#pragma once
#include <atl/graph/concepts.hpp>
#include <atl/graph/detail/edge_count.hpp>
#include <atl/graph/max_flow.hpp>
#include <atl/types/alias.hpp>
#include <atl/utils/assert.hpp>
#include <algorithm>
#include <concepts>
#include <cstddef>
#include <limits>
#include <ranges>
#include <type_traits>
#include <utility>
#include <vector>

namespace atl::graph {
	/**
	 * @brief An owned optimum flow witness: the flow value, its
	 *        cost and a witness (per-edge flows). The dual
	 *        certificate is a separate call: @ref atl::graph::min_cost_flow_potentials.
	 * @tparam Flow Signed capacity and flow arithmetic.
	 * @tparam Cost Signed objective and potential arithmetic.
	 */
	template<signed_flow_value Flow, signed_flow_value Cost>
	struct min_cost_flow_result {
		Flow value{};				 /**< the flow value (min_cost_max_flow) or the supplied amount (min_cost_feasible_flow) */
		Cost cost{};				 ///< Sum of cost times flow, accumulated in input order.
		std::vector<Flow> edge_flow; ///< flow on each input edge, parallel to the input
	};

	namespace detail {
		template<typename Cost>
		concept cost_arithmetic = signed_flow_value<Cost> && std::semiregular<Cost>
							   && std::convertible_to<int, Cost> && std::constructible_from<Cost, std::size_t>
							   && requires(Cost a, Cost b) {
									  { a * b } -> std::convertible_to<Cost>;
									  { a / b } -> std::convertible_to<Cost>;
									  a *= b;
								  };

		template<typename Flow, typename Cost, typename EdgeList>
		concept cost_network = bounded_flow_network<Flow, EdgeList> && cost_capacitated_edge_list<EdgeList>
							&& cost_arithmetic<Cost>
							&& requires(std::ranges::range_reference_t<EdgeList const> e, Flow flow) {
								   Cost(graph::cost(e));
								   Cost(flow);
							   };

		template<typename EdgeList>
		concept unbounded_cost_edges = !bounded_capacitated_edge<std::ranges::range_value_t<EdgeList const>>
									&& !bounded_capacitated_edge<std::remove_cvref_t<std::ranges::range_reference_t<EdgeList const>>>;

		// Division checks the product without first forming an overflowing bound.
		template<cost_arithmetic Value>
		[[nodiscard]] constexpr Value cost_product(Value a, Value b) {
			if constexpr (std::is_floating_point_v<Value>) {
				// dividing an extremum by |b| < 1 would itself overflow: check the product
				Value const product = a * b;
				atl_assert(product <= (std::numeric_limits<Value>::max)() && product >= std::numeric_limits<Value>::lowest());
				return product;
			} else if (a > 0) {
				atl_assert(b > 0 ? a <= (std::numeric_limits<Value>::max)() / b
								 : b >= std::numeric_limits<Value>::lowest() / a);
			} else if (a < 0) {
				atl_assert(b > 0 ? a >= std::numeric_limits<Value>::lowest() / b
								 : b == 0 || a >= (std::numeric_limits<Value>::max)() / b);
			}
			return Value(a * b);
		}

		template<signed_flow_value Value>
		[[nodiscard]] constexpr Value flow_difference(Value value, Value subtract) {
			atl_assert(subtract >= 0 ? value >= std::numeric_limits<Value>::lowest() + subtract
									 : value <= (std::numeric_limits<Value>::max)() + subtract);
			return Value(value - subtract);
		}

		template<typename Cost, typename EdgeList>
		using cost_type = std::conditional_t<std::is_void_v<Cost>, cost_t<EdgeList>, Cost>;

		/**
		 * @brief The costed residual: max_flow's scan-friendly layout plus a
		 *        per-arc cost array (`-cost` on the reverse arcs).
		 */
		template<signed_flow_value Flow, cost_arithmetic Cost>
			requires(std::semiregular<Flow> && std::convertible_to<int, Flow>)
		struct cost_residual {
			std::vector<uint32> offset, head, mate, input_arc;
			std::vector<Flow> capacity;
			std::vector<Cost> cost;

			template<cost_capacitated_edge_list EdgeList>
				requires cost_network<Flow, Cost, EdgeList>
			cost_residual(std::size_t n, EdgeList const &edges) {
				auto const m = detail::checked_edge_count(edges, (std::numeric_limits<uint32>::max)() / 2);
				atl_assert(n < none - 1 && m <= (std::numeric_limits<uint32>::max)() / 2);
				offset.assign(n + 1, 0);
				{
					auto edges_it = std::ranges::begin(edges);
					auto edges_last = std::ranges::end(edges);
					for (; edges_it != edges_last; ++edges_it) {
						auto const &e = *edges_it;
						atl_assert(graph::source(e) < n && graph::target(e) < n
								   && graph::capacity(e) >= 0);
						++offset[graph::source(e) + 1];
						++offset[graph::target(e) + 1];
					}
				}
				for (std::size_t v = 0; v < n; ++v) offset[v + 1] += offset[v];
				head.resize(2 * m);
				capacity.resize(2 * m);
				cost.resize(2 * m);
				mate.resize(2 * m);
				input_arc.resize(m);
				std::vector<uint32> cursor(offset.begin(), offset.end() - 1);
				std::size_t i = 0;
				{
					auto edges_it = std::ranges::begin(edges);
					auto edges_last = std::ranges::end(edges);
					for (; edges_it != edges_last; ++edges_it) {
						auto const &e = *edges_it;
						uint32 const a = cursor[graph::source(e)]++;
						uint32 const b = cursor[graph::target(e)]++;
						head[a] = graph::target(e);
						capacity[a] = Flow(graph::capacity(e));
						cost[a] = Cost(graph::cost(e));
						head[b] = graph::source(e);
						capacity[b] = 0;
						atl_assert(cost[a] != std::numeric_limits<Cost>::lowest());
						cost[b] = Cost(-cost[a]);
						mate[a] = b;
						mate[b] = a;
						input_arc[i++] = a;
					}
				}
			}
		};

		// Rebase feasible, nonpositive prices using a virtual zero-cost source.
		// Dijkstra starts with -price[v], so price[v]+distance[v] is the
		// shortest original (cost+slack) path from that source. It lies in
		// [-(n-1)*max|cost|, 0]; eligibility may further restrict the paths.
		// Optional fixed vertices instead have virtual arcs of cost price[v],
		// hence initial distance zero. Their feasible prices stay unchanged;
		// the lower bound then also includes the minimum fixed price.
		// Callers use this only when a cheap drift guard exhausts its budget.
		template<signed_flow_value Flow, cost_arithmetic Cost>
		void normalize_cost_potentials(cost_residual<Flow, Cost> const &net, std::vector<Cost> &price, Flow threshold, Cost slack,
									   std::vector<uint8> const &fixed = {}) {
			std::size_t const n = price.size();
			atl_assert(fixed.empty() || fixed.size() == n);
			std::vector<Cost> distance(n);
			std::vector<uint32> heap(n), position(n);
			for (uint32 v = 0; v < n; ++v) {
				atl_assert(price[v] <= 0);
				distance[v] = !fixed.empty() && fixed[v] ? Cost(0) : Cost(-price[v]);
				heap[v] = v;
			}
			std::ranges::make_heap(heap, [&](uint32 v, uint32 w) { return distance[v] > distance[w]; });
			for (uint32 i = 0; i < n; ++i) position[heap[i]] = i;
			while (!heap.empty()) {
				uint32 const v = heap.front(), last = heap.back();
				heap.pop_back();
				position[v] = graph::none;
				if (!heap.empty()) {
					uint32 at = 0;
					while (std::size_t(at) * 2 + 1 < heap.size()) {
						uint32 child = at * 2 + 1;
						if (child + 1 < heap.size() && distance[heap[child + 1]] < distance[heap[child]]) ++child;
						if (distance[last] <= distance[heap[child]]) break;
						heap[at] = heap[child];
						position[heap[at]] = at;
						at = child;
					}
					heap[at] = last;
					position[last] = at;
				}
				Cost const base = detail::flow_difference(distance[v], Cost(-price[v]));
				for (uint32 a = net.offset[v]; a < net.offset[v + 1]; ++a) {
					uint32 const w = net.head[a];
					if (net.capacity[a] <= 0 || net.capacity[a] < threshold || position[w] == graph::none) continue;
					Cost candidate = base;
					detail::add_flow(candidate, net.cost[a]);
					detail::add_flow(candidate, slack);
					candidate = detail::flow_difference(candidate, price[w]);
					atl_assert(candidate >= distance[v]);
					if (candidate >= distance[w]) continue;
					distance[w] = candidate;
					uint32 at = position[w];
					while (at != 0) {
						uint32 const parent = (at - 1) / 2;
						if (distance[heap[parent]] <= candidate) break;
						heap[at] = heap[parent];
						position[heap[at]] = at;
						at = parent;
					}
					heap[at] = w;
					position[w] = at;
				}
			}
			for (uint32 v = 0; v < n; ++v) detail::add_flow(price[v], distance[v]);
		}

		// Preserve every price in the deficit-reachable region. Only vertices
		// without a residual path to a deficit can be raised by this guard,
		// so it does not reset the active vertices' local relabel progress.
		template<signed_flow_value Flow, cost_arithmetic Cost>
		void normalize_unreached_cost_potentials(cost_residual<Flow, Cost> const &net, std::vector<Cost> &price,
												 std::vector<Flow> const &excess, Cost slack) {
			std::vector<uint8> fixed(price.size(), 0);
			std::vector<uint32> queue;
			queue.reserve(price.size());
			for (uint32 v = 0; v < price.size(); ++v)
				if (excess[v] < 0) {
					fixed[v] = 1;
					queue.push_back(v);
				}
			for (std::size_t front = 0; front < queue.size(); ++front) {
				uint32 const w = queue[front];
				for (uint32 a = net.offset[w]; a < net.offset[w + 1]; ++a) {
					uint32 const v = net.head[a];
					if (fixed[v] || net.capacity[net.mate[a]] <= 0) continue;
					fixed[v] = 1;
					queue.push_back(v);
				}
			}
			detail::normalize_cost_potentials(net, price, Flow(0), slack, fixed);
		}

		template<signed_flow_value Flow, cost_arithmetic Cost>
			requires(std::semiregular<Flow> && std::convertible_to<int, Flow>)
		[[nodiscard]] std::vector<Flow> edge_flows(cost_residual<Flow, Cost> const &net) {
			std::vector<Flow> flow(net.input_arc.size());
			for (std::size_t i = 0; i < flow.size(); ++i) flow[i] = net.capacity[net.mate[net.input_arc[i]]];
			return flow;
		}

	}
}
