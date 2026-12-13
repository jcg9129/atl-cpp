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
		concept unbounded_cost_edges = !bounded_capacitated_edge<std::ranges::range_value_t<EdgeList>>
									&& !bounded_capacitated_edge<std::remove_cvref_t<std::ranges::range_reference_t<EdgeList const>>>;

		// Division checks the product without first forming an overflowing bound.
		template<cost_arithmetic Value>
		[[nodiscard]] constexpr Value cost_product(Value a, Value b) {
			if (a > 0) {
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
				for (auto const &e : edges) {
					atl_assert(graph::source(e) < n && graph::target(e) < n
							   && graph::capacity(e) >= 0);
					++offset[graph::source(e) + 1];
					++offset[graph::target(e) + 1];
				}
				for (std::size_t v = 0; v < n; ++v) offset[v + 1] += offset[v];
				head.resize(2 * m);
				capacity.resize(2 * m);
				cost.resize(2 * m);
				mate.resize(2 * m);
				input_arc.resize(m);
				std::vector<uint32> cursor(offset.begin(), offset.end() - 1);
				std::size_t i = 0;
				for (auto const &e : edges) {
					uint32 const a = cursor[graph::source(e)]++;
					uint32 const b = cursor[graph::target(e)]++;
					head[a] = graph::target(e);
					capacity[a] = Flow(graph::capacity(e));
					cost[a] = Cost(graph::cost(e));
					head[b] = graph::source(e);
					capacity[b] = 0;
					atl_assert(cost[a] != std::numeric_limits<Cost>::lowest());
					cost[b] = -cost[a];
					mate[a] = b;
					mate[b] = a;
					input_arc[i++] = a;
				}
			}
		};

		template<signed_flow_value Flow, cost_arithmetic Cost>
			requires(std::semiregular<Flow> && std::convertible_to<int, Flow>)
		[[nodiscard]] std::vector<Flow> edge_flows(cost_residual<Flow, Cost> const &net) {
			std::vector<Flow> flow(net.input_arc.size());
			for (std::size_t i = 0; i < flow.size(); ++i) flow[i] = net.capacity[net.mate[net.input_arc[i]]];
			return flow;
		}

	}
}
