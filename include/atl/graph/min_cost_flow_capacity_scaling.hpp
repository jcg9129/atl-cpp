#pragma once
#include <atl/graph/detail/min_cost_flow_common.hpp>
#include <algorithm>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <ranges>
#include <utility>
#include <vector>

namespace atl::graph {
	/**
	 * @brief Capacity-scaling primal-dual circulation with a factor of four,
	 * indexed binary-heap Dijkstra, nearest-deficit early stop and settled-only
	 * potential updates. A negative-reward sink-to-source arc maximizes value.
	 * Negative costs and cycles are supported by an initial circulation solve.
	 * @pre Negative-cost capacities are below max(F). At each vertex, the sums
	 * of incoming and outgoing negative-cost capacities fit F (asserted).
	 * @pre Endpoints are below n, capacities and limit are nonnegative, and
	 * fewer than UINT32_MAX/2 input arcs leave room for the closure (asserted).
	 * Capacities and limit are integer-valued; the cost computation type is integer.
	 * Conversions are exact; per-vertex saturation sums and excesses fit F.
	 * The sufficient bound 16*(n+1)*(max|cost|+1) fits C (asserted without overflow).
	 * For every input edge, capacity(e)*|cost(e)| and the sum of these
	 * nonnegative products fit C, regardless of the returned optimal witness.
	 * Arithmetic is checked
	 * before addition, subtraction and multiplication with ATL_ASSERT enabled.
	 * @tparam Flow Flow arithmetic, or void for the edge capacity type.
	 * @tparam Cost Integer cost arithmetic, or void for the edge cost type.
	 * @tparam EdgeList Stable const forward costed edge range without lower bounds.
	 * @param n Vertex count, below none-1.
	 * @param edges Input edges, in output witness order.
	 * @param source Valid source vertex, distinct from sink.
	 * @param sink Valid sink vertex.
	 * @param limit Nonnegative integer-valued maximum flow value (asserted).
	 * @return Exact maximum value, minimum cost and owned per-edge flows.
	 * @complexity O(n+m + m log(U+1) (m+n) log(n+1)) time, where U bounds capacities;
	 * O(n+m) heap storage and O(1) stack.
	 * @note Runtime only. Allocation failures propagate. No tie order is promised.
	 */
	template<typename Flow = void, typename Cost = void, graph::cost_capacitated_edge_list EdgeList>
		requires(graph::detail::cost_network<graph::detail::flow_t<Flow, EdgeList>, graph::detail::cost_type<Cost, EdgeList>, EdgeList>
				 && graph::detail::unbounded_cost_edges<EdgeList>
				 && std::numeric_limits<graph::detail::cost_type<Cost, EdgeList>>::is_integer)
	[[nodiscard]] auto min_cost_max_flow_by_capacity_scaling(
		std::size_t n, EdgeList const &edges, graph::vertex_id source, graph::vertex_id sink,
		graph::detail::flow_t<Flow, EdgeList> limit = (std::numeric_limits<graph::detail::flow_t<Flow, EdgeList>>::max)()) {
		using F = graph::detail::flow_t<Flow, EdgeList>;
		using C = graph::detail::cost_type<Cost, EdgeList>;
		atl_assert(n < graph::none - 1 && source < n && sink < n && source != sink && limit >= 0);
		if constexpr (std::is_floating_point_v<F>) atl_assert(std::trunc(limit) == limit);
		graph::min_cost_flow_result<F, C> r;
		C largest = 0;
		F out = 0, top = 0;
		bool has_negative = false;
		std::vector<graph::flow_arc<F, C>> arcs;
		if constexpr (std::ranges::sized_range<EdgeList const>) {
			atl_assert(std::ranges::size(edges) < arcs.max_size());
			arcs.reserve(std::ranges::size(edges) + 1);
		}
		{
			auto edges_it = std::ranges::begin(edges);
			auto edges_last = std::ranges::end(edges);
			for (; edges_it != edges_last; ++edges_it) {
				auto const &e = *edges_it;
				atl_assert(graph::source(e) < n && graph::target(e) < n && graph::capacity(e) >= 0);
				arcs.push_back({graph::vertex_id(graph::source(e)), graph::vertex_id(graph::target(e)), F(graph::capacity(e)), C(graph::cost(e))});
				atl_assert(arcs.size() < (std::numeric_limits<uint32>::max)() / 2);
				C const c = arcs.back().cost;
				atl_assert(c != std::numeric_limits<C>::lowest());
				has_negative = has_negative || c < C(0);
				largest = (std::max)(largest, c < C(0) ? C(-c) : c);
				top = (std::max)(top, arcs.back().capacity);
				if (arcs.back().from == source && arcs.back().to != source)
					out = arcs.back().capacity > limit - out ? limit : F(out + arcs.back().capacity);
			}
		}
		if constexpr (std::numeric_limits<C>::is_integer && std::numeric_limits<C>::digits < std::numeric_limits<std::size_t>::digits)
			atl_assert(n < std::size_t((std::numeric_limits<C>::max)()));
		// R=nL+1 beats every simple source-to-sink path. A simple residual
		// path, including the closure, costs at most B=2R in magnitude.
		// Searches start with prices in [-2B,0], offer distances <=3B and
		// leave prices in [-5B,0]. The conditional normalization below and
		// reduced-cost intermediates need at most 6B <=16(n+1)(L+1).
		atl_assert(largest < (std::numeric_limits<C>::max)() / C(16) / C(n + 1));
		C const reward = C(graph::detail::cost_product(C(n), largest) + 1);
		C const path_bound = graph::detail::cost_product(C(2), reward);
		C const price_floor = C(-graph::detail::cost_product(C(2), path_bound));
		arcs.push_back({sink, source, out, C(-reward)});
		graph::detail::cost_residual<F, C> net(n, arcs);
		std::vector<C> pi(n, 0), dist(n);
		C minimum_pi = 0;
		std::vector<F> excess(n, 0);
		// Start with the closure fully used, but hide its return residual
		// until the unit phase. A coarse phase must retain unroutable excess
		// for smaller thresholds instead of cancelling its injected supply.
		uint32 const closure = net.input_arc.back(), fallback = net.mate[closure];
		net.capacity[closure] = 0;
		net.capacity[fallback] = 0;
		std::vector<uint32> in_arc(n), position(n, graph::none), settled, deficits;

		struct label {
			C distance;
			uint32 vertex;
		};

		std::vector<label> heap;
		heap.reserve(n);
		settled.reserve(n);
		deficits.reserve(n);
		auto const reduced = [&](C c, C from, C to) {
			graph::detail::add_flow(c, from);
			return graph::detail::flow_difference(c, to);
		};
		auto const offer = [&](uint32 v, C d) {
			uint32 at = position[v];
			if (at == graph::none) {
				at = uint32(heap.size());
				heap.push_back({d, v});
			}
			while (at != 0) {
				uint32 const parent = (at - 1) / 2;
				if (heap[parent].distance <= d) break;
				heap[at] = heap[parent];
				position[heap[at].vertex] = at;
				at = parent;
			}
			heap[at] = {d, v};
			position[v] = at;
		};
		if (has_negative) {
			// Saturation leaves only nonnegative original residual costs.
			// Track both sums separately so cancellation cannot hide overflow.
			std::vector<F> incoming(n, 0), outgoing(n, 0);
			for (std::size_t i = 0; i + 1 < arcs.size(); ++i) {
				if (arcs[i].cost >= C(0)) continue;
				F const amount = arcs[i].capacity;
				atl_assert(amount < (std::numeric_limits<F>::max)());
				graph::detail::add_flow(outgoing[arcs[i].from], amount);
				graph::detail::add_flow(incoming[arcs[i].to], amount);
				uint32 const a = net.input_arc[i];
				net.capacity[a] = 0;
				net.capacity[net.mate[a]] = amount;
			}
			for (uint32 v = 0; v < n; ++v)
				excess[v] = graph::detail::flow_difference(incoming[v], outgoing[v]);
		}
		// The first pass restores a minimum-cost circulation, whose residual
		// has no negative cycles; the terminal pass reuses those potentials.
		// Keep the phases in this function: a large capturing lambda can hide
		// the local vectors' non-aliasing relationships from the optimizer.
		for (bool terminal_phase = !has_negative;; terminal_phase = true) {
			if (terminal_phase) {
				excess[source] = out;
				excess[sink] = F(-out);
			}
			F const threshold = terminal_phase ? (std::min)(top, out) : top;
			F delta = 1;
			while (delta <= threshold / 2) delta *= 2;
			for (;;) {
				// Complete the closure residual pair when every positive
				// integer capacity is eligible; returning unused supply is now safe.
				if (terminal_phase && delta == 1) net.capacity[fallback] = out;
				// Restore dual feasibility on the newly admitted residual arcs.
				for (uint32 v = 0; v < n; ++v)
					for (uint32 a = net.offset[v]; a < net.offset[v + 1]; ++a) {
						if (net.capacity[a] < delta) continue;
						uint32 const w = net.head[a];
						if (reduced(net.cost[a], pi[v], pi[w]) >= C(0)) continue;
						F const amount = net.capacity[a];
						if (w != v) { // a saturated self-loop leaves the excess unchanged
							graph::detail::add_flow(excess[v], F(-amount));
							graph::detail::add_flow(excess[w], amount);
						}
						net.capacity[net.mate[a]] += amount;
						net.capacity[a] = 0;
					}
				deficits.clear();
				for (uint32 v = 0; v < n; ++v)
					if (excess[v] <= F(-delta)) deficits.push_back(v);
				std::size_t next_deficit = 0;
				for (uint32 src = 0; src < n; ++src)
					while (excess[src] >= delta) {
						while (next_deficit < deficits.size() && excess[deficits[next_deficit]] > F(-delta)) ++next_deficit;
						if (next_deficit == deficits.size()) break;
						if (minimum_pi < price_floor) {
							graph::detail::normalize_cost_potentials(net, pi, delta, C(0));
							minimum_pi = *std::ranges::min_element(pi);
						}
						offer(src, C(0));
						uint32 dst = src;
						C reach = 0;
						while (!heap.empty()) {
							auto const [d, v] = heap.front();
							if (excess[v] <= F(-delta)) {
								dst = v;
								reach = d;
								break;
							}
							position[v] = graph::none - 1;
							dist[v] = d;
							settled.push_back(v);
							label const last = heap.back();
							heap.pop_back();
							if (!heap.empty()) {
								uint32 at = 0;
								while (std::size_t(at) * 2 + 1 < heap.size()) {
									uint32 child = at * 2 + 1;
									if (child + 1 < heap.size() && heap[child + 1].distance < heap[child].distance) ++child;
									if (last.distance <= heap[child].distance) break;
									heap[at] = heap[child];
									position[heap[at].vertex] = at;
									at = child;
								}
								heap[at] = last;
								position[last.vertex] = at;
							}
							C base = d;
							graph::detail::add_flow(base, pi[v]);
							for (uint32 a = net.offset[v]; a < net.offset[v + 1]; ++a) {
								if (net.capacity[a] < delta) continue;
								uint32 const w = net.head[a], at = position[w];
								if (at == graph::none - 1) continue;
								C const candidate = reduced(net.cost[a], base, pi[w]);
								atl_assert(candidate >= d);
								if (at == graph::none || candidate < heap[at].distance) {
									in_arc[w] = a;
									offer(w, candidate);
								}
							}
						}
						// Subtracting reach from the usual clamped update changes
						// only a common offset: unsettled potentials stay untouched.
						for (uint32 v : settled) {
							if (dst != src) graph::detail::add_flow(pi[v], graph::detail::flow_difference(dist[v], reach));
							minimum_pi = (std::min)(minimum_pi, pi[v]);
							position[v] = graph::none;
						}
						for (auto const &entry : heap) position[entry.vertex] = graph::none;
						heap.clear();
						settled.clear();
						if (dst == src) break;
						F push = (std::min)(excess[src], graph::detail::flow_difference(F(0), excess[dst]));
						for (uint32 v = dst; v != src; v = net.head[net.mate[in_arc[v]]])
							push = (std::min)(push, net.capacity[in_arc[v]]);
						for (uint32 v = dst; v != src; v = net.head[net.mate[in_arc[v]]]) {
							net.capacity[in_arc[v]] -= push;
							net.capacity[net.mate[in_arc[v]]] += push;
						}
						excess[src] -= push;
						excess[dst] += push;
					}
				if (delta == 1) break;
				delta = delta <= 4 ? F(1) : F(delta / 4);
			}
			for (auto const ex : excess) atl_assert(ex == 0);
			if (terminal_phase) break;
		}
		r.edge_flow = graph::detail::edge_flows(net);
		r.value = r.edge_flow.back();
		r.edge_flow.pop_back();
		for (std::size_t i = 0; i < r.edge_flow.size(); ++i)
			graph::detail::add_flow(r.cost, graph::detail::cost_product(C(r.edge_flow[i]), arcs[i].cost));
		return r;
	}

}
