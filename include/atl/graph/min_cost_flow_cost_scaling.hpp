#pragma once
#include <atl/graph/detail/min_cost_flow_common.hpp>
#include <algorithm>
#include <concepts>
#include <cstddef>
#include <limits>
#include <ranges>
#include <utility>
#include <vector>

namespace atl::graph {
	namespace detail {
		/** @brief CSR residual with reversed vertex numbering and forward arcs first. */
		template<graph::signed_flow_value F, graph::detail::cost_arithmetic C, graph::cost_capacitated_edge_list EdgeList>
			requires graph::detail::cost_network<F, C, EdgeList>
		[[nodiscard]] auto partial_augment_residual(std::size_t n, EdgeList const &edges) {
			std::vector<graph::flow_arc<F, C>> const empty;
			graph::detail::cost_residual<F, C> net(n, empty);
			auto const m = graph::detail::checked_edge_count(edges, (std::numeric_limits<uint32>::max)() / 2);
			std::vector<uint32> forward_count(n, 0);
			{
				auto edges_it = std::ranges::begin(edges);
				auto edges_last = std::ranges::end(edges);
				for (; edges_it != edges_last; ++edges_it) {
					auto const &e = *edges_it;
					atl_assert(graph::source(e) < n && graph::target(e) < n && graph::capacity(e) >= 0);
					++net.offset[n - graph::source(e)];
					++net.offset[n - graph::target(e)];
					++forward_count[n - 1 - graph::source(e)];
				}
			}
			for (std::size_t v = 0; v < n; ++v) net.offset[v + 1] += net.offset[v];
			net.head.resize(2 * m);
			net.mate.resize(2 * m);
			net.capacity.resize(2 * m);
			net.cost.resize(2 * m);
			net.input_arc.resize(m);
			std::vector<uint32> forward(net.offset.begin(), net.offset.end() - 1), backward(n);
			for (uint32 v = 0; v < n; ++v) backward[v] = net.offset[v] + forward_count[v];
			{
				std::size_t i = 0;
				auto edges_it = std::ranges::begin(edges);
				auto edges_last = std::ranges::end(edges);
				for (; edges_it != edges_last; ++edges_it) {
					auto const &e = *edges_it;
					uint32 const a = forward[n - 1 - graph::source(e)]++;
					net.head[a] = uint32(n - 1 - graph::target(e));
					net.cost[a] = C(graph::cost(e));
					atl_assert(net.cost[a] != std::numeric_limits<C>::lowest());
					net.capacity[a] = F(graph::capacity(e));
					net.input_arc[i++] = a;
				}
			}
			for (uint32 v = 0; v < n; ++v)
				for (uint32 a = net.offset[v] + forward_count[v]; a-- > net.offset[v];) {
					uint32 const b = backward[net.head[a]]++;
					net.head[b] = v;
					net.cost[b] = C(-net.cost[a]);
					net.capacity[b] = F(0);
					net.mate[a] = b;
					net.mate[b] = a;
				}
			return net;
		}
	}

	/**
	 * @brief Integer cost scaling with bounded admissible-path searches.
	 *
	 * Fixes the maximum flow value with a max-flow pass, then
	 * refines epsilon-optimal residuals using FIFO partial augmentation,
	 * price refinement and global price updates. Parallel arcs, self-loops,
	 * negative cycles and disconnected components are supported.
	 * @tparam Flow Signed flow arithmetic, or void for the capacity type.
	 * @tparam Cost Integer cost arithmetic, or void for the edge cost type.
	 * @tparam EdgeList Stable const forward costed edge range without bounds.
	 * @param n Vertex count; n+1 must satisfy max_flow's size bound.
	 * @param edges Input arcs in output witness order.
	 * @param source Source vertex, distinct from sink.
	 * @param sink Sink vertex.
	 * @param limit Nonnegative maximum value.
	 * @return Exact maximum value, minimum cost and per-input-edge flows.
	 * @pre Endpoints are below n, capacities and limit are nonnegative, and
	 * fewer than UINT32_MAX/2 input arcs leave room for the extra source (asserted).
	 * Conversions are exact. Flow covers per-vertex saturation sums and
	 * excesses; the max-flow pass injects at most limit, even if source
	 * capacities sum above max(Flow). For every input edge, capacity(e)*|cost(e)|
	 * and the sum of these nonnegative products fit Cost, regardless of the
	 * returned optimal witness. For nonzero costs, the sufficient bound
	 * 128*(n+1)^2*(max|cost|+1) fits Cost (asserted without overflow).
	 * All-zero costs return the max-flow witness without scaling or this bound.
	 * All price arithmetic is additionally checked, like the library.
	 * @complexity O(n+m + n^2 m log((n+1)(D+1))) time, where D=max|cost| (zero for no edges),
	 * O(n+m) heap storage and O(1) call stack.
	 * @note Runtime only; integer costs. Allocation failures propagate.
	 */
	template<typename Flow = void, typename Cost = void, graph::cost_capacitated_edge_list EdgeList>
		requires(graph::detail::cost_network<graph::detail::flow_t<Flow, EdgeList>, graph::detail::cost_type<Cost, EdgeList>, EdgeList>
				 && graph::detail::unbounded_cost_edges<EdgeList>
				 && std::numeric_limits<graph::detail::cost_type<Cost, EdgeList>>::is_integer)
	[[nodiscard]] auto min_cost_max_flow_by_cost_scaling(
		std::size_t n, EdgeList const &edges, graph::vertex_id source, graph::vertex_id sink,
		graph::detail::flow_t<Flow, EdgeList> limit = (std::numeric_limits<graph::detail::flow_t<Flow, EdgeList>>::max)()) {
		using F = graph::detail::flow_t<Flow, EdgeList>;
		using C = graph::detail::cost_type<Cost, EdgeList>;
		static_assert(std::numeric_limits<C>::is_integer);
		atl_assert(source < n && sink < n && source != sink && limit >= 0);
		atl_assert(n < (std::size_t(1) << 31) - 1);
		auto net = detail::partial_augment_residual<F, C>(n, edges);
		C largest = 0;
		for (auto const c : net.cost) largest = (std::max)(largest, c < C(0) ? C(-c) : c);
		if (largest > C(0)) {
			atl_assert(n < (std::numeric_limits<std::size_t>::max)() / 64);
			if constexpr (std::numeric_limits<C>::digits < std::numeric_limits<std::size_t>::digits)
				atl_assert(n + 1 <= std::size_t((std::numeric_limits<C>::max)()));
			atl_assert(largest < (std::numeric_limits<C>::max)() / C(128) / C(n + 1) / C(n + 1));
		}

		graph::min_cost_flow_result<F, C> result;
		std::vector<C> price(n, 0);
		std::vector<F> excess(n, 0);

		std::vector<uint32> current(n), queue(n + 1), indegree(n);
		std::vector<uint8> queued(n, 0);
		// A broad zero-cost source region supplies many independent active
		// vertices. Amortize global scans over more local work in that case.
		std::size_t supply_region = 1;
		queue[0] = uint32(n - 1 - source);
		queued[n - 1 - source] = 1;
		for (std::size_t front = 0; front < supply_region; ++front) {
			uint32 const v = queue[front];
			for (uint32 a = net.offset[v]; a < net.offset[v + 1]; ++a) {
				uint32 const w = net.head[a];
				if (net.cost[a] != C(0) || queued[w] || (net.capacity[a] <= 0 && net.capacity[net.mate[a]] <= 0)) continue;
				queued[w] = 1;
				queue[supply_region++] = w;
			}
		}
		bool const broad_supply = supply_region > n / supply_region;
		std::size_t const update_period = broad_supply ? 3 * n : n / 4 + 1;
		{
			std::vector<graph::flow_arc<F>> plain;
			plain.reserve(net.input_arc.size() + 1);
			{
				auto edges_it = std::ranges::begin(edges);
				auto edges_last = std::ranges::end(edges);
				for (; edges_it != edges_last; ++edges_it) {
					auto const &e = *edges_it;
					plain.push_back({graph::vertex_id(graph::source(e)), graph::vertex_id(graph::target(e)), F(graph::capacity(e))});
				}
			}
			plain.push_back({uint32(n), source, limit});
			if (broad_supply || largest == C(0)) {
				auto feasible = graph::max_flow(n + 1, plain, uint32(n), sink);
				result.value = feasible.value;
				if (largest == C(0)) {
					result.edge_flow = std::move(feasible.edge_flow);
					result.edge_flow.pop_back();
					return result;
				}
				for (std::size_t i = 0; i < net.input_arc.size(); ++i) {
					uint32 const arc = net.input_arc[i];
					net.capacity[arc] -= feasible.edge_flow[i];
					net.capacity[net.mate[arc]] = feasible.edge_flow[i];
				}
			} else {
				result.value = graph::max_flow_value(n + 1, plain, uint32(n), sink);
				excess[n - 1 - source] = result.value;
				excess[n - 1 - sink] = F(-result.value);
			}
		}
		C const alpha = 16;
		C const cost_scale = graph::detail::cost_product(C(16), C(n + 1));
		C const scaled_largest = graph::detail::cost_product(largest, cost_scale);
		// Write M=scaled_largest, H=(n+1)M. Epsilon<=M/32 and the entry
		// bound covers 8H. Refinements stay above -2H. During flow repair,
		// deficit prices stay fixed. A phase-end normalization bounds the
		// next phase's starting prices above -(n-1)M when needed.
		// A simple residual path to a deficit, including pending backwards
		// arcs during relabel, bounds local prices below by
		// -2H-(n-1)(M+2epsilon)>-49H/16. Every deficit-reachable vertex
		// obeys that bound. Normalize unreached prices below -5H after
		// global updates, preserving all deficit-reachable prices. The
		// normalized minimum exceeds -65H/16, above the guard's floor.
		// A global update shifts by <=2H, so even unreached prices stay
		// above -7H before the guard, independently of the update count.
		// Slack 2epsilon-1 preserves the strict integer c_p>-2epsilon
		// invariant; all intermediate arithmetic remains below 8H.
		C const price_budget = graph::detail::cost_product(C(n + 1), scaled_largest);
		C const refine_floor = C(-graph::detail::cost_product(C(2), price_budget));
		C const price_floor = C(-graph::detail::cost_product(C(5), price_budget));
		// Start one binary digit below the usual largest/alpha estimate.
		// Even with truncation the initial cost/epsilon ratio is below 4*alpha.
		C epsilon = (std::max)(C(1), C(scaled_largest / C(32)));
		for (auto &c : net.cost) c = graph::detail::cost_product(c, cost_scale);

		auto const reduced = [&](uint32 v, uint32 a) {
			C c = net.cost[a];
			graph::detail::add_flow(c, graph::detail::flow_difference(price[v], price[net.head[a]]));
			return c;
		};
		// Intrusive distance buckets have one entry per vertex. The factor
		// 4*alpha covers truncated scaling ratios and relaxed global updates.
		std::size_t rank_limit = 4 * std::size_t(alpha) * (n + 1);
		if constexpr (std::numeric_limits<C>::digits < std::numeric_limits<std::size_t>::digits)
			rank_limit = (std::min)(rank_limit, std::size_t((std::numeric_limits<C>::max)()));
		std::vector<uint32> buckets(rank_limit, graph::none), next(n), previous(n);
		std::size_t used_buckets = 0;
		auto const clear_buckets = [&] {
			for (std::size_t r = 0; r < used_buckets; ++r) buckets[r] = graph::none;
			used_buckets = 0;
		};
		std::vector<std::size_t> rank(n);
		auto const insert_bucket = [&](uint32 v, std::size_t r) {
			used_buckets = (std::max)(used_buckets, r + 1);
			rank[v] = r;
			previous[v] = graph::none;
			next[v] = buckets[r];
			if (next[v] != graph::none) previous[next[v]] = v;
			buckets[r] = v;
		};
		auto const remove_bucket = [&](uint32 v) {
			if (previous[v] == graph::none)
				buckets[rank[v]] = next[v];
			else
				next[previous[v]] = next[v];
			if (next[v] != graph::none) previous[next[v]] = previous[v];
		};
		// Topologically rank negative residual arcs, then propagate ranks
		// downhill through all residual arcs. A successful pass tightens the
		// dual without changing flow. Cycles or a bounded work budget fall
		// back to flow repair, restoring the prices from before the attempt.
		auto const refine_price = [&] {
			auto const saved = price;
			for (int pass = 0; pass < 8; ++pass) {
				std::ranges::fill(indegree, uint32(0));
				std::ranges::fill(rank, std::size_t(0));
				for (uint32 v = uint32(n); v-- > 0;)
					for (uint32 a = net.offset[v]; a < net.offset[v + 1]; ++a)
						if (net.capacity[a] > 0 && reduced(v, a) < C(0)) ++indegree[net.head[a]];
				std::size_t front = 0, back = 0, top_rank = 0;
				for (uint32 v = 0; v < n; ++v)
					if (indegree[v] == 0) queue[back++] = v;
				while (front < back) {
					uint32 const v = queue[front++];
					for (uint32 a = net.offset[v]; a < net.offset[v + 1]; ++a) {
						if (net.capacity[a] <= 0) continue;
						C const c = reduced(v, a);
						if (c >= C(0)) continue;
						uint32 const w = net.head[a];
						C const step = C(-(c + 1) / epsilon);
						if (step >= C(rank_limit - rank[v])) {
							price = saved;
							return false;
						}
						rank[w] = (std::max)(rank[w], rank[v] + std::size_t(step));
						top_rank = (std::max)(top_rank, rank[w]);
						if (--indegree[w] == 0) queue[back++] = w;
					}
				}
				if (back != n) {
					price = saved;
					return false;
				}
				if (top_rank == 0) return true;
				clear_buckets();
				for (uint32 v = uint32(n); v-- > 0;)
					if (rank[v] > 0) insert_bucket(v, rank[v]);
				for (std::size_t r = top_rank; r > 0; --r) {
					while (buckets[r] != graph::none) {
						uint32 const v = buckets[r];
						remove_bucket(v);
						for (uint32 a = net.offset[v]; a < net.offset[v + 1]; ++a) {
							uint32 const w = net.head[a];
							if (net.capacity[a] <= 0 || rank[w] >= r) continue;
							C const c = reduced(v, a);
							C length = c < C(0) ? C(-1) : C(c / epsilon);
							graph::detail::add_flow(length, C(1));
							if (length >= C(r - rank[w])) continue;
							if (rank[w] > 0) remove_bucket(w);
							insert_bucket(w, r - std::size_t(length));
						}
					}
				}
				for (uint32 v = uint32(n); v-- > 0;) {
					C const shift = graph::detail::cost_product(epsilon, C(rank[v]));
					if (shift > graph::detail::flow_difference(price[v], refine_floor)) {
						price = saved;
						return false;
					}
					graph::detail::add_flow(price[v], C(-shift));
				}
			}
			price = saved;
			return false;
		};
		// Truncation towards zero gives length 1 for -epsilon<c_p<0.
		// Consequently global updates keep c_p>-2*epsilon. Once epsilon<=8,
		// every simple cycle costs more than -16*n; a negative scaled cycle
		// would cost at most -16*(n+1), so the feasible flow is exact.
		auto const global_price = [&] {
			clear_buckets();
			std::ranges::fill(rank, rank_limit);
			std::size_t active = 0;
			for (uint32 v = uint32(n); v-- > 0;) {
				if (excess[v] > 0) ++active;
				if (excess[v] < 0) insert_bucket(v, 0);
			}
			std::size_t last = 0;
			for (std::size_t r = 0; active && r < rank_limit; ++r) {
				while (active && buckets[r] != graph::none) {
					uint32 const w = buckets[r];
					buckets[r] = next[w];
					if (next[w] != graph::none) previous[next[w]] = graph::none;
					last = r;
					if (excess[w] > 0) --active;
					for (uint32 a = net.offset[w]; a < net.offset[w + 1]; ++a) {
						uint32 const b = net.mate[a], v = net.head[a];
						if (rank[v] <= r || net.capacity[b] <= 0) continue;
						// Reverse costs and endpoints are already available in
						// this contiguous row; only capacity needs the mate arc.
						C c = C(-net.cost[a]);
						graph::detail::add_flow(c, graph::detail::flow_difference(price[v], price[w]));
						C length = c < C(0) ? (c > C(-epsilon) ? C(0) : C(-1)) : C(c / epsilon);
						graph::detail::add_flow(length, C(1));
						if (length >= C(rank_limit - r)) continue;
						std::size_t const target_rank = r + std::size_t(length);
						if (target_rank >= rank[v]) continue;
						if (rank[v] < rank_limit) remove_bucket(v);
						insert_bucket(v, target_rank);
					}
				}
			}
			atl_assert(active == 0);
			C minimum_price = 0;
			for (uint32 v = uint32(n); v-- > 0;) {
				minimum_price = (std::min)(minimum_price, price[v]);
				std::size_t const distance = (std::min)(rank[v], last);
				if (distance == 0) continue;
				graph::detail::add_flow(price[v], C(-graph::detail::cost_product(epsilon, C(distance))));
				minimum_price = (std::min)(minimum_price, price[v]);
				// Unchanged prices only increase outgoing reduced costs, so
				// their current-arc prefixes remain safely nonadmissible.
				current[v] = net.offset[v];
			}
			if (minimum_price < price_floor) {
				graph::detail::normalize_unreached_cost_potentials(net, price, excess, C(C(2) * epsilon - 1));
				for (uint32 v = 0; v < n; ++v) current[v] = net.offset[v];
			}
		};
		bool first = true;
		for (;;) {
			// Keep the price origin close to zero between scaling phases.
			C const origin = *std::ranges::max_element(price);
			for (auto &p : price) p = graph::detail::flow_difference(p, origin);
			if (first || !refine_price()) {
				for (uint32 v = 0; v < n; ++v)
					for (uint32 a = net.offset[v]; a < net.offset[v + 1]; ++a) {
						if (net.capacity[a] <= 0 || reduced(v, a) >= C(0)) continue;
						F const amount = net.capacity[a];
						if (net.head[a] != v) { // a saturated self-loop leaves the excess unchanged
							graph::detail::add_flow(excess[v], F(-amount));
							graph::detail::add_flow(excess[net.head[a]], amount);
						}
						net.capacity[net.mate[a]] += amount;
						net.capacity[a] = 0;
					}
				std::size_t front = 0, back = 0, relabels = 0;
				std::ranges::fill(queued, uint8(0));
				for (uint32 v = 0; v < n; ++v) {
					current[v] = net.offset[v];
					if (excess[v] > 0) {
						queue[back++] = v;
						queued[v] = 1;
					}
				}
				while (front != back) {
					uint32 const start = queue[front];
					if (excess[start] <= 0) {
						queued[start] = 0;
						if (++front == queue.size()) front = 0;
						continue;
					}
					uint32 path[4];
					std::size_t length = 0;
					uint32 v = start;
					while (length < 4 && excess[v] >= 0) {
						C best = (std::numeric_limits<C>::max)();
						uint32 &a = current[v];
						uint32 const prefix_end = a;
						for (; a < net.offset[v + 1]; ++a) {
							if (net.capacity[a] <= 0) continue;
							C const c = reduced(v, a);
							if (c < C(0)) break;
							best = (std::min)(best, c);
						}
						if (a < net.offset[v + 1]) {
							bool cycle = false;
							for (std::size_t k = 0; k < length; ++k) cycle = cycle || path[k] == a;
							path[length++] = a;
							v = net.head[a];
							if (cycle) break;
						} else {
							// Rescan the skipped prefix; include the reverse of the
							// pending path edge even before it carries any flow.
							if (length) best = (std::min)(best, reduced(v, net.mate[path[length - 1]]));
							for (uint32 b = net.offset[v]; b < prefix_end; ++b)
								if (net.capacity[b] > 0) best = (std::min)(best, reduced(v, b));
							atl_assert(best != (std::numeric_limits<C>::max)());
							graph::detail::add_flow(best, epsilon);
							price[v] = graph::detail::flow_difference(price[v], best);
							current[v] = net.offset[v];
							++relabels;
							if (length) v = net.head[net.mate[path[--length]]];
						}
					}
					v = start;
					for (std::size_t k = 0; k < length; ++k) {
						uint32 const a = path[k], w = net.head[a];
						F const amount = (std::min)(excess[v], net.capacity[a]);
						net.capacity[a] -= amount;
						net.capacity[net.mate[a]] += amount;
						excess[v] -= amount;
						graph::detail::add_flow(excess[w], amount);
						if (excess[w] > 0 && !queued[w]) {
							queued[w] = 1;
							queue[back] = w;
							if (++back == queue.size()) back = 0;
						}
						v = w;
					}
					if (relabels >= update_period) {
						global_price();
						relabels = 0;
					}
				}
			}
			first = false;
			if (*std::ranges::min_element(price) < refine_floor)
				graph::detail::normalize_cost_potentials(net, price, F(0), C(C(2) * epsilon - 1));
			if (epsilon <= C(8)) break;
			epsilon = (std::max)(C(1), C(epsilon / alpha));
		}
		result.edge_flow = graph::detail::edge_flows(net);
		{
			std::size_t i = 0;
			auto edges_it = std::ranges::begin(edges);
			auto edges_last = std::ranges::end(edges);
			for (; edges_it != edges_last; ++edges_it) {
				auto const &e = *edges_it;
				graph::detail::add_flow(result.cost, graph::detail::cost_product(C(result.edge_flow[i++]), C(graph::cost(e))));
			}
		}
		return result;
	}

}
