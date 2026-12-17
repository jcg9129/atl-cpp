#pragma once
#include <atl/graph/bipartite_matching.hpp>
#include <atl/graph/max_flow.hpp>
#include <atl/types/alias.hpp>
#include <atl/utils/assert.hpp>
#include <cstddef>
#include <ranges>
#include <utility>
#include <vector>

namespace atl::experimental {
	namespace detail {
		template<typename Arc, graph::flow_value Flow>
		[[nodiscard]] constexpr graph::chain_cover chain_cover_from_flow(std::size_t n, std::vector<Arc> const &arcs,
																		 graph::max_flow_result<Flow> flow) {
			uint32 const source = uint32(2 * n), sink = source + 1;
			graph::chain_cover result{std::size_t(flow.value), std::vector<uint32>(n, graph::none),
									  std::vector<uint32>(n, graph::none), std::vector<uint8>(n, 0)};
			for (uint32 v = 0; v < n; ++v)
				result.antichain[v] = flow.source_side[2 * v] && !flow.source_side[2 * v + 1];

			std::vector<uint32> offset(2 * n + 3, 0), index(arcs.size());
			for (auto const &arc : arcs) ++offset[arc.from + 1];
			for (std::size_t v = 0; v < 2 * n + 2; ++v) offset[v + 1] += offset[v];
			std::vector<uint32> cursor(offset.begin(), offset.end() - 1);
			for (uint32 i = 0; i < arcs.size(); ++i) index[cursor[arcs[i].from]++] = i;
			cursor.assign(offset.begin(), offset.end() - 1);
			std::vector<uint8> seen(n, 0);
			for (std::size_t chain = 0; chain < result.count; ++chain) {
				uint32 last = graph::none;
				for (uint32 at = source; at != sink;) {
					if (at < source && at % 2 == 0 && !seen[at / 2]) {
						uint32 const v = at / 2;
						seen[v] = 1;
						if (last != graph::none) {
							result.next[last] = v;
							result.prev[v] = last;
						}
						last = v;
					}
					while (cursor[at] < offset[at + 1] && flow.edge_flow[index[cursor[at]]] == 0) ++cursor[at];
					atl_assert(cursor[at] < offset[at + 1]);
					uint32 const edge_index = index[cursor[at]];
					--flow.edge_flow[edge_index];
					at = arcs[edge_index].to;
				}
				atl_assert(last != graph::none);
			}
			return result;
		}
	}

	/**
	 * @brief Minimum chain partition and maximum antichain without a transitive closure.
	 *
	 * Give every split edge v_in -> v_out lower bound one, and all split,
	 * original, source and sink edges capacity n+1. An integral minimum flow
	 * is a minimum collection of possibly overlapping DAG paths. Decompose it
	 * one unit at a time, retaining each vertex only on its first path. Skipped
	 * vertices preserve comparability. No path can become empty: that would
	 * yield a smaller cover than the optimum flow. The minimum-flow cut has no
	 * backward capacity edge (n+1 exceeds its value); its forward split edges
	 * therefore identify an antichain of exactly the optimum size.
	 *
	 * @pre Stable DAG edges with endpoints in [0,n), n < 2^30-2, and
	 * 2(m+3n) <= UINT32_MAX/2. Bounds and acyclicity are asserted.
	 * @return A graph::chain_cover with the same guarantees as graph::minimum_chain_cover;
	 * choices among optimal partitions and certificates can differ.
	 * @complexity O(n^2 sqrt(m+n) + n(m+n)) time, O(n+m) heap storage,
	 * O(1) call stack. Decomposition takes O(m+n^2) time, O(n+m) storage.
	 */
	template<graph::edge_list EdgeList>
	[[nodiscard]] constexpr graph::chain_cover minimum_chain_cover_by_bounded_flow(std::size_t n, EdgeList const &edges) {
		auto const m = graph::detail::checked_edge_count(edges, graph::none);
		atl_assert(n < (std::size_t(1) << 30) - 2);
		atl_assert(uint64(4) * (uint64(m) + uint64(3) * n) <= graph::none);
		atl_assert(graph::detail::acyclic(n, edges));
		uint32 const source = uint32(2 * n), sink = source + 1;
		int64 const wide = int64(n) + 1;
		std::vector<graph::bounded_flow_arc<int64>> arcs;
		arcs.reserve(m + 3 * n);
		for (uint32 v = 0; v < n; ++v) {
			arcs.push_back({2 * v, 2 * v + 1, 1, wide});
			arcs.push_back({source, 2 * v, 0, wide});
			arcs.push_back({2 * v + 1, sink, 0, wide});
		}
		for (auto const &edge : std::ranges::subrange(std::ranges::begin(edges), std::ranges::end(edges))) {
			atl_assert(graph::source(edge) < n && graph::target(edge) < n);
			arcs.push_back({2 * graph::source(edge) + 1, 2 * graph::target(edge), 0, wide});
		}
		auto flow = graph::bounded_min_flow(2 * n + 2, arcs, source, sink);
		atl_assert(flow.has_value()); // n singleton paths always give a feasible flow
		return detail::chain_cover_from_flow(n, arcs, std::move(*flow));
	}

	/**
	 * @brief The same lower-bounded minimum-flow reduction, starting from n singleton paths.
	 *
	 * Cancel as much flow as possible from sink to source in the singleton
	 * cover's residual. Forward source/sink arcs can be omitted: they only
	 * return to the cancellation source or leave its unreachable sink. Every
	 * cancellation source edge has capacity one, so int32 arithmetic suffices.
	 * @pre Stable DAG edges with endpoints in [0,n), n < 2^30-1 and
	 * m+3n <= UINT32_MAX/2 (asserted, as is acyclicity).
	 * @return Minimum partition and maximum antichain, with unspecified ties.
	 * @complexity O(n^2 sqrt(m+n) + n(m+n)) time, O(n+m) heap storage,
	 * O(1) call stack; decomposition takes O(m+n^2) time.
	 */
	template<graph::edge_list EdgeList>
	[[nodiscard]] constexpr graph::chain_cover minimum_chain_cover_by_cancellation(std::size_t n, EdgeList const &edges) {
		auto const m = graph::detail::checked_edge_count(edges, graph::none);
		atl_assert(n < (std::size_t(1) << 30) - 1);
		atl_assert(uint64(2) * (uint64(m) + uint64(3) * n) <= graph::none);
		atl_assert(graph::detail::acyclic(n, edges));
		uint32 const source = uint32(2 * n), sink = source + 1;
		int32 const wide = int32(n) + 1;
		std::vector<graph::flow_arc<int32>> arcs;
		arcs.reserve(m + 3 * n);
		for (uint32 v = 0; v < n; ++v) {
			arcs.push_back({2 * v, 2 * v + 1, wide - 1});
			arcs.push_back({2 * v, source, 1});
			arcs.push_back({sink, 2 * v + 1, 1});
		}
		for (auto const &edge : std::ranges::subrange(std::ranges::begin(edges), std::ranges::end(edges))) {
			atl_assert(graph::source(edge) < n && graph::target(edge) < n);
			arcs.push_back({2 * graph::source(edge) + 1, 2 * graph::target(edge), wide});
		}
		auto flow = graph::max_flow(2 * n + 2, arcs, sink, source);
		flow.value = int32(n) - flow.value;
		for (auto &side : flow.source_side) side = uint8(1 - side);
		for (std::size_t v = 0; v < n; ++v) {
			++flow.edge_flow[3 * v];
			for (std::size_t const index : {3 * v + 1, 3 * v + 2}) {
				flow.edge_flow[index] = 1 - flow.edge_flow[index];
				std::swap(arcs[index].from, arcs[index].to);
			}
		}
		return detail::chain_cover_from_flow(n, arcs, std::move(flow));
	}
}
