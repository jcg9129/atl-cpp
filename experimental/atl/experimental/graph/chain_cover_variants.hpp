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
		return graph::detail::chain_cover_from_flow(n, arcs, std::move(*flow));
	}
}
