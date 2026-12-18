#pragma once
#include <atl/graph/concepts.hpp>
#include <atl/graph/partition.hpp>
#include <atl/graph/traversal.hpp>
#include <atl/types/alias.hpp>
#include <atl/utils/assert.hpp>
#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

namespace atl::graph {
	namespace detail {
		/**
		 * @brief Settle the terminal singleton suffix without building DFS frames.
		 * Once all larger vertices are settled, a row with no smaller target can
		 * only reach itself or finished components. Stop at the first other row;
		 * the remaining prefix still needs a Pearce/Tarjan/Gabow search.
		 * @param g Unchanged graph with targets below component.size().
		 * @param component Initially unassigned labels; suffix labels are filled in place.
		 * @return Number of vertices left in the unassigned prefix.
		 */
		// Keep this indexed scan independent of the caller's register pressure.
		template<scannable_graph Graph>
#if defined(__GNUC__)
		[[gnu::noinline]]
#endif
		constexpr uint32 scc_singleton_suffix(Graph const &g, std::vector<uint32> &component) {
			auto const n = uint32(component.size());
			for (vertex_id v = n; v-- > 0;) {
				auto row = edge_scan<Graph, true>(g, v);
				while (!row.exhausted()) {
					vertex_id const w = graph::target(row.current());
					atl_assert(w < n);
					if (w < v) return v + 1;
					row.advance();
				}
				component[v] = v;
			}
			return 0;
		}

		/**
		 * @brief Search the unassigned prefix using immutable recycled discovery ranks.
		 * @param g Unchanged graph, with the public SCC input preconditions.
		 * @param component State/output array of vertex_count(g) entries; the prefix
		 * is unassigned and the terminal singleton suffix is already labelled.
		 * @param remaining Size of the unassigned prefix, strictly positive.
		 * @return First used descending component id. A single component covering
		 * the whole prefix is left for the caller to fill in vertex order.
		 */
		// Clang keeps the raw state pointer here without the result wrapper's
		// metadata; GCC spills fewer search locals when flattening this helper.
		template<scannable_graph Graph>
#if defined(__clang__)
		[[gnu::noinline]]
#endif
		constexpr uint32 scc_search(Graph const &g, uint32 *component, uint32 remaining) {
			using scan = edge_scan<Graph, true>;
			[[maybe_unused]] auto const n = uint32(graph::vertex_count(g));

			struct frame {
				vertex_id v;									  ///< Suspended vertex.
				[[no_unique_address]] typename scan::position at; ///< Position after the tree edge.
				/** @brief Suspended parent's minimum reachable discovery rank. */
				uint32 low;
			};

			std::vector<frame> frames;
			dfs_rows<Graph> rows;
			std::vector<vertex_id> open;
			uint32 timer = 0, next_component = remaining;
			for (vertex_id s = 0; s < remaining; ++s) {
				if (component[s] != none) continue;
				vertex_id v = s;
				auto at = scan::initial(g, v);
				uint32 low = timer++;
				component[v] = low;
				for (;;) {
					// Only suspended parents need frames. Keep the active row and
					// its minimum in locals, including for immediately closed SCCs.
					auto row = [&] {
						if constexpr (retains_dfs_rows<Graph>)
							return rows.template scan<true>(g, v, at, frames.size());
						else
							return scan(g, v, at);
					}();
					bool has_descended = false;

					while (!row.exhausted()) {
						vertex_id const w = graph::target(row.current());
						atl_assert(w < n);
						row.advance();
						uint32 const next = component[w];
						if (next == none) {
							frames.push_back({v, row.pos(), low});
							v = w;
							at = scan::initial(g, v);
							low = timer++;
							component[v] = low;
							has_descended = true;
							break;
						}
						if (next < low) low = next;
					}

					if (has_descended) continue;
					if (low != component[v]) {
						open.push_back(v);
					} else {
						--next_component;
						// The live ranks count ancestors, the active root, and open
						// nonroots. Completed child SCCs have returned their ranks,
						// so the ranks acquired since entry give this exact suffix.
						auto const count = timer - low - 1;
						if (count != 0) {
							atl_assert(count <= open.size());
							// There are at most remaining - 1 nonroots. Testing
							// that bound keeps the rank delta intact on GCC.
							if (count >= remaining - 1) {
								// Every prefix vertex is live in this component.
								// The caller can fill it in vertex order.
								return next_component;
							}
							auto const first = open.end() - std::ptrdiff_t(count);
							for (auto it = first; it != open.end(); ++it) component[*it] = next_component;
							open.erase(first, open.end());
						}
						component[v] = next_component;
						timer = low;
					}
					if constexpr (retains_dfs_rows<Graph>) rows.trim(frames.size());
					if (frames.empty()) break;
					v = frames.back().v;
					at = frames.back().at;
					// A closed child's minimum is its own discovery rank, which
					// exceeds the parent's. No separate closed-child test is needed.
					if (frames.back().low < low) low = frames.back().low;
					frames.pop_back();
				}
			}
			return next_component;
		}

	}

	/**
	 * @brief Strongly connected components in topological order, computed by an
	 * iterative Tarjan search with recycled discovery ranks in the component array.
	 * @tparam Graph Scannable adjacency graph; reference-returning rows are
	 * forward ranges, value-returning rows are sized random-access ranges.
	 * @param g Directed graph, unchanged throughout the call.
	 * @pre `vertex_count(g) < none`; every target is below `vertex_count(g)`
	 * (asserted). Index-resumed rows have at most `none` arcs (asserted).
	 * Repeated row access preserves order and reference-returning
	 * rows remain valid throughout the call (documented only).
	 * @param out Result overwritten in place, retaining vector capacities. Contents
	 * are unspecified if allocation or graph access throws.
	 * @post The result is an owning partition with dense ids in `[0, count())`. For every
	 * edge `u -> v`, `component[u] <= component[v]`. No order is promised
	 * between unrelated components. The empty graph has zero components.
	 * @complexity O(n + m) time and O(n) auxiliary storage, assuming O(1)
	 * graph access, target extraction and iterator operations. Explicit heap stacks avoid recursion
	 * proportional to path depth. Pooled generated rows add
	 * O(depth + sum of row storage on the current path) storage and O(n + m)
	 * total generation when row construction is linear in row size. Trivial indexable and non-movable
	 * rows regenerate on parent resumption, potentially O(sum(degree(u)^2)) generated
	 * entries. Other graph access/generation costs are additional. Allocation failures propagate.
	 */
	template<detail::scannable_graph Graph>
#if defined(__GNUC__)
	[[gnu::flatten]]
#endif
	constexpr void scc(Graph const &g, vertex_partition &out) {
		atl_assert(graph::vertex_count(g) < none);
		auto &component = out.component;
		component.assign(graph::vertex_count(g), none);
		// component[] holds immutable discovery ranks for open vertices. Live
		// ranks grow upward from 0, and completed SCCs return their ranks. Final ids
		// are assigned from n downward — the ranges cannot meet, so a
		// plain `<` comparison ignores finished vertices for free.
		auto const n = uint32(component.size());
		auto const remaining = detail::scc_singleton_suffix(g, component);
		if (remaining == 0) {
			out = vertex_partition{std::move(component), std::size_t(n)};
			return;
		}
		auto const next_component = detail::scc_search(g, component.data(), remaining);
		if (next_component == remaining - 1) {
			std::ranges::fill(component.begin(), component.begin() + std::ptrdiff_t(remaining), uint32(0));
			for (vertex_id w = remaining; w < n; ++w) component[w] -= next_component;
		} else {
			for (auto &c : component) c -= next_component;
		}
		out = vertex_partition{std::move(component), std::size_t(n - next_component)};
	}

	/** @brief Owning convenience wrapper for @ref graph::scc(Graph const &, vertex_partition &).
	 * @param g Graph satisfying the reuse overload's preconditions.
	 * @return The same decomposition as the reuse overload.
	 * @complexity O(n + m) time and O(n) auxiliary storage, plus the generated-row
	 * costs and path storage documented on the reuse overload.
	 */
	template<detail::scannable_graph Graph>
	[[nodiscard]] constexpr vertex_partition scc(Graph const &g) {
		vertex_partition out;
		graph::scc(g, out);
		return out;
	}
}
