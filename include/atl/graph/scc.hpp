#pragma once
#include <atl/graph/concepts.hpp>
#include <atl/graph/partition.hpp>
#include <atl/graph/traversal.hpp>
#include <atl/types/alias.hpp>
#include <atl/utils/assert.hpp>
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
		template<scannable_graph Graph>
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
	}

	/**
	 * @brief Strongly connected components in topological order, computed by an
	 * iterative Pearce search with one discovery/low-link/component array.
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
	 * proportional to path depth. Allocation failures propagate.
	 */
	template<detail::scannable_graph Graph>
#if defined(__GNUC__)
	[[gnu::flatten]]
#endif
	constexpr void scc(Graph const &g, vertex_partition &out) {
		atl_assert(graph::vertex_count(g) < none);
		auto &component = out.component;
		component.assign(graph::vertex_count(g), none);
		// component[] doubles as Pearce's rindex during the run: discovery
		// indices grow upward from 0 for in-progress vertices, final ids
		// are assigned from n downward — the ranges cannot meet, so a
		// plain `<` comparison ignores finished vertices for free.
		auto const n = uint32(component.size());
		auto const remaining = detail::scc_singleton_suffix(g, component);
		if (remaining == 0) {
			out = vertex_partition{std::move(component), std::size_t(n)};
			return;
		}
		using scan = detail::edge_scan<Graph, true>;

		struct frame {
			vertex_id v;
			[[no_unique_address]] typename scan::position at;
			uint32 discovery;
		};

		std::vector<frame> frames;
		std::vector<vertex_id> open;
		uint32 timer = 0, next_component = remaining;
		for (vertex_id s = 0; s < remaining; ++s) {
			if (component[s] != none) continue;
			vertex_id v = s;
			auto at = scan::initial(g, v);
			uint32 low = timer++;
			uint32 discovery = low;
			component[v] = low;
			for (;;) {
				// Only suspended parents need frames. Keep the active row and
				// its minimum in locals, including for immediately closed SCCs.
				auto row = scan(g, v, at);
				bool has_descended = false;
				while (!row.exhausted()) {
					vertex_id const w = graph::target(row.current());
					atl_assert(w < n);
					row.advance();
					uint32 const next = component[w];
					if (next == none) {
						component[v] = low; // Publish before descendants can probe v.
						frames.push_back({v, row.pos(), discovery});
						v = w;
						at = scan::initial(g, v);
						low = timer++;
						component[v] = low;
						discovery = low;
						has_descended = true;
						break;
					}
					if (next < low) low = next;
				}
				if (has_descended) continue;
				if (low == discovery) {
					--next_component;
					// Discovery counts the ancestors plus the open prefix at entry.
					// Only descendants have changed open since then, so this gives
					// the exact component slice without probing member low links.
					atl_assert(std::size_t(discovery) >= frames.size());
					auto const first = std::size_t(discovery) - frames.size();
					atl_assert(first <= open.size());
					for (std::size_t i = first; i < open.size(); ++i) component[open[i]] = next_component;
					open.erase(open.begin() + std::ptrdiff_t(first), open.end());
					component[v] = next_component;
					timer = discovery;
				} else {
					component[v] = low;
					open.push_back(v);
				}
				if (frames.empty()) break;
				auto const parent = frames.back();
				frames.pop_back();
				v = parent.v;
				at = parent.at;
				discovery = parent.discovery;
				// A closed child's discovery rank exceeds its parent's, so
				// this minimum also handles closed components without a flag.
				if (component[v] < low) low = component[v];
			}
		}
		for (auto &c : component) c -= next_component;
		out = vertex_partition{std::move(component), std::size_t(n - next_component)};
	}

	/** @brief Owning convenience wrapper for @ref scc(Graph const &, vertex_partition &).
	 * @param g Graph satisfying the reuse overload's preconditions.
	 * @return The same decomposition as the reuse overload.
	 * @complexity O(n + m) time and O(n) auxiliary storage.
	 */
	template<detail::scannable_graph Graph>
	[[nodiscard]] constexpr vertex_partition scc(Graph const &g) {
		vertex_partition out;
		scc(g, out);
		return out;
	}
}
