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
	 * @return An owning partition with dense ids in `[0, count())`. For every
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
	[[nodiscard]] constexpr vertex_partition scc(Graph const &g) {
		atl_assert(graph::vertex_count(g) < none);
		std::vector<uint32> component(graph::vertex_count(g), none);
		// component[] doubles as Pearce's rindex during the run: discovery
		// indices grow upward from 0 for in-progress vertices, final ids
		// are assigned from n downward — the ranges cannot meet, so a
		// plain `<` comparison ignores finished vertices for free.
		auto const n = uint32(component.size());
		using scan = detail::edge_scan<Graph, true>;

		struct frame {
			vertex_id v;
			[[no_unique_address]] typename scan::position at;
			uint32 is_root_candidate;
		};

		std::vector<frame> frames;
		std::vector<vertex_id> open;
		uint32 timer = 0, next_component = n;
		constexpr bool rebuilds_rows = !detail::has_edges_by_reference<Graph> && !std::ranges::borrowed_range<out_edges_t<Graph>>;
		for (vertex_id s = 0; s < n; ++s) {
			if (component[s] != none) continue;
			component[s] = timer++;
			auto const root_at = scan::initial(g, s);
			frames.push_back({s, root_at, 1});
			auto es = [&] {
				if constexpr (rebuilds_rows)
					return detail::nothing{};
				else
					return scan(g, s, root_at);
			}();
			auto *active_component = &component[s];
			for (;;) {
				bool has_descended = false;
				if constexpr (rebuilds_rows) {
					// Generated rows own inline storage: rebuild without assigning their scans.
					frame &f = frames.back();
					auto row = scan(g, f.v, f.at);
					while (!row.exhausted()) {
						vertex_id const w = graph::target(row.current());
						atl_assert(w < n);
						row.advance();
						if (component[w] == none) {
							f.at = row.pos(); // Save before stack growth can invalidate f.
							component[w] = timer++;
							frames.push_back({w, scan::initial(g, w), 1});
							has_descended = true;
							break;
						}
						if (component[w] < component[f.v]) {
							component[f.v] = component[w];
							f.is_root_candidate = 0;
						}
					}
				} else {
					while (!es.exhausted()) {
						vertex_id const w = graph::target(es.current());
						atl_assert(w < n);
						es.advance();
						if (component[w] == none) {
							frames.back().at = es.pos();
							component[w] = timer++;
							auto const child_at = scan::initial(g, w);
							frames.push_back({w, child_at, 1});
							active_component = &component[w];
							es = scan(g, w, child_at);
							has_descended = true;
							break;
						}
						if (component[w] < *active_component) {
							*active_component = component[w];
							frames.back().is_root_candidate = 0;
						}
					}
				}
				if (has_descended) continue;
				vertex_id const v = frames.back().v;
				uint32 const is_root_candidate = frames.back().is_root_candidate;
				frames.pop_back();
				if (is_root_candidate) {
					// close the component: everything on `open` with an
					// index at or above the root's belongs to it
					--next_component;
					--timer;
					while (!open.empty() && component[open.back()] >= component[v]) {
						component[open.back()] = next_component;
						open.pop_back();
						--timer;
					}
					component[v] = next_component;
				} else {
					open.push_back(vertex_id{v});
					if (!frames.empty() && component[v] < component[frames.back().v]) {
						component[frames.back().v] = component[v];
						frames.back().is_root_candidate = 0;
					}
				}
				if (frames.empty()) break;
				if constexpr (!rebuilds_rows) {
					vertex_id const parent = frames.back().v;
					active_component = &component[parent];
					es = scan(g, parent, frames.back().at);
				}
			}
		}
		for (auto &c : component) c -= next_component;
		return vertex_partition{std::move(component), std::size_t(n - next_component)};
	}
}
