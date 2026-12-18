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
		/** @brief Shared Pearce DFS; optionally emit bridges when a child class closes.
		 * The component array is discovery/low-link scratch, with unnormalized final ids.
		 */
		template<scannable_graph Graph>
#if defined(__GNUC__)
		[[gnu::flatten]]
#endif
		constexpr std::size_t two_edge_connected_run(Graph const &g, std::vector<uint32> &component, std::vector<arc<>> *bridge_output) {
			atl_assert(graph::vertex_count(g) < none);
			component.assign(graph::vertex_count(g), none);
			// component[] doubles as the discovery index during the run: indices
			// grow upward from 0 for in-progress vertices, final ids are assigned
			// from n downward — the ranges cannot meet, so a plain `<` comparison
			// ignores finished vertices for free.
			auto const n = uint32(component.size());
			using scan = edge_scan<Graph, true>;

			/** @brief Suspended ancestor with compact row position and Pearce flags. */
			struct frame {
				vertex_id v;
				[[no_unique_address]] typename scan::position at;
				uint8 is_root_candidate;
				uint8 has_skipped_parent;
			};

			std::vector<frame> frames;
			dfs_rows<Graph> rows;
			std::vector<vertex_id> open;
			uint32 timer = 0, next_component = n;
			constexpr bool rebuilds_rows = !has_edges_by_reference<Graph> && !std::ranges::borrowed_range<out_edges_t<Graph>>;
			for (vertex_id s = 0; s < n; ++s) {
				if (component[s] != none) continue;
				component[s] = timer++;
				std::size_t v = s;
				vertex_id pending_parent = none;
				auto *active_component = &component[s];
				uint8 is_root_candidate = 1;
				auto at = scan::initial(g, s);
				auto es = [&] {
					if constexpr (rebuilds_rows)
						return nothing{};
					else
						return scan(g, s, at);
				}();
				// Frames contain suspended ancestors only; the active row and flags
				// stay local. The DFS parent is the top suspended vertex.
				for (;;) {
					bool has_descended = false;
					if constexpr (rebuilds_rows) {
						// Resume the retained generated row without moving its storage.
						auto row = rows.template scan<true>(g, vertex_id(v), at, frames.size());
						while (!row.exhausted()) {
							vertex_id const w = graph::target(row.current());
							atl_assert(w < n);
							row.advance();
							if (w == pending_parent) {
								pending_parent = none;
								continue;
							}
							if (component[w] == none) {
								frames.push_back({vertex_id(v), row.pos(), is_root_candidate, uint8(pending_parent == none)});
								component[w] = timer++;
								pending_parent = vertex_id(v);
								v = w;
								active_component = &component[w];
								is_root_candidate = 1;
								has_descended = true;
								break;
							}
							if (component[w] < *active_component) {
								*active_component = component[w];
								is_root_candidate = 0;
							}
						}
						if (has_descended) at = scan::initial(g, vertex_id(v));
					} else {
						while (!es.exhausted()) {
							vertex_id const w = graph::target(es.current());
							atl_assert(w < n);
							es.advance();
							if (w == pending_parent) {
								pending_parent = none;
								continue;
							}
							if (component[w] == none) {
								frames.push_back({vertex_id(v), es.pos(), is_root_candidate, uint8(pending_parent == none)});
								component[w] = timer++;
								pending_parent = vertex_id(v);
								v = w;
								active_component = &component[w];
								is_root_candidate = 1;
								es = scan(g, w, scan::initial(g, w));
								has_descended = true;
								break;
							}
							if (component[w] < *active_component) {
								*active_component = component[w];
								is_root_candidate = 0;
							}
						}
					}
					if (has_descended) continue;
					if (is_root_candidate) {
						// A root candidate has no back edge to an ancestor.
						// Emit directly at DFS completion, before closing its class.
						if (bridge_output != nullptr && !frames.empty()) bridge_output->push_back({frames.back().v, vertex_id(v)});
						// Close this bridge class (or the DFS root's class).
						--next_component;
						--timer;
						while (!open.empty() && component[open.back()] >= *active_component) {
							component[open.back()] = next_component;
							open.pop_back();
							--timer;
						}
						component[v] = next_component;
					} else {
						open.push_back(vertex_id(v));
					}
					if constexpr (retains_dfs_rows<Graph>) rows.trim(frames.size());
					if (frames.empty()) break;
					v = frames.back().v;
					if (!is_root_candidate && *active_component < component[v]) {
						component[v] = *active_component;
						is_root_candidate = 0;
					} else {
						is_root_candidate = frames.back().is_root_candidate;
					}
					active_component = &component[v];
					pending_parent = frames.back().has_skipped_parent || frames.size() == 1 ? none : frames[frames.size() - 2].v;
					if constexpr (rebuilds_rows)
						at = frames.back().at;
					else
						es = scan(g, vertex_id(v), frames.back().at);
					frames.pop_back();
				}
			}
			return std::size_t(n - next_component);
		}

	}

	/**
	 * @brief Bridge-connected vertex classes from an iterative, single-array
	 * Pearce-style search. An edge is a bridge iff its endpoints differ in class.
	 * @tparam Graph Scannable adjacency graph, as for atl::graph::scc.
	 * @param g Undirected graph represented by symmetric adjacency, unchanged
	 * throughout the call.
	 * @pre `vertex_count(g) < none`; every target is below `vertex_count(g)`
	 * (asserted). Index-resumed rows have at most `none` arcs (asserted).
	 * Each undirected edge contributes one arc in each direction,
	 * including every parallel copy (documented only). Repeated row access
	 * preserves order and reference-returning rows remain valid during the call.
	 * @param out Result overwritten in place, retaining vector capacities. Contents
	 * are unspecified if allocation or graph access throws.
	 * @post The result is an owning partition with dense ids in `[0, count())`. Root each
	 * bridge tree at the class containing its connected component's lowest
	 * vertex: parent ids are smaller than child ids. No order is promised
	 * across connected components. Isolated vertices form singleton classes;
	 * self-loops change no class, and parallel edges are supported by skipping
	 * exactly one arc to the DFS parent. The empty graph has zero components.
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
	constexpr void two_edge_connected_components(Graph const &g, vertex_partition &out) {
		auto const count = detail::two_edge_connected_run(g, out.component, nullptr);
		auto const first = uint32(out.component.size() - count);
		for (auto &c : out.component) c -= first;
		out = vertex_partition{std::move(out.component), count};
	}

	/** @brief Owning convenience wrapper for @ref graph::two_edge_connected_components(Graph const &, vertex_partition &).
	 * @param g Graph satisfying the reuse overload's preconditions.
	 * @return The same decomposition as the reuse overload.
	 * @complexity O(n + m) time and O(n) auxiliary storage, plus the generated-row
	 * costs and path storage documented on the reuse overload.
	 */
	template<detail::scannable_graph Graph>
	[[nodiscard]] constexpr vertex_partition two_edge_connected_components(Graph const &g) {
		vertex_partition out;
		graph::two_edge_connected_components(g, out);
		return out;
	}

	/**
	 * @brief List each undirected bridge once, directly from the shared 2ECC DFS.
	 * @param g Symmetric undirected adjacency, unchanged throughout the call.
	 * @param out Overwritten bridge list, retaining vector capacity. Each `arc<>`
	 * stores `(from, to) = (DFS parent, DFS child)`.
	 * @pre The same graph concepts and preconditions as two_edge_connected_components.
	 * @post Bridges are in DFS child-completion order, with roots visited in ascending
	 * vertex order and adjacency scanned in its given order. This is deterministic
	 * for stable adjacency. Parallel copies and self-loops are never bridges.
	 * Contents are unspecified if allocation or graph access throws.
	 * @complexity O(n + m) time and O(n) auxiliary storage, plus the generated-row
	 * costs and path storage documented on two_edge_connected_components. No partition is constructed.
	 */
	template<detail::scannable_graph Graph>
	constexpr void bridges(Graph const &g, std::vector<arc<>> &out) {
		out.clear();
		std::vector<uint32> scratch;
		(void)detail::two_edge_connected_run(g, scratch, &out);
	}

	/** @brief Owning bridge list; see the reuse overload for orientation and order.
	 * @param g Symmetric undirected adjacency satisfying the 2ECC preconditions.
	 * @return Each bridge once as `arc<>`, in deterministic DFS child-completion order.
	 * @complexity O(n + m) time and O(n) auxiliary storage, plus the generated-row
	 * costs and path storage documented on the reuse overload.
	 */
	template<detail::scannable_graph Graph>
	[[nodiscard]] constexpr std::vector<arc<>> bridges(Graph const &g) {
		std::vector<arc<>> out;
		graph::bridges(g, out);
		return out;
	}
}
