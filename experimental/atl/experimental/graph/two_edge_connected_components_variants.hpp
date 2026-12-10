#pragma once
#include <atl/graph/concepts.hpp>
#include <atl/graph/csr.hpp>
#include <atl/graph/partition.hpp>
#include <atl/graph/traversal.hpp>
#include <atl/types/alias.hpp>
#include <atl/utils/assert.hpp>
#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

/** @file
 * @brief Bridge-component comparisons using low-links, Gabow boundaries or
 * chain decomposition. All use heap stacks and symmetric multigraph input,
 * skipping one parent arc (one tree arc for chains). The partition agrees
 * with the library; low-link and Gabow ids have no parent-order guarantee.
 * A brute-force edge-deletion oracle in the tests certifies every variant.
 * See docs/graph-components.md for complete measurements.
 */
namespace atl::experimental {
	namespace detail {
		/** @brief Suspended row and its one parent arc still to skip (none after skipping). */
		struct two_edge_skip_frame {
			uint32 v, idx;
			/** @brief Parent arc awaiting its single skip, or graph::none. */
			uint32 pending_parent;
		};

		/** @brief Suspended DFS row for the chain decomposition tree pass. */
		struct two_edge_bare_frame {
			uint32 v, idx;
		};
	}

/**
 * @brief Textbook iterative low-link: discovery + low arrays and one open
 *        stack; a vertex with `low == disc` closes a component (the tree
 *        edge above it is a bridge, or it roots a DFS tree).
 * @pre net is a symmetric digraph, net.vertex_count() < graph::none
 * @complexity O(n + m) time, O(n) heap storage; no depth-proportional recursion.
 *
 * @param net Input graph; valid targets, unchanged adjacency.
 * @return A dense vertex partition.
 * @note Not constexpr (runtime comparison; constant evaluation is not enabled).
 */
#if defined(__GNUC__)
	[[gnu::flatten]]
#endif
	[[nodiscard]] inline graph::vertex_partition two_edge_connected_components_by_low_link(graph::csr<graph::vertex_id> const &net) {
		std::vector<uint32> component(net.vertex_count(), graph::none);
		std::size_t count = 0;
		atl_assert(component.size() < graph::none);
		auto const n = uint32(component.size());
		std::vector<uint32> disc(n, graph::none), low(n);
		std::vector<uint32> open;
		open.reserve(n);
		std::vector<detail::two_edge_skip_frame> frames;
		uint32 timer = 0;
		for (uint32 s = 0; s < n; ++s) {
			if (disc[s] != graph::none) continue;
			disc[s] = low[s] = timer++;
			open.push_back(s);
			uint32 v = s, pending_parent = graph::none, idx = 0;
			uint32 active_low = low[s];
			auto es = net.out_edges(s);
			for (;;) {
				bool has_descended = false;
				while (idx != uint32(es.size())) {
					uint32 const w = es[idx++];
					if (w == pending_parent) {
						pending_parent = graph::none;
						continue;
					}
					if (disc[w] == graph::none) {
						low[v] = active_low;
						frames.push_back({v, idx, pending_parent});
						disc[w] = active_low = timer++;
						open.push_back(w);
						pending_parent = v;
						v = w;
						idx = 0;
						es = net.out_edges(w);
						has_descended = true;
						break;
					}
					active_low = (std::min)(active_low, disc[w]);
				}
				if (has_descended) continue;
				if (active_low == disc[v]) {
					auto const id = uint32(count++);
					uint32 w = 0;
					do {
						w = open.back();
						open.pop_back();
						component[w] = id;
					} while (w != v);
				}
				if (frames.empty()) break;
				v = frames.back().v;
				idx = frames.back().idx;
				pending_parent = frames.back().pending_parent;
				frames.pop_back();
				active_low = (std::min)(low[v], active_low);
				es = net.out_edges(v);
			}
		}
		return graph::vertex_partition{std::move(component), count};
	}

/**
 * @brief Gabow's path-based variant: no low array; a second stack of
 *        path-segment boundaries, contracted whenever a back edge closes
 *        a cycle.
 *
 * Each undirected edge is contracted at its deeper endpoint (the
 * shallower endpoint's later sighting is a no-op), so cycles are never
 * missed.
 * @pre net is a symmetric digraph, net.vertex_count() < graph::none
 * @complexity O(n + m) time, O(n) heap storage; no depth-proportional recursion.
 *
 * @param net Input graph; valid targets, unchanged adjacency.
 * @return A dense vertex partition.
 * @note Not constexpr (runtime comparison; constant evaluation is not enabled).
 */
#if defined(__GNUC__)
	[[gnu::flatten]]
#endif
	[[nodiscard]] inline graph::vertex_partition two_edge_connected_components_by_gabow(graph::csr<graph::vertex_id> const &net) {
		std::vector<uint32> component(net.vertex_count(), graph::none);
		std::size_t count = 0;
		atl_assert(component.size() < graph::none);
		auto const n = uint32(component.size());
		std::vector<uint32> disc(n, graph::none);
		std::vector<uint32> open, bounds;
		std::vector<detail::two_edge_skip_frame> frames;
		uint32 timer = 0;
		for (uint32 s = 0; s < n; ++s) {
			if (disc[s] != graph::none) continue;
			disc[s] = timer++;
			open.push_back(s);
			bounds.push_back(s);
			uint32 v = s, pending_parent = graph::none, idx = 0;
			auto es = net.out_edges(s);
			for (;;) {
				bool has_descended = false;
				while (idx != uint32(es.size())) {
					uint32 const w = es[idx++];
					if (w == pending_parent) {
						pending_parent = graph::none;
						continue;
					}
					if (disc[w] == graph::none) {
						frames.push_back({v, idx, pending_parent});
						disc[w] = timer++;
						open.push_back(w);
						bounds.push_back(w);
						pending_parent = v;
						v = w;
						idx = 0;
						es = net.out_edges(w);
						has_descended = true;
						break;
					}
					while (disc[bounds.back()] > disc[w]) bounds.pop_back();
				}
				if (has_descended) continue;
				if (bounds.back() == v) {
					bounds.pop_back();
					auto const id = uint32(count++);
					uint32 w = 0;
					do {
						w = open.back();
						open.pop_back();
						component[w] = id;
					} while (w != v);
				}
				if (frames.empty()) break;
				v = frames.back().v;
				idx = frames.back().idx;
				pending_parent = frames.back().pending_parent;
				frames.pop_back();
				es = net.out_edges(v);
			}
		}
		return graph::vertex_partition{std::move(component), count};
	}

/**
 * @brief Schmidt's chain decomposition — a two-pass algorithm:
 *        build the DFS tree and preorder, then every back edge opens a
 *        chain walked upward via parent pointers until it meets an
 *        earlier chain.
 *
 * Tree edges covered by no chain are exactly the bridges; components are
 * then labeled down the tree (each component's tree edges form a
 * connected subtree, so a vertex joins its parent unless the edge above
 * it is a bridge).
 * @pre net is a symmetric digraph, net.vertex_count() < graph::none
 * @complexity O(n + m) time, O(n) heap storage; no depth-proportional recursion.
 *
 * @param net Input graph; valid targets, unchanged adjacency.
 * @return A dense vertex partition.
 * @note Not constexpr (runtime comparison; constant evaluation is not enabled).
 */
#if defined(__GNUC__)
	[[gnu::flatten]]
#endif
	[[nodiscard]] inline graph::vertex_partition two_edge_connected_components_by_chain_decomposition(graph::csr<graph::vertex_id> const &net) {
		std::vector<uint32> component(net.vertex_count(), graph::none);
		std::size_t count = 0;
		atl_assert(component.size() < graph::none);
		auto const n = uint32(component.size());
		std::vector<uint32> disc(n, graph::none), parent(n, graph::none);
		std::vector<uint32> order;
		order.reserve(n);
		{
			std::vector<detail::two_edge_bare_frame> frames;
			uint32 timer = 0;
			for (uint32 s = 0; s < n; ++s) {
				if (disc[s] != graph::none) continue;
				disc[s] = timer++;
				order.push_back(s);
				uint32 v = s, idx = 0;
				auto es = net.out_edges(s);
				for (;;) {
					if (idx == uint32(es.size())) {
						if (frames.empty()) break;
						v = frames.back().v;
						idx = frames.back().idx;
						frames.pop_back();
						es = net.out_edges(v);
						continue;
					}
					uint32 const w = es[idx++];
					if (disc[w] != graph::none) continue;
					frames.push_back({v, idx});
					disc[w] = timer++;
					parent[w] = v;
					order.push_back(w);
					v = w;
					idx = 0;
					es = net.out_edges(w);
				}
			}
		}
		// visited: vertex lies on some chain (or already started its own);
		// covered: the tree edge parent[x] -> x lies on some chain;
		// tree_arc_seen: the one arc u -> w that *is* the tree edge, so a
		// second parallel copy counts as the back edge it is
		std::vector<uint8> visited(n, 0), covered(n, 0), tree_arc_seen(n, 0);
		for (uint32 const u : order) {
			visited[u] = 1;
			for (uint32 const w : net.out_edges(u)) {
				// the deeper endpoint owns the edge; `<=` also drops self-loops
				if (disc[w] <= disc[u]) continue;
				if (parent[w] == u && !tree_arc_seen[w]) {
					tree_arc_seen[w] = 1;
					continue;
				}
				for (uint32 x = w; !visited[x]; x = parent[x]) {
					visited[x] = 1;
					covered[x] = 1;
				}
			}
		}
		for (uint32 const v : order)
			component[v] = parent[v] == graph::none || !covered[v] ? uint32(count++) : component[parent[v]];
		return graph::vertex_partition{std::move(component), count};
	}

}
