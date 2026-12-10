#pragma once
#include <atl/graph/biconnected_components.hpp>
#include <atl/graph/concepts.hpp>
#include <atl/graph/csr.hpp>
#include <atl/graph/traversal.hpp>
#include <atl/types/alias.hpp>
#include <atl/utils/assert.hpp>
#include <algorithm>
#include <vector>

/** @file
 * @brief Block comparisons using single-array state, low-links or paired
 * boundaries; chain decomposition computes only the articulation mask.
 * Searches use heap stacks, symmetric multigraph input and one skipped
 * parent/tree arc. Tests certify blocks by vertex deletion and cuts by an
 * independent deletion oracle; the chain method is the readable cut oracle.
 * See docs/graph-components.md for complete measurements.
 */
namespace atl::experimental {
	namespace detail {
		struct bcc_lowlink_frame {
			uint32 v, idx;
			uint8 has_skipped_parent;
		};

		/**
		 * @brief Frame of the single-array variant.
		 *
		 * The evolving low-link lives here (the array must keep the immutable
		 * discovery index while a vertex is on the path — see the algorithm's
		 * doc), plus the open stack's size at descent (block membership is
		 * popped by position, not by value — low-links of pending sibling
		 * blocks can tie).
		 */
		struct bcc_state_frame {
			uint32 v, idx, low, mark;
			uint8 has_skipped_parent;
		};

		struct bcc_chain_frame {
			uint32 v, idx;
		};
	}

/**
 * @brief Pearce-inspired single-array variant: one per-vertex integer
 *        holds the discovery index while the vertex is on the DFS path,
 *        its final low-link once it moves to the open stack, then the
 *        block id (encoded downward from `none - 1` so live values, final
 *        ids and `none` can never collide). The evolving low lives in the
 *        frame — it is path-local anyway.
 *
 * The array must keep the *discovery index* while a vertex is on the
 * path: a back edge into ancestor `w` must contribute `disc(w)` — `w`'s
 * evolving low counts paths through `w` itself, which are no escape when
 * `w` is the close point under test (the classic disc-not-low rule of
 * articulation searches). A finished open vertex may contribute its final
 * low: every such value is the disc of a target genuinely reachable
 * without touching any close point above. Block membership pops by the
 * frame's saved open-stack mark, not by value — low-links of pending
 * sibling blocks can tie with the closing block's threshold.
 * @pre net is a symmetric digraph, net.vertex_count() < 2^31
 * @complexity O(n + m) time, O(n) heap storage; no depth-proportional recursion.
 *
 * @param net Input graph; valid targets, unchanged adjacency.
 * @return Dense block ids with the library encoding.
 * @note Not constexpr (runtime comparison; constant evaluation is not enabled).
 */
#if defined(__GNUC__)
	[[gnu::flatten]]
#endif
	[[nodiscard]] inline graph::block_decomposition biconnected_components_by_single_array(graph::csr<graph::vertex_id> const &net) {
		atl_assert(net.vertex_count() < (uint64(1) << 31)); // block ids count down from none - 1
		auto const n = uint32(net.vertex_count());
		graph::block_decomposition r{std::vector<uint32>(n, graph::none), {}};
		auto &state = r.block; // disc on path, low on open, block id when done
		std::vector<uint32> open;
		std::vector<detail::bcc_state_frame> frames;
		uint32 timer = 0;
		for (uint32 s = 0; s < n; ++s) {
			if (state[s] != graph::none) continue;
			state[s] = timer++;
			frames.push_back({s, 0, state[s], uint32(open.size()), 0});
			uint32 v = s, parent = graph::none, idx = 0, low = state[s];
			uint8 has_skipped_parent = 0;
			auto es = net.out_edges(s);
			uint32 row_end = uint32(es.size());
			for (;;) {
				bool has_descended = false;
				while (idx < row_end) {
					uint32 const w = es[idx++];
					if (w == parent && !has_skipped_parent) {
						has_skipped_parent = 1;
						continue;
					}
					if (state[w] == graph::none) {
						auto &f = frames.back();
						f.idx = idx;
						f.low = low;
						f.has_skipped_parent = has_skipped_parent;
						uint32 const child_low = timer++;
						state[w] = child_low;
						frames.push_back({w, 0, child_low, uint32(open.size()), 0});
						parent = v;
						v = w;
						low = child_low;
						idx = 0;
						has_skipped_parent = 0;
						es = net.out_edges(w);
						row_end = uint32(es.size());
						has_descended = true;
						break;
					}
					low = (std::min)(low, state[w]);
				}
				if (has_descended) continue;
				uint32 const mark = frames.back().mark;
				frames.pop_back();
				if (frames.empty()) {
					state[v] = graph::none; // DFS root: no tree edge above
					break;
				}
				auto &pf = frames.back();
				if (low >= state[pf.v]) {
					auto const id = uint32(r.top_vertices.size());
					r.top_vertices.push_back(pf.v);
					while (open.size() > mark) {
						state[open.back()] = (graph::none - 1) - id;
						open.pop_back();
					}
					state[v] = (graph::none - 1) - id;
				} else {
					open.push_back(v);
					state[v] = low;
					pf.low = (std::min)(pf.low, low);
				}
				v = pf.v;
				parent = frames.size() > 1 ? frames[frames.size() - 2].v : graph::none;
				idx = pf.idx;
				low = pf.low;
				has_skipped_parent = pf.has_skipped_parent;
				es = net.out_edges(v);
				row_end = uint32(es.size());
			}
		}
		for (auto &c : state)
			if (c != graph::none) c = (graph::none - 1) - c;
		return r;
	}

/**
 * @brief Textbook iterative Hopcroft–Tarjan low-link search with a vertex
 *        stack: a block closes at the tree edge `parent -> v` whenever
 *        `low[v] >= disc[parent]`, popping exactly the block's still-open
 *        subtree vertices. Uses one more n-word array than the library
 *        path-based search.
 * @pre net is a symmetric digraph, net.vertex_count() < graph::none
 * @complexity O(n + m) time, O(n) heap storage; no depth-proportional recursion.
 *
 * @param net Input graph; valid targets, unchanged adjacency.
 * @return Dense block ids with the library encoding.
 * @note Not constexpr (runtime comparison; constant evaluation is not enabled).
 */
#if defined(__GNUC__)
	[[gnu::flatten]]
#endif
	[[nodiscard]] inline graph::block_decomposition biconnected_components_by_low_link(graph::csr<graph::vertex_id> const &net) {
		atl_assert(net.vertex_count() < graph::none);
		auto const n = uint32(net.vertex_count());
		graph::block_decomposition r{std::vector<uint32>(n, graph::none), {}};
		std::vector<uint32> disc(n, graph::none), low(n);
		std::vector<uint32> open;
		std::vector<detail::bcc_lowlink_frame> frames;
		uint32 timer = 0;
		for (uint32 s = 0; s < n; ++s) {
			if (disc[s] != graph::none) continue;
			disc[s] = timer++;
			frames.push_back({s, 0, 0});
			uint32 v = s, parent = graph::none, idx = 0, active_low = disc[s];
			uint8 has_skipped_parent = 0;
			auto es = net.out_edges(s);
			for (;;) {
				bool has_descended = false;
				while (idx < es.size()) {
					uint32 const w = es[idx++];
					if (w == parent && !has_skipped_parent) {
						has_skipped_parent = 1;
						continue;
					}
					if (disc[w] == graph::none) {
						auto &f = frames.back();
						f.idx = idx;
						f.has_skipped_parent = has_skipped_parent;
						low[v] = active_low;
						disc[w] = timer;
						active_low = timer++;
						open.push_back(w);
						frames.push_back({w, 0, 0});
						parent = v;
						v = w;
						idx = 0;
						has_skipped_parent = 0;
						es = net.out_edges(w);
						has_descended = true;
						break;
					}
					active_low = (std::min)(active_low, disc[w]);
				}
				if (has_descended) continue;
				low[v] = active_low;
				frames.pop_back();
				if (frames.empty()) break; // DFS root: no tree edge above
				uint32 const up = frames.back().v;
				low[up] = (std::min)(low[up], active_low);
				if (active_low >= disc[up]) {
					auto const id = uint32(r.top_vertices.size());
					r.top_vertices.push_back(up);
					uint32 w = 0;
					do {
						w = open.back();
						open.pop_back();
						r.block[w] = id;
					} while (w != v);
				}
				v = up;
				parent = frames.size() > 1 ? frames[frames.size() - 2].v : graph::none;
				idx = frames.back().idx;
				has_skipped_parent = frames.back().has_skipped_parent;
				active_low = low[v];
				es = net.out_edges(v);
			}
		}
		return r;
	}

/**
 * @brief Articulation points via Schmidt's chain decomposition — the
 *        readable reference (it emits no certificate): a vertex is an articulation point iff it
 *        starts a cycle chain other than its component's first chain, or
 *        it is incident to a bridge and has another (non-self-loop) edge.
 *        Blocks are not produced; this is the readable cut-vertex oracle.
 * @pre net is a symmetric digraph, net.vertex_count() < graph::none
 * @complexity O(n + m) time, O(n) heap storage; no depth-proportional recursion.
 *
 * @param net Input graph; valid targets, unchanged adjacency.
 * @return A 0/1 articulation mask.
 * @note Not constexpr (runtime comparison; constant evaluation is not enabled).
 */
#if defined(__GNUC__)
	[[gnu::flatten]]
#endif
	[[nodiscard]] inline std::vector<uint8> cut_vertex_mask_by_chain_decomposition(graph::csr<graph::vertex_id> const &net) {
		atl_assert(net.vertex_count() < graph::none);
		auto const n = uint32(net.vertex_count());
		std::vector<uint32> disc(n, graph::none), parent(n, graph::none);
		std::vector<uint32> order;
		order.reserve(n);
		{
			std::vector<detail::bcc_chain_frame> frames;
			uint32 timer = 0;
			for (uint32 s = 0; s < n; ++s) {
				if (disc[s] != graph::none) continue;
				disc[s] = timer++;
				order.push_back(s);
				frames.push_back({s, 0});
				uint32 v = s, idx = 0;
				auto es = net.out_edges(s);
				uint32 row_end = uint32(es.size());
				for (;;) {
					if (idx < row_end) {
						uint32 const w = es[idx++];
						if (disc[w] != graph::none) continue;
						frames.back().idx = idx;
						disc[w] = timer++;
						parent[w] = v;
						order.push_back(w);
						frames.push_back({w, 0});
						v = w;
						idx = 0;
						es = net.out_edges(w);
						row_end = uint32(es.size());
						continue;
					}
					frames.pop_back();
					if (frames.empty()) break;
					v = frames.back().v;
					idx = frames.back().idx;
					es = net.out_edges(v);
					row_end = uint32(es.size());
				}
			}
		}
		std::vector<uint8> cut(n, 0), visited(n, 0), covered(n, 0), tree_arc_seen(n, 0);
		bool is_first_pending = false; // the component's first chain is always a cycle and never marks
		for (uint32 const u : order) {
			if (parent[u] == graph::none) is_first_pending = true;
			visited[u] = 1;
			for (uint32 const w : net.out_edges(u)) {
				// the deeper endpoint owns the edge; `<=` also drops self-loops
				if (disc[w] <= disc[u]) continue;
				if (parent[w] == u && !tree_arc_seen[w]) {
					tree_arc_seen[w] = 1;
					continue;
				}
				uint32 x = w;
				while (!visited[x]) {
					visited[x] = 1;
					covered[x] = 1;
					x = parent[x];
				}
				if (x == u && !is_first_pending) cut[u] = 1;
				is_first_pending = false;
			}
		}
		// bridges: uncovered tree edges; an endpoint is a cut vertex iff it
		// still has another non-self-loop edge
		std::vector<uint32> degree(n, 0);
		for (uint32 v = 0; v < n; ++v)
			for (uint32 const w : net.out_edges(v)) degree[v] += w != v;
		for (uint32 const v : order)
			if (parent[v] != graph::none && !covered[v]) {
				if (degree[v] >= 2) cut[v] = 1;
				if (degree[parent[v]] >= 2) cut[parent[v]] = 1;
			}
		return cut;
	}

	/**
	 * @brief Gabow search storing both child vertex and parent discovery index
	 * in each boundary; the DFS parent is derived from the frame stack.
	 * @tparam Graph Scannable adjacency graph.
	 * @param g Symmetric adjacency, unchanged during the call.
	 * @pre Same input preconditions as atl::graph::biconnected_components.
	 * @return Dense blocks with the library encoding; ids have no ordering guarantee.
	 * @complexity O(n + m) time, O(n) heap storage; no depth-proportional recursion.
	 */
	template<graph::detail::scannable_graph Graph>
#if defined(__GNUC__)
	[[gnu::flatten]]
#endif
	[[nodiscard]] constexpr graph::block_decomposition biconnected_components_by_paired_boundaries(Graph const &g) {
		atl_assert(graph::vertex_count(g) < graph::none);
		auto const n = uint32(graph::vertex_count(g));
		graph::block_decomposition r{std::vector<uint32>(n, graph::none), {}};
		std::vector<uint32> disc(n, graph::none);
		std::vector<graph::vertex_id> open;

		struct boundary {
			graph::vertex_id v;
			uint32 parent_discovery;
		};

		std::vector<boundary> bounds;
		using scan = graph::detail::edge_scan<Graph, true>;

		struct frame {
			graph::vertex_id v;
			[[no_unique_address]] typename scan::position at;
			uint8 has_skipped_parent;
		};

		std::vector<frame> frames;
		uint32 timer = 0;
		for (graph::vertex_id s = 0; s < n; ++s) {
			if (disc[s] != graph::none) continue;
			disc[s] = timer++;
			auto const root_at = scan::initial(g, s);
			frames.push_back({s, root_at, 0});
			graph::vertex_id v = s, parent = graph::none;
			uint8 has_skipped_parent = 0;
			constexpr bool rebuilds_rows = !graph::detail::has_edges_by_reference<Graph> && !std::ranges::borrowed_range<graph::out_edges_t<Graph>>;
			auto es = [&] {
				if constexpr (rebuilds_rows)
					return graph::detail::nothing{};
				else
					return scan(g, s, root_at);
			}();
			for (;;) {
				// Generated rows own their storage. Stored rows keep a local scan,
				// and only save the compact resume position when descending.
				bool has_descended = false;
				if constexpr (rebuilds_rows) {
					auto row = scan(g, v, frames.back().at);
					while (!row.exhausted()) {
						graph::vertex_id const w = graph::target(row.current());
						atl_assert(w < n);
						row.advance();
						if (w == parent && !has_skipped_parent) {
							has_skipped_parent = 1;
							continue;
						}
						if (disc[w] == graph::none) {
							frames.back().at = row.pos();
							frames.back().has_skipped_parent = has_skipped_parent;
							disc[w] = timer++;
							open.push_back(w);
							bounds.push_back({w, disc[v]});
							auto const child_at = scan::initial(g, w);
							frames.push_back({w, child_at, 0});
							parent = v;
							v = w;
							has_skipped_parent = 0;
							has_descended = true;
							break;
						}
						while (!bounds.empty() && bounds.back().parent_discovery > disc[w]) bounds.pop_back();
					}
				} else {
					while (!es.exhausted()) {
						graph::vertex_id const w = graph::target(es.current());
						atl_assert(w < n);
						es.advance();
						if (w == parent && !has_skipped_parent) {
							has_skipped_parent = 1;
							continue;
						}
						if (disc[w] == graph::none) {
							frames.back().at = es.pos();
							frames.back().has_skipped_parent = has_skipped_parent;
							disc[w] = timer++;
							open.push_back(w);
							bounds.push_back({w, disc[v]});
							auto const child_at = scan::initial(g, w);
							frames.push_back({w, child_at, 0});
							parent = v;
							v = w;
							has_skipped_parent = 0;
							es = scan(g, w, child_at);
							has_descended = true;
							break;
						}
						while (!bounds.empty() && bounds.back().parent_discovery > disc[w]) bounds.pop_back();
					}
				}
				if (has_descended) continue;
				frames.pop_back();
				if (frames.empty()) break; // DFS root: no tree edge above
				graph::vertex_id const up = frames.back().v;
				if (!bounds.empty() && bounds.back().v == v) {
					// The surviving boundary closes the block through up -> v.
					bounds.pop_back();
					auto const id = uint32(r.top_vertices.size());
					r.top_vertices.push_back(up);
					graph::vertex_id w = 0;
					do {
						w = open.back();
						open.pop_back();
						r.block[w] = id;
					} while (w != v);
				}
				v = up;
				parent = frames.size() > 1 ? frames[frames.size() - 2].v : graph::none;
				has_skipped_parent = frames.back().has_skipped_parent;
				if constexpr (!rebuilds_rows) es = scan(g, v, frames.back().at);
			}
		}
		return r;
	}
}
