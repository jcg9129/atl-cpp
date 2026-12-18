#pragma once
#include <atl/graph/concepts.hpp>
#include <atl/graph/partition.hpp>
#include <atl/graph/traversal.hpp>
#include <atl/types/alias.hpp>
#include <atl/utils/assert.hpp>
#include <cstddef>
#include <limits>
#include <vector>

namespace atl::graph {
	/**
	 * @brief Edge blocks encoded by tree-edge labels and shallowest vertices,
	 * without edge identities. Produced by @ref atl::graph::biconnected_components.
	 *
	 * Blocks partition *edges*, but tree edges are in bijection with non-root
	 * vertices and every block is determined by its tree edges — so `block[v]`
	 * stores the block of the tree edge above `v`. A non-isolated, non-cut vertex belongs to
	 * exactly one block; its entry names it unless it is a DFS root. A cut
	 * vertex belongs to several and its entry is the one above it (or `none` for a root) in this run's
	 * DFS tree. The one shallowest vertex of each block (an articulation point
	 * or a DFS root) closes the vertex set: see `top_vertices` and @ref atl::graph::block_decomposition::groups.
	 *
	 * Self-loops belong to no block and never influence cuts; a vertex with
	 * only self-loops is treated as isolated (`block[v] == none`, no group).
	 * @pre Public arrays encode a valid DFS block decomposition on fewer than
	 * `none` vertices: every non-sentinel block id is below `count()`, each top
	 * is a valid vertex outside its block's non-root entries, and every block
	 * has at least one non-root entry. Preserve these invariants on mutation.
	 * Returned masks and groups own independent storage; spans from flat groups
	 * are invalidated by reallocation or destruction of that group's members.
	 */
	struct block_decomposition {
		/**
		 * @brief Per vertex: id of the block containing the tree edge above it;
		 * `none` for DFS roots and isolated vertices.
		 */
		std::vector<uint32> block;
		/**
		 * @brief Per block id: its shallowest vertex — the articulation point (or
		 * DFS root) through which the block attaches upward.
		 */
		std::vector<vertex_id> top_vertices;

		/** @brief Number of edge blocks. @return `top_vertices.size()`. @complexity O(1) */
		[[nodiscard]] constexpr std::size_t count() const { return top_vertices.size(); }

		/**
		 * @brief The block containing edge `{u, v}`. Two blocks share at most
		 *        one vertex, so the edge's block is `block[u]` when that block
		 *        also holds v (as v's own entry or as its top), else `block[v]`.
		 * @param u First endpoint. @param v Second endpoint.
		 * @pre Both endpoints are valid and distinct (asserted), and `{u, v}` is
		 * an edge of the decomposed graph (documented only).
		 * @return The edge's block id in `[0, count())`.
		 * @complexity O(1)
		 */
		[[nodiscard]] constexpr uint32 edge_block(vertex_id u, vertex_id v) const {
			atl_assert(u < block.size() && v < block.size() && u != v);
			uint32 const bu = block[u];
			if (bu != none && (block[v] == bu || top_vertices[bu] == v)) return bu;
			atl_assert(block[v] != none && top_vertices[block[v]] == u);
			return block[v];
		}

		/**
		 * @brief 0/1 mask of articulation points: a non-root vertex is one iff it is
		 * the top of at least one block, a root iff it is the top of at least two.
		 * @return One 0/1 entry per vertex.
		 * @complexity O(n + count()) time, O(n) storage.
		 */
		[[nodiscard]] constexpr std::vector<uint8> cut_vertex_mask() const {
			std::vector<uint8> cut(block.size(), 0);
			for (auto const t : top_vertices)
				if (cut[t] < 2) ++cut[t]; // saturating: only 0/1/2+ matters
			for (vertex_id v = 0; v < block.size(); ++v)
				cut[v] = cut[v] >= (block[v] == none ? 2 : 1);
			return cut;
		}

		/**
		 * @brief The vertices of every block in flat storage: its top first, then
		 * tree-edge members ascending. Cut vertices occur in every block they touch.
		 * No group is returned for isolated vertices; no per-block allocation.
		 * @pre `count() + 1` fits `size_t`, and total membership fits `uint32`
		 * (both asserted); total membership can be
		 * as large as twice the number of non-root vertices.
		 * @return Independent flat storage.
		 * @complexity O(n + count()) time and storage.
		 */
		[[nodiscard]] constexpr vertex_groups groups() const {
			std::size_t const blocks = top_vertices.size();
			atl_assert(blocks < (std::numeric_limits<std::size_t>::max)());
			vertex_groups out{std::vector<uint32>(blocks + 1, 0), {}};
			for (auto const b : block)
				if (b != none) ++out.offsets[b + 1];
			uint64 total = 0;
			for (std::size_t b = 0; b < blocks; ++b) {
				total += uint64(out.offsets[b + 1]) + 1;
				atl_assert(total <= (std::numeric_limits<uint32>::max)());
				out.offsets[b + 1] = uint32(total);
			}
			out.members.resize(out.offsets[blocks]);
			// Fill backwards using the ends as cursors, preserving ascending members.
			for (std::size_t v = block.size(); v-- > 0;)
				if (block[v] != none) out.members[--out.offsets[block[v] + 1]] = vertex_id(v);
			for (std::size_t b = 0; b < blocks; ++b) out.members[--out.offsets[b + 1]] = top_vertices[b];
			for (std::size_t b = 0; b < blocks; ++b) out.offsets[b] = out.offsets[b + 1];
			out.offsets[blocks] = uint32(total);
			return out;
		}
	};

	/**
	 * @brief Edge blocks and articulation points from an iterative Gabow search
	 * with pending boundaries instead of a low-link array.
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
	 * @post The result is an owning atl::graph::block_decomposition. Block ids are dense
	 * in `[0, count())`, with no ordering guarantee. Self-loops belong to no
	 * block; isolated and loop-only vertices have no group. Parallel copies
	 * share a block. Parent arcs are scanned normally: they cannot merge a
	 * boundary past the parent, so they leave the block partition unchanged.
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
	constexpr void biconnected_components(Graph const &g, block_decomposition &out) {
		atl_assert(graph::vertex_count(g) < none);
		auto const n = uint32(graph::vertex_count(g));
		auto &r = out;
		r.block.assign(n, none);
		r.top_vertices.clear();
		// Unseen = none, live discovery ranks count down, finished ids count up.
		// Reclaiming each closed subtree's rank suffix keeps these disjoint:
		// live vertices + finished blocks <= n < none. No decoding pass or
		// half-range restriction is needed. A completed root can become none
		// again: its outer-loop index has passed, and symmetry forbids a later
		// component from reaching it.
		auto &disc = r.block;
		std::vector<vertex_id> open;
		// A pending boundary is its child's parent's rank. Keep the newest
		// boundary locally; the vector holds its predecessors. The root's
		// implicit boundary has the largest rank, so back edges cannot pop
		// past it and need no empty-stack test.
		std::vector<uint32> bounds;
		using scan = detail::edge_scan<Graph, true>;

		// Parent arcs need no filtering for blocks: their rank cannot merge
		// the boundary past the parent. The frame below supplies the vertex
		// to resume after finishing a row.
		struct frame {
			vertex_id v;
			[[no_unique_address]] typename scan::position at;
		};

		std::vector<frame> frames;
		detail::dfs_rows<Graph> rows;
		uint32 timer = none - 1;
		for (vertex_id s = 0; s < n; ++s) {
			if (disc[s] != none) continue;
			disc[s] = timer--;
			uint32 active_boundary = disc[s]; // implicit root boundary
			auto const root_at = scan::initial(g, s);
			frames.push_back({s, root_at});
			vertex_id v = s;
			constexpr bool rebuilds_rows = !detail::has_edges_by_reference<Graph> && !std::ranges::borrowed_range<out_edges_t<Graph>>;
			auto es = [&] {
				if constexpr (rebuilds_rows)
					return detail::nothing{};
				else
					return scan(g, s, root_at);
			}();
			for (;;) {
				// Generated rows own their storage. Stored rows keep a local scan,
				// and only save the compact resume position when descending.
				bool has_descended = false;
				if constexpr (rebuilds_rows) {
					auto row = rows.template scan<true>(g, v, frames.back().at, frames.size() - 1);
					while (!row.exhausted()) {
						vertex_id const w = graph::target(row.current());
						atl_assert(w < n);
						row.advance();
						if (disc[w] == none) {
							frames.back().at = row.pos();
							disc[w] = timer--;
							bounds.push_back(active_boundary);
							active_boundary = disc[v];
							auto const child_at = scan::initial(g, w);
							frames.push_back({w, child_at});
							v = w;
							has_descended = true;
							break;
						}
						while (active_boundary < disc[w]) {
							active_boundary = bounds.back();
							bounds.pop_back();
						}
					}
				} else {
					while (!es.exhausted()) {
						vertex_id const w = graph::target(es.current());
						atl_assert(w < n);
						es.advance();
						if (disc[w] == none) {
							frames.back().at = es.pos();
							disc[w] = timer--;
							bounds.push_back(active_boundary);
							active_boundary = disc[v];
							auto const child_at = scan::initial(g, w);
							frames.push_back({w, child_at});
							v = w;
							es = scan(g, w, child_at);
							has_descended = true;
							break;
						}
						while (active_boundary < disc[w]) {
							active_boundary = bounds.back();
							bounds.pop_back();
						}
					}
				}
				if (has_descended) continue;
				frames.pop_back();
				if constexpr (detail::retains_dfs_rows<Graph>) rows.trim(frames.size());
				if (frames.empty()) {
					disc[v] = none;
					timer = none - 1;
					break; // DFS root: no tree edge above
				}
				vertex_id const up = frames.back().v;
				if (active_boundary == disc[up]) {
					// The surviving boundary closes the block through up -> v.
					active_boundary = bounds.back();
					bounds.pop_back();
					auto const id = uint32(r.top_vertices.size());
					r.top_vertices.push_back(up);
					// Only finished, unassigned descendants remain in this rank
					// suffix. They occupy the open stack's suffix in postorder;
					// v itself has never been pushed. Bridges need no stack work.
					uint32 remaining = disc[v] - timer - 1;
					timer = disc[v];
					while (remaining != 0) {
						--remaining;
						r.block[open.back()] = id;
						open.pop_back();
					}
					r.block[v] = id;
				} else {
					open.push_back(v); // defer insertion until its boundary has merged
				}
				v = up;
				if constexpr (!rebuilds_rows) es = scan(g, v, frames.back().at);
			}
		}
	}

	/** @brief Owning convenience wrapper for @ref graph::biconnected_components(Graph const &, block_decomposition &).
	 * @param g Graph satisfying the reuse overload's preconditions.
	 * @return The same decomposition as the reuse overload.
	 * @complexity O(n + m) time and O(n) auxiliary storage, plus the generated-row
	 * costs and path storage documented on the reuse overload.
	 */
	template<detail::scannable_graph Graph>
	[[nodiscard]] constexpr block_decomposition biconnected_components(Graph const &g) {
		block_decomposition out;
		graph::biconnected_components(g, out);
		return out;
	}
}
