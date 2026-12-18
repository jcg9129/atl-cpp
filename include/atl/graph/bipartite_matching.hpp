#pragma once
#include <atl/graph/concepts.hpp>
#include <atl/graph/csr.hpp>
#include <atl/graph/detail/edge_count.hpp>
#include <atl/graph/max_flow.hpp>
#include <atl/graph/partition.hpp>
#include <atl/graph/scc.hpp>
#include <atl/graph/traversal.hpp>
#include <atl/types/alias.hpp>
#include <atl/utils/assert.hpp>
#include <algorithm>
#include <bit>
#include <cstddef>
#include <limits>
#include <ranges>
#include <utility>
#include <vector>

namespace atl::graph {
	/**
	 * @brief What @ref atl::graph::bipartite_matching computes: a maximum matching as the two
	 * pair arrays (`none` = unmatched).
	 */
	struct bipartite_matching_result {
		std::size_t size = 0;			///< maximum matching cardinality
		std::vector<uint32> left_pair;	///< matched right vertex per left vertex, `none` if unmatched
		std::vector<uint32> right_pair; ///< matched left vertex per right vertex, `none` if unmatched
	};

	namespace detail {
		// The default observer compiles away; tests specialize it to count
		// auction work (including pops) and HK phases without clock timing.
		struct matching_work_observer {
			constexpr void operator()(bool, uint64) const noexcept {}
		};

		/**
		 * @brief The @ref atl::graph::bipartite_matching engine on a prebuilt adjacency in
		 *        both directions: left l's rights are
		 *        `left_target[left_offset[l] .. left_offset[l + 1])`, right
		 *        w's lefts `right_target[right_offset[w] .. right_offset[w + 1])`.
		 *        Lets @ref atl::graph::minimum_chain_cover hand over the closure's CSR
		 *        without materializing it as an edge list.
		 * @pre the two directions hold the same edges, endpoints in range
		 */
		template<typename ObserveWork = matching_work_observer>
		[[nodiscard]] constexpr bipartite_matching_result bipartite_matching_csr(std::size_t left, std::size_t right,
																				 std::vector<uint32> const &left_offset,
																				 std::vector<uint32> const &left_target,
																				 std::vector<uint32> const &right_offset,
																				 std::vector<uint32> const &right_target,
																				 ObserveWork observe_work = {}) {
			atl_assert(left < none && right < none && left_target.size() <= none);
			bipartite_matching_result r{0, std::vector<uint32>(left, none), std::vector<uint32>(right, none)};
			auto &ml = r.left_pair;
			auto &mr = r.right_pair;
			std::size_t const lim = (std::min)(left, right);
			std::size_t size = 0;

			std::vector<uint64> lv(left);
			std::vector<uint32> queue;
			auto constexpr infinite_level = (std::numeric_limits<uint64>::max)();
			queue.reserve(left);
			std::vector<uint32> ring(right + 1); // free rights, each queued at most once
			std::size_t head = 0, tail = 0, live = 0;
			auto const push = [&](uint32 w) {
				ring[tail] = w;
				if (++tail == ring.size()) tail = 0;
				++live;
			};
			auto const pop = [&] {
				uint32 const w = ring[head];
				if (++head == ring.size()) head = 0;
				--live;
				return w;
			};
			for (uint32 w = 0; w < right; ++w) push(w);

			auto const global_relabel = [&] {
				std::ranges::fill(lv, infinite_level);
				queue.clear();
				for (uint32 l = 0; l < left; ++l)
					if (ml[l] == none) {
						lv[l] = 0;
						queue.push_back(l);
					}
				for (std::size_t at = 0; at < queue.size(); ++at) {
					uint32 const l = queue[at];
					for (uint32 k = left_offset[l]; k < left_offset[l + 1]; ++k) {
						uint32 const u = mr[left_target[k]];
						if (u != none && lv[u] > lv[l] + 2) {
							lv[u] = lv[l] + 2;
							queue.push_back(u);
						}
					}
				}
			};

			uint64 const period = uint64(left) + right;
			uint64 const relabel_work = period + left_target.size();
			// Bound both the whole auction and the work between relabels.
			// Expensive rows must not consume the budget before unreachable
			// bidders get a chance to retire. Charge rows outside edge loops.
			uint64 budget = 32 * relabel_work;
			uint64 ticks = 0, sweep_work = 0;
			// With an empty matching every left is free: lv is already exact.
			while (live > 0 && size < lim) {
				if (ticks == period || sweep_work >= 2 * relabel_work) {
					if (budget < relabel_work) break;
					budget -= relabel_work;
					observe_work(true, relabel_work);
					global_relabel();
					ticks = 0;
					sweep_work = 0;
				}
				++ticks;
				observe_work(true, 1);
				uint32 const w = pop();
				uint64 const bid_work = right_offset[w + 1] - right_offset[w];
				if (budget < bid_work) break; // leave the current matching intact
				budget -= bid_work;
				sweep_work += bid_work;
				observe_work(true, bid_work);
				uint32 best = none;
				uint64 best_lv = infinite_level;
				for (uint32 k = right_offset[w]; k < right_offset[w + 1]; ++k)
					if (lv[right_target[k]] < best_lv) {
						best_lv = lv[right_target[k]];
						best = right_target[k];
					}
				if (best_lv == infinite_level) continue; // no left reaches a free one: w rests until HK
				uint32 const old = ml[best];
				if (old != none) {
					mr[old] = none;
					push(old);
				} else {
					++size;
				}
				ml[best] = w;
				mr[w] = best;
				lv[best] = best_lv + 2;
			}

			// Keep main's fixed allocation footprint, including saturated inputs.
			std::vector<uint32> dist(left), it(left);
			if (size == lim) {
				r.size = size;
				return r;
			}

			// Each phase blocks globally shortest augmenting paths. Full forward
			// BFS also records the region reachable from the remaining free lefts.
			// Boolean backward reachability within that region certifies dead
			// vertices; it does not supply the DFS distances. A dead region is
			// closed under alternating transitions and contains no free right.
			// An augmentation cannot enter it (it could not then leave), so its
			// free roots stay dead. Conversely, forward-unreachable vertices stay
			// unreachable when paths entirely inside the reached region flip.
			// Recompute both marks each phase, including after a region loses its
			// final exit. Auction-infinite vertices are already forward-unreachable.
			//
			// Setup costs O(V+m). Every retained left/right row is nonempty, so
			// vertex initialization, both reachability searches and current-edge
			// DFS cost O(m) per phase, even with isolated vertices. Blocking all
			// shortest paths increases their length. After O(sqrt(V)) phases,
			// symmetric difference with an optimum has only O(sqrt(V)) disjoint
			// augmenting paths left. Thus there are O(sqrt(V)) phases in total.
			// The auction costs O(V+m): its row/relabel budget is linear, each
			// nonempty pop charges an edge, and empty rows are popped once.
			// Total time is O(V + m sqrt(V)); CSR and reused buffers use O(V+m)
			// storage. Neither pruning nor path depth adds an allocation.
			auto constexpr dead = none - 1;
			auto &active = lv;
			std::size_t kept = 0;
			for (uint32 l = 0; l < left; ++l) {
				if (lv[l] != infinite_level && left_offset[l] != left_offset[l + 1]) {
					dist[l] = none;
					active[kept++] = l;
				} else {
					dist[l] = dead;
				}
			}
			active.resize(kept);
			// The ring now stores candidate free rights; the queue doubles as
			// the DFS stack. Unwinding uses each child's old matched right.
			ring.clear();
			for (uint32 w = 0; w < right; ++w)
				if (mr[w] == none && right_offset[w] != right_offset[w + 1]) ring.push_back(w);
			auto &stack = queue;
			while (size < lim && !active.empty()) {
				observe_work(false, 1);
				if constexpr (requires { observe_work.hk_work(uint64{}); }) observe_work.hk_work(active.size());
				queue.clear();
				for (uint64 const id : active) {
					uint32 const l = uint32(id);
					it[l] = 0; // backward reachability mark until DFS begins
					dist[l] = none;
					if (ml[l] == none) {
						dist[l] = 0;
						queue.push_back(l);
					}
				}
				uint32 shortest = none;
				for (std::size_t at = 0; at < queue.size(); ++at) {
					uint32 const l = queue[at];
					if constexpr (requires { observe_work.hk_work(uint64{}); }) observe_work.hk_work(left_offset[l + 1] - left_offset[l]);
					if constexpr (requires { observe_work.hk_scan_left(l, uint64{}); }) observe_work.hk_scan_left(l, left_offset[l + 1] - left_offset[l]);
					for (uint32 k = left_offset[l]; k < left_offset[l + 1]; ++k) {
						uint32 const l2 = mr[left_target[k]];
						if (l2 == none)
							shortest = (std::min)(shortest, dist[l] + 1);
						else if (dist[l2] == none) {
							dist[l2] = dist[l] + 1;
							queue.push_back(l2);
						}
					}
				}
				if (shortest == none) break;

				queue.clear();
				auto const scan_right = [&](uint32 w) {
					if constexpr (requires { observe_work.hk_work(uint64{}); }) observe_work.hk_work(right_offset[w + 1] - right_offset[w]);
					bool reached = false;
					for (uint32 k = right_offset[w]; k < right_offset[w + 1]; ++k) {
						uint32 const l = right_target[k];
						if (dist[l] == none || dist[l] == dead) continue;
						reached = true;
						if (it[l] == 0) {
							it[l] = 1;
							queue.push_back(l);
						}
					}
					return reached;
				};
				kept = 0;
				for (uint32 const w : ring)
					if (mr[w] == none && scan_right(w)) ring[kept++] = w;
				ring.resize(kept);
				for (std::size_t at = 0; at < queue.size(); ++at) {
					uint32 const w = ml[queue[at]];
					if (w != none) (void)scan_right(w);
				}
				kept = 0;
				for (uint64 const id : active) {
					uint32 const l = uint32(id);
					if (it[l] != 0) {
						active[kept++] = l;
						it[l] = left_offset[l];
					} else {
						dist[l] = dead;
						if constexpr (requires { observe_work.hk_retire(l); }) observe_work.hk_retire(l);
					}
				}
				active.resize(kept);
				for (uint64 const id : active) {
					uint32 const root = uint32(id);
					if (ml[root] != none) continue;
					stack.clear();
					stack.push_back(root);
					while (!stack.empty()) {
						uint32 const l = stack.back();
						bool has_advanced = false;
						while (it[l] < left_offset[l + 1]) {
							if constexpr (requires { observe_work.hk_work(uint64{}); }) observe_work.hk_work(1);
							uint32 const w = left_target[it[l]++];
							uint32 const l2 = mr[w];
							if (l2 == none) {
								if (dist[l] + 1 != shortest) continue;
								uint32 next_right = w;
								for (std::size_t i = stack.size(); i-- > 0;) {
									uint32 const path_left = stack[i], old = ml[path_left];
									ml[path_left] = next_right;
									mr[next_right] = path_left;
									next_right = old;
								}
								++size;
								if constexpr (requires { observe_work.hk_augment(root, stack.size()); }) observe_work.hk_augment(root, stack.size());
								stack.clear();
								has_advanced = true;
								break;
							}
							if (dist[l2] == dist[l] + 1 && dist[l2] < shortest) {
								stack.push_back(l2);
								has_advanced = true;
								break;
							}
						}
						if (!has_advanced) {
							dist[l] = none;
							stack.pop_back();
						}
					}
				}
			}

			r.size = size;
			return r;
		}
	}

	/**
	 * @brief Maximum matching over separate left and right vertex ranges.
	 * @tparam EdgeList Const forward edge range; parallel edges are permitted.
	 * @param left Number of left vertices.
	 * @param right Number of right vertices.
	 * @param edges Edges with source in `[0, left)` and target in `[0, right)`.
	 * @return Owning mutual pair arrays with `none` for unmatched vertices and their cardinality.
	 * No particular maximum matching is selected when several exist. Input order
	 * is preserved within adjacency rows; no input references are retained.
	 * @pre Both side counts are less than `none`; the edge count is at most `none`
	 * and endpoints are in range (asserted). Edge iteration is stable during the call.
	 * @complexity O(V + m sqrt(V)) worst-case time, V = left + right:
	 * O(V + m) capped auction work plus O(V + m sqrt(V)) for Hopcroft-Karp.
	 * O(left + right + m)
	 * heap storage. All searches use queues or explicit stacks, including on
	 * million-vertex alternating paths. Auction levels and relabel periods use
	 * uint64: between relabels finite levels are below `4 * left + 2 * right + 2`.
	 * Allocation failures propagate.
	 */
	template<edge_list EdgeList>
	[[nodiscard]] constexpr bipartite_matching_result bipartite_matching(std::size_t left, std::size_t right,
																		 EdgeList const &edges) {
		auto const m = detail::checked_edge_count(edges, none);
		atl_assert(left < none && right < none && m <= none);
		std::vector<uint32> left_offset(left + 1, 0), left_target(m), right_offset(right + 1, 0), right_target(m);
		{
			auto edges_it = std::ranges::begin(edges);
			auto edges_last = std::ranges::end(edges);
			for (; edges_it != edges_last; ++edges_it) {
				auto const &e = *edges_it;
				atl_assert(graph::source(e) < left && graph::target(e) < right);
				++left_offset[graph::source(e) + 1];
				++right_offset[graph::target(e) + 1];
			}
		}
		for (std::size_t v = 0; v < left; ++v) left_offset[v + 1] += left_offset[v];
		for (std::size_t v = 0; v < right; ++v) right_offset[v + 1] += right_offset[v];
		{
			std::vector<uint32> cl(left_offset.begin(), left_offset.end() - 1), cr(right_offset.begin(), right_offset.end() - 1);
			{
				auto edges_it = std::ranges::begin(edges);
				auto edges_last = std::ranges::end(edges);
				for (; edges_it != edges_last; ++edges_it) {
					auto const &e = *edges_it;
					left_target[cl[graph::source(e)]++] = graph::target(e);
					right_target[cr[graph::target(e)]++] = graph::source(e);
				}
			}
		}
		return detail::bipartite_matching_csr(left, right, left_offset, left_target, right_offset, right_target);
	}

	/**
	 * @brief A choice of vertices on both sides of a bipartite graph — what
	 * @ref atl::graph::minimum_vertex_cover and @ref atl::graph::maximum_independent_set produce.
	 */
	struct bipartite_vertex_set {
		std::size_t size = 0;	  ///< number of chosen vertices
		std::vector<uint8> left;  ///< 0/1: left vertex chosen
		std::vector<uint8> right; ///< 0/1: right vertex chosen
	};

	namespace detail {
		/**
		 * @brief The @ref atl::graph::minimum_vertex_cover construction on a prebuilt
		 *        left adjacency `to[offset[l] .. offset[l + 1])`.
		 * @pre @p matching is maximum for these edges (cardinality checked for a valid matching)
		 */
		[[nodiscard]] constexpr bipartite_vertex_set vertex_cover_csr(std::size_t left, std::size_t right,
																	  std::vector<uint32> const &offset, std::vector<uint32> const &to,
																	  bipartite_matching_result const &matching) {
			// alternating BFS from the free lefts: left -> any unmatched edge ->
			// right -> its matched left. (Scanning the one matched edge too is a
			// no-op: its endpoint is already in Z.)
			std::vector<uint8> zl(left, 0), zr(right, 0);
			std::vector<uint32> queue;
			queue.reserve(left);
			for (uint32 l = 0; l < left; ++l)
				if (matching.left_pair[l] == none) {
					zl[l] = 1;
					queue.push_back(l);
				}
			for (std::size_t at = 0; at < queue.size(); ++at) {
				uint32 const l = queue[at];
				for (uint32 k = offset[l]; k < offset[l + 1]; ++k) {
					uint32 const w = to[k];
					if (zr[w]) continue;
					zr[w] = 1;
					uint32 const l2 = matching.right_pair[w];
					if (l2 != none && !zl[l2]) {
						zl[l2] = 1;
						queue.push_back(l2);
					}
				}
			}

			bipartite_vertex_set cover{0, std::move(zl), std::move(zr)};
			for (uint32 l = 0; l < left; ++l) {
				cover.left[l] = !cover.left[l];
				cover.size += cover.left[l];
			}
			for (uint32 w = 0; w < right; ++w) cover.size += cover.right[w];
			atl_assert(cover.size == matching.size); // else the matching was not maximum
			return cover;
		}
	}

	/**
	 * @brief Minimum vertex cover by alternating reachability (König's theorem).
	 * @tparam EdgeList Const forward edge range.
	 * @param left Number of left vertices, less than `none`.
	 * @param right Number of right vertices, less than `none`.
	 * @param edges Stable input edges, at most `none`, with endpoints in range.
	 * @param matching A valid maximum matching of this graph.
	 * @return Owning 0/1 masks with size equal to the maximum matching's size.
	 * @pre Side counts, edge count, endpoints and pair-array sizes are asserted;
	 * validity and mutual consistency of the supplied matching are documented only.
	 * For a valid matching, equality of cover and matching sizes asserts maximum cardinality.
	 * @complexity O(left + right + m) time and heap storage; O(1) call stack.
	 */
	template<edge_list EdgeList>
	[[nodiscard]] constexpr bipartite_vertex_set minimum_vertex_cover(std::size_t left, std::size_t right, EdgeList const &edges,
																	  bipartite_matching_result const &matching) {
		atl_assert(matching.left_pair.size() == left && matching.right_pair.size() == right);
		auto const m = detail::checked_edge_count(edges, none);
		atl_assert(left < none && right < none && m <= none);
		std::vector<uint32> offset(left + 1, 0), to(m);
		{
			auto edges_it = std::ranges::begin(edges);
			auto edges_last = std::ranges::end(edges);
			for (; edges_it != edges_last; ++edges_it) {
				auto const &e = *edges_it;
				atl_assert(graph::source(e) < left && graph::target(e) < right);
				++offset[graph::source(e) + 1];
			}
		}
		for (std::size_t v = 0; v < left; ++v) offset[v + 1] += offset[v];
		{
			std::vector<uint32> cursor(offset.begin(), offset.end() - 1);
			{
				auto edges_it = std::ranges::begin(edges);
				auto edges_last = std::ranges::end(edges);
				for (; edges_it != edges_last; ++edges_it) {
					auto const &e = *edges_it;
					to[cursor[graph::source(e)]++] = graph::target(e);
				}
			}
		}
		return detail::vertex_cover_csr(left, right, offset, to, matching);
	}

	/**
	 * @brief Complement of the minimum vertex cover, with owning 0/1 masks.
	 * @tparam EdgeList Const forward edge range.
	 * @param left Number of left vertices.
	 * @param right Number of right vertices.
	 * @param edges The same graph used to compute the matching.
	 * @param matching A valid maximum matching of this graph.
	 * @return A set of size `left + right - matching.size` containing no edge.
	 * @pre The minimum_vertex_cover preconditions hold, and `left + right` fits
	 * size_t (asserted). Matching validity and stable iteration are documented only.
	 * @complexity O(left + right + m) time and heap storage; O(1) call stack.
	 */
	template<edge_list EdgeList>
	[[nodiscard]] constexpr bipartite_vertex_set maximum_independent_set(std::size_t left, std::size_t right, EdgeList const &edges,
																		 bipartite_matching_result const &matching) {
		atl_assert(right <= (std::numeric_limits<std::size_t>::max)() - left);
		auto s = graph::minimum_vertex_cover(left, right, edges, matching);
		for (auto &c : s.left) c = !c;
		for (auto &c : s.right) c = !c;
		s.size = left + right - s.size;
		return s;
	}

	namespace detail {
		/**
		 * @brief Whether the edge list is a DAG — the assert-only guard of the
		 *        cover functions (Kahn's algorithm; zero cost in release
		 *        builds).
		 * @pre every endpoint is in `[0, n)` (asserted)
		 * @complexity O(n + m)
		 */
		template<edge_list EdgeList>
		[[nodiscard]] constexpr bool acyclic(std::size_t n, EdgeList const &edges) {
			auto const m = detail::checked_edge_count(edges, none);
			atl_assert(n < none && m <= none);
			std::vector<uint32> offset(n + 1, 0), to(m);
			std::vector<uint32> indegree(n, 0);
			{
				auto edges_it = std::ranges::begin(edges);
				auto edges_last = std::ranges::end(edges);
				for (; edges_it != edges_last; ++edges_it) {
					auto const &e = *edges_it;
					atl_assert(graph::source(e) < n && graph::target(e) < n);
					++offset[graph::source(e) + 1];
					++indegree[graph::target(e)];
				}
			}
			for (std::size_t v = 0; v < n; ++v) offset[v + 1] += offset[v];
			{
				std::vector<uint32> cursor(offset.begin(), offset.end() - 1);
				{
					auto edges_it = std::ranges::begin(edges);
					auto edges_last = std::ranges::end(edges);
					for (; edges_it != edges_last; ++edges_it) {
						auto const &e = *edges_it;
						to[cursor[graph::source(e)]++] = graph::target(e);
					}
				}
			}
			std::vector<uint32> queue;
			queue.reserve(n);
			for (uint32 v = 0; v < n; ++v)
				if (indegree[v] == 0) queue.push_back(v);
			for (std::size_t at = 0; at < queue.size(); ++at)
				for (uint32 k = offset[queue[at]]; k < offset[queue[at] + 1]; ++k)
					if (--indegree[to[k]] == 0) queue.push_back(to[k]);
			return queue.size() == n;
		}

		/**
		 * @brief Transitive closure of a DAG as a CSR, `to[offset[u] ..
		 *        offset[u + 1])` the vertices u reaches in increasing order —
		 *        one bitset row per vertex, filled in reverse topological order
		 *        so every edge to a not-yet-reached target costs n/64 word-ORs (an edge
		 *        to a reached one is skipped: its row is already contained).
		 * @pre @p edges form a DAG on `[0, n)` (both asserted); @p m is the checked edge count.
		 * @complexity O(n + m + (n + m) ceil(n/64) + q) time and O(n ceil(n/64) + m + q) storage, where q is the closure edge count
		 */
		template<edge_list EdgeList>
		[[nodiscard]] constexpr std::pair<std::vector<uint32>, std::vector<uint32>> closure_csr(
			std::size_t n, EdgeList const &edges, std::size_t m) {
			atl_assert(n < none && m <= none);
			std::vector<uint32> offset(n + 1, 0), to(m);
			std::vector<uint32> indegree(n, 0);
			{
				auto edges_it = std::ranges::begin(edges);
				auto edges_last = std::ranges::end(edges);
				for (; edges_it != edges_last; ++edges_it) {
					auto const &e = *edges_it;
					atl_assert(graph::source(e) < n && graph::target(e) < n);
					++offset[graph::source(e) + 1];
					++indegree[graph::target(e)];
				}
			}
			for (std::size_t v = 0; v < n; ++v) offset[v + 1] += offset[v];
			{
				std::vector<uint32> cursor(offset.begin(), offset.end() - 1);
				{
					auto edges_it = std::ranges::begin(edges);
					auto edges_last = std::ranges::end(edges);
					for (; edges_it != edges_last; ++edges_it) {
						auto const &e = *edges_it;
						to[cursor[graph::source(e)]++] = graph::target(e);
					}
				}
			}
			std::vector<uint32> topo;
			topo.reserve(n);
			for (uint32 v = 0; v < n; ++v)
				if (indegree[v] == 0) topo.push_back(v);
			for (std::size_t at = 0; at < topo.size(); ++at)
				for (uint32 k = offset[topo[at]]; k < offset[topo[at] + 1]; ++k)
					if (--indegree[to[k]] == 0) topo.push_back(to[k]);
			atl_assert(topo.size() == n); // a cycle makes chains meaningless

			std::size_t const words = n / 64 + (n % 64 != 0);
			atl_assert(words == 0 || n <= std::vector<uint64>().max_size() / words);
			std::vector<uint64> reach(n * words, 0);
			for (std::size_t i = topo.size(); i-- > 0;) {
				uint32 const u = topo[i];
				for (uint32 k = offset[u]; k < offset[u + 1]; ++k) {
					uint32 const v = to[k];
					uint64 &word = reach[u * words + v / 64];
					uint64 const bit = uint64(1) << (v % 64);
					// v already reached: its finished row arrived with it
					if (word & bit) continue;
					word |= bit;
					for (std::size_t w = 0; w < words; ++w) reach[u * words + w] |= reach[v * words + w];
				}
			}

			std::vector<uint32> closed_offset(n + 1, 0);
			for (std::size_t u = 0; u < n; ++u) {
				std::size_t bits = 0;
				for (std::size_t w = 0; w < words; ++w) bits += std::size_t(std::popcount(reach[u * words + w]));
				atl_assert(bits <= none - closed_offset[u]);
				closed_offset[u + 1] = closed_offset[u] + uint32(bits);
			}
			std::vector<uint32> closed(closed_offset[n]);
			for (std::size_t u = 0, k = 0; u < n; ++u)
				for (std::size_t w = 0; w < words; ++w)
					for (uint64 row = reach[u * words + w]; row; row &= row - 1)
						closed[k++] = uint32(w * 64) + uint32(std::countr_zero(row));
			return {std::move(closed_offset), std::move(closed)};
		}
	}

	/**
	 * @brief What @ref atl::graph::minimum_path_cover computes: vertex-disjoint paths through a
	 * DAG as successor/predecessor links (`none` at path ends).
	 */
	struct path_cover {
		std::size_t count = 0;	  ///< number of paths
		std::vector<uint32> next; ///< path successor per vertex, `none` at path ends
		std::vector<uint32> prev; ///< path predecessor per vertex, `none` at path starts

		/** @brief Reconstruct paths in increasing start-vertex order. @return Owning vertex lists, each start to end. @pre Links describe a path partition. @complexity O(n) time and heap storage; O(1) call stack. */
		[[nodiscard]] constexpr std::vector<std::vector<vertex_id>> paths() const {
			std::vector<std::vector<vertex_id>> out;
			if (prev.empty()) return out;
			atl_assert(next.size() == prev.size());
			atl_assert(count <= prev.size());
			out.reserve(count);
			for (uint32 v = 0; v < prev.size(); ++v) {
				if (prev[v] != none) continue;
				auto &path = out.emplace_back();
				for (uint32 at = v; at != none; at = next[at]) path.push_back(at);
			}
			return out;
		}
	};

	/**
	 * @brief Minimum path cover of a DAG — the fewest vertex-disjoint paths
	 *        (along edges) covering every vertex: split each vertex into
	 *        predecessor/successor copies, match, and each vertex's matched
	 *        right is its path successor; `n - matching` paths by König.
	 * @pre @p edges form a DAG (assert-checked in debug builds; on a cyclic
	 * input matched successors may contain cycles, so the result need not be
	 * a path cover).
	 * @tparam EdgeList Const forward edge range.
	 * @param n Number of vertices, less than `none`.
	 * @param edges Stable DAG edges, at most `none`, with endpoints in `[0, n)`.
	 * @return Owning links and the minimum number of paths, `n - matching.size`.
	 * @pre The size and endpoint bounds of bipartite_matching hold (asserted).
	 * @complexity O(n + m sqrt(n)) worst-case time, O(n + m) heap storage, O(1) call stack.
	 */
	template<edge_list EdgeList>
	[[nodiscard]] constexpr path_cover minimum_path_cover(std::size_t n, EdgeList const &edges) {
		atl_assert(detail::acyclic(n, edges));
		auto match = graph::bipartite_matching(n, n, edges);
		return {n - match.size, std::move(match.left_pair), std::move(match.right_pair)};
	}

	/**
	 * @brief What @ref atl::graph::minimum_chain_cover computes: the chain partition plus the
	 * maximum antichain that certifies it.
	 */
	struct chain_cover {
		std::size_t count = 0;		  ///< number of chains
		std::vector<uint32> next;	  ///< chain successor per vertex (a reachable vertex), `none` at chain ends
		std::vector<uint32> prev;	  ///< chain predecessor, `none` at chain starts
		std::vector<uint8> antichain; ///< 0/1: in a maximum antichain (exactly `count` vertices)

		/** @brief Reconstruct chains in increasing start-vertex order. @return Owning vertex lists, each start to end. @pre Links describe a chain partition. @complexity O(n) time and heap storage; O(1) call stack. */
		[[nodiscard]] constexpr std::vector<std::vector<vertex_id>> chains() const {
			std::vector<std::vector<vertex_id>> out;
			if (prev.empty()) return out;
			atl_assert(next.size() == prev.size());
			atl_assert(count <= prev.size());
			out.reserve(count);
			for (uint32 v = 0; v < prev.size(); ++v) {
				if (prev[v] != none) continue;
				auto &chain = out.emplace_back();
				for (uint32 at = v; at != none; at = next[at]) chain.push_back(at);
			}
			return out;
		}
	};

	namespace detail {
		/** @brief Decompose an integral covering flow, keeping each vertex on its first path. */
		template<typename Arc, flow_value Flow>
		[[nodiscard]] constexpr chain_cover chain_cover_from_flow(std::size_t n, std::vector<Arc> const &arcs,
																  max_flow_result<Flow> flow) {
			uint32 const source = uint32(2 * n), sink = source + 1;
			chain_cover result{std::size_t(flow.value), std::vector<uint32>(n, none),
							   std::vector<uint32>(n, none), std::vector<uint8>(n, 0)};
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
				uint32 last = none;
				for (uint32 at = source; at != sink;) {
					if (at < source && at % 2 == 0 && !seen[at / 2]) {
						uint32 const v = at / 2;
						seen[v] = 1;
						if (last != none) {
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
				atl_assert(last != none);
			}
			return result;
		}

		/**
		 * @brief Minimum covering flow on the original DAG, starting from n singleton paths.
		 *
		 * Cancel as much flow as possible from sink to source in the singleton
		 * cover's residual. Forward source/sink arcs can be omitted: they only
		 * return to the cancellation source or leave its unreachable sink. Every
		 * cancellation source edge has capacity one, so int32 arithmetic suffices.
		 * The split edges have lower bound one; all other original capacities
		 * are n+1, exceeding the cover size. Thus the minimum-flow cut's forward
		 * split edges certify a maximum antichain. Decompose the integral flow
		 * into paths, retaining each vertex only on its first path: skipping
		 * repeated vertices preserves reachability. An empty path would imply
		 * a smaller cover than the minimum flow, so every path yields a chain.
		 * @pre Stable DAG edges with endpoints in [0,n), n < 2^30-1 and
		 * m+3n <= UINT32_MAX/2 (asserted, as is acyclicity); m is the checked edge count.
		 * @return Minimum partition and maximum antichain, with unspecified ties.
		 * @complexity O(n^2 sqrt(m+n) + n(m+n)) time, O(n+m) heap storage,
		 * O(1) call stack; decomposition takes O(m+n^2) time.
		 */
		template<edge_list EdgeList>
		[[nodiscard]] constexpr chain_cover minimum_chain_cover_by_cancellation(std::size_t n, EdgeList const &edges, std::size_t m) {
			atl_assert(n < (std::size_t(1) << 30) - 1);
			atl_assert(uint64(2) * (uint64(m) + uint64(3) * n) <= none);
			uint32 const source = uint32(2 * n), sink = source + 1;
			int32 const wide = int32(n) + 1;
			std::vector<graph::flow_arc<int32>> arcs;
			arcs.reserve(m + 3 * n);
			for (uint32 v = 0; v < n; ++v) {
				arcs.push_back({2 * v, 2 * v + 1, wide - 1});
				arcs.push_back({2 * v, source, 1});
				arcs.push_back({sink, 2 * v + 1, 1});
			}
			{
				auto edges_it = std::ranges::begin(edges);
				auto const edges_last = std::ranges::end(edges);
				for (; edges_it != edges_last; ++edges_it) {
					auto const &edge = *edges_it;
					atl_assert(graph::source(edge) < n && graph::target(edge) < n);
					arcs.push_back({2 * graph::source(edge) + 1, 2 * graph::target(edge), wide});
				}
			}
			// Check the cached original edges so debug validation does not walk
			// the caller's range again. Dividing split endpoints restores the DAG.
			atl_assert(detail::acyclic(n, arcs | std::views::drop(3 * n) | std::views::transform([](graph::flow_arc<int32> const &edge) {
											  return graph::arc<>{edge.from / 2, edge.to / 2};
										  })));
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

		/** @brief Match the reachability closure and extract its Dilworth certificate. */
		template<edge_list EdgeList>
		[[nodiscard]] constexpr chain_cover minimum_chain_cover_by_closure(std::size_t n, EdgeList const &edges, std::size_t m) {
			// one closure CSR serves the matching and the cover; only the right
			// side's adjacency is derived (a transpose, already in left order)
			auto const [offset, to] = detail::closure_csr(n, edges, m);
			std::vector<uint32> in_offset(n + 1, 0), in_from(to.size());
			for (auto const v : to) ++in_offset[v + 1];
			for (std::size_t v = 0; v < n; ++v) in_offset[v + 1] += in_offset[v];
			{
				std::vector<uint32> cursor(in_offset.begin(), in_offset.end() - 1);
				for (uint32 u = 0; u < n; ++u)
					for (uint32 k = offset[u]; k < offset[u + 1]; ++k) in_from[cursor[to[k]]++] = u;
			}
			auto match = detail::bipartite_matching_csr(n, n, offset, to, in_offset, in_from);
			// the antichain: both split copies outside the cover (König)
			auto const cover = detail::vertex_cover_csr(n, n, offset, to, match);
			chain_cover r{n - match.size, std::move(match.left_pair), std::move(match.right_pair),
						  std::vector<uint8>(n, 0)};
			for (uint32 v = 0; v < n; ++v) r.antichain[v] = !cover.left[v] && !cover.right[v];
			return r;
		}

		/** @brief Choose the dense method using input counts only; m <= none. */
		[[nodiscard]] constexpr bool chain_cover_use_closure(std::size_t n, std::size_t m) {
			// closure edge ids are uint32: at most n (n - 1) / 2 closure edges must fit
			if (n == 0 || uint64(n) * (n - 1) / 2 > none) return false;
			// Measured crossover: closure wins once about two ninths of all vertex
			// pairs are input edges, at every tested size. Its at most n^2 / 2
			// closure edges then stay within a constant factor of the input, and
			// cancellation's flow network needs more memory than the closure.
			// n < 2^17 here and m <= none keep both products within uint64.
			return 9 * uint64(m) >= uint64(n) * n;
		}
	}

	/**
	 * @brief Minimum chain cover and maximum antichain of a DAG's reachability
	 *        poset. Dense inputs use split-graph
	 *        matching on the transitive closure; other inputs cancel a covering
	 *        flow on the original DAG. Both construct owning partition links
	 *        and a maximum antichain. The two certify each other by Dilworth's
	 *        theorem: every antichain is at most every chain cover's size,
	 *        and these are equal. Choices among optimal results are unspecified.
	 * @pre @p edges form a DAG (assert-checked in debug builds).
	 * @tparam EdgeList Const forward edge range.
	 * @param n Number of vertices, less than `none`.
	 * @param edges Stable DAG edges, at most `none`, with endpoints in `[0, n)`.
	 * @return Owning chain links and a maximum-antichain mask of `count` vertices.
	 * @pre On the cancellation branch, n < 2^30-1 and m+3n <= UINT32_MAX/2
	 * (asserted). The closure branch runs only when every possible closure edge id fits uint32.
	 * @complexity Cancellation: O(n^2 sqrt(m+n) + n(m+n)) time, O(n+m) heap
	 * storage, including O(m+n^2) decomposition time. Closure:
	 * O(n + m + (n+m) ceil(n/64) + q sqrt(n)) conservative time,
	 * O(n ceil(n/64) + m + q) heap storage, where q is the closure edge count.
	 * Dispatch uses O(1) time for sized ranges, O(m) otherwise. O(1) call stack.
	 */
	template<edge_list EdgeList>
	[[nodiscard]] constexpr chain_cover minimum_chain_cover(std::size_t n, EdgeList const &edges) {
		auto const m = detail::checked_edge_count(edges, none);
		atl_assert(n < none);
		if (detail::chain_cover_use_closure(n, m)) return detail::minimum_chain_cover_by_closure(n, edges, m);
		return detail::minimum_chain_cover_by_cancellation(n, edges, m);
	}

	/**
	 * @brief Membership of an edge across *all* maximum matchings — what
	 * @ref atl::graph::matching_edge_roles decides per input edge.
	 */
	enum class matching_edge : uint8 {
		forbidden, ///< in no maximum matching
		allowed,   ///< in some maximum matching, but not all
		mandatory, ///< in every maximum matching
	};

	/**
	 * @brief Classify every edge by its role across the maximum matchings —
	 *        the fine (SCC) part of the Dulmage–Mendelsohn decomposition.
	 *
	 * Over the flow-residual digraph of any one maximum matching (unmatched
	 * edges left->right, matched edges right->left, plus source/sink arcs
	 * encoding the free vertices), one rerouting criterion decides
	 * everything: an edge's unit can be moved iff its endpoints share a
	 * strongly connected component. Same SCC = `allowed`; different SCCs =
	 * `mandatory` if matched, `forbidden` if not. Parallel copies classify
	 * themselves (the matched copy's arc and an unmatched copy's arc form a
	 * 2-cycle, so no specific copy is ever mandatory).
	 *
	 * Pay-per-use like the König functions: pass the graph again plus a
	 * **maximum** matching for it.
	 * @pre @p matching is a maximum matching of these edges with pair arrays
	 *      of sizes @p left and @p right (sizes asserted)
	 * @tparam EdgeList Const forward edge range.
	 * @param left Number of left vertices.
	 * @param right Number of right vertices.
	 * @param edges Stable graph edges in output order, including distinct parallel copies.
	 * @param matching A valid maximum matching for this graph (validity documented only).
	 * @return One role per input edge, in input iteration order.
	 * @pre `left + right + 2 < none` and `m + left + right < none` (asserted),
	 * so residual vertices and edges fit CSR ids and size_t on 32-bit targets.
	 * Endpoints and pair-array sizes are asserted; iteration must remain stable.
	 * @complexity O(left + right + m) time and heap storage, O(1) call stack.
	 */
	template<edge_list EdgeList>
	[[nodiscard]] constexpr std::vector<matching_edge> matching_edge_roles(std::size_t left, std::size_t right,
																		   EdgeList const &edges,
																		   bipartite_matching_result const &matching) {
		atl_assert(matching.left_pair.size() == left && matching.right_pair.size() == right);
		auto const m = detail::checked_edge_count(edges, none);
		atl_assert(left < none && right < none && m <= none);
		atl_assert(uint64(left) + right + 2 < none);
		atl_assert(uint64(m) + left + right < none);
		uint32 const s = uint32(left + right), t = s + 1;
		std::vector<arc<>> arcs;
		arcs.reserve(m + left + right);
		std::vector<uint8> matched_copy(left, 0); // one copy per pair plays the matched role
		{
			auto edges_it = std::ranges::begin(edges);
			auto edges_last = std::ranges::end(edges);
			for (; edges_it != edges_last; ++edges_it) {
				auto const &e = *edges_it;
				atl_assert(graph::source(e) < left && graph::target(e) < right);
				uint32 const l = graph::source(e), r = uint32(left) + graph::target(e);
				if (matching.left_pair[l] == graph::target(e) && !matched_copy[l]) {
					matched_copy[l] = 1;
					arcs.push_back({r, l});
				} else {
					arcs.push_back({l, r});
				}
			}
		}
		for (uint32 l = 0; l < left; ++l)
			arcs.push_back(matching.left_pair[l] == none ? arc<>{s, l} : arc<>{l, s});
		for (uint32 r = 0; r < right; ++r)
			arcs.push_back(matching.right_pair[r] == none ? arc<>{uint32(left) + r, t}
														  : arc<>{t, uint32(left) + r});

		auto const components = graph::scc(csr(left + right + 2, arcs));
		std::vector<matching_edge> kind(m);
		std::size_t i = 0;
		{
			auto edges_it = std::ranges::begin(edges);
			auto edges_last = std::ranges::end(edges);
			for (; edges_it != edges_last; ++edges_it) {
				auto const &e = *edges_it;
				uint32 const l = graph::source(e), r = uint32(left) + graph::target(e);
				if (components.same(l, r))
					kind[i] = matching_edge::allowed;
				else if (matching.left_pair[l] == graph::target(e))
					kind[i] = matching_edge::mandatory;
				else
					kind[i] = matching_edge::forbidden;
				++i;
			}
		}
		return kind;
	}
}
