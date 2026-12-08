#pragma once
#include <atl/graph/concepts.hpp>
#include <atl/graph/traversal.hpp>
#include <atl/types/alias.hpp>
#include <atl/utils/assert.hpp>
#include <atl/utils/prefetch.hpp>
#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <functional>
#include <limits>
#include <numeric>
#include <optional>
#include <ranges>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace atl::graph {
	namespace detail {
		/**
		 * @brief The adjacency element a list edge naturally compresses to: its
		 *        target alone when unweighted, `edge<W>` when weighted. (A
		 *        partial specialization, not conditional_t — the weighted
		 *        branch must not be instantiated for weightless arcs.)
		 */
		template<list_edge A>
		struct adjacent_of {
			using type = vertex_id;
		};

		template<weighted_list_edge A>
		struct adjacent_of<A> {
			using type = edge<edge_weight_t<A>>;
		};

		template<typename A>
		using adjacent_of_t = typename adjacent_of<A>::type;

		template<typename R>
		using list_reference_t = std::add_lvalue_reference_t<std::add_const_t<
			std::remove_reference_t<std::ranges::range_reference_t<R const>>>>;

		/**
		 * @brief Whether adjacency element @p Edge can be built from list edge
		 *        @p A: an integral @p Edge from the target alone, a weighted
		 *        @p Edge as `Edge{target, weight}` (so @p A must be weighted),
		 *        any other @p Edge as `Edge{target}`.
		 */
		template<typename Edge, typename A>
		concept adjacent_buildable =
			adjacency_edge<Edge> && std::default_initializable<Edge> && std::movable<Edge> && list_edge<A>
			&& (std::integral<Edge>
				|| (weighted_adjacency_edge<Edge>
						? requires(A const &a, vertex_id v) { Edge{v, graph::weight(a)}; }
						: requires(vertex_id v) { Edge{v}; }));

		/**
		 * @brief The adjacency element @p Edge pointing at @p to and carrying
		 *        list edge @p a's weight when @p Edge is weighted (see
		 *        `adjacent_buildable`). Undirected builds pass the source
		 *        here for the reverse direction, so no reversed copy of @p a is
		 *        ever made.
		 */
		template<typename Edge, list_edge A>
			requires adjacent_buildable<Edge, A>
		[[nodiscard]] constexpr Edge adjacent_from(A const &a, vertex_id to) {
			if constexpr (std::integral<Edge>) {
				atl_assert(uint64(to) <= uint64((std::numeric_limits<Edge>::max)()));
				return Edge(to);
			} else if constexpr (weighted_adjacency_edge<Edge>)
				return Edge{to, graph::weight(a)};
			else
				return Edge{to};
		}

		template<typename Edge, list_edge A>
			requires adjacent_buildable<Edge, A>
		[[nodiscard]] constexpr Edge adjacent_from(A const &a) {
			return detail::adjacent_from<Edge>(a, graph::target(a));
		}
	}

	/**
	 * @brief Compressed sparse row adjacency: all edges in one flat array,
	 *        per-vertex slices via an offset table. The cache-friendly static
	 *        representation — build once from an edge list, traverse fast.
	 *
	 * Models @ref atl::graph::adjacency_graph. Edges of a vertex keep the input's relative
	 * order (the counting sort is stable); self-loops and parallel edges are retained.
	 * @pre `n <= none`, `n + 1` fits `size_t`, and stored edges fit `uint32`.
	 * Every endpoint is below `n` (asserted). The projection must preserve valid targets.
	 * Allocation failure propagates the standard container exception.
	 * @complexity O(n + m) time and storage for construction; `out_edges` is a contiguous span.
	 *
	 * @tparam Edge The stored adjacency element (`vertex_id`, `edge<W>`, or any
	 *           @ref atl::graph::adjacency_edge).
	 */
	template<adjacency_edge Edge>
	class csr {
		/** @brief `n + 1` entries; the edges of `u` live in `[offset_[u], offset_[u + 1])`. */
		std::vector<uint32> offset_;
		std::vector<Edge> edges_;

		/**
		 * @brief Counting-sort build shared by every constructor: one stored
		 *        edge per element (two when @p HasBothDirections), projected
		 *        through `proj(element, head)`, in stable input order per source.
		 * @pre `n <= 2^32 - 1` and the stored edge count fits `uint32` (both asserted).
		 */
		template<bool HasBothDirections, edge_list R, typename Proj>
			requires std::convertible_to<
				std::invoke_result_t<Proj const &, detail::list_reference_t<R>, vertex_id>, Edge>
		constexpr void build(std::size_t n, R const &arcs, Proj const &proj) {
			atl_assert(n <= (std::numeric_limits<vertex_id>::max)() && n < (std::numeric_limits<std::size_t>::max)());
			offset_.assign(n + 1, 0);
			[[maybe_unused]] std::size_t stored = 0;
			for (auto const &a : arcs) {
				atl_assert(graph::source(a) < n && graph::target(a) < n);
				atl_assert(stored <= (std::numeric_limits<uint32>::max)() - (HasBothDirections ? 2U : 1U));
				++offset_[graph::source(a) + 1];
				if constexpr (HasBothDirections) ++offset_[graph::target(a) + 1];
				stored += HasBothDirections ? 2 : 1;
			}
			atl_assert(stored <= (std::numeric_limits<uint32>::max)());
			std::partial_sum(offset_.begin(), offset_.end(), offset_.begin());
			edges_.resize(offset_.back());
			// offset_[u] doubles as u's write cursor, ending at u's slice end =
			// the start of u + 1; one shift right restores the starts (cheaper
			// than a separate cursor copy, measured in benchmarks/graph/csr.cpp)
			auto scatter = [&] {
				for (auto const &a : arcs) {
					vertex_id const s = graph::source(a), t = graph::target(a);
					edges_[offset_[s]++] = std::invoke(proj, a, t);
					if constexpr (HasBothDirections) edges_[offset_[t]++] = std::invoke(proj, a, s);
				}
			};
			if constexpr (HasBothDirections && weighted_adjacency_edge<Edge> && std::is_trivially_copyable_v<Edge> && sizeof(Edge) == sizeof(edge<int64>)
						  && std::ranges::contiguous_range<R const> && std::ranges::sized_range<R const>
						  && !atl::detail::uses_prefetch_fallback) {
				constexpr std::size_t batch = 128;
				if consteval {
					scatter();
				} else {
					if (stored < batch) {
						scatter();
					} else {
						// Reserve destinations in input order, then give their cache lines
						// time to arrive before storing the larger weighted records.
						std::array<uint32, batch * 2> slots;
						auto const first = std::ranges::data(arcs);
						auto const count = std::ranges::size(arcs);
						auto *const data = edges_.data();
						auto *const cursor = offset_.data();
						for (std::size_t base = 0; base < count;) {
							auto const size = (std::ranges::min)(batch, std::size_t(count - base));
							for (std::size_t k = 0; k < size; ++k) {
								auto const &a = first[base + k];
								auto const slot = cursor[graph::source(a)]++;
								slots[k * 2] = slot;
								atl::prefetch<true>(&data[slot]);
								auto const reverse = cursor[graph::target(a)]++;
								slots[k * 2 + 1] = reverse;
								atl::prefetch<true>(&data[reverse]);
							}
							for (std::size_t k = 0; k < size; ++k) {
								auto const &a = first[base + k];
								Edge first_edge = std::invoke(proj, a, graph::target(a));
								Edge second_edge = std::invoke(proj, a, graph::source(a));
								data[slots[k * 2]] = std::move(first_edge);
								data[slots[k * 2 + 1]] = std::move(second_edge);
							}
							base += size;
						}
					}
				}
			} else {
				scatter();
			}
			std::ranges::copy_backward(offset_.begin(), offset_.end() - 1, offset_.end());
			offset_[0] = 0;
		}

		// user-provided, not defaulted: MSVC rejects constant evaluation of a
		// defaulted private constructor (C2248)
		constexpr csr(std::vector<uint32> offsets, std::vector<Edge> edges) noexcept
			: offset_(std::move(offsets)), edges_(std::move(edges)) {}

	public:
		/** @brief Stored adjacency element type. */
		using value_type = Edge;

		/**
		 * @brief Directed graph from an edge list: each element contributes one edge
		 * `source -> target`.
		 * @param n Vertex count. @param arcs Multipass list of valid endpoints.
		 * @complexity O(n + m)
		 */
		template<edge_list R>
			requires detail::adjacent_buildable<Edge, std::ranges::range_value_t<R>>
				  && detail::adjacent_buildable<Edge, std::remove_cvref_t<detail::list_reference_t<R>>>
		constexpr csr(std::size_t n, R const &arcs) {
			build<false>(n, arcs, []<list_edge A>(A const &a, vertex_id to)
							 requires detail::adjacent_buildable<Edge, A>
						 { return detail::adjacent_from<Edge>(a, to); });
		}

		/**
		 * @brief As above with an explicit projection `proj(list_edge) -> Edge` — for
		 * stored elements richer than target + weight.
		 * @param n Vertex count. @param arcs Multipass list of valid endpoints.
		 * @param proj Const-invocable mapping to a valid stored adjacency element.
		 * @complexity O(n + m) plus projection costs.
		 */
		template<edge_list R, typename Proj>
			requires std::default_initializable<Edge> && std::movable<Edge>
				  && std::convertible_to<std::invoke_result_t<Proj const &, detail::list_reference_t<R>>, Edge>
		constexpr csr(std::size_t n, R const &arcs, Proj proj) {
			build<false>(n, arcs, [&proj]<list_edge A>(A const &a, vertex_id)
							 requires std::is_invocable_r_v<Edge, Proj const &, A const &>
						 { return std::invoke(std::as_const(proj), a); });
		}

		/**
		 * @brief Undirected graph: every element contributes both directions, the
		 * reverse one built from `source(a)` and `weight(a)` (so any
		 * @ref atl::graph::list_edge works, `graph_traits`-adapted ones included).
		 * @complexity O(n + m)
		 */
		template<edge_list R>
			requires detail::adjacent_buildable<Edge, std::ranges::range_value_t<R>>
				  && detail::adjacent_buildable<Edge, std::remove_cvref_t<detail::list_reference_t<R>>>
		[[nodiscard]] static constexpr csr undirected(std::size_t n, R const &arcs) {
			// starts from adopt's prvalue: MSVC rejects constant evaluation of a
			// private constructor initializing a named local here (C2248)
			csr g = adopt({0}, {});
			g.build<true>(n, arcs, []<list_edge A>(A const &a, vertex_id to)
							  requires detail::adjacent_buildable<Edge, A>
						  { return detail::adjacent_from<Edge>(a, to); });
			return g;
		}

		/**
		 * @brief Take ownership of an already built row table and edge array, for
		 *        callers that know every vertex's degree in advance and can place
		 *        edges directly: no edge list, no counting sort, no copy.
		 *
		 * @param offsets `n + 1` entries; the edges of `u` are `edges[offsets[u] .. offsets[u + 1])`.
		 * @param edges   All adjacency elements, grouped by source vertex.
		 * @pre `offsets` is non-empty, starts at 0, is non-decreasing and ends at
		 *      `edges.size()`; every edge targets a vertex below `n` (all asserted,
		 *      the O(n + m) scans only under `ATL_ASSERT`); the vertex count must fit `vertex_id`.
		 * @complexity O(1), O(n + m) under `ATL_ASSERT`
		 */
		[[nodiscard]] static constexpr csr adopt(std::vector<uint32> offsets, std::vector<Edge> edges) {
			atl_assert(!offsets.empty() && offsets.size() - 1 <= none);
			atl_assert(!offsets.empty() && offsets.front() == 0 && offsets.back() == edges.size());
			atl_assert(std::ranges::is_sorted(offsets));
			atl_assert(std::ranges::all_of(
				edges, [n = offsets.size() - 1](Edge const &e) { return std::size_t(graph::target(e)) < n; }));
			return csr(std::move(offsets), std::move(edges));
		}

		/** @brief Number of row slices. @complexity O(1) */
		[[nodiscard]] constexpr std::size_t vertex_count() const noexcept { return offset_.size() - 1; }

		/** @brief Number of stored directed adjacency elements. @complexity O(1) */
		[[nodiscard]] constexpr std::size_t edge_count() const noexcept { return edges_.size(); }

		/** @brief Stable input-order row. @pre `u < vertex_count()` (asserted).
		 * @return A span invalidated by destruction or assignment of its storage owner. @complexity O(1)
		 */
		[[nodiscard]] constexpr std::span<Edge const> out_edges(vertex_id u) const {
			atl_assert(u < vertex_count());
			return std::span<Edge const>(edges_).subspan(offset_[u], offset_[u + 1] - offset_[u]);
		}

		/** @brief Number of elements in row @p u. @pre `u < vertex_count()` (asserted). @complexity O(1) */
		[[nodiscard]] constexpr std::size_t out_degree(vertex_id u) const {
			atl_assert(u < vertex_count());
			return offset_[u + 1] - offset_[u];
		}
	};

	/** @brief Deduce the adjacency element from an edge list: `csr rows(n, arcs)`. */
	template<edge_list R>
	csr(std::size_t, R &&) -> csr<detail::adjacent_of_t<std::ranges::range_value_t<R>>>;

	/** @brief Deduced undirected build: `undirected_csr(n, arcs)`. */
	template<edge_list R>
		requires detail::adjacent_buildable<detail::adjacent_of_t<std::ranges::range_value_t<R>>, std::ranges::range_value_t<R>>
			  && detail::adjacent_buildable<detail::adjacent_of_t<std::ranges::range_value_t<R>>,
											std::remove_cvref_t<detail::list_reference_t<R>>>
	[[nodiscard]] constexpr auto undirected_csr(std::size_t n, R const &arcs) {
		return csr<detail::adjacent_of_t<std::ranges::range_value_t<R>>>::undirected(n, arcs);
	}

	namespace detail {
		template<adjacency_edge Edge>
		struct reversed_element {
			using type = vertex_id;
		};

		template<weighted_adjacency_edge Edge>
		struct reversed_element<Edge> {
			using type = edge<edge_weight_t<Edge>>;
		};
	}

	/**
	 * @brief Reverse every arc, preserving weights, parallel arcs and self-loops.
	 * Rows contain original sources in ascending vertex order; arcs from the
	 * same original source retain their original row order.
	 * @pre The shared scannable-graph lifetime/order contract holds. Vertex count
	 * is at most `none`, `n + 1` fits `size_t`, total arcs fit `uint32`, and
	 * every target is below n (asserted, as in csr construction).
	 * @return A `csr<vertex_id>`, or `csr<edge<W>>` for weighted adjacency.
	 * Weights must be copy-constructible; default construction and assignment are not required.
	 * @complexity O(n + m) time and storage, plus graph access and weight-copy costs.
	 */
	template<detail::scannable_graph Graph>
		requires(!weighted_adjacency_edge<edge_t<Graph>> || std::copy_constructible<edge_weight_t<edge_t<Graph>>>)
	[[nodiscard]] constexpr auto reversed_csr(Graph const &g) {
		using Edge = typename detail::reversed_element<edge_t<Graph>>::type;
		auto const n = graph::vertex_count(g);
		atl_assert(n <= none && n < (std::numeric_limits<std::size_t>::max)());
		std::vector<uint32> offsets(n + 1);
		std::size_t stored = 0;
		for (vertex_id u = 0; u < n; ++u)
			for (detail::edge_scan<Graph, true> scan(g, u); !scan.exhausted(); scan.advance()) {
				auto const v = graph::target(scan.current());
				atl_assert(v < n && stored < none);
				++stored;
				++offsets[v + 1];
			}
		std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
		std::vector<Edge> edges;
		if constexpr (std::default_initializable<Edge> && std::is_move_assignable_v<Edge>) {
			edges.resize(stored);
			for (vertex_id u = 0; u < n; ++u)
				for (detail::edge_scan<Graph, true> scan(g, u); !scan.exhausted(); scan.advance()) {
					auto const &e = scan.current();
					auto &slot = edges[offsets[graph::target(e)]++];
					if constexpr (weighted_adjacency_edge<Edge>)
						slot = Edge{u, graph::weight(e)};
					else
						slot = u;
				}
		} else {
			// Scannable weighted graphs need not have default-constructible or
			// assignable weights. Stage only those types in disengaged slots.
			std::vector<std::optional<Edge>> slots(stored);
			for (vertex_id u = 0; u < n; ++u)
				for (detail::edge_scan<Graph, true> scan(g, u); !scan.exhausted(); scan.advance()) {
					auto const &e = scan.current();
					slots[offsets[graph::target(e)]++].emplace(u, graph::weight(e));
				}
			edges.reserve(stored);
			for (auto &slot : slots) edges.push_back(std::move(*slot));
		}
		std::ranges::copy_backward(offsets.begin(), offsets.end() - 1, offsets.end());
		offsets[0] = 0;
		return csr<Edge>::adopt(std::move(offsets), std::move(edges));
	}

}
