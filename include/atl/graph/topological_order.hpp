#pragma once
#include <atl/graph/concepts.hpp>
#include <atl/graph/traversal.hpp>
#include <atl/types/alias.hpp>
#include <atl/utils/assert.hpp>
#include <atl/utils/prefetch.hpp>
#include <algorithm>
#include <concepts>
#include <cstddef>
#include <functional>
#include <limits>
#include <utility>
#include <vector>

namespace atl::graph {
	template<adjacency_edge Edge>
	class csr;

	/** @brief Either a complete DAG order or one directed cycle. */
	struct topological_order_result {
		std::vector<vertex_id> order; ///< All vertices for a DAG; empty on a cycle.
		std::vector<vertex_id> cycle; ///< Distinct vertices with a closing arc to the first; a self-loop is `{v}`.

		/** @brief Whether the graph is a DAG, including the empty graph. */
		[[nodiscard]] constexpr explicit operator bool() const noexcept { return cycle.empty(); }
	};

	/** @brief A strict weak order on vertex ids (its semantic laws are unchecked). */
	template<typename Compare>
	concept vertex_compare = std::strict_weak_order<Compare &, vertex_id, vertex_id>;

	namespace detail {
		/** @brief Whether the total arc count bounds every in-degree to 32 bits. */
		template<scannable_graph Graph>
		constexpr bool topological_order_small_degrees(Graph const &g) {
			auto constexpr limit = (std::numeric_limits<uint32>::max)();
			uint64 m = 0;
			for (vertex_id u = 0; u < graph::vertex_count(g); ++u) {
				auto const count = uint64(std::ranges::distance(graph::out_edges(g, u)));
				if (count > limit - m) return false;
				m += count;
			}
			return true;
		}

		/** @brief CSR supplies its exact arc count without inspecting rows. */
		template<adjacency_edge Edge>
		constexpr bool topological_order_small_degrees(csr<Edge> const &g) {
			return g.edge_count() <= (std::numeric_limits<uint32>::max)();
		}

		/** @brief Count arbitrary adjacency rows without assuming shared storage. */
		template<scannable_graph Graph, typename Degree>
		constexpr void topological_order_count_degrees(Graph const &g, std::vector<Degree> &degree) {
			for (vertex_id u = 0; u < graph::vertex_count(g); ++u)
				for (traversal_scan<Graph> scan(g, u); !scan.exhausted(); scan.advance()) {
					auto const v = graph::target(scan.current());
					atl_assert(v < degree.size());
					++degree[v];
				}
		}

		/** @brief Scan CSR's single edge allocation without per-row loop boundaries. */
		template<adjacency_edge Edge, typename Degree>
		constexpr void topological_order_count_degrees(csr<Edge> const &g, std::vector<Degree> &degree) {
			if (g.edge_count() == 0) return;
			auto const *edges = g.out_edges(0).data();
			for (std::size_t i = 0; i < g.edge_count(); ++i) {
				auto const v = graph::target(edges[i]);
				atl_assert(v < degree.size());
				++degree[v];
			}
		}

		/** @brief Kahn traversal with a degree buffer selected from the arc count. */
		template<bool UsesHeap, scannable_graph Graph, vertex_compare Compare, typename Degree>
		constexpr topological_order_result topological_order_run(Graph const &g, Compare cmp, std::vector<Degree> degree) {
			atl_assert(graph::vertex_count(g) < none);
			auto const n = graph::vertex_count(g);
			topological_order_count_degrees(g, degree);
			topological_order_result result;
			result.order.resize(n);
			auto *const order = result.order.data();
			std::size_t head = 0, tail = 0, ready = 0;
			// Completed output grows from the front; the heap grows from the back.
			// Each vertex becomes ready once, so these regions never overlap.
			auto const heap_begin = result.order.rbegin();
			// Standard heap algorithms expose the greatest element under their
			// comparator; reverse the arguments to expose the user's smallest.
			auto heap_cmp = [&cmp](vertex_id a, vertex_id b) { return std::invoke(cmp, b, a); };
			auto enqueue = [&](vertex_id v) {
				if constexpr (UsesHeap) {
					order[n - 1 - ready++] = v;
					std::ranges::push_heap(heap_begin, heap_begin + std::ptrdiff_t(ready), heap_cmp);
				} else
					order[tail++] = v;
			};
			if constexpr (UsesHeap) {
				for (vertex_id v = 0; v < n; ++v)
					if (degree[v] == 0) order[n - 1 - ready++] = v;
				std::ranges::make_heap(heap_begin, heap_begin + std::ptrdiff_t(ready), heap_cmp);
			} else {
				for (vertex_id v = 0; v < n; ++v)
					if (degree[v] == 0) enqueue(v);
			}

			for (;;) {
				vertex_id u;
				if constexpr (UsesHeap) {
					if (ready == 0) break;
					std::ranges::pop_heap(heap_begin, heap_begin + std::ptrdiff_t(ready), heap_cmp);
					u = order[n - ready];
					--ready;
					order[tail++] = u;
				} else {
					if (head == tail) break;
					u = order[head++];
				}
				for (traversal_scan<Graph> scan(g, u); !scan.exhausted(); scan.advance()) {
					auto const v = graph::target(scan.current());
					if (--degree[v] == 0) enqueue(v);
				}
			}
			if (tail == n) return result;
			result.order.clear();
			// Every remaining vertex has a remaining predecessor. Choose one per
			// vertex, then follow this functional graph until a vertex repeats.
			std::vector<vertex_id> predecessor(n, none);
			vertex_id start = none;
			for (vertex_id u = 0; u < n; ++u)
				if (degree[u] != 0) {
					start = u;
					for (traversal_scan<Graph> scan(g, u); !scan.exhausted(); scan.advance()) {
						auto const v = graph::target(scan.current());
						if (degree[v] != 0) predecessor[v] = u;
					}
				}
			// Residual degrees are positive; zero now marks a visited predecessor.
			while (degree[start] != 0) {
				degree[start] = 0;
				start = predecessor[start];
			}
			auto v = start;
			do {
				result.cycle.push_back(v);
				v = predecessor[v];
			} while (v != start);
			std::ranges::reverse(result.cycle);
			return result;
		}

		/** @brief Dispatch once, keeping the counter width out of the hot loops. */
		template<bool UsesHeap, scannable_graph Graph, vertex_compare Compare>
		constexpr topological_order_result topological_order_dispatch(Graph const &g, Compare cmp) {
			atl_assert(graph::vertex_count(g) < none);
			if (topological_order_small_degrees(g))
				return topological_order_run<UsesHeap>(g, std::move(cmp), std::vector<uint32>(graph::vertex_count(g)));
			return topological_order_run<UsesHeap>(g, std::move(cmp), std::vector<uint64>(graph::vertex_count(g)));
		}
	}

	/**
	 * @brief Kahn's algorithm with a FIFO ready queue and no recursion or binary heap.
	 * @pre As for scc: `vertex_count(g) < none`, valid targets (asserted),
	 * index-resumed rows have at most `none` arcs (asserted); stable adjacency
	 * order and reference-row lifetimes throughout the call (documented only).
	 * @return A complete order or one directed cycle among unremoved vertices.
	 * @complexity O(n + m) time, O(n) auxiliary storage; graph access costs additional.
	 */
	template<detail::scannable_graph Graph>
	[[nodiscard]] constexpr topological_order_result topological_order(Graph const &g) {
		return detail::topological_order_dispatch<false>(g, std::less<>{});
	}

	/**
	 * @brief Lexicographically smallest topological order under cmp, using a binary heap.
	 * Defaults to ascending vertex ids with `std::less<>`.
	 * @param g Directed graph satisfying the same preconditions as the FIFO overload.
	 * @param cmp Strict weak order on vertex ids; equivalent ids have unspecified tie order.
	 * @return A complete order or one directed cycle, as in the FIFO overload.
	 * @complexity O((n + m) log(n + 1)) time, O(n) auxiliary storage; comparison and graph access costs additional.
	 */
	template<detail::scannable_graph Graph, vertex_compare Compare = std::less<>>
	[[nodiscard]] constexpr topological_order_result lexicographic_topological_order(Graph const &g, Compare cmp = {}) {
		return detail::topological_order_dispatch<true>(g, std::move(cmp));
	}
}
