#pragma once
#include <atl/graph/concepts.hpp>
#include <atl/graph/traversal.hpp>
#include <atl/types/alias.hpp>
#include <atl/utils/assert.hpp>
#include <algorithm>
#include <concepts>
#include <cstddef>
#include <functional>
#include <utility>
#include <vector>

namespace atl::graph {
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
		template<bool UsesHeap, scannable_graph Graph, vertex_compare Compare>
		constexpr topological_order_result topological_order_run(Graph const &g, Compare cmp) {
			atl_assert(graph::vertex_count(g) < none);
			auto const n = graph::vertex_count(g);
			std::vector<uint64> degree(n);
			for (vertex_id u = 0; u < n; ++u)
				for (traversal_scan<Graph> scan(g, u); !scan.exhausted(); scan.advance()) {
					auto const v = graph::target(scan.current());
					atl_assert(v < n);
					++degree[v];
				}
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
		return detail::topological_order_run<false>(g, std::less<>{});
	}

	/**
	 * @brief Lexicographically smallest topological order under cmp, using a binary heap.
	 * @param g Directed graph satisfying the same preconditions as the FIFO overload.
	 * @param cmp Strict weak order on vertex ids; equivalent ids have unspecified tie order.
	 * @return A complete order or one directed cycle, as in the FIFO overload.
	 * @complexity O((n + m) log(n + 1)) time, O(n) auxiliary storage; comparison and graph access costs additional.
	 */
	template<detail::scannable_graph Graph, vertex_compare Compare>
	[[nodiscard]] constexpr topological_order_result topological_order(Graph const &g, Compare cmp) {
		return detail::topological_order_run<true>(g, std::move(cmp));
	}
}
