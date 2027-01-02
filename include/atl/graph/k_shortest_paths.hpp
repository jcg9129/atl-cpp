#pragma once
#include <atl/graph/detail/k_shortest_paths.hpp>

namespace atl::graph {
	/**
	 * @brief Up to k shortest simple directed paths, with distinct input edge sequences.
	 * @tparam Sum Length type; void uses the input weight type. Conversions must preserve weights.
	 * @pre source,target < n < UINT32_MAX; fewer than UINT32_MAX edges; endpoints in [0,n).
	 * Weights are nonnegative finite arithmetic values (asserted). Every evaluated sum,
	 * including non-improving relaxations and heuristic keys, must fit the internal key
	 * type; returned lengths must fit the length type. Overflow is the caller's responsibility.
	 * Output must not alias input.
	 * @post Nondecreasing lengths and walking-order input edge IDs; ties unspecified.
	 * Paths never repeat vertices. Parallel edges distinguish paths. source==target gives
	 * just the empty path for k>0. k==0 clears output without allocating staging storage.
	 * Clears/refills output retaining capacity; contents unspecified on exception, but reusable.
	 * @note Floating keys use detail::floating_key_t (float to double; double to long double
	 * when more precise). Rounding can misorder mathematically near-equal paths; use integral
	 * weights for exact enumeration. See docs/k-shortest-paths.md for numeric limits.
	 * @note Runtime-only: the prefix trie uses C++23 std::map. Allocation failures propagate.
	 * No lengths-only overload: Yen needs reconstructed paths for deviations.
	 * @complexity O(n+m + k n (m+n log(n+2))) amortized worst-case time;
	 * O(n+m+k n²) storage, including candidate paths and their prefix trie.
	 * Range operations count as O(1); retained caller capacity is excluded.
	 */
	template<typename Sum = void, typename R>
		requires detail::walk_input<R, Sum>
	void k_shortest_paths(vertex_id n, R const &edges, vertex_id source, vertex_id target, std::size_t k,
						  k_shortest_result<detail::walk_length_t<Sum, R>> &out) {
		atl::graph::detail::enumerate_paths<true, true, Sum>(n, edges, source, target, k, out);
	}

	/** @brief Owning simple paths; same contracts as the caller-output overload. */
	template<typename Sum = void, typename R>
		requires detail::walk_input<R, Sum>
	[[nodiscard]] auto k_shortest_paths(vertex_id n, R const &edges, vertex_id source, vertex_id target, std::size_t k) {
		k_shortest_result<detail::walk_length_t<Sum, R>> out;
		atl::graph::k_shortest_paths<Sum>(n, edges, source, target, k, out);
		return out;
	}
}
