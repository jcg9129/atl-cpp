#pragma once
#include <atl/graph/detail/k_shortest_walks.hpp>

namespace atl::graph {
	/**
	 * @brief Up to k shortest directed walks, with repeated vertices/edges and parallel-edge multiplicity.
	 * @tparam Sum Length type; void uses the input weight type. Conversions must preserve weights.
	 * @pre source,target < n < UINT32_MAX; fewer than UINT32_MAX edges; endpoints in [0,n).
	 * Weights are nonnegative finite arithmetic values. All evaluated sums must fit the internal
	 * key type, including queue candidates and non-improving relaxations; results must fit the length type.
	 * Heap pools have fewer than
	 * UINT32_MAX nodes. Output must not alias input.
	 * @post out holds nondecreasing lengths and walking-order input edge IDs; ties unspecified.
	 * The empty source==target walk has length zero; walks may leave and revisit target.
	 * Clears/refills output retaining capacity; contents unspecified on exception, but reusable.
	 * @note Floating distances and keys use the widened type: float to double, double to long double
	 * when more precise. If a weight is below the widened rounding unit of a distance it is added to,
	 * a positive cycle can have zero computed cost. Arbitrarily many walks can then be reported at a
	 * too-small length while genuinely shorter alternatives are suppressed. Use integral weights
	 * (or scale to integers) when exact enumeration matters; see docs/k-shortest-paths.md.
	 * @note Runtime-only: C++23 std::priority_queue is not constexpr. Allocation failures propagate.
	 * @complexity Expected amortized O(n + m log(m+2) + k log(k+2) + L) time,
	 * expected O(n + m log(m+2) + k + L) storage, where L is the total returned edge count.
	 * Range operations (begin/end/increment/dereference) count as O(1).
	 * Storage excludes capacity already held by a caller-output argument.
	 */
	template<typename Sum = void, typename R>
		requires detail::walk_input<R, Sum>
	void k_shortest_walks(vertex_id n, R const &edges, vertex_id source, vertex_id target, std::size_t k,
						  k_shortest_walks_result<detail::walk_length_t<Sum, R>> &out) {
		detail::enumerate_walks<true, Sum>(n, edges, source, target, k, out.lengths, out.offsets, out.edge_ids);
	}

	/** @brief Owning walks; same contracts as the caller-output overload. */
	template<typename Sum = void, typename R>
		requires detail::walk_input<R, Sum>
	[[nodiscard]] auto k_shortest_walks(vertex_id n, R const &edges, vertex_id source, vertex_id target, std::size_t k) {
		k_shortest_walks_result<detail::walk_length_t<Sum, R>> out;
		atl::graph::k_shortest_walks<Sum>(n, edges, source, target, k, out);
		return out;
	}

	/** @brief Lengths only, without reconstruction history. Same contracts as the walks overload,
	 * excluding the L terms in time/storage. Clears/refills out retaining capacity. */
	template<typename Sum = void, typename R>
		requires detail::walk_input<R, Sum>
	void k_shortest_walks(vertex_id n, R const &edges, vertex_id source, vertex_id target, std::size_t k,
						  std::vector<detail::walk_length_t<Sum, R>> &out) {
		std::vector<std::size_t> offsets;
		std::vector<vertex_id> ids;
		detail::enumerate_walks<false, Sum>(n, edges, source, target, k, out, offsets, ids);
	}

	/** @brief Select the owning lengths-only overload. */
	struct lengths_only_t {
		explicit lengths_only_t() = default;
	};

	/** @brief Request lengths without storing walk reconstruction history. */
	inline constexpr lengths_only_t lengths_only{};

	/** @brief Owning lengths only; same contracts as the caller-output lengths overload. */
	template<typename Sum = void, typename R>
		requires detail::walk_input<R, Sum>
	[[nodiscard]] auto k_shortest_walks(vertex_id n, R const &edges, vertex_id source, vertex_id target, std::size_t k, lengths_only_t) {
		std::vector<detail::walk_length_t<Sum, R>> out;
		atl::graph::k_shortest_walks<Sum>(n, edges, source, target, k, out);
		return out;
	}
}
