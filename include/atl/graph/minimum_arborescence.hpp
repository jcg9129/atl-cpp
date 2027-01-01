#pragma once
#include <atl/graph/detail/minimum_arborescence.hpp>
#include <concepts>
#include <vector>

namespace atl::graph {
	/**
	 * @brief Minimum directed spanning arborescence rooted at `root`.
	 * @pre `0 <= root < n < 2^31`, fewer than 2^31 edges, endpoints in `[0,n)`.
	 * Weights are finite arithmetic values. Reduced keys, lazy shifts, and requested
	 * sums must be representable. Output must not alias input.
	 * @return Feasibility and opt-in total; infeasible output is empty, total is Sum{}.
	 * Otherwise out[v] is the original incoming edge ID, with none at root.
	 * Self-loops and edges into root are ignored; tied IDs are unspecified.
	 * Clears/refills output retaining capacity; contents unspecified on exception.
	 * @complexity O(n + m log(n + 1)) amortized time, O(m+n) heap memory; iterative.
	 */
	template<typename Sum = void, typename R, typename Out = std::vector<vertex_id>>
		requires std::same_as<Out, std::vector<vertex_id>> && detail::arborescence_input<R, Sum>
	constexpr arborescence_info<Sum> minimum_arborescence(vertex_id n, R const &edges, vertex_id root, Out &out) {
		using Heap = detail::arborescence_pairing_heap<detail::arborescence_key_t<detail::list_weight_t<R>>>;
		return detail::arborescence_tarjan<Sum, R, Heap>(n, edges, root, out);
	}

	/** @brief Owning minimum arborescence; same contracts as the caller-output overload. */
	template<typename Sum = void, typename R>
		requires detail::arborescence_input<R, Sum>
	[[nodiscard]] constexpr minimum_arborescence_result<Sum> minimum_arborescence(vertex_id n, R const &edges, vertex_id root) {
		std::vector<vertex_id> out;
		auto info = atl::graph::minimum_arborescence<Sum>(n, edges, root, out);
		return detail::arborescence_own(std::move(info), std::move(out));
	}
}
