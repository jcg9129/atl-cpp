#pragma once
#include <atl/graph/long_path_decomposition.hpp>
#include <atl/utils/assert.hpp>
#include <concepts>
#include <cstddef>
#include <functional>
#include <span>

namespace atl::experimental {
	namespace detail {
		template<typename Callback, typename T>
		concept depth_dp_vertex_callback = std::invocable<Callback &, graph::vertex_id const &, std::span<T> const &>;

		template<typename Callback, typename T>
		concept depth_dp_merge_callback = std::invocable<Callback &, graph::vertex_id const &, graph::vertex_id const &, std::span<T> const &, std::span<T const>>;
	}

	/**
	 * @brief Experimental allocation-free depth DP over the long-path buffer layout.
	 * @param lpd Completed forest index; callbacks must not modify it or invalidate buffer.
	 * @param buffer Exactly lpd.size() live user states; initial contents need not be identities.
	 * @param init Called once as init(v, a), with a[1..] inherited from the finished long child.
	 *             Writes a[0]; a has height(v) entries indexed by depth below v.
	 * @param merge Called as merge(v, child, a, c) once per short child, in unspecified order.
	 *              c is the child's finished height(child)-entry array, disjoint from a.
	 * @param finish Called once as finish(v, a) after all merges. Save answers here:
	 *               ancestors can overwrite a later. Per-vertex state belongs to the caller.
	 * @pre buffer.size() == lpd.size(). Callbacks obey the inheritance/merge contract.
	 * @complexity O(n) driver work, O(1) auxiliary space, no allocations or recursion.
	 *             Merging each short-child array linearly takes O(n) total element work.
	 * @note Reverse long-first preorder suffices: each child finishes before its parent,
	 *       and a parent's slice contains only its long chain, never a short subtree.
	 *       Experimental pending the dedicated-server depth-DP benchmark.
	 */
	template<typename T, typename Init, typename Merge, typename Finish>
		requires detail::depth_dp_vertex_callback<Init, T> && detail::depth_dp_merge_callback<Merge, T> && detail::depth_dp_vertex_callback<Finish, T>
	constexpr void depth_dp(graph::long_path_decomposition const &lpd, std::span<T> buffer, Init &&init, Merge &&merge, Finish &&finish) {
		atl_assert(buffer.size() == lpd.size());
		auto const &order = lpd.order();
		for (std::size_t i = order.size(); i-- > 0;) {
			graph::vertex_id const v = order[i], long_child = lpd.long_child(v);
			auto const a = buffer.subspan(lpd.slot(v), lpd.height(v));
			std::invoke(init, v, a);
			// Skip the whole long subtree, then jump from one short subtree to the next.
			for (auto at = long_child == graph::none ? lpd.exit_slot(v) : lpd.exit_slot(long_child); at < lpd.exit_slot(v);) {
				graph::vertex_id const child = order[at];
				std::invoke(merge, v, child, a, std::span<T const>(buffer.subspan(at, lpd.height(child))));
				at = lpd.exit_slot(child);
			}
			std::invoke(finish, v, a);
		}
	}
}
