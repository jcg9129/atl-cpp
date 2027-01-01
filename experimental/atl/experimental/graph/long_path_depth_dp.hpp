#pragma once
#include <atl/config.hpp>
#include <atl/graph/long_path_decomposition.hpp>
#include <atl/utils/assert.hpp>
#include <concepts>
#include <cstddef>
#include <functional>
#include <span>

namespace atl::experimental {
	namespace detail {
		template<typename Callback, typename T>
		concept depth_dp_init_callback = std::invocable<Callback &, graph::vertex_id const &, graph::vertex_id const &, std::span<T> const &>;

		template<typename Callback, typename T>
		concept depth_dp_vertex_callback = std::invocable<Callback &, graph::vertex_id const &, std::span<T> const &>;

		template<typename Callback, typename T>
		concept depth_dp_merge_callback = std::invocable<Callback &, graph::vertex_id const &, graph::vertex_id const &, std::span<T> const &, std::span<T const>>;
	}

	/**
	 * @brief Experimental allocation-free depth DP over the long-path buffer layout.
	 * @param lpd Completed forest index; callbacks must not modify it or invalidate buffer.
	 * @param buffer Exactly lpd.size() live user states; initial contents need not be identities.
	 * @param init Called once as init(v, long_child, a); long_child is graph::none at a leaf.
	 *             a[1..] is inherited from the finished long child.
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
	// Keep caller-owned scalar state visible to the optimiser across all three callbacks.
	template<typename T, typename Init, typename Merge, typename Finish>
		requires detail::depth_dp_init_callback<Init, T> && detail::depth_dp_merge_callback<Merge, T> && detail::depth_dp_vertex_callback<Finish, T>
	ATL_ALWAYS_INLINE constexpr void depth_dp(graph::long_path_decomposition const &lpd, std::span<T> buffer, Init &&init, Merge &&merge, Finish &&finish) {
		atl_assert(buffer.size() == lpd.size());
		auto const *order = lpd.order().data();
		for (std::size_t i = lpd.size(); i-- > 0;) {
			graph::vertex_id const v = order[i], long_child = lpd.long_child(v);
			// The reverse-preorder position is already slot(v).
			auto const a = std::span<T>(buffer.data() + i, lpd.height(v));
			auto const end = lpd.exit_slot(v);
			auto at = long_child == graph::none ? end : lpd.exit_slot(long_child);
			// Expose the common init/finish-only case without a merge-loop join.
			if (at == end) {
				std::invoke(init, v, long_child, a);
				std::invoke(finish, v, a);
				continue;
			}
			std::invoke(init, v, long_child, a);
			// Skip the whole long subtree, then jump from one short subtree to the next.
			for (; at < end;) {
				graph::vertex_id const child = order[at];
				std::invoke(merge, v, child, a, std::span<T const>(buffer.data() + at, lpd.height(child)));
				at = lpd.exit_slot(child);
			}
			std::invoke(finish, v, a);
		}
	}
}
