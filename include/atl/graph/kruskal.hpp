#pragma once
#include <atl/graph/detail/kruskal.hpp>

namespace atl::graph {
	namespace detail {
		template<typename Sum = void, typename R, typename Compare = std::less<>, typename Sorter = detail::forest_builtin_sort>
			requires detail::forest_input<R, Sum, Compare>
		constexpr forest_info<Sum> kruskal_impl(vertex_id n, R const &edges, std::vector<vertex_id> &out, Compare const &comp, Sorter &&sorter = {}) {
			out.clear();
			auto info = detail::make_forest_info<Sum>(n);
			auto const scan = [&](auto &ids, auto const &at, bool indirect) {
				if (ids.empty() || n <= 1) return;
				auto *selected = ids.data();
				std::size_t accepted = 0;
				auto const *order = ids.data();
				auto const count = ids.size();
				detail::with_forest_dsu(n, [&](auto &sets) {
					auto run = [&]<bool Prefetch>() {
						auto scan_info = std::move(info);
						auto remaining = n;
						for (auto current = order; current != order + count; ++current) {
							if constexpr (Prefetch && std::integral<detail::list_weight_t<R>> && !std::same_as<detail::list_weight_t<R>, bool> && (std::same_as<Compare, std::less<>> || std::same_as<Compare, std::greater<>> || std::same_as<Compare, std::ranges::less>)) {
#if defined(__GNUC__) || defined(__clang__)
								if (!std::is_constant_evaluated()) {
									if (order + count - current > 16) {
										auto const &future = at(current[16]);
										sets.prefetch(graph::source(future));
										sets.prefetch(graph::target(future));
									}
								}
#endif
							}
							auto const &e = at(*current);
							if (sets.unite(graph::source(e), graph::target(e))) {
								selected[accepted++] = *current;
								detail::forest_add(scan_info, graph::weight(e));
								if (--remaining <= 1) break;
							}
						}
						scan_info.components = remaining;
						info = std::move(scan_info);
					};
					if (indirect && count > 16)
						run.template operator()<true>();
					else
						run.template operator()<false>();
				});
				out.assign(selected, selected + accepted);
			};
			detail::forest_sorted(n, edges, comp, scan, sorter);
			return info;
		}

	}

	/**
	 * @brief Minimum (or comparator-ordered maximum) spanning forest of an undirected edge list.
	 * @pre All endpoints are in `[0,n)`, edge count is at most `none`, and requested sums do not overflow.
	 * Output must not alias input. Clears/refills output, retaining its capacity.
	 * @return Components and optional total initialized with Sum{}. IDs follow weight order, then increasing input ID.
	 * @complexity O(m log m + n + m alpha(n)), or O(sizeof(W) m + n + m alpha(n)) for integral radix keys; O(m+n) memory; radix scratch is released before DSU construction.
	 */
	template<typename Sum = void, typename R, typename Compare = std::less<>, typename Out = std::vector<vertex_id>>
		requires std::same_as<Out, std::vector<vertex_id>> && detail::forest_input<R, Sum, Compare>
	constexpr forest_info<Sum> kruskal(vertex_id n, R const &edges, Out &out, Compare comp = {}) {
		return detail::kruskal_impl<Sum>(n, edges, out, comp);
	}

	/** @brief Owning Kruskal result; same contracts and complexity as the caller-output overload. */
	template<typename Sum = void, typename R, typename Compare = std::less<>>
		requires detail::forest_input<R, Sum, Compare>
	constexpr kruskal_result<Sum> kruskal(vertex_id n, R const &edges, Compare comp = {}) {
		std::vector<vertex_id> out;
		auto info = detail::kruskal_impl<Sum>(n, edges, out, comp);
		if constexpr (std::same_as<Sum, void>)
			return {info.components, std::move(out)};
		else
			return {info.components, std::move(info.total), std::move(out)};
	}

	/** @brief Caller-supplied sorting; sorter receives the identity ID span, ranges::less, and a weight projection once, unless empty or n<=1.
	 * @pre Sorter leaves a permutation sorted non-decreasingly by weight under ranges::less; checked by atl_assert.
	 * @complexity Sorter cost plus O(m+n+m alpha(n)) time and O(m+n) library memory, excluding sorter scratch.
	 */
	template<typename Sum = void, typename R, typename Sorter>
		requires detail::forest_sorter_input<R, Sum, Sorter>
	constexpr forest_info<Sum> kruskal(vertex_id n, R const &edges, std::vector<vertex_id> &out, Sorter &&sorter) {
		return detail::kruskal_impl<Sum>(n, edges, out, std::ranges::less{}, sorter);
	}

	/** @brief Owning Kruskal with caller-supplied sorting; same contract as its caller-output overload. */
	template<typename Sum = void, typename R, typename Sorter>
		requires detail::forest_sorter_input<R, Sum, Sorter>
	constexpr kruskal_result<Sum> kruskal(vertex_id n, R const &edges, Sorter &&sorter) {
		std::vector<vertex_id> out;
		auto info = detail::kruskal_impl<Sum>(n, edges, out, std::ranges::less{}, sorter);
		if constexpr (std::same_as<Sum, void>)
			return {info.components, std::move(out)};
		else
			return {info.components, std::move(info.total), std::move(out)};
	}
}
