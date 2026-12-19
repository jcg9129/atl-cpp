#pragma once
#include <atl/graph/detail/kruskal.hpp>

namespace atl::graph {
	namespace detail {
		template<typename Sum = void, typename R, typename Compare = std::less<>>
			requires detail::forest_input<R, Sum, Compare>
		constexpr forest_info<Sum> kruskal_impl(vertex_id n, R const &edges, std::vector<vertex_id> &out, Compare const &comp) {
			out.clear();
			auto info = detail::make_forest_info<Sum>(n);
			detail::forest_sorted(n, edges, comp, [&](auto &ids, auto const &at, bool indirect) {
				if (ids.empty() || n <= 1) return;
				auto *selected = ids.data();
				std::size_t accepted = 0;
				auto const *order = ids.data();
				auto const count = ids.size();
				detail::with_forest_dsu(n, [&](auto &sets) {
					auto run = [&]<bool Prefetch>() {
						auto scan_info = std::move(info);
						auto remaining = n;
						for (std::size_t i = 0; i < count; ++i) {
							if constexpr (Prefetch && std::integral<detail::list_weight_t<R>> && !std::same_as<detail::list_weight_t<R>, bool> && (std::same_as<Compare, std::less<>> || std::same_as<Compare, std::greater<>>)) {
								if constexpr (std::is_lvalue_reference_v<decltype(at(vertex_id{}))>) {
									if (count - i > 16) {
										auto const next = (std::min)(i + std::size_t(16), count - 1);
										auto const &future = at(order[next]);
										sets.prefetch(graph::source(future));
										sets.prefetch(graph::target(future));
									}
								}
							}
							auto const &e = at(order[i]);
							if (sets.unite(graph::source(e), graph::target(e))) {
								selected[accepted++] = order[i];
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
			});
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
	template<typename Sum = void, typename R, typename Compare = std::less<>>
		requires detail::forest_input<R, Sum, Compare>
	constexpr forest_info<Sum> kruskal(vertex_id n, R const &edges, std::vector<vertex_id> &out, Compare comp = {}) {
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
}
