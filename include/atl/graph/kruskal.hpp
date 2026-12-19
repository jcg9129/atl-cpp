#pragma once
#include <atl/graph/detail/kruskal.hpp>

namespace atl::graph {
	/**
	 * @brief Minimum (or comparator-ordered maximum) spanning forest of an undirected edge list.
	 * @pre All endpoints are in `[0,n)`, edge count is at most `none`, and requested sums do not overflow.
	 * Output must not alias input. Clears/refills output, retaining its capacity.
	 * @return Components and optional total. IDs follow weight order, then increasing input ID.
	 * @complexity O(m log m + n + m alpha(n)), or O(sizeof(W) m + n + m alpha(n)) for integral radix keys; O(m+n) memory.
	 */
	template<typename Sum = void, typename R, typename Compare = std::less<>>
		requires detail::forest_input<R, Sum, Compare>
	constexpr forest_info<Sum> kruskal(vertex_id n, R const &edges, std::vector<vertex_id> &out, Compare comp = {}) {
		out.clear();
		forest_info<Sum> info{};
		info.components = n;
		detail::forest_dsu sets(n);
		detail::forest_sorted(n, edges, comp, [&](vertex_id id, auto const &e) {
			if (info.components <= 1) return false;
			if (sets.unite(graph::source(e), graph::target(e))) {
				out.push_back(id);
				--info.components;
				detail::forest_add(info, graph::weight(e));
			}
			return info.components > 1;
		});
		return info;
	}

	/** @brief Owning Kruskal result; same contracts and complexity as the caller-output overload. */
	template<typename Sum = void, typename R, typename Compare = std::less<>>
		requires detail::forest_input<R, Sum, Compare>
	constexpr kruskal_result<Sum> kruskal(vertex_id n, R const &edges, Compare comp = {}) {
		std::vector<vertex_id> out;
		auto info = kruskal<Sum>(n, edges, out, std::move(comp));
		if constexpr (std::same_as<Sum, void>)
			return {info.components, std::move(out)};
		else
			return {info.components, std::move(info.total), std::move(out)};
	}
}
