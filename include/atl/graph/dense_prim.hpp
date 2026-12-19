#pragma once
#include <atl/graph/detail/spanning_forest.hpp>
#include <memory>

namespace atl::graph {
	/**
	 * @brief Array Prim over undirected costs W or optional<W>; nullopt means absent.
	 * Calls cost(i,j) only for i<j, at most once per pair. Roots are smallest members;
	 * equivalent costs use normalized endpoint pairs. Clears/refills parent, retaining capacity.
	 * @pre Comparator is a strict weak order; requested accumulation does not overflow.
	 * @return Components and optional acceptance-order total. Root parents are `none`.
	 * @complexity O(n^2) time plus cost calls, O(n) memory.
	 */
	template<typename Sum = void, typename F, typename Compare = std::less<>>
		requires detail::dense_forest_cost<F, Sum, Compare>
	constexpr forest_info<Sum> dense_prim(vertex_id n, F &&cost, std::vector<vertex_id> &parent, Compare comp = {}) {
		using W = detail::cost_weight_t<F>;
		parent.assign(n, none);
		std::vector<std::optional<W>> key(n);
		std::vector<bool> used(n);
		forest_info<Sum> info{};
		auto pair = [&](vertex_id v) { return std::pair{(std::min)(v, parent[v]), (std::max)(v, parent[v])}; };
		auto before = [&](W const &a, W const &b) { return std::invoke(std::as_const(comp), a, b); };
		for (vertex_id step = 0; step < n; ++step) {
			vertex_id chosen = none, root = none;
			W const *chosen_weight = nullptr;
			for (vertex_id v = 0; v < n; ++v) {
				if (used[v]) continue;
				if (root == none) root = v;
				auto const &entry = key[v];
				if (entry && (chosen_weight == nullptr || before(*entry, *chosen_weight) || (!before(*chosen_weight, *entry) && pair(v) < pair(chosen)))) {
					chosen = v;
					chosen_weight = std::addressof(*entry);
				}
			}
			if (chosen == none) {
				chosen = root;
				++info.components;
			} else
				detail::forest_add(info, *chosen_weight);
			used[chosen] = true;
			for (vertex_id v = 0; v < n; ++v) {
				if (used[v]) continue;
				std::optional<W> candidate = std::invoke(cost, (std::min)(v, chosen), (std::max)(v, chosen));
				if (!candidate) continue;
				auto endpoints = std::pair{(std::min)(v, chosen), (std::max)(v, chosen)};
				auto &current = key[v];
				if (!current || before(*candidate, *current) || (!before(*current, *candidate) && endpoints < pair(v))) {
					current = std::move(candidate);
					parent[v] = chosen;
				}
			}
		}
		return info;
	}

	/** @brief Owning array-Prim result; same contracts and complexity as the caller-output overload. */
	template<typename Sum = void, typename F, typename Compare = std::less<>>
		requires detail::dense_forest_cost<F, Sum, Compare>
	constexpr dense_prim_result<Sum> dense_prim(vertex_id n, F &&cost, Compare comp = {}) {
		std::vector<vertex_id> out;
		auto info = dense_prim<Sum>(n, std::forward<F>(cost), out, std::move(comp));
		if constexpr (std::same_as<Sum, void>)
			return {info.components, std::move(out)};
		else
			return {info.components, std::move(info.total), std::move(out)};
	}
}
