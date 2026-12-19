#pragma once
#include <atl/graph/detail/spanning_forest.hpp>
#include <limits>
#include <memory>

namespace atl::graph {
	namespace detail {
		template<typename Sum = void, typename F, typename Compare = std::less<>>
			requires detail::dense_forest_cost<F, Sum, Compare>
		constexpr forest_info<Sum> dense_prim_impl(vertex_id n, F &&cost, std::vector<vertex_id> &parent, Compare const &comp) {
			using W = detail::cost_weight_t<F>;
			parent.assign(n, none);
			constexpr bool compact = std::is_arithmetic_v<W> && std::is_trivially_copyable_v<W> && !std::same_as<W, bool>;
			using CostResult = std::remove_cvref_t<std::invoke_result_t<F &, vertex_id, vertex_id>>;
			if constexpr (compact && !std::same_as<CostResult, std::optional<W>>
						  && (std::same_as<Compare, std::less<>> || std::same_as<Compare, std::greater<>>)) {
				// Plain array Prim: keys start at the worst value, and a vertex whose parent is
				// `none` has no edge yet. Because `none` exceeds every vertex, the tie rule
				// `chosen < parent[v]` also accepts a real edge whose weight equals that start value.
				constexpr bool ascending = std::same_as<Compare, std::less<>>;
				constexpr W worst = [] {
					if constexpr (std::numeric_limits<W>::has_infinity)
						return ascending ? std::numeric_limits<W>::infinity() : -std::numeric_limits<W>::infinity();
					else
						return ascending ? (std::numeric_limits<W>::max)() : (std::numeric_limits<W>::lowest)();
				}();
				std::vector<W> key(n, worst);
				std::vector<uint8> used(n);
				auto info = detail::make_forest_info<Sum>(0);
				auto pair = [&](vertex_id v) { return std::pair{(std::min)(v, parent[v]), (std::max)(v, parent[v])}; };
				vertex_id chosen = 0;
				for (vertex_id step = 0; step < n; ++step) {
					if (parent[chosen] == none)
						++info.components;
					else
						detail::forest_add(info, key[chosen]);
					used[chosen] = 1;
					for (vertex_id v = 0; v < n; ++v) {
						if (used[v]) continue;
						W const c = std::invoke(cost, vertex_id((std::min)(chosen, v)), vertex_id((std::max)(chosen, v)));
						if (comp(c, key[v]) || (c == key[v] && chosen < parent[v])) {
							key[v] = c;
							parent[v] = chosen;
						}
					}
					vertex_id next = none;
					W best = worst;
					for (vertex_id v = 0; v < n; ++v) {
						if (used[v]) continue;
						if (comp(key[v], best)) {
							best = key[v];
							next = v;
						} else if (key[v] == best && parent[v] != none && (next == none || pair(v) < pair(next)))
							next = v;
					}
					if (next == none)
						for (vertex_id v = 0; v < n; ++v)
							if (!used[v]) {
								next = v;
								break;
							}
					if (next == none) break;
					chosen = next;
				}
				return info;
			} else {
				using Key = std::conditional_t<compact, W, std::optional<W>>;
				std::vector<Key> key(n);
				std::vector<uint8> used(n);
				auto info = detail::make_forest_info<Sum>(0);
				auto pair = [&](vertex_id v) { return std::pair{(std::min)(v, parent[v]), (std::max)(v, parent[v])}; };
				auto before = [&](W const &a, W const &b) -> decltype(auto) { return std::invoke(comp, a, b); };
				auto weight_at = [&](vertex_id v) -> W const & {
					if constexpr (compact)
						return key[v];
					else
						return *key[v];
				};
				vertex_id chosen = n == 0 ? none : vertex_id(0);
				for (vertex_id step = 0; step < n; ++step) {
					if (parent[chosen] == none)
						++info.components;
					else
						detail::forest_add(info, weight_at(chosen));
					used[chosen] = 1;
					vertex_id next = none, root = none;
					for (vertex_id v = 0; v < n; ++v) {
						if (used[v]) continue;
						if (root == none) root = v;
						auto lo = (std::min)(v, chosen), hi = (std::max)(v, chosen);
						auto candidate = [&]() -> std::optional<W> {
							using Result = std::remove_cvref_t<std::invoke_result_t<F &, vertex_id, vertex_id>>;
							if constexpr (std::same_as<Result, std::optional<W>>)
								return std::invoke(cost, vertex_id(lo), vertex_id(hi));
							else
								return std::optional<W>(std::in_place, std::invoke(cost, vertex_id(lo), vertex_id(hi)));
						}();
						if (candidate && (parent[v] == none || before(*candidate, weight_at(v)) || (chosen < parent[v] && !before(weight_at(v), *candidate)))) {
							if constexpr (compact)
								key[v] = *candidate;
							else
								key[v] = std::move(candidate);
							parent[v] = chosen;
						}
						if (parent[v] != none && (next == none || before(weight_at(v), weight_at(next)) || (parent[v] != parent[next] && !before(weight_at(next), weight_at(v)) && pair(v) < pair(next)))) next = v;
					}
					chosen = next == none ? root : next;
				}
				return info;
			}
		}

	}

	/**
	 * @brief Array Prim over undirected costs W or optional<W>; nullopt means absent.
	 * Calls cost(i,j) only for i<j, at most once per pair. Roots are smallest members;
	 * equivalent costs use normalized endpoint pairs. Clears/refills parent, retaining capacity.
	 * @pre Comparator is a strict weak order on the costs (no NaN costs); requested accumulation does not overflow.
	 * @return Components and optional acceptance-order total initialized with Sum{}. Root parents are `none`.
	 * @complexity O(n^2) time plus cost calls, O(n) memory; arithmetic keys use compact storage.
	 */
	template<typename Sum = void, typename F, typename Compare = std::less<>>
		requires detail::dense_forest_cost<F, Sum, Compare>
	constexpr forest_info<Sum> dense_prim(vertex_id n, F &&cost, std::vector<vertex_id> &parent, Compare comp = {}) {
		return detail::dense_prim_impl<Sum>(n, std::forward<F>(cost), parent, comp);
	}

	/** @brief Owning array-Prim result; same contracts and complexity as the caller-output overload. */
	template<typename Sum = void, typename F, typename Compare = std::less<>>
		requires detail::dense_forest_cost<F, Sum, Compare>
	constexpr dense_prim_result<Sum> dense_prim(vertex_id n, F &&cost, Compare comp = {}) {
		std::vector<vertex_id> out;
		auto info = detail::dense_prim_impl<Sum>(n, std::forward<F>(cost), out, comp);
		if constexpr (std::same_as<Sum, void>)
			return {info.components, std::move(out)};
		else
			return {info.components, std::move(info.total), std::move(out)};
	}
}
