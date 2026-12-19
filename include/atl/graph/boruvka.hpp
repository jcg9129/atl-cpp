#pragma once
#include <atl/graph/detail/spanning_forest.hpp>

namespace atl::graph {
	namespace detail {
		template<typename W, typename Sum = void, typename Oracle, typename Compare = std::less<>>
			requires detail::forest_types<W, Sum, Compare> && detail::forest_oracle<Oracle, W, Compare>
		constexpr forest_info<Sum> boruvka_impl(vertex_id n, Oracle &&oracle, std::vector<selected_edge> &out, Compare const &comp) {
			out.clear();
			auto info = detail::make_forest_info<Sum>(n);
			if (n <= 1) return info;
			detail::with_forest_dsu(n, [&](auto &sets) {
				std::vector<vertex_id> component(n);
				std::vector<std::optional<cut_edge<W>>> best;
				while (info.components > 1) {
					std::ranges::fill(component, none);
					vertex_id count = 0;
					for (vertex_id v = 0; v < n; ++v) {
						auto root = sets.find(v);
						if (component[root] == none) component[root] = count++;
						component[v] = component[root];
					}
					best.assign(count, std::nullopt);
					auto component_view = std::span<vertex_id const>(component);
					auto best_view = std::span(best);
					std::invoke(oracle, component_view, best_view, comp);
					auto previous = info.components;
					for (vertex_id c = 0; c < count; ++c) {
						auto const &entry = best[c];
						if (!entry) continue;
						auto const &proposal = *entry;
						auto u = proposal.e.from, v = proposal.e.to;
						atl_assert(u < n && v < n);
						atl_assert((component[u] == c) != (component[v] == c));
						if (sets.unite(u, v)) {
							out.push_back({(std::min)(u, v), (std::max)(u, v), proposal.id});
							--info.components;
							detail::forest_add(info, proposal.e.weight);
						}
					}
					if (info.components == previous) break;
				}
			});
			return info;
		}

	}

	/**
	 * @brief Boruvka with one batched oracle call per frozen partition.
	 * Dense component IDs follow smallest members; best starts empty. Each proposal must
	 * be cheapest under comp across its component's cut (either endpoint may be inside).
	 * Proposals are processed in component order with cycle rejection; selected endpoints
	 * are normalized. Stops at one component or a phase without unions.
	 * Clears/refills out, retaining capacity. No oracle calls for n<=1.
	 * @pre Endpoints in range, proposals cross their frozen cuts, sums do not overflow.
	 * @return Components and optional acceptance-order total initialized with Sum{}.
	 * @complexity O(log n) oracle phases; O(n alpha(n)) library work per phase, O(n) memory, including one component-label array.
	 */
	template<typename W, typename Sum = void, typename Oracle, typename Compare = std::less<>>
		requires detail::forest_types<W, Sum, Compare> && detail::forest_oracle<Oracle, W, Compare>
	constexpr forest_info<Sum> boruvka(vertex_id n, Oracle &&oracle, std::vector<selected_edge> &out, Compare comp = {}) {
		return detail::boruvka_impl<W, Sum>(n, std::forward<Oracle>(oracle), out, comp);
	}

	/** @brief Owning Boruvka result; same contracts and complexity as the caller-output overload. */
	template<typename W, typename Sum = void, typename Oracle, typename Compare = std::less<>>
		requires detail::forest_types<W, Sum, Compare> && detail::forest_oracle<Oracle, W, Compare>
	constexpr boruvka_result<Sum> boruvka(vertex_id n, Oracle &&oracle, Compare comp = {}) {
		std::vector<selected_edge> out;
		auto info = detail::boruvka_impl<W, Sum>(n, std::forward<Oracle>(oracle), out, comp);
		if constexpr (std::same_as<Sum, void>)
			return {info.components, std::move(out)};
		else
			return {info.components, std::move(info.total), std::move(out)};
	}
}
