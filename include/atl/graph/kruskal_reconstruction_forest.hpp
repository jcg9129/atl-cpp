#pragma once
#include <atl/graph/detail/kruskal.hpp>

namespace atl::graph {
	/** @brief Merge i creates node n+i, with ordered child IDs and the accepted original edge. */
	template<typename W>
	struct kruskal_merge {
		vertex_id left;
		vertex_id right;
		vertex_id id;
		W weight;
	};

	/** @brief Binary merge hierarchy, with final roots in increasing node order. */
	template<typename W>
	struct kruskal_reconstruction_result {
		std::vector<kruskal_merge<W>> merges;
		std::vector<vertex_id> roots;
	};

	/**
	 * @brief Kruskal reconstruction forest using the same weight/ID order as kruskal.
	 * Leaves are [0,n); internal nodes are n+i for merge i. For distinct connected
	 * vertices the default-order LCA merge weight is the minimax path bottleneck.
	 * @pre Endpoints in [0,n), m<=none, and 2*n-components<=none (checked in uint64).
	 * @complexity Kruskal sorting and O(m alpha(n)+n) time, O(m+n) memory.
	 */
	template<typename R, typename Compare = std::less<>>
		requires detail::forest_input<R, void, Compare>
	constexpr kruskal_reconstruction_result<detail::list_weight_t<R>> kruskal_reconstruction_forest(
		vertex_id n, R const &edges, Compare comp = {}) {
		kruskal_reconstruction_result<detail::list_weight_t<R>> result;
		detail::forest_dsu sets(n);
		std::vector<vertex_id> top(n);
		for (vertex_id v = 0; v < n; ++v) top[v] = v;
		detail::forest_sorted(n, edges, comp, [&](vertex_id id, auto const &e) {
			if (n == 0 || result.merges.size() == std::size_t(n - 1)) return false;
			vertex_id a = sets.find(graph::source(e)), b = sets.find(graph::target(e));
			if (a == b) return true;
			auto left = top[a], right = top[b];
			if (left > right) std::swap(left, right);
			atl_assert(uint64(n) + uint64(result.merges.size()) + 1 <= uint64(none));
			auto node = vertex_id(uint64(n) + uint64(result.merges.size()));
			result.merges.push_back({left, right, id, graph::weight(e)});
			sets.unite(a, b);
			top[sets.find(a)] = node;
			return result.merges.size() < std::size_t(n - 1);
		});
		for (vertex_id v = 0; v < n; ++v)
			if (sets.find(v) == v) result.roots.push_back(top[v]);
		atl_assert(uint64(n) * 2 - uint64(result.roots.size()) <= uint64(none));
		std::ranges::sort(result.roots);
		return result;
	}
}
