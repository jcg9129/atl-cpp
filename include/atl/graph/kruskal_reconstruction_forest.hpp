#pragma once
#include <atl/graph/detail/kruskal.hpp>

namespace atl::graph {
	/** @brief Merge i creates node n+i, with ordered child IDs and the accepted original edge. */
	template<typename W>
	struct kruskal_merge {
		vertex_id left;	 ///< smaller child node ID (a vertex in [0, n) or an earlier merge node)
		vertex_id right; ///< larger child node ID
		vertex_id id;	 ///< input position of the edge that caused the merge
		W weight;		 ///< that edge's weight
	};

	/** @brief Binary merge hierarchy, with final roots in increasing node order. */
	template<typename W>
	struct kruskal_reconstruction_result {
		std::vector<kruskal_merge<W>> merges; ///< merge i creates node n + i, in acceptance order
		std::vector<vertex_id> roots;		  ///< root node of each tree, increasing
	};

	namespace detail {
		template<typename R, typename Compare, typename Sorter = detail::forest_builtin_sort>
			requires detail::forest_input<R, void, Compare>
		constexpr kruskal_reconstruction_result<detail::list_weight_t<R>> kruskal_reconstruction_impl(
			vertex_id n, R const &edges, Compare const &comp, Sorter &&sorter = {}) {
			kruskal_reconstruction_result<detail::list_weight_t<R>> result;
			auto const scan = [&](auto const &ids, auto const &at, bool) {
				if (ids.empty() || n <= 1) {
					result.roots.reserve(n);
					for (vertex_id v = 0; v < n; ++v) result.roots.push_back(v);
					return;
				}
				// forest_sorted releases sorting scratch before invoking this scan.
				struct endpoints {
					vertex_id from; ///< source vertex in sorted edge order
					vertex_id to;	///< target vertex in sorted edge order
				};
				std::vector<endpoints> points(ids.size());
				for (std::size_t i = 0; i < ids.size(); ++i) {
					auto const &e = at(ids[i]);
					points[i] = {graph::source(e), graph::target(e)};
				}
				result.merges.reserve((std::min)(ids.size(), std::size_t(n - 1)));
				detail::with_forest_dsu(n, [&](auto &sets) {
					std::vector<vertex_id> top(n);
					for (vertex_id v = 0; v < n; ++v) top[v] = v;
					for (std::size_t i = 0; i < ids.size(); ++i) {
						vertex_id a = sets.find(points[i].from), b = sets.find(points[i].to);
						if (a == b) continue;
						auto left = top[a], right = top[b];
						if (left > right) std::swap(left, right);
						atl_assert(uint64(n) + uint64(result.merges.size()) + 1 <= uint64(none));
						auto node = vertex_id(uint64(n) + uint64(result.merges.size()));
						result.merges.push_back({left, right, ids[i], graph::weight(at(ids[i]))});
						top[sets.link_roots(a, b)] = node;
						if (result.merges.size() == std::size_t(n - 1)) break;
					}
					if (result.merges.size() == std::size_t(n - 1)) {
						result.roots.push_back(vertex_id(uint64(n) + uint64(result.merges.size()) - 1));
						return;
					}
					result.roots.reserve(std::size_t(n) - result.merges.size());
					// Emit leaves first; reuse the root mapping to mark consumed internal nodes.
					for (vertex_id v = 0; v < n; ++v)
						if (sets.find(v) == v && top[v] < n) result.roots.push_back(top[v]);
					std::ranges::fill(std::span(top).first(result.merges.size()), vertex_id(0));
					for (auto const &merge : result.merges) {
						if (merge.left >= n) top[merge.left - n] = 1;
						if (merge.right >= n) top[merge.right - n] = 1;
					}
					for (std::size_t i = 0; i < result.merges.size(); ++i)
						if (top[i] == 0) result.roots.push_back(vertex_id(uint64(n) + uint64(i)));
				});
			};
			detail::forest_sorted(n, edges, comp, scan, sorter);
			atl_assert(uint64(n) * 2 - uint64(result.roots.size()) <= uint64(none));
			return result;
		}

	}

	/**
	 * @brief Kruskal reconstruction forest using the same weight/ID order as kruskal.
	 * Leaves are [0,n); internal nodes are n+i for merge i. For distinct connected
	 * vertices the default-order LCA merge weight is the minimax path bottleneck.
	 * @pre Endpoints in [0,n), m<=none, and 2*n-components<=none (checked in uint64).
	 * @complexity Kruskal sorting and O(m alpha(n)+n) time, O(m+n) memory; root emission is linear and sorting scratch precedes compact endpoint gathering and DSU storage.
	 */
	template<typename R, typename Compare = std::less<>>
		requires detail::forest_input<R, void, Compare>
	constexpr kruskal_reconstruction_result<detail::list_weight_t<R>> kruskal_reconstruction_forest(
		vertex_id n, R const &edges, Compare comp = {}) {
		return detail::kruskal_reconstruction_impl(n, edges, comp);
	}

	/** @brief Reconstruction with caller-supplied sorting; same sorter contract as kruskal. */
	template<typename R, typename Sorter>
		requires detail::forest_sorter_input<R, void, Sorter>
	constexpr kruskal_reconstruction_result<detail::list_weight_t<R>> kruskal_reconstruction_forest(
		vertex_id n, R const &edges, Sorter &&sorter) {
		return detail::kruskal_reconstruction_impl(n, edges, std::ranges::less{}, sorter);
	}
}
