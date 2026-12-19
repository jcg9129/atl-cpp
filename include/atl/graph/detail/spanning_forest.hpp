#pragma once
#include <atl/graph/concepts.hpp>
#include <algorithm>
#include <concepts>
#include <functional>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace atl::graph {
	/** @brief Component count and opt-in acceptance-order sum. */
	template<typename Sum = void>
	struct forest_info {
		vertex_id components;
		Sum total;
	};

	/** @brief Component count without weight accumulation. */
	template<>
	struct forest_info<void> {
		vertex_id components;
	};

	/** @brief Explicit-list forest; IDs are positions in the original const range. */
	template<typename Sum = void>
	struct kruskal_result {
		vertex_id components;
		Sum total;
		std::vector<vertex_id> edge_ids;
	};

	/** @brief Explicit-list forest without weight accumulation. */
	template<>
	struct kruskal_result<void> {
		vertex_id components;
		std::vector<vertex_id> edge_ids;
	};

	/** @brief Dense forest; roots have parent `none`. */
	template<typename Sum = void>
	struct dense_prim_result {
		vertex_id components;
		Sum total;
		std::vector<vertex_id> parent;
	};

	/** @brief Dense forest without weight accumulation. */
	template<>
	struct dense_prim_result<void> {
		vertex_id components;
		std::vector<vertex_id> parent;
	};

	/** @brief Selected implicit edge, with normalized endpoints and an optional caller ID. */
	struct selected_edge {
		vertex_id from;
		vertex_id to;
		vertex_id id = none;
	};

	/** @brief Oracle forest in phase/component acceptance order. */
	template<typename Sum = void>
	struct boruvka_result {
		vertex_id components;
		Sum total;
		std::vector<selected_edge> edges;
	};

	/** @brief Oracle forest without weight accumulation. */
	template<>
	struct boruvka_result<void> {
		vertex_id components;
		std::vector<selected_edge> edges;
	};

	/** @brief Cheapest edge crossing one frozen component's cut. */
	template<typename W>
	struct cut_edge {
		arc<W> e;
		vertex_id id = none;
	};

	namespace detail {
		template<typename Sum, typename W>
		inline constexpr bool forest_accumulator_v = [] {
			if constexpr (std::same_as<Sum, void>)
				return true;
			else
			return std::default_initializable<Sum> && std::movable<Sum> &&
					   requires(Sum & s, W const &w)
			{ s += static_cast<Sum>(w); };
		}();

		template<typename W, typename Sum, typename Compare>
		concept forest_types = std::copyable<W> && std::strict_weak_order<Compare const &, W const &, W const &>
							&& forest_accumulator_v<Sum, W>;

		template<typename R>
		using list_weight_t = std::remove_cvref_t<decltype(graph::weight(std::declval<std::ranges::range_reference_t<R const>>()))>;
		template<typename R, typename Sum, typename Compare>
		concept forest_input = weighted_edge_list<R> && forest_types<list_weight_t<R>, Sum, Compare>;

		template<typename T>
		struct forest_cost {
			using type = T;
		};

		template<typename W>
		struct forest_cost<std::optional<W>> {
			using type = W;
		};

		template<typename F>
		using cost_weight_t = typename forest_cost<std::remove_cvref_t<std::invoke_result_t<F &, vertex_id, vertex_id>>>::type;
		template<typename F, typename Sum, typename Compare>
		concept dense_forest_cost = std::invocable<F &, vertex_id, vertex_id> && forest_types<cost_weight_t<F>, Sum, Compare>;
		template<typename Oracle, typename W, typename Compare>
		concept forest_oracle = requires(Oracle &oracle, std::span<vertex_id const> component,
										 std::span<std::optional<cut_edge<W>>> best, Compare const &comp) {
			{ std::invoke(oracle, component, best, comp) } -> std::same_as<void>;
		};

		template<typename Sum, typename W>
		constexpr void forest_add(forest_info<Sum> &info, W const &w) {
			if constexpr (!std::same_as<Sum, void>) info.total += static_cast<Sum>(w);
		}

		// A signed 64-bit size/parent covers every valid 32-bit vertex count.
		class forest_dsu {
			std::vector<int64> data_;

		public:
			constexpr explicit forest_dsu(vertex_id n) : data_(n, int64(-1)) {}

			constexpr vertex_id find(vertex_id v) {
				vertex_id root = v;
				while (data_[root] >= 0) root = vertex_id(data_[root]);
				while (data_[v] >= 0) {
					auto next = vertex_id(data_[v]);
					data_[v] = int64(root);
					v = next;
				}
				return root;
			}

			constexpr bool unite(vertex_id a, vertex_id b) {
				a = find(a);
				b = find(b);
				if (a == b) return false;
				if (data_[a] > data_[b]) std::swap(a, b);
				data_[a] += data_[b];
				data_[b] = int64(a);
				return true;
			}
		};
	}
}
