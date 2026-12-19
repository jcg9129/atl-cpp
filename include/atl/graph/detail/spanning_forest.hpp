#pragma once
#include <atl/graph/concepts.hpp>
#include <algorithm>
#include <concepts>
#include <functional>
#include <limits>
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
		concept dense_forest_cost = std::invocable<F &, vertex_id, vertex_id>
								 && std::same_as<cost_weight_t<F>, std::remove_cv_t<cost_weight_t<F>>>
								 && !std::same_as<cost_weight_t<F>, std::in_place_t>
								 && !std::same_as<cost_weight_t<F>, std::nullopt_t>
								 && forest_types<cost_weight_t<F>, Sum, Compare>;
		template<typename Oracle, typename W, typename Compare>
		concept forest_oracle = requires(Oracle &oracle, std::span<vertex_id const> component,
										 std::span<std::optional<cut_edge<W>>> best, Compare const &comp) {
			{ std::invoke(oracle, component, best, comp) } -> std::same_as<void>;
		};

		template<typename Sum, typename W>
		constexpr void forest_add(forest_info<Sum> &info, W const &w) {
			if constexpr (!std::same_as<Sum, void>) info.total += static_cast<Sum>(w);
		}

		template<typename Sum>
		constexpr forest_info<Sum> make_forest_info(vertex_id count) {
			if constexpr (std::same_as<Sum, void>)
				return {count};
			else
				return {count, Sum{}};
		}

		// Small domains use signed sizes; the full domain uses parents and byte ranks.
		template<bool Compact>
		class forest_dsu {
			using entry = std::conditional_t<Compact, int32, vertex_id>;
			std::vector<entry> data_;
			std::vector<uint8> rank_;

		public:
			constexpr explicit forest_dsu(vertex_id n) : data_(n, entry(-1)) {
				if constexpr (!Compact) {
					rank_.resize(n);
					for (vertex_id v = 0; v < n; ++v) data_[v] = v;
				}
			}

			constexpr vertex_id find(vertex_id v) {
				if constexpr (Compact) {
					if (data_[v] < 0) return v;
					return vertex_id(data_[v] = int32(find(vertex_id(data_[v]))));
				} else {
					while (data_[v] != v) {
						data_[v] = data_[data_[v]];
						v = data_[v];
					}
					return v;
				}
			}

			constexpr vertex_id link_roots(vertex_id a, vertex_id b) {
				if constexpr (Compact) {
					if (data_[a] > data_[b]) std::swap(a, b);
					data_[a] += data_[b];
					data_[b] = int32(a);
				} else {
					if (rank_[a] < rank_[b]) std::swap(a, b);
					data_[b] = a;
					if (rank_[a] == rank_[b]) ++rank_[a];
				}
				return a;
			}

			constexpr bool unite(vertex_id a, vertex_id b) {
				a = find(a);
				b = find(b);
				if (a == b) return false;
				link_roots(a, b);
				return true;
			}

			constexpr void prefetch(vertex_id v) const {
#if defined(__GNUC__) || defined(__clang__)
				if (!std::is_constant_evaluated()) __builtin_prefetch(data_.data() + v, 0, 1);
#else
				static_cast<void>(v);
#endif
			}
		};

		template<typename F>
		constexpr decltype(auto) with_forest_dsu(vertex_id n, F const &f) {
			if (n <= vertex_id((std::numeric_limits<int32>::max)())) {
				forest_dsu<true> sets(n);
				return std::invoke(f, sets);
			} else {
				forest_dsu<false> sets(n);
				return std::invoke(f, sets);
			}
		}
	}
}
