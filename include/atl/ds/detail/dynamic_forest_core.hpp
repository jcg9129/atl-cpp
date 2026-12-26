#pragma once
#include <atl/types/alias.hpp>
#include <atl/types/concepts.hpp>
#include <atl/types/vertex.hpp>
#include <atl/utils/assert.hpp>
#include <atl/utils/hash_seed.hpp> // Preserve process seed initialization for vertex-only forest users.
#include <concepts>
#include <cstddef>
#include <ranges>
#include <type_traits>
#include <utility>
#include <vector>

namespace atl {
	/**
	 * @brief Tag selecting the edge tier of @ref atl::link_cut_tree and
	 *        @ref atl::top_tree : values live on edges, given to `link(u, v, w)`, and
	 *        path folds and updates cover the edges of the path. As the
	 *        `ValuePlacement` template argument, or as the first constructor
	 *        argument (`atl::edge_values`), which deduces it.
	 */
	struct edge_values_t {
		/** @brief Construct the edge-value selector. */
		explicit edge_values_t() = default;
	};

	/** @brief The `atl::edge_values_t` tag value. */
	inline constexpr edge_values_t edge_values{};

	/**
	 * @brief Where a dynamic forest keeps its values: `void` (on vertices;
	 *        the default) or `atl::edge_values_t` (on edges).
	 */
	template<typename ValuePlacement>
	concept value_placement = std::is_void_v<ValuePlacement> || std::same_as<ValuePlacement, edge_values_t>;
}

namespace atl::detail {
	/** @brief Whether an original parent is a vertex, graph::none, or signed -1, before narrowing. */
	template<typename Parent>
	[[nodiscard]] constexpr bool is_parent_id(Parent const &parent, std::size_t n) {
		if constexpr (requires { parent.get(); } && !atl::integral<Parent>) {
			// Reference-like wrappers expose the original integer through get().
			if constexpr (!std::same_as<std::remove_cvref_t<decltype(parent.get())>, std::remove_cv_t<Parent>> && (atl::integral<std::remove_cvref_t<decltype(parent.get())>> || std::convertible_to<decltype(parent.get()), uint32>))
				return ::atl::detail::is_parent_id(parent.get(), n);
			else
				return uint32(parent) == graph::none || uint32(parent) < n;
		} else if constexpr (atl::signed_integral<Parent>)
			return int128(parent) == int128(-1) || int128(parent) == int128(graph::none) || (int128(parent) >= int128(0) && uint128(parent) < uint128(n));
		else if constexpr (atl::unsigned_integral<Parent>)
			return uint128(parent) == uint128(graph::none) || uint128(parent) < uint128(n);
		else if constexpr (std::integral<Parent>)
			return std::cmp_equal(+parent, graph::none) || std::cmp_equal(+parent, -1)
				|| (std::cmp_greater_equal(+parent, 0) && std::cmp_less(+parent, n));
		else if constexpr (std::is_enum_v<Parent>)
			return ::atl::detail::is_parent_id(static_cast<std::underlying_type_t<Parent>>(parent), n);
		else
			return uint32(parent) == graph::none || uint32(parent) < n;
	}

	/** @brief Check parent integers in their original width (assert-only). */
	template<typename Parents>
	[[nodiscard]] constexpr bool has_parent_ids(Parents const &parents, std::size_t n) {
		for (auto it = std::ranges::begin(parents); it != std::ranges::end(parents); ++it)
			if (!::atl::detail::is_parent_id(*it, n)) return false;
		return true;
	}

	/** @brief The key of the unordered pair {u, v}: (min, max) packed into 64 bits. */
	[[nodiscard]] constexpr uint64 forest_edge_key(uint32 u, uint32 v) {
		return u < v ? uint64(u) << 32 | v : uint64(v) << 32 | u;
	}

	struct forest_edge_registry;

	/**
	 * @brief O(n) acyclicity check of a parent array of @p n vertices
	 *        (assert-only): roots are `graph::none` or self-parents, every
	 *        vertex reaches one, each vertex walked once.
	 */
	[[nodiscard]] constexpr bool is_parent_forest(std::vector<uint32> const &p, std::size_t n) {
		if (p.size() != n) return false;	   // also keeps the uint32 walk indices exact
		std::vector<uint8> state(p.size(), 0); // 0 unseen, 1 on the current walk, 2 reaches a root
		for (std::size_t start = 0; start < p.size(); ++start) {
			uint32 v = uint32(start);
			while (state[v] == 0) {
				state[v] = 1;
				if (p[v] == graph::none || p[v] == v) break;
				if (p[v] >= p.size()) return false;
				v = p[v];
			}
			if (state[v] == 1 && p[v] != graph::none && p[v] != v) return false; // walked into its own walk
			for (uint32 w = uint32(start); state[w] == 1;) {
				state[w] = 2;
				if (p[w] == graph::none || p[w] == w) break;
				w = p[w];
			}
		}
		return true;
	}
}
