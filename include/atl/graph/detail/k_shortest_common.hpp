#pragma once
#include <atl/graph/concepts.hpp>
#include <atl/graph/detail/edge_count.hpp>
#include <atl/graph/detail/floating_key.hpp>
#include <atl/graph/k_shortest_result.hpp>
#include <atl/types/alias.hpp>
#include <atl/types/concepts.hpp>
#include <atl/utils/assert.hpp>
#include <cmath>
#include <concepts>
#include <limits>
#include <ranges>
#include <type_traits>
#include <utility>

namespace atl::graph::detail {

	template<typename R>
	using walk_weight_t = std::remove_cvref_t<decltype(graph::weight(std::declval<std::ranges::range_reference_t<R const>>()))>;
	template<typename Sum, typename R>
	using walk_length_t = std::conditional_t<std::is_void_v<Sum>, walk_weight_t<R>, Sum>;
	template<typename Length>
	concept walk_length = (std::is_arithmetic_v<Length> || atl::integral<Length>) && std::same_as<Length, std::remove_cv_t<Length>>;
	template<typename R, typename Sum>
	concept walk_input = weighted_edge_list<R> && std::is_arithmetic_v<walk_weight_t<R>>
					  && walk_length<walk_length_t<Sum, R>> && std::constructible_from<walk_length_t<Sum, R>, walk_weight_t<R>>;

	// Nonnegative arithmetic also handles narrow integral promotion and bool.
	template<walk_length Length>
	[[nodiscard]] constexpr Length walk_add(Length a, Length b) {
		if constexpr (std::numeric_limits<Length>::is_signed) atl_assert(a >= 0 && b >= 0);
		atl_assert(b <= Length((std::numeric_limits<Length>::max)() - a));
		Length const result = Length(a + b);
		atl_assert(result - result == 0);
		return result;
	}

	/** @brief Convert a nonnegative finite input weight, asserting exact representation. */
	template<walk_length Length, typename Weight>
		requires std::is_arithmetic_v<Weight>
	[[nodiscard]] Length walk_cast(Weight weight) {
		if constexpr (std::numeric_limits<Length>::is_integer) {
			if constexpr (std::floating_point<Weight>) {
				// No finite Weight reaches the bound when the integer covers its exponent range.
				// Otherwise a strict power-of-two bound avoids a rounded max() at conversion.
				if constexpr (std::numeric_limits<Length>::digits < std::numeric_limits<Weight>::max_exponent)
					atl_assert(weight < std::ldexp(Weight(1), std::numeric_limits<Length>::digits));
			} else
				atl_assert(atl::uint128(weight) <= atl::uint128((std::numeric_limits<Length>::max)()));
		}
		Length const result = Length(weight);
		atl_assert(result - result == 0);
		if constexpr (std::floating_point<Weight>)
			atl_assert(Weight(result) == weight);
		else if constexpr (std::floating_point<Length>)
			atl_assert(atl::uint128(result) == atl::uint128(weight));
		return result;
	}
}
