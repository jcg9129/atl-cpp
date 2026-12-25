#pragma once

/**
 * @file
 * @brief The wide arithmetic of the DP-optimization family (`atl/dp/`): the
 *        type intermediate sums, differences and products of an integral
 *        value are formed in, and the order that compares candidate totals
 *        in it.
 */

#include <atl/types/alias.hpp>
#include <atl/types/concepts.hpp>
#include <concepts>
#include <functional>
#include <limits>
#include <type_traits>

namespace atl::detail {
	/**
	 * @brief The type the family forms intermediates of a `T` in: an integer
	 *        wide enough for a sum, difference or product of two values of
	 *        the next narrower width (`int8`, `int16` -> `int32`, `int32` ->
	 *        `int64`, `int64` -> `int128`, and the corresponding unsigned
	 *        widths). Signedness is preserved: unsigned sums and products
	 *        are exact, but unsigned differences are exact only when
	 *        nonnegative; otherwise they wrap modulo the wide type's range.
	 *        `T` itself for a 128-bit integer (nothing wider: there the
	 *        intermediates must fit, a documented precondition), a floating
	 *        type or any other value type.
	 */
	template<typename T>
	struct dp_wide {
		using type = T;
	};

	template<typename T>
		requires(signed_integral<T> && sizeof(T) <= 2)
	struct dp_wide<T> {
		using type = int32;
	};

	template<typename T>
		requires(signed_integral<T> && sizeof(T) == 4)
	struct dp_wide<T> {
		using type = int64;
	};

	template<typename T>
		requires(signed_integral<T> && sizeof(T) == 8)
	struct dp_wide<T> {
		using type = int128;
	};

	template<typename T>
		requires(unsigned_integral<T> && sizeof(T) <= 2)
	struct dp_wide<T> {
		using type = uint32;
	};

	template<typename T>
		requires(unsigned_integral<T> && sizeof(T) == 4)
	struct dp_wide<T> {
		using type = uint64;
	};

	template<typename T>
		requires(unsigned_integral<T> && sizeof(T) == 8)
	struct dp_wide<T> {
		using type = uint128;
	};

	template<typename T>
	using dp_wide_t = typename dp_wide<std::remove_cv_t<T>>::type;

	/** @brief Whether converting a numeric `Value` to `To` preserves its range. */
	template<typename To, typename Value>
	inline constexpr bool contains_numeric_range_v = [] {
		if constexpr (!std::is_arithmetic_v<To> || !std::is_arithmetic_v<Value>)
			return false;
		else if constexpr (std::is_integral_v<To> && std::is_integral_v<Value>)
			return std::numeric_limits<To>::digits >= std::numeric_limits<Value>::digits
				&& (std::numeric_limits<To>::is_signed || !std::numeric_limits<Value>::is_signed);
		else
			return static_cast<long double>((std::numeric_limits<To>::lowest)())
					<= static_cast<long double>((std::numeric_limits<Value>::lowest)())
				&& static_cast<long double>((std::numeric_limits<To>::max)())
					   >= static_cast<long double>((std::numeric_limits<Value>::max)());
	}();

	/** @brief Whether `Compare` is the numeric less order on `Value`. */
	template<typename Compare, typename Value>
	inline constexpr bool is_numeric_less_v = std::same_as<Compare, std::ranges::less>;

	template<typename To, typename Value>
	inline constexpr bool is_numeric_less_v<std::less<To>, Value> = std::same_as<To, void>
																 || std::same_as<To, Value> || contains_numeric_range_v<To, Value>;

	/** @brief Whether `Compare` is the numeric greater order on `Value`. */
	template<typename Compare, typename Value>
	inline constexpr bool is_numeric_greater_v = std::same_as<Compare, std::ranges::greater>;

	template<typename To, typename Value>
	inline constexpr bool is_numeric_greater_v<std::greater<To>, Value> = std::same_as<To, void>
																	   || std::same_as<To, Value> || contains_numeric_range_v<To, Value>;

	/**
	 * @brief The type the solvers form and compare candidate totals of a
	 *        `Value` ordered by `Compare` in: `dp_wide_t` when `Compare` is
	 *        a numeric order (`std::less`, `std::greater`, their `ranges`
	 *        forms), whose meaning carries over to the wide type; `Value`
	 *        itself for any other comparator, which is only known to order
	 *        `Value`s.
	 */
	template<typename Value, typename Compare>
	using dp_total_t = std::conditional_t<is_numeric_less_v<Compare, Value> || is_numeric_greater_v<Compare, Value>,
										  dp_wide_t<Value>, Value>;

	/**
	 * @brief `Compare` on `dp_total_t`: `<` or `>` for a numeric order,
	 *        else the comparator itself (through `std::invoke`).
	 */
	template<typename Value, typename Compare>
	struct total_order {
		using total = dp_total_t<Value, Compare>;

		Compare const &comp; ///< The supplied order, used for unchanged generic values.

		[[nodiscard]] constexpr bool operator()(total const &a, total const &b) const {
			if constexpr (is_numeric_less_v<Compare, Value> && (!std::same_as<total, Value> || std::is_arithmetic_v<Value>))
				return a < b;
			else if constexpr (is_numeric_greater_v<Compare, Value> && (!std::same_as<total, Value> || std::is_arithmetic_v<Value>))
				return a > b;
			else
				return std::invoke(comp, a, b);
		}
	};

	/** @brief Add converted totals using the const lvalue operands checked by the cost concept. */
	template<typename Total, typename A, typename B>
	[[nodiscard]] constexpr Total add_dp_totals(A const &a, B const &b) {
		Total const left(a), right(b);
		return Total(left + right);
	}

	/**
	 * @brief Whether `std::vector<Value>` stores its values contiguously
	 *        (has `data()`), as the solvers that index raw rows need: every
	 *        type but `bool`.
	 */
	template<typename Value>
	concept contiguously_storable = !std::same_as<std::remove_cv_t<Value>, bool>;
}
