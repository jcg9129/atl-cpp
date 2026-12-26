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

	/** @brief Whether `T` is a standard or atl integer type. */
	template<typename T>
	inline constexpr bool is_dp_integer_v = std::is_integral_v<T> || atl::integral<T>;

	/** @brief Whether conversion to `To` preserves every numeric `Value` and its order exactly. */
	template<typename To, typename Value>
	inline constexpr bool contains_numeric_range_v = [] {
		if constexpr (is_dp_integer_v<To> && is_dp_integer_v<Value>)
			return std::numeric_limits<To>::digits >= std::numeric_limits<Value>::digits
				&& (std::numeric_limits<To>::is_signed || !std::numeric_limits<Value>::is_signed);
		else if constexpr (std::is_floating_point_v<To> && is_dp_integer_v<Value>)
			return std::numeric_limits<To>::radix == 2
				&& std::numeric_limits<To>::digits >= std::numeric_limits<Value>::digits
				&& std::numeric_limits<To>::max_exponent > std::numeric_limits<Value>::digits;
		else if constexpr (std::is_floating_point_v<To> && std::is_floating_point_v<Value>)
			return std::numeric_limits<To>::radix == std::numeric_limits<Value>::radix
				&& std::numeric_limits<To>::digits >= std::numeric_limits<Value>::digits
				&& std::numeric_limits<To>::min_exponent - std::numeric_limits<To>::digits
					   <= std::numeric_limits<Value>::min_exponent - std::numeric_limits<Value>::digits
				&& std::numeric_limits<To>::max_exponent >= std::numeric_limits<Value>::max_exponent;
		else
			return false;
	}();

	/** @brief Whether `Compare` is the numeric less order on `Value`. */
	template<typename Compare, typename Value>
	inline constexpr bool is_numeric_less_impl_v = std::same_as<Compare, std::ranges::less>;

	template<typename To, typename Value>
	inline constexpr bool is_numeric_less_impl_v<std::less<To>, Value> = std::same_as<To, void>
																	  || std::same_as<To, Value> || contains_numeric_range_v<To, Value>;

	/** @brief Classify a comparator independently of its cv-qualifiers and reference category. */
	template<typename Compare, typename Value>
	inline constexpr bool is_numeric_less_v = is_numeric_less_impl_v<std::remove_cvref_t<Compare>, Value>;

	/** @brief Whether `Compare` is the numeric greater order on `Value`. */
	template<typename Compare, typename Value>
	inline constexpr bool is_numeric_greater_impl_v = std::same_as<Compare, std::ranges::greater>;

	template<typename To, typename Value>
	inline constexpr bool is_numeric_greater_impl_v<std::greater<To>, Value> = std::same_as<To, void>
																			|| std::same_as<To, Value> || contains_numeric_range_v<To, Value>;

	/** @brief Classify a comparator independently of its cv-qualifiers and reference category. */
	template<typename Compare, typename Value>
	inline constexpr bool is_numeric_greater_v = is_numeric_greater_impl_v<std::remove_cvref_t<Compare>, Value>;

	/**
	 * @brief The type the solvers form and compare candidate totals of a
	 *        `Value` ordered by `Compare` in: `dp_wide_t` when `Compare` is
	 *        a numeric order (`std::less`, `std::greater`, their `ranges`
	 *        forms), whose meaning carries over to the wide type. A typed
	 *        integral target must contain `Value`'s range (ATL 128-bit types
	 *        included); a floating target must represent every integer `Value`
	 *        exactly. `Value` itself for any other comparator, only known to order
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
			if constexpr (is_numeric_less_v<Compare, Value> && (!std::same_as<total, Value> || (std::is_arithmetic_v<Value> || atl::integral<Value>)))
				return a < b;
			else if constexpr (is_numeric_greater_v<Compare, Value> && (!std::same_as<total, Value> || (std::is_arithmetic_v<Value> || atl::integral<Value>)))
				return a > b;
			else
				return std::invoke(comp, a, b);
		}
	};

	/** @brief Add const lvalue operands, converting each differing type once and reusing matching totals. */
	template<typename Total, typename A, typename B>
	[[nodiscard]] constexpr Total add_dp_totals(A const &a, B const &b) {
		if constexpr (std::same_as<A, Total> && std::same_as<B, Total>) {
			return Total(a + b);
		} else if constexpr (std::same_as<A, Total>) {
			Total const right(b);
			return Total(a + right);
		} else if constexpr (std::same_as<B, Total>) {
			Total const left(a);
			return Total(left + b);
		} else {
			Total const left(a), right(b);
			return Total(left + right);
		}
	}

	/**
	 * @brief Materialize a transition directly as a const total prvalue while
	 *        its index arguments are alive. Const prevents selection of
	 *        mutable rvalue arithmetic; a by-value operand still benefits
	 *        from guaranteed copy elision.
	 */
	template<typename Total, typename Cost>
	[[nodiscard]] constexpr Total const invoke_dp_total(Cost &cost, uint32 row, uint32 column) {
		return Total(std::invoke(cost, uint32(row), uint32(column)));
	}

	/**
	 * @brief Add a borrowed DP state and an owned transition, preserving
	 *        elision into a by-value right operand. If arithmetic rejects
	 *        const rvalues, use its required const-lvalue interface instead.
	 */
	template<typename Total, typename A, typename Cost>
	[[nodiscard]] constexpr Total add_dp_cost(A const &a, Cost &cost, uint32 row, uint32 column) {
		if constexpr (!std::same_as<A, Total>) {
			Total const left(a);
			return atl::detail::add_dp_cost<Total>(left, cost, row, column);
		} else if constexpr (requires { Total(a + atl::detail::invoke_dp_total<Total>(cost, row, column)); }) {
			return Total(a + atl::detail::invoke_dp_total<Total>(cost, row, column));
		} else {
			Total const right(atl::detail::invoke_dp_total<Total>(cost, row, column));
			return Total(a + right);
		}
	}

	/**
	 * @brief Whether `std::vector<Value>` stores its values contiguously
	 *        (has `data()`), as the solvers that index raw rows need: every
	 *        type but `bool`.
	 */
	template<typename Value>
	concept contiguously_storable = !std::same_as<std::remove_cv_t<Value>, bool>;
}
