#pragma once

#include <memory>
#include <type_traits>
#include <utility>

namespace atl::detail {

	template<typename>
	struct member_pointer_value;

	template<typename Class, typename Member>
	struct member_pointer_value<Member Class::*> {
		using type = Member; ///< Declared type of the member.
	};

	/**
	 * @brief Declared type of a data member, named through a member pointer.
	 *
	 * Special-member constraints use this instead of `decltype(member_)`: clang rejects
	 * an implicit `this` there when it builds implicit deduction guides.
	 */
	template<auto Member>
	using member_type = typename member_pointer_value<decltype(Member)>::type;

	/** @brief Keep usable configuration in the source when copying cannot throw. */
	template<typename T>
	constexpr decltype(auto) keep_or_move(T &source) noexcept {
		// Copy when that cannot throw, or when moving is impossible (deleted move).
		if constexpr (std::is_nothrow_copy_constructible_v<T> || !std::is_move_constructible_v<T>)
			return std::as_const(source);
		else
			return std::move(source);
	}

	/** @brief Assignment uses the copy-assignment trait, independently of construction. */
	template<typename T>
	constexpr decltype(auto) keep_or_move_for_assign(T &source) noexcept {
		if constexpr (std::is_nothrow_copy_assignable_v<T> || !std::is_move_assignable_v<T>)
			return std::as_const(source);
		else
			return std::move(source);
	}

	template<typename T>
	inline constexpr bool keep_constructible = std::is_constructible_v<T, decltype(atl::detail::keep_or_move(std::declval<T &>()))>;
	template<typename T>
	inline constexpr bool nothrow_keep_constructible = std::is_nothrow_constructible_v<T, decltype(atl::detail::keep_or_move(std::declval<T &>()))>;
	template<typename T>
	inline constexpr bool keep_assignable = std::is_assignable_v<T &, decltype(atl::detail::keep_or_move_for_assign(std::declval<T &>()))>;
	template<typename T>
	inline constexpr bool nothrow_keep_assignable = std::is_nothrow_assignable_v<T &, decltype(atl::detail::keep_or_move_for_assign(std::declval<T &>()))>;

	/** @brief Transfer invariant state and leave its source in the supplied empty state. */
	template<typename T>
	constexpr T take_and_reset(T &source, std::type_identity_t<T> empty = T{}) noexcept(std::is_nothrow_move_constructible_v<T> && std::is_nothrow_move_assignable_v<T>) {
		return std::exchange(source, std::move(empty));
	}

	/** @brief Assignment counterpart of take_and_reset; self-move also becomes empty. */
	template<typename T>
	constexpr void move_and_reset(T &destination, T &source, std::type_identity_t<T> empty = T{}) noexcept(std::is_nothrow_move_constructible_v<T> && std::is_nothrow_move_assignable_v<T>) {
		if (std::addressof(destination) == std::addressof(source))
			destination = std::move(empty);
		else
			destination = atl::detail::take_and_reset(source, std::move(empty));
	}
}
