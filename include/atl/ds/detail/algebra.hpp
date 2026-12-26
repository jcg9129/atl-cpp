#pragma once
#include <concepts>
#include <functional>
#include <type_traits>
#include <utility>

namespace atl::detail {
	/** @brief Exclude bool storage because std::vector<bool> returns proxy references instead of bool references. */
	template<typename T>
	concept not_bool_storage = !std::same_as<std::remove_cv_t<T>, bool>;

	/** @brief An invocation whose result converts to the declared stored type. */
	template<typename Result, typename Callable, typename... Args>
	concept algebra_invocation = std::invocable<Callable const &, Args...> && std::convertible_to<std::invoke_result_t<Callable const &, Args...>, Result>;

	/** @brief Convert a callable result to storage only when its type differs, preserving exact-type references.
	 * Ordinary callables are called directly rather than through `std::invoke`: argument-conversion
	 * temporaries then live until the conversion here completes, so a reference result into one of
	 * them is still valid when it is read. Member pointers go through `std::invoke`. */
	template<typename Result, typename Callable, typename... Args>
		requires std::invocable<Callable, Args...> && std::convertible_to<std::invoke_result_t<Callable, Args...>, Result>
	constexpr decltype(auto) invoke_converted(Callable &&callable, Args &&...args) {
		constexpr bool exact = std::same_as<std::remove_cvref_t<std::invoke_result_t<Callable, Args...>>, Result>;
		if constexpr (std::is_member_pointer_v<std::remove_cvref_t<Callable>>) {
			if constexpr (exact)
				return std::invoke(std::forward<Callable>(callable), std::forward<Args>(args)...);
			else
				return static_cast<Result>(std::invoke(std::forward<Callable>(callable), std::forward<Args>(args)...));
		} else if constexpr (exact)
			return std::forward<Callable>(callable)(std::forward<Args>(args)...);
		else
			return static_cast<Result>(std::forward<Callable>(callable)(std::forward<Args>(args)...));
	}

	/** @brief The category an algebra operand is passed with: a named operand as a const lvalue,
	 * a temporary as an rvalue so by-value parameters can take it over. */
	template<typename Arg>
	using algebra_operand_t = std::conditional_t<std::is_lvalue_reference_v<Arg>, std::remove_reference_t<Arg> const &, Arg &&>;

	/** @brief Invoke an algebra with const named operands and moved temporaries, converting differing result types.
	 * Exact stored-type results retain their value category without extra copies. */
	template<typename Result, typename Callable, typename... Args>
		requires algebra_invocation<Result, Callable, algebra_operand_t<Args>...>
	constexpr decltype(auto) invoke_algebra(Callable const &callable, Args &&...args) {
		return atl::detail::invoke_converted<Result>(callable, static_cast<algebra_operand_t<Args>>(args)...);
	}

	/** @brief A deleted move constructor must not hide a usable copy constructor. */
	template<typename Callable>
		requires std::is_move_constructible_v<Callable> || std::is_copy_constructible_v<Callable>
	constexpr decltype(auto) move_or_copy(Callable &callable) noexcept {
		if constexpr (std::is_move_constructible_v<Callable>)
			return std::move(callable);
		else
			return std::as_const(callable);
	}
}
