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

	/** @brief Convert a result while argument-conversion temporaries are still alive.
	 * Scalar references other than std::identity results are materialized too: even an exact-type reference can
	 * designate a subobject of an implicitly converted operand. Exact class-type
	 * references retain their category to avoid extra payload copies in hot paths;
	 * these must refer to original operands or other storage outliving the call,
	 * never to argument-conversion temporaries. Member pointers use std::invoke
	 * and must not borrow from argument-conversion temporaries, even for scalars. */
	template<typename Result, typename Callable, typename... Args>
		requires std::invocable<Callable, Args...> && std::convertible_to<std::invoke_result_t<Callable, Args...>, Result>
	constexpr decltype(auto) invoke_converted(Callable &&callable, Args &&...args) {
		using returned = std::invoke_result_t<Callable, Args...>;
		constexpr bool preserve = std::is_reference_v<returned> && std::same_as<std::remove_cvref_t<returned>, Result> && (std::is_class_v<Result> || std::is_union_v<Result> || std::same_as<std::remove_cvref_t<Callable>, std::identity>);
		if constexpr (std::is_member_pointer_v<std::remove_cvref_t<Callable>>) {
			if constexpr (preserve)
				return std::invoke(std::forward<Callable>(callable), std::forward<Args>(args)...);
			else
				return static_cast<Result>(std::invoke(std::forward<Callable>(callable), std::forward<Args>(args)...));
		} else if constexpr (preserve)
			return std::forward<Callable>(callable)(std::forward<Args>(args)...);
		else
			return static_cast<Result>(std::forward<Callable>(callable)(std::forward<Args>(args)...));
	}

	/** @brief Evaluate operand producers directly in the call expression, preserving
	 * mandatory elision for nested by-value algebra operations. Producers return
	 * const references for named operands and values for fresh summaries.
	 * Materialize reference results if any producer returns a temporary. Exact
	 * class references into converted operands have the same lifetime precondition
	 * as invoke_converted when all producers return references. */
	template<typename Result, typename Callable, typename... Produce>
	constexpr decltype(auto) evaluate_algebra(Callable const &callable, Produce &&...produce) {
		using returned = std::invoke_result_t<Callable const &, std::invoke_result_t<Produce &>...>;
		constexpr bool preserve = std::is_reference_v<returned> && std::same_as<std::remove_cvref_t<returned>, Result> && (std::is_class_v<Result> || std::is_union_v<Result>) && (std::is_reference_v<std::invoke_result_t<Produce &>> && ...);
		if constexpr (std::is_member_pointer_v<Callable>) {
			if constexpr (preserve)
				return std::invoke(callable, produce()...);
			else
				return static_cast<Result>(std::invoke(callable, produce()...));
		} else if constexpr (preserve)
			return callable(produce()...);
		else
			return static_cast<Result>(callable(produce()...));
	}

	/** @brief The category an algebra operand is passed with: a named operand as a const lvalue,
	 * a temporary as an rvalue so by-value parameters can take it over. */
	template<typename Arg>
	using algebra_operand_t = std::conditional_t<std::is_lvalue_reference_v<Arg>, std::remove_reference_t<Arg> const &, Arg &&>;

	/** @brief Invoke an algebra with const named operands and moved temporaries, converting differing result types.
	 * Scalar references that can involve conversions are materialized; exact class references require stable referents. */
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
