#pragma once
#include <concepts>
#include <cstddef>
#include <functional>
#include <ranges>
#include <type_traits>
#include <utility>

namespace atl::detail {
	/** @brief A count argument must not bypass the range deduction guides. */
	template<typename N>
	concept size_argument = std::convertible_to<N, std::size_t> && !std::ranges::range<N>;

	/**
	 * @brief Visit a named range through the ranges begin/end CPOs.
	 *
	 * The range and callable are never copied. Iterator and sentinel may have
	 * different types; dereferenced elements retain their reference category.
	 * Calling directly also preserves copy elision for yielded prvalues.
	 * Sized single-pass ranges are consumed exactly size() times, without
	 * advancing after the last used element or starting an empty range.
	 * Callers keep responsibility for the range's element-forwarding policy.
	 * @tparam R The source range type (iteration always uses its named lvalue).
	 * @tparam Visit An inlineable callable invoked once per element.
	 * @param range The source range, whose lifetime covers the traversal.
	 * @param visit The operation applied to each dereferenced iterator.
	 */
	template<std::ranges::range R, typename Visit>
	constexpr void for_each_range(R &&range, Visit &&visit) {
		if constexpr (std::ranges::sized_range<R> && !std::ranges::forward_range<R>) {
			auto const count = std::ranges::size(range);
			if (count == 0) return;
			auto it = std::ranges::begin(range);
			for (decltype(std::ranges::size(range)) i = 0; i < count; ++i) {
				if (i != 0) ++it;
				if constexpr (std::is_member_pointer_v<std::remove_cvref_t<Visit>>)
					std::invoke(visit, *it);
				else
					visit(*it);
			}
		} else {
			auto it = std::ranges::begin(range);
			auto last = std::ranges::end(range);
			for (; it != last; ++it) {
				if constexpr (std::is_member_pointer_v<std::remove_cvref_t<Visit>>)
					std::invoke(visit, *it);
				else
					visit(*it); // Preserve mandatory elision for immovable yielded prvalues.
			}
		}
	}

	/**
	 * @brief Whether a range constructor taking `R &&` may move elements out of
	 *        the range: only when `R` is an rvalue that owns its elements.
	 *
	 * A `borrowed_range` (`std::span`, `std::string_view`, `views::take` over a
	 * borrowed range) and a `std::ranges::view` (`views::filter`, which is not
	 * borrowed yet still refers to the caller's container) are excluded even as
	 * rvalues: moving through them would gut a container the caller still owns.
	 * Everything else is copied.
	 *
	 * @tparam R The range type as deduced from a forwarding parameter.
	 */
	template<std::ranges::range R>
	inline constexpr bool moves_range_elements = [] {
		if constexpr (std::is_lvalue_reference_v<R> || std::ranges::borrowed_range<R>)
			return false;
		// Check the opt-in first: view checks movable, which can re-enter a range
		// constructor's constraints while checking its enclosing type's move constructor.
		else if constexpr (std::ranges::enable_view<std::remove_cvref_t<R>>)
			return !std::ranges::view<std::remove_cvref_t<R>>;
		else
			return true;
	}();

	/**
	 * @brief The library-wide element-forwarding rule for range constructors:
	 *        @p element (obtained by iterating a range passed as `R &&`) as an
	 *        rvalue when @ref moves_range_elements<R> holds, as a const lvalue
	 *        (so it is copied) otherwise.
	 *
	 * An element the range yields by value (`range_reference_t<R>` is not a
	 * reference, e.g. from `views::transform` or `views::iota`) is a temporary the
	 * constructor already owns, so it is always forwarded as an rvalue. An element
	 * yielded as `T &&` (e.g. `views::as_rvalue`, or a transform returning
	 * `std::move(x)`) still refers to the caller's storage, so it follows the rule
	 * for its range like an lvalue element.
	 *
	 * @tparam R The range type as deduced from the constructor's forwarding parameter.
	 */
	template<std::ranges::range R, typename Element>
	[[nodiscard]] constexpr auto &&forward_element(Element &&element) noexcept {
		if constexpr (moves_range_elements<R> || !std::is_reference_v<std::ranges::range_reference_t<R>>)
			return static_cast<std::remove_reference_t<Element> &&>(element);
		else
			return std::as_const(element);
	}

	/**
	 * @brief The type @ref forward_element yields for an element of a range passed
	 *        as `R &&` — what a constraint on a range constructor should check.
	 */
	template<std::ranges::range R>
	using forwarded_element_t = decltype(atl::detail::forward_element<R>(std::declval<std::ranges::range_reference_t<R>>()));
}
