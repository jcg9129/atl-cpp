#pragma once
#include <concepts>
#include <type_traits>

namespace atl::detail {
	/** @brief A bool in an ordinary vector slot, preserving access to a real bool object. */
	struct bool_storage {
		bool value = false; ///< Stored boolean value.

		/** @brief Construct a false slot. */
		constexpr bool_storage() = default;

		/** @brief Store a boolean value. */
		constexpr bool_storage(bool initial) noexcept : value(initial) {} // NOLINT(google-explicit-constructor): a bool converts, as in a vector<bool>

		/** @brief Store the value of a bool proxy such as `std::vector<bool>::const_reference`. */
		template<typename Proxy>
			requires(!std::same_as<std::remove_cvref_t<Proxy>, bool_storage>) && (!std::is_arithmetic_v<std::remove_cvref_t<Proxy>>)
				 && std::convertible_to<Proxy const &, bool>
		constexpr bool_storage(Proxy const &proxy) noexcept(noexcept(static_cast<bool>(proxy))) // NOLINT(google-explicit-constructor): a proxy converts like its bool
			: value(static_cast<bool>(proxy)) {}

		/** @brief Read the stored bool without a vector proxy. */
		[[nodiscard]] constexpr operator bool const &() const noexcept { return value; } // NOLINT(google-explicit-constructor): reads as a bool
	};

	/** @brief Substitute an ordinary slot only for bool; leave every other type unchanged. */
	template<typename T>
	using bool_storage_t = std::conditional_t<std::is_same_v<T, bool>, bool_storage, T>;
}
