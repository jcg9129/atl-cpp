#pragma once

#include <catch2/catch.hpp>
#include <charconv>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <iterator>
#include <limits>
#include <random>
#include <ranges>
#include <string_view>
#include <system_error>
#include <type_traits>
#include <utility>
#include "audit_allocation_failure.hpp"

namespace atl_test::fuzz {
	/** @brief Read an unsigned replay setting; invalid settings fail the test. Not constexpr (environment access). */
	inline std::uint64_t setting(char const *name, std::uint64_t fallback) {
		auto const *value = std::getenv(name);
		if (value == nullptr) return fallback;
		std::string_view const input(value);
		std::uint64_t result = 0;
		auto const parsed = std::from_chars(input.data(), input.data() + input.size(), result);
		INFO(name << '=' << input);
		REQUIRE(parsed.ec == std::errc{});
		REQUIRE(parsed.ptr == input.data() + input.size());
		return result;
	}

	/** @brief Run a replayable sequence, attaching seed and step to every assertion. Not constexpr (Catch/environment). */
	template<std::invocable<std::mt19937_64 &, std::uint64_t> Step>
	void sequence(Step &&step, std::uint64_t default_iterations = 1200) {
		auto const seed = setting("ATL_FUZZ_SEED", 0x41544c);
		auto const iterations = setting("ATL_FUZZ_ITERS", default_iterations);
		std::mt19937_64 random(seed);
		for (std::uint64_t index = 0; index < iterations; ++index) {
			INFO("ATL_FUZZ_SEED=" << seed << " ATL_FUZZ_ITERS=" << iterations << " step=" << index);
			std::invoke(step, random, index);
		}
	}

	/** @brief Pick a reference to a stored element; range must be nonempty. Not constexpr (PRNG). */
	template<std::ranges::forward_range R>
	decltype(auto) alias(R &values, std::mt19937_64 &random) {
		REQUIRE(!values.empty());
		auto it = values.begin();
		auto const offset = static_cast<std::size_t>(random() % static_cast<std::uint64_t>(values.size()));
		for (std::size_t index = 0; index < offset; ++index) ++it;
		return *it;
	}

	/**
	 * @brief Check the source immediately after a move-like operation, with a documented postcondition.
	 * @note The invariant must use only operations allowed on the source by its class contract.
	 *        An explicit expectation supports range transfers that retain moved-from elements.
	 */
	template<typename Source, typename Check, typename Expected>
		requires std::invocable<Check &, Source const &> && std::invocable<Expected &, Source const &>
	void moved_from(Source const &source, Check &&check, Expected &&expected) {
		std::invoke(check, source);
		std::invoke(expected, source);
	}

	/** @brief Default move postcondition for atl containers: valid and empty. */
	template<typename Source, typename Check>
		requires std::invocable<Check &, Source const &>
	void moved_from(Source const &source, Check &&check) {
		moved_from(source, std::forward<Check>(check), [](auto const &value) {
			REQUIRE(value.empty());
			REQUIRE(value.size() == 0);
		});
	}

	/**
	 * @brief Wrap a callback with a read-only observation before and after each invocation.
	 * @note Observer returns an equality-comparable snapshot. Both callables must obey the
	 *        structure's re-entrancy contract; splaying reads require explicit support.
	 *        Reference and void callback results are preserved. Not constexpr (Catch).
	 */
	template<typename Observe, typename Callback>
		requires std::invocable<Observe &> && std::equality_comparable<std::invoke_result_t<Observe &>>
	auto reentrant_callback(Observe observe, Callback callback) {
		return [observe = std::move(observe), callback = std::move(callback)](auto &&...args) mutable -> decltype(auto) {
			auto const before = std::invoke(observe);
			if constexpr (std::is_void_v<std::invoke_result_t<Callback &, decltype(args)...>>) {
				std::invoke(callback, std::forward<decltype(args)>(args)...);
				REQUIRE(std::invoke(observe) == before);
			} else {
				decltype(auto) result = std::invoke(callback, std::forward<decltype(args)>(args)...);
				REQUIRE(std::invoke(observe) == before);
				if constexpr (std::is_reference_v<decltype(result)>)
					return std::forward<decltype(result)>(result);
				else
					return result;
			}
		};
	}

	/**
	 * @brief A callback whose structure observations are deferred until outside the operation.
	 * @note Use for contracts forbidding even reads during a visitor. Construct before traversal,
	 *        pass by reference, and call verify() afterwards. The visitor itself never observes.
	 */
	template<typename Observe, typename Callback>
	class deferred_callback {
		Observe observe_;
		Callback callback_;
		std::remove_cvref_t<std::invoke_result_t<Observe &>> before_;

	public:
		deferred_callback(Observe observe, Callback callback)
			: observe_(std::move(observe)), callback_(std::move(callback)), before_(std::invoke(observe_)) {}

		template<typename... Args>
			requires std::invocable<Callback &, Args...>
		decltype(auto) operator()(Args &&...args) {
			return std::invoke(callback_, std::forward<Args>(args)...);
		}

		void verify() { REQUIRE(std::invoke(observe_) == before_); }
	};

	/** @brief Select deferred observation when a callback must not touch the structure. */
	template<typename Observe, typename Callback>
		requires std::invocable<Observe &> && std::equality_comparable<std::invoke_result_t<Observe &>>
	auto reentrant_callback(Observe observe, Callback callback, std::false_type) {
		return deferred_callback<Observe, Callback>(std::move(observe), std::move(callback));
	}

	/**
	 * @brief Recreate state for each failing allocation, checking it after failure and on success.
	 * @note Not constexpr (global allocation injection/Catch); include in one independent executable only.
	 */
	template<std::invocable Make, typename Operation, typename Check>
		requires std::invocable<Operation &, std::invoke_result_t<Make> &> && std::invocable<Check &, std::invoke_result_t<Make> &, bool>
	std::ptrdiff_t allocation_sweep(Make &&make, Operation &&operation, Check &&check) {
		for (std::ptrdiff_t permitted = 0; permitted < (std::numeric_limits<std::ptrdiff_t>::max)(); ++permitted) {
			INFO("allocation index=" << permitted);
			auto state = std::invoke(make);
			bool const has_failed = audit_allocations::fails_after(permitted, [&] { std::invoke(operation, state); });
			std::invoke(check, state, has_failed);
			if (!has_failed) return permitted;
		}
		FAIL("allocation sweep exhausted ptrdiff_t");
		return 0;
	}
}
