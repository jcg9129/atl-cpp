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
	void sequence(Step &&step) {
		auto const seed = setting("ATL_FUZZ_SEED", 0x41544c);
		auto const iterations = setting("ATL_FUZZ_ITERS", 1200);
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
	 * @brief Recreate state for each failing allocation, checking it after failure and on success.
	 * @note Not constexpr (global allocation injection/Catch); include in one independent executable only.
	 */
	template<std::invocable Make, typename Operation, typename Check>
		requires std::invocable<Operation &, std::invoke_result_t<Make> &> && std::invocable<Check &, std::invoke_result_t<Make> const &, bool>
	std::ptrdiff_t allocation_sweep(Make &&make, Operation &&operation, Check &&check) {
		for (std::ptrdiff_t permitted = 0; permitted < (std::numeric_limits<std::ptrdiff_t>::max)(); ++permitted) {
			INFO("allocation index=" << permitted);
			auto state = std::invoke(make);
			bool const has_failed = audit_allocations::fails_after(permitted, [&] { std::invoke(operation, state); });
			std::invoke(check, std::as_const(state), has_failed);
			if (!has_failed) return permitted;
		}
		FAIL("allocation sweep exhausted ptrdiff_t");
		return 0;
	}
}
