#pragma once

#include <algorithm>
#include <compare>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <memory>
#include <random>
#include <ranges>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
#include "fuzz_support.hpp"

namespace atl_test::container_fuzz {
	inline std::size_t pick(std::mt19937_64 &random, std::size_t count) {
		REQUIRE(count != 0);
		return static_cast<std::size_t>(random() % static_cast<std::uint64_t>(count));
	}

	// Same explicit default constructor as persistent_fuzz_support.hpp.
	struct explicit_default {
		int value;

		constexpr explicit explicit_default(int v = 0) noexcept : value(v) {}

		friend auto operator<=>(explicit_default const &, explicit_default const &) = default;
	};

	template<typename T>
	T value(std::uint64_t number) {
		if constexpr (std::same_as<T, std::string>)
			return std::to_string(number % 101) + std::string(80, 'x');
		else
			return T(static_cast<int>(number % 101) - 50);
	}

	struct order {
		bool reverse = false;

		template<typename T>
		bool operator()(T const &a, T const &b) const { return reverse ? b < a : a < b; }
	};

	struct indirect_order {
		bool operator()(std::unique_ptr<int> const &a, std::unique_ptr<int> const &b) const { return *a < *b; }
	};

	// Object identity, rather than payload identity, detects duplicate destruction.
	// Tracking never allocates, including while allocation failure is injected.
	struct tracked {
		static inline int live = 0, made = 0, destroyed = 0;
		static inline int copies_left = -1;
		int value = 0;
		bool alive = true;

		static void copy_point() {
			if (copies_left == 0) throw std::runtime_error("element copy");
			if (copies_left > 0) --copies_left;
		}

		explicit tracked(int v = 0) noexcept : value(v) {
			++live;
			++made;
		}

		tracked(tracked const &other) : value(other.value) {
			copy_point();
			++live;
			++made;
		}

		tracked(tracked &&other) noexcept : value(std::exchange(other.value, -1)) {
			++live;
			++made;
		}

		tracked &operator=(tracked const &other) {
			copy_point();
			value = other.value;
			return *this;
		}

		tracked &operator=(tracked &&other) noexcept {
			value = std::exchange(other.value, -1);
			return *this;
		}

		~tracked() {
			if (!alive) std::abort();
			alive = false;
			--live;
			++destroyed;
		}

		friend auto operator<=>(tracked const &a, tracked const &b) { return a.value <=> b.value; }

		friend bool operator==(tracked const &a, tracked const &b) { return a.value == b.value; }
	};

	// Drain a copy to expose every entry and verify heap order via public operations.
	// The size bound also turns cycles/duplicate nodes into finite test failures.
	template<typename H>
	auto drain(H heap) {
		std::vector<typename H::entry_type> result;
		auto const count = heap.size();
		for (std::size_t i = 0; i < count; ++i) {
			REQUIRE(!heap.empty());
			auto const top = heap.top();
			auto entry = heap.pop();
			REQUIRE(entry == top);
			result.push_back(std::move(entry));
			REQUIRE(heap.size() == count - i - 1);
		}
		REQUIRE(heap.empty());
		return result;
	}
}
