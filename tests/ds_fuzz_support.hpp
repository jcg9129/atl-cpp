#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <random>
#include <ranges>
#include <type_traits>
#include <utility>
#include <vector>
#include "fuzz_support.hpp"

namespace atl_test::ds_fuzz {
	namespace fuzz = atl_test::fuzz;

	inline std::size_t index(std::mt19937_64 &random, std::size_t bound) {
		return static_cast<std::size_t>(random() % static_cast<std::uint64_t>(bound));
	}

	// A genuinely input-only, unsized range to exercise streaming dispatch.
	template<typename T>
	struct input_view : std::ranges::view_interface<input_view<T>> {
		std::vector<T> const *values;

		struct iterator {
			using value_type = T;
			using difference_type = std::ptrdiff_t;
			using iterator_concept = std::input_iterator_tag;
			std::vector<T> const *values = nullptr;
			std::size_t position = 0;

			T const &operator*() const { return (*values)[position]; }

			iterator &operator++() {
				++position;
				return *this;
			}

			void operator++(int) { ++*this; }

			bool operator==(std::default_sentinel_t) const { return position == values->size(); }
		};

		explicit input_view(std::vector<T> const &v) : values(&v) {}

		iterator begin() const { return {values, 0}; }

		std::default_sentinel_t end() const { return {}; }
	};

	// Keep the range size wider than size_t on 32-bit builds, even for cheap inputs.
	template<typename T>
	struct wide_size_view : input_view<T> {
		explicit wide_size_view(std::vector<T> const &v) : input_view<T>(v) {}

		std::uint64_t size() const { return static_cast<std::uint64_t>(this->values->size()); }
	};

	// Bias toward endpoints and duplicates without overflowing signed arithmetic.
	template<typename T>
	T value(std::mt19937_64 &random) {
		switch (random() % 8) {
		case 0:
			return (std::numeric_limits<T>::min)();
		case 1:
			return (std::numeric_limits<T>::max)();
		case 2:
			return T(0);
		case 3:
			return T(1);
		case 4:
			return static_cast<T>((std::numeric_limits<T>::min)() + T(1));
		case 5:
			return static_cast<T>((std::numeric_limits<T>::max)() - T(1));
		default:
			if constexpr (std::is_signed_v<T>)
				return static_cast<T>(static_cast<std::int64_t>(random() % 127) - 63);
			else if constexpr (sizeof(T) > sizeof(std::uint64_t))
				return (T(random()) << 64) | T(random());
			else
				return static_cast<T>(random());
		}
	}

	// Every transfer is checked immediately, including the documented empty source.
	template<typename S, typename Model, typename Check>
	void transfer(S &s, Model &model, S empty, Check check, std::uint64_t operation) {
		auto moved = [&](S const &source) { fuzz::moved_from(source, [&](S const &v) { check(v, Model{}); }); };
		switch (operation % 8) {
		case 0: {
			S copy(s);
			check(copy, model);
			break;
		}
		case 1:
			empty = s;
			check(empty, model);
			break;
		case 2: {
			S copy(std::move(s));
			moved(s);
			s = std::move(copy);
			moved(copy);
			break;
		}
		case 3:
			empty = std::move(s);
			moved(s);
			s = std::move(empty);
			moved(empty);
			break;
		case 4: {
			auto const &alias = s;
			s = alias;
			break;
		}
		case 5: {
			auto &alias = s;
			s = std::move(alias);
			model.clear();
			moved(s);
			break;
		}
		case 6:
			std::swap(s, empty);
			check(s, Model{});
			check(empty, model);
			std::swap(s, empty);
			break;
		default:
			std::swap(s, s);
			break;
		}
		check(s, model);
	}
}
