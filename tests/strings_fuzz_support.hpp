#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <random>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include "fuzz_support.hpp"

namespace atl_test::strings_fuzz {
	/** @brief Small replayable texts; each cycle includes empty, singleton and adversarial shapes. */
	inline std::vector<std::uint32_t> text(std::mt19937_64 &random, std::uint64_t step, std::size_t limit = 12) {
		auto const shape = step % 12;
		std::size_t const length = shape == 0 ? 0 : shape == 1 ? 1
															   : 2 + std::size_t(random() % (limit - 1));
		std::vector<std::uint32_t> result(length);
		std::vector<std::uint32_t> fibonacci{0}, next{0, 1};
		if (shape == 6) {
			while (next.size() < length) {
				auto combined = next;
				combined.insert(combined.end(), fibonacci.begin(), fibonacci.end());
				fibonacci = std::move(next);
				next = std::move(combined);
			}
		}
		// Concatenated binary triples: de Bruijn-like overlapping contexts, not an algorithm under test.
		constexpr std::array<std::uint32_t, 24> triples{0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 0, 1, 1, 1, 0, 1, 1, 1};
		for (std::size_t index = 0; index < length; ++index) {
			switch (shape) {
			case 2:
				result[index] = 0;
				break; // unary
			case 3:
				result[index] = std::uint32_t(random() % 2);
				break;
			case 4:
				result[index] = std::uint32_t(random() % 5);
				break;
			case 5:
				result[index] = std::uint32_t(index % 3);
				break;
			case 6:
				result[index] = next[index];
				break;
			case 7:
				result[index] = std::uint32_t(std::popcount(index) % 2);
				break; // Thue-Morse
			case 8:
				result[index] = triples[index % triples.size()];
				break;
			case 9:
				result[index] = std::uint32_t(index / 3);
				break; // runs
			case 10:
				result[index] = index % 2 == 0 ? 0u : (std::numeric_limits<std::uint32_t>::max)() - 1;
				break;
			default:
				result[index] = std::uint32_t(random() % 1'000'000);
				break;
			}
		}
		return result;
	}

	template<typename Symbol>
	std::vector<Symbol> slice(std::vector<Symbol> const &values, std::size_t start, std::size_t length) {
		return {values.begin() + std::ptrdiff_t(start), values.begin() + std::ptrdiff_t(start + length)};
	}

	/** @brief Small multisets with duplicates, nested prefixes/suffixes and independent shaped words. */
	inline auto words(std::mt19937_64 &random, std::uint64_t step) {
		std::vector<std::vector<std::uint32_t>> result;
		if (step % 12 == 0) return result;
		auto const stem = text(random, step, 8);
		result.push_back(stem);
		for (std::size_t index = 0, count = std::size_t(random() % 6); index < count; ++index) {
			auto const length = std::size_t(random() % (stem.size() + 1));
			switch (index % 4) {
			case 0:
				result.push_back(stem);
				break;
			case 1:
				result.push_back(slice(stem, 0, length));
				break;
			case 2:
				result.push_back(slice(stem, stem.size() - length, length));
				break;
			default:
				result.push_back(text(random, step + index, 8));
				break;
			}
		}
		return result;
	}

	template<typename Symbol>
	bool starts_with(std::vector<Symbol> const &word, std::vector<Symbol> const &prefix) {
		return prefix.size() <= word.size() && std::equal(prefix.begin(), prefix.end(), word.begin());
	}

	/** @brief Scan sorted words; on a miss return the query's lexicographic insertion position. */
	template<typename Symbol>
	std::pair<std::uint32_t, std::uint32_t> prefix_interval(std::vector<std::vector<Symbol>> const &sorted, std::vector<Symbol> const &query) {
		std::uint32_t begin = 0;
		while (begin < sorted.size() && std::lexicographical_compare(sorted[begin].begin(), sorted[begin].end(), query.begin(), query.end())) ++begin;
		auto end = begin;
		while (end < sorted.size() && starts_with(sorted[end], query)) ++end;
		return {begin, end};
	}

	/** @brief Compare symbols with operator<, including signed char (unlike memcmp string ordering). */
	template<typename Symbol>
	bool less(std::vector<Symbol> const &left, std::vector<Symbol> const &right) {
		return std::lexicographical_compare(left.begin(), left.end(), right.begin(), right.end());
	}

	/** @brief Scan every possible start, retaining overlaps. Empty patterns have n+1 matches. */
	template<typename Symbol>
	std::vector<std::uint32_t> positions(std::vector<Symbol> const &values, std::vector<Symbol> const &pattern) {
		std::vector<std::uint32_t> found;
		for (std::size_t start = 0; start <= values.size(); ++start)
			if (pattern.size() <= values.size() - start
				&& std::equal(pattern.begin(), pattern.end(), values.begin() + std::ptrdiff_t(start)))
				found.push_back(std::uint32_t(start));
		return found;
	}

	/** @brief Enumerate every nonempty substring once per position, across word instances. */
	template<typename Symbol>
	auto substrings(std::vector<std::vector<Symbol>> const &words) {
		std::map<std::vector<Symbol>, std::uint64_t> found;
		for (auto const &values : words)
			for (std::size_t start = 0; start < values.size(); ++start)
				for (std::size_t length = 1; length <= values.size() - start; ++length)
					++found[slice(values, start, length)];
		return found;
	}

	template<typename Symbol>
	std::uint64_t suffix_count(std::vector<std::vector<Symbol>> const &words, std::vector<Symbol> const &pattern) {
		std::uint64_t total = 0;
		for (auto const &values : words)
			if (pattern.size() <= values.size()
				&& std::equal(pattern.rbegin(), pattern.rend(), values.rbegin())) ++total;
		return total;
	}

	template<typename Symbol>
	std::size_t total_size(std::vector<std::vector<Symbol>> const &words) {
		std::size_t total = 0;
		for (auto const &values : words) total += values.size();
		return total;
	}

	/** @brief Exercise all standard character types and narrow/full-width integer alphabets. */
	template<typename Visit>
	void symbol_types(Visit visit) {
		visit.template operator()<char>();
		visit.template operator()<signed char>();
		visit.template operator()<unsigned char>();
		visit.template operator()<char8_t>();
		visit.template operator()<char16_t>();
		visit.template operator()<char32_t>();
		visit.template operator()<wchar_t>();
		visit.template operator()<std::int16_t>();
		visit.template operator()<std::int64_t>();
		visit.template operator()<std::uint64_t>();
	}

	template<typename Symbol>
	auto boundary_texts() {
		auto const minimum = (std::numeric_limits<Symbol>::lowest)();
		auto const maximum = (std::numeric_limits<Symbol>::max)();
		return std::vector<std::vector<Symbol>>{{}, {minimum}, {maximum}, {minimum, maximum, minimum, maximum, minimum}, {maximum, minimum, Symbol(0), maximum, minimum}, std::vector<Symbol>(12, maximum)};
	}

	/** @brief Boundary values plus short random shaped texts in each accepted scalar type. */
	template<typename Symbol>
	auto typed_texts() {
		auto samples = boundary_texts<Symbol>();
		std::mt19937_64 random(fuzz::setting("ATL_FUZZ_SEED", 0x41544c));
		for (std::uint64_t step = 0; step < 24; ++step) {
			std::vector<Symbol> values;
			for (auto symbol : text(random, step, 10)) {
				if (symbol == (std::numeric_limits<std::uint32_t>::max)() - 1)
					values.push_back((std::numeric_limits<Symbol>::max)());
				else if (symbol == 0 && step >= 12)
					values.push_back((std::numeric_limits<Symbol>::lowest)());
				else
					values.push_back(static_cast<Symbol>(symbol % 7));
			}
			samples.push_back(std::move(values));
		}
		return samples;
	}
}
