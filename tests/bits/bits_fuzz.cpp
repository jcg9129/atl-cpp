#include <atl/bits/bitlow.hpp>
#include <atl/bits/next_bits_combination.hpp>
#include <atl/types/int128.hpp>
#include <array>
#include <bit>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <tuple>
#include <vector>
#include "../fuzz_support.hpp"

namespace {
	namespace fz = atl_test::fuzz;
	using bit_words = std::tuple<unsigned char, unsigned short, unsigned int, unsigned long, unsigned long long, atl::uint128, atl::detail::software_uint128>;

	template<typename Word>
	Word scan_lowest(Word input) {
		for (std::size_t bit = 0; bit < sizeof(Word) * CHAR_BIT; ++bit) {
			auto const mask = Word(Word(1) << bit);
			if ((input & mask) != 0) return mask;
		}
		return 0;
	}

	// Represent a subset by its sorted bit positions. Move the first movable
	// position up one, resetting all earlier positions to 0,1,... .
	template<typename Word>
	Word scan_successor(Word input) {
		constexpr std::size_t width = sizeof(Word) * CHAR_BIT;
		std::array<std::size_t, width> positions{};
		std::size_t count = 0;
		for (std::size_t bit = 0; bit < width; ++bit)
			if ((input & Word(Word(1) << bit)) != 0) positions[count++] = bit;
		for (std::size_t index = 0; index < count; ++index) {
			auto const next = index + 1 == count ? width : positions[index + 1];
			if (positions[index] + 1 >= next) continue;
			++positions[index];
			for (std::size_t earlier = 0; earlier < index; ++earlier) positions[earlier] = earlier;
			Word result = 0;
			for (std::size_t chosen = 0; chosen < count; ++chosen) result |= Word(Word(1) << positions[chosen]);
			return result;
		}
		return 0;
	}

	template<typename Word>
	void check_word(Word input) {
		REQUIRE(atl::lowest_one(input) == scan_lowest(input));
		REQUIRE(atl::next_bits_combination(input) == scan_successor(input));
		REQUIRE(atl::lowest_one<Word const>(input) == scan_lowest(input));
		REQUIRE(atl::next_bits_combination<Word const>(input) == scan_successor(input));
	}
}

TEMPLATE_LIST_TEST_CASE("bits fuzz: every unsigned width against position loops", "[bits][fuzz]", bit_words) {
	using word_type = TestType;
	constexpr std::size_t width = sizeof(word_type) * CHAR_BIT;
	check_word(word_type(0));
	check_word(word_type(1));
	check_word(word_type(~word_type(0)));
	for (std::size_t bit = 0; bit < width; ++bit) {
		auto const power = word_type(word_type(1) << bit);
		check_word(power);
		check_word(word_type(power - 1));
		check_word(word_type(~power));
	}
	fz::sequence([](auto &random, auto) {
		word_type value = word_type(random());
		if constexpr (sizeof(word_type) > 8) value = word_type((value << 64) | word_type(random()));
		check_word(value);
	},
				 1000);
}

TEMPLATE_LIST_TEST_CASE("bits fuzz: all small k-subsets in increasing numeric order", "[bits][fuzz]", bit_words) {
	using word_type = TestType;
	fz::sequence([](auto &random, auto) {
		unsigned const width = unsigned(random() % 9);
		unsigned const limit = 1u << width;
		for (unsigned count = 0; count <= width; ++count) {
			std::vector<unsigned> expected;
			for (unsigned mask = 0; mask < limit; ++mask)
				if (unsigned(std::popcount(mask)) == count) expected.push_back(mask);
			std::vector<unsigned> actual;
			word_type current = count == 0 ? word_type(0) : word_type((1u << count) - 1);
			if (count == 0)
				actual.push_back(0);
			else {
				while (current != 0 && unsigned(current) < limit) {
					actual.push_back(unsigned(current));
					REQUIRE(actual.size() <= expected.size());
					current = atl::next_bits_combination(current);
				}
			}
			REQUIRE(actual == expected);
		}
	},
				 1000);
}

TEST_CASE("bits fuzz: scalar helpers do not allocate", "[bits][fuzz][allocation]") {
	auto const allocations = fz::allocation_sweep([] { return std::array<std::uint64_t, 2>{}; }, [](auto &result) {
		result[0] = atl::lowest_one(std::uint64_t(48));
		result[1] = atl::next_bits_combination(std::uint64_t(48)); }, [](auto const &result, bool failed) {
		REQUIRE_FALSE(failed);
		REQUIRE(result[0] == 16u);
		REQUIRE(result[1] == 65u); });
	REQUIRE(allocations == 0);
}
