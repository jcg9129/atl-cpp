#include <atl/nt/floor_sum.hpp>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include "../nt_fuzz_support.hpp"

namespace {
	namespace nf = atl_test::nt_fuzz;
	namespace ff = atl_test::fuzz;

	/** @brief Direct sum with explicit rounding down; at most 31 terms of 64-bit inputs. */
	atl::int128 direct_sum(std::int64_t count, std::int64_t modulus, std::int64_t slope, std::int64_t offset) {
		atl::int128 result = 0;
		for (std::int64_t index = 0; index < count; ++index) {
			auto const numerator = atl::int128(slope) * index + offset;
			auto quotient = numerator / modulus;
			if (numerator < 0 && numerator % modulus != 0) --quotient;
			result += quotient;
		}
		return result;
	}
}

TEST_CASE("floor sum fuzz: direct sums with signed endpoints and small lengths", "[nt][fuzz][floor_sum]") {
	ff::sequence([](auto &random, auto step) {
		auto const count = std::int64_t(step % 9 == 0 ? (step / 9) % 2 : random() % 32);
		auto const modulus = step % 3 == 0 ? 1 + std::int64_t(random() % 31) : 1 + std::int64_t(random() % std::uint64_t((std::numeric_limits<std::int64_t>::max)()));
		auto const slope = nf::integer<std::int64_t>(random, step);
		auto const offset = nf::integer<std::int64_t>(random, step / 8);
		auto const expected = direct_sum(count, modulus, slope, offset);
		auto const actual = atl::floor_sum(count, modulus, slope, offset);
		REQUIRE(actual == expected);
	});
}

TEST_CASE("floor sum fuzz: huge term counts with exact closed forms", "[nt][fuzz][floor_sum]") {
	ff::sequence([](auto &random, auto step) {
		auto const top = (std::numeric_limits<std::int64_t>::max)();
		auto const count = step % 2 == 0 ? top - std::int64_t(random() % 32) : std::int64_t(random() >> 1);
		auto const modulus = 1 + std::int64_t(random() % std::uint64_t(top));
		auto const pairs = atl::int128(count) * (count - 1) / 2;
		REQUIRE(atl::floor_sum(count, modulus, modulus, 0) == pairs);
		REQUIRE(atl::floor_sum(count, modulus, -modulus, 0) == -pairs);
		REQUIRE(atl::floor_sum(count, modulus, 0, -modulus) == -atl::int128(count));
		// For 0 <= i < n, floor((n-1)*i/n) is i-1 except at i=0.
		if (count != 0) REQUIRE(atl::floor_sum(count, count, count - 1, 0) == pairs - (count - 1));
	});
}

TEST_CASE("floor sum fuzz: staircase order against short literal words", "[nt][fuzz][floor_sum]") {
	ff::sequence([](auto &random, auto step) {
		auto const count = step % 8 == 0 ? 0u : random() % 13;
		auto const modulus = 1 + random() % 17, slope = random() % 25, offset = random() % 40;
		std::string expected(std::size_t(offset / modulus), 'U');
		for (std::uint64_t index = 1; index <= count; ++index) {
			auto const climb = (slope * index + offset) / modulus - (slope * (index - 1) + offset) / modulus;
			expected.append(std::size_t(climb), 'U');
			expected.push_back('R');
		}
		auto const concat = [](std::string const &left, std::string const &right) { return left + right; };
		auto const actual = atl::floor_staircase_product(count, modulus, slope, offset, std::string("U"), std::string("R"), std::string{}, concat);
		REQUIRE(actual == expected);
	});
}

TEST_CASE("floor sum fuzz: first residue by enumerating the entire small period", "[nt][fuzz][floor_sum]") {
	ff::sequence([](auto &random, auto step) {
		auto const modulus = 1 + random() % 96;
		auto const slope = nf::shaped(random, step, modulus), offset = nf::shaped(random, step / 10, modulus);
		auto const low = random() % modulus, high = low + random() % (modulus - low);
		std::optional<std::uint64_t> expected;
		for (std::uint64_t index = 0; index < modulus; ++index) {
			auto const residue = nf::add(nf::multiply(slope, index, modulus), offset % modulus, modulus);
			if (low <= residue && residue <= high) {
				expected = index;
				break;
			}
		}
		auto const actual = atl::first_residue_in_range(modulus, slope, offset, low, high);
		REQUIRE(actual == expected);
	});
}

TEST_CASE("floor sum fuzz: first residues and staircase counts at uint64 boundaries", "[nt][fuzz][floor_sum]") {
	ff::sequence([](auto &random, auto step) {
		auto const modulus = nf::moduli[std::size_t(step % nf::moduli.size())];
		auto const low = random() % modulus, high = low + random() % (modulus - low);
		REQUIRE(atl::first_residue_in_range(modulus, 1, 0, low, high) == low);
		REQUIRE(atl::first_residue_in_range(modulus, modulus - 1, 0, low, high) == (low == 0 ? 0u : modulus - high));
		auto const count = random();
		// The commutative counting monoid remains valid when a literal word is too long to store.
		auto const actual = atl::floor_staircase_product(count, modulus, modulus, 0, std::uint64_t(1), std::uint64_t(0), std::uint64_t(0),
														 [](std::uint64_t left, std::uint64_t right) { return left + right; });
		REQUIRE(actual == count);
	});
}
