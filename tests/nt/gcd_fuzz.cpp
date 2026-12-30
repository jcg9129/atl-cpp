#include <atl/nt/gcd.hpp>
#include <atl/nt/modular.hpp>
#include <algorithm>
#include <array>
#include <limits>
#include <numeric>
#include "../nt_fuzz_support.hpp"

namespace {
	namespace nf = atl_test::nt_fuzz;
	namespace ff = atl_test::fuzz;

	// Eight 32-bit limbs let us check full 128-bit Bezout identities exactly,
	// without overflowing a signed intermediate or using atl's multiplication.
	using BezoutTestLimbs = std::array<std::uint32_t, 8>;

	BezoutTestLimbs expand(nf::two_words input) {
		return {std::uint32_t(input.low), std::uint32_t(input.low >> 32), std::uint32_t(input.high), std::uint32_t(input.high >> 32), 0, 0, 0, 0};
	}

	BezoutTestLimbs exact_product(nf::two_words first, nf::two_words second) {
		auto const first_limbs = expand(first), second_limbs = expand(second);
		BezoutTestLimbs result{};
		for (std::size_t row = 0; row < 4; ++row) {
			std::uint64_t carry = 0;
			for (std::size_t column = 0; column < 4; ++column) {
				auto const total = std::uint64_t(first_limbs[row]) * second_limbs[column] + result[row + column] + carry;
				result[row + column] = std::uint32_t(total);
				carry = total >> 32;
			}
			result[row + 4] = std::uint32_t(carry);
		}
		return result;
	}

	bool smaller(BezoutTestLimbs const &first, BezoutTestLimbs const &second) {
		return std::lexicographical_compare(first.rbegin(), first.rend(), second.rbegin(), second.rend());
	}

	BezoutTestLimbs exact_sum(BezoutTestLimbs first, BezoutTestLimbs const &second) {
		std::uint64_t carry = 0;
		for (std::size_t limb = 0; limb < first.size(); ++limb) {
			auto const total = std::uint64_t(first[limb]) + second[limb] + carry;
			first[limb] = std::uint32_t(total);
			carry = total >> 32;
		}
		REQUIRE(carry == 0u);
		return first;
	}

	BezoutTestLimbs exact_difference(BezoutTestLimbs first, BezoutTestLimbs const &second) {
		std::uint64_t borrow = 0;
		for (std::size_t limb = 0; limb < first.size(); ++limb) {
			auto const subtrahend = std::uint64_t(second[limb]) + borrow;
			auto const original = first[limb];
			first[limb] = std::uint32_t(std::uint64_t(original) - subtrahend);
			borrow = std::uint64_t(original) < subtrahend ? 1u : 0u;
		}
		REQUIRE(borrow == 0u);
		return first;
	}

	template<typename Integer>
	bool is_negative(Integer input) {
		if constexpr (atl::signed_integral<Integer>)
			return input < 0;
		else
			return false;
	}

	template<typename Integer>
	void check(Integer first, Integer second) {
		auto const first_magnitude = nf::words(nf::magnitude(first)), second_magnitude = nf::words(nf::magnitude(second));
		auto first_rest = first_magnitude, second_rest = second_magnitude;
		while (second_rest != nf::two_words{}) {
			auto const rest = nf::remainder_wide(first_rest, second_rest);
			first_rest = second_rest;
			second_rest = rest;
		}
		auto const result = atl::extended_gcd(first, second);
		auto const divisor = nf::words(result.gcd);
		REQUIRE(divisor == first_rest);
		auto const coefficient_first = nf::words(nf::magnitude(result.x)), coefficient_second = nf::words(nf::magnitude(result.y));
		auto const term_first = exact_product(first_magnitude, coefficient_first), term_second = exact_product(second_magnitude, coefficient_second);
		bool const negative_first = is_negative(first) != is_negative(result.x), negative_second = is_negative(second) != is_negative(result.y);
		BezoutTestLimbs positive{}, negative{};
		if (negative_first)
			negative = term_first;
		else
			positive = term_first;
		if (negative_second)
			negative = exact_sum(negative, term_second);
		else
			positive = exact_sum(positive, term_second);
		REQUIRE_FALSE(smaller(positive, negative));
		REQUIRE(exact_difference(positive, negative) == expand(divisor));
		if (divisor == nf::two_words{}) {
			REQUIRE(result.x == 1);
			REQUIRE(result.y == 0);
		} else {
			// |x| <= max(1, |b|/(2g)) is equivalent to |x| <= 1 or 2g|x| <= |b|.
			if (nf::less({1, 0}, coefficient_first)) {
				auto const bound_product = exact_product(divisor, coefficient_first);
				REQUIRE_FALSE(smaller(expand(second_magnitude), exact_sum(bound_product, bound_product)));
			}
			if (nf::less({1, 0}, coefficient_second)) {
				auto const bound_product = exact_product(divisor, coefficient_second);
				REQUIRE_FALSE(smaller(expand(first_magnitude), exact_sum(bound_product, bound_product)));
			}
		}
		if constexpr (sizeof(Integer) <= 8) {
			auto const plain_gcd = nf::gcd(first_magnitude.low, second_magnitude.low);
			REQUIRE(result.gcd == plain_gcd);
			// gcd.hpp exposes extended_gcd only. Check the usual gcd/lcm relation
			// in the representable unsigned domain, also used by the CRT oracle.
			REQUIRE(std::gcd(first_magnitude.low, second_magnitude.low) == plain_gcd);
			if (plain_gcd != 0 && (second_magnitude.low == 0 || first_magnitude.low / plain_gcd <= (std::numeric_limits<std::uint64_t>::max)() / second_magnitude.low))
				REQUIRE(std::lcm(first_magnitude.low, second_magnitude.low) == (first_magnitude.low / plain_gcd) * second_magnitude.low);
		}
	}
}

TEMPLATE_TEST_CASE("gcd fuzz: exact Bezout identities, coefficient bounds and all integer limits", "[nt][fuzz][gcd]",
				   signed char, unsigned char, short, unsigned short, int, unsigned, long, unsigned long,
				   long long, unsigned long long, std::size_t, atl::int128, atl::uint128) {
	using Integer = TestType;
	ff::sequence([](auto &random, auto step) {
		auto const first = nf::integer<Integer>(random, step);
		auto const second = nf::integer<Integer>(random, step / 8);
		check(first, second);
		if (step % 16 == 0) {
			check(first, Integer(0));
			check(Integer(0), first);
			check(first, first);
		}
	});
}

TEMPLATE_TEST_CASE("gcd fuzz: inverses characterized by their product", "[nt][fuzz][gcd][modular]",
				   unsigned char, unsigned short, unsigned, unsigned long, unsigned long long, std::size_t) {
	using Word = TestType;
	ff::sequence([](auto &random, auto step) {
		auto const modulus = Word(nf::moduli[std::size_t(step % nf::moduli.size())] % (std::numeric_limits<Word>::max)() + 1);
		auto const input = nf::integer<Word>(random, step);
		if (nf::gcd(input, modulus) != 1) return;
		auto const inverse = atl::inverse_mod(input, modulus);
		REQUIRE(inverse < modulus);
		REQUIRE(nf::multiply(input, inverse, modulus) == 1u % modulus);
	});
}
