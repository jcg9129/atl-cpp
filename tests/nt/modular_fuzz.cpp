#include <atl/nt/basic.hpp>
#include <atl/nt/modular.hpp>
#include <atl/nt/power.hpp>
#include <atl/nt/static_modulus.hpp>
#include <limits>
#include <vector>
#include "../nt_fuzz_support.hpp"

namespace {
	namespace nf = atl_test::nt_fuzz;
	namespace ff = atl_test::fuzz;

	template<typename Word>
	void helpers(std::mt19937_64 &random, std::uint64_t step, Word modulus) {
		auto const raw_first = Word(nf::shaped(random, step, modulus));
		auto const raw_second = Word(nf::shaped(random, step + 3, modulus));
		auto const first = Word(raw_first % modulus), second = Word(raw_second % modulus);
		CAPTURE(sizeof(Word), modulus, raw_first, raw_second);
		REQUIRE(atl::reduce_mod(raw_first, modulus) == first);
		REQUIRE(atl::add_mod(raw_first, raw_second, modulus) == nf::add(first, second, modulus));
		REQUIRE(atl::sub_mod(raw_first, raw_second, modulus) == nf::subtract(first, second, modulus));
		REQUIRE(atl::mul_mod(raw_first, raw_second, modulus) == nf::multiply(first, second, modulus));
		REQUIRE(atl::add_mod_unchecked(first, second, modulus) == nf::add(first, second, modulus));
		REQUIRE(atl::sub_mod_unchecked(first, second, modulus) == nf::subtract(first, second, modulus));
		REQUIRE(atl::mul_mod_unchecked(first, second, modulus) == nf::multiply(first, second, modulus));
		REQUIRE(atl::mul_mod_binary(first, second, modulus) == nf::multiply(first, second, modulus));
		REQUIRE(atl::neg_mod(first, modulus) == nf::subtract(0, first, modulus));
		REQUIRE(atl::incr_mod(first, modulus) == nf::add(first, 1u % modulus, modulus));
		REQUIRE(atl::decr_mod(first, modulus) == nf::subtract(first, 1u % modulus, modulus));
		auto const exp = nf::exponent(random, step);
		REQUIRE(atl::pow_mod(raw_first, exp, modulus) == nf::power(first, exp, modulus));
		if (nf::gcd(raw_first, modulus) == 1) {
			auto const inverse = atl::inverse_mod(raw_first, modulus);
			REQUIRE(inverse < modulus);
			REQUIRE(nf::multiply(first, inverse, modulus) == 1u % modulus);
		}
		if constexpr (sizeof(Word) <= 4) {
			atl::barrett const reducer{atl::uint32(modulus)};
			REQUIRE(reducer.mod() == modulus);
			REQUIRE(reducer.mul(first, second) == nf::multiply(first, second, modulus));
		} else {
			atl::barrett64 const reducer{atl::uint64(modulus)};
			REQUIRE(reducer.mod() == modulus);
			REQUIRE(reducer.mul(first, second) == nf::multiply(first, second, modulus));
		}
	}
}

TEMPLATE_TEST_CASE_SIG("modular fuzz: helpers and Barrett over the full word range", "[nt][fuzz][modular]",
					   ((std::uint64_t Modulus), Modulus),
					   1, 2, 3, 4, 6, 9, 17, 998244353, 1000000007, 1073741789, 1073741823, 1073741824, 1073741827,
					   2147483647, 2147483648, 4294967291, 4294967295,
					   std::uint64_t(4294967296ull), std::uint64_t(2305843009213693951ull), std::uint64_t(4611686018427387903ull),
					   std::uint64_t(4611686018427387904ull), std::uint64_t(4611686018427387905ull), 9223372036854775783ull,
					   std::uint64_t(9223372036854775808ull), std::uint64_t(9223372036854775809ull), 18446744073709551557ull, 18446744073709551615ull) {
	ff::sequence([](auto &random, auto step) {
		helpers(random, step, Modulus);
		using Plain = atl::static_modulus<Modulus>;
		auto const first = nf::shaped(random, step, Modulus) % Modulus, second = nf::shaped(random, step + 3, Modulus) % Modulus;
		REQUIRE(Plain::to_form(first) == first);
		REQUIRE(Plain::from_form(first) == first);
		REQUIRE(Plain::one() == 1u % Modulus);
		REQUIRE(Plain::add(first, second) == nf::add(first, second, Modulus));
		REQUIRE(Plain::sub(first, second) == nf::subtract(first, second, Modulus));
		REQUIRE(Plain::mul(first, second) == nf::multiply(first, second, Modulus));
		REQUIRE(Plain::neg(first) == nf::subtract(0, first, Modulus));
		REQUIRE(Plain::incr(first) == nf::add(first, 1u % Modulus, Modulus));
		REQUIRE(Plain::decr(first) == nf::subtract(first, 1u % Modulus, Modulus));
		auto const exp = nf::exponent(random, step);
		REQUIRE(Plain::power(first, exp) == nf::power(first, exp, Modulus));
		if (nf::gcd(first, Modulus) == 1) {
			auto const inverse = Plain::inverse(first);
			REQUIRE(inverse < Modulus);
			REQUIRE(nf::multiply(first, inverse, Modulus) == 1u % Modulus);
		}
		if constexpr ((Modulus >> 32) == 0) helpers(random, step, std::uint32_t(Modulus));
	});
}

TEST_CASE("modular fuzz: reduction from every accepted integer spelling", "[nt][fuzz][modular]") {
	nf::integer_types([]<typename Integer>() {
		ff::sequence([](auto &random, auto step) {
			auto const source = nf::integer<Integer>(random, step);
			for (auto modulus : nf::moduli) {
				REQUIRE(atl::reduce_mod(source, modulus) == nf::normalize(source, modulus));
				if (modulus <= (std::numeric_limits<std::uint32_t>::max)())
					REQUIRE(atl::reduce_mod(source, std::uint32_t(modulus)) == nf::normalize(source, modulus));
			}
		});
	});
}

TEST_CASE("modular fuzz: portable reference product and division agree with native arithmetic", "[nt][fuzz][oracle]") {
	ff::sequence([](auto &random, auto step) {
		auto const first = nf::shaped(random, step, 17), second = nf::shaped(random, step + 3, 17);
		auto const modulus = nf::moduli[std::size_t(step % nf::moduli.size())];
		auto const full = nf::product(first, second);
		auto const rest = nf::portable_remainder(full, modulus);
		REQUIRE(rest == nf::multiply(first, second, modulus));
#if ATL_HAS_INT128
		auto const native = __uint128_t(first) * second;
		REQUIRE(full.low == std::uint64_t(native));
		REQUIRE(full.high == std::uint64_t(native >> 64));
#endif
		REQUIRE(nf::remainder_wide(full, {modulus, 0}) == nf::two_words{rest, 0});
	});
}

TEMPLATE_TEST_CASE("power fuzz: unsigned products wrap, including promoted narrow operands", "[nt][fuzz][power]",
				   unsigned char, unsigned short, unsigned, unsigned long, unsigned long long, std::size_t) {
	using Word = TestType;
	ff::sequence([](auto &random, auto step) {
		auto const base = nf::integer<Word>(random, step);
		auto const exp = random() % 80;
		Word expected = 1;
		for (std::uint64_t index = 0; index < exp; ++index)
			expected = Word(nf::product(std::uint64_t(expected), std::uint64_t(base)).low);
		REQUIRE(atl::power(base, exp) == expected);
		REQUIRE(atl::power(base, exp, Word(1)) == expected);
		auto const huge = nf::exponent(random, step);
		REQUIRE(atl::power(Word(0), huge) == (huge == 0 ? Word(1) : Word(0)));
		REQUIRE(atl::power(Word(1), huge) == Word(1));
		REQUIRE(atl::power((std::numeric_limits<Word>::max)(), huge) == (huge % 2 == 0 ? Word(1) : (std::numeric_limits<Word>::max)()));
	});
}

TEMPLATE_TEST_CASE("power fuzz: signed representable powers and no unused final square", "[nt][fuzz][power]",
				   signed char, short, int, long, long long) {
	using Signed = TestType;
	ff::sequence([](auto &random, auto step) {
		auto const base = Signed(std::int64_t(random() % 15) - 7);
		auto const requested = random() % 64;
		Signed expected = 1;
		std::uint64_t exp = 0;
		while (exp < requested) {
			bool const negative = (expected < 0) != (base < 0);
			auto const limit = negative ? std::uint64_t(nf::magnitude((std::numeric_limits<Signed>::min)())) : std::uint64_t((std::numeric_limits<Signed>::max)());
			auto const factor = std::uint64_t(nf::magnitude(base));
			if (factor != 0 && std::uint64_t(nf::magnitude(expected)) > limit / factor) break;
			expected = Signed(std::int64_t(expected) * base);
			++exp;
		}
		REQUIRE(atl::power(base, exp) == expected);
		auto const endpoint = nf::integer<Signed>(random, step);
		REQUIRE(atl::power(endpoint, 1u) == endpoint);
		REQUIRE(atl::power(endpoint, 0u, Signed(1)) == Signed(1));
		auto const huge = nf::exponent(random, step);
		REQUIRE(atl::power(Signed(-1), huge) == (huge % 2 == 0 ? Signed(1) : Signed(-1)));
	});
}

TEST_CASE("basic fuzz: primality and factorization against small trial division", "[nt][fuzz][basic]") {
	ff::sequence([](auto &random, auto step) {
		auto const input = step % 8 == 0 ? step % 2 : random() % 100000;
		auto remaining = input;
		std::vector<atl::prime_factor> expected;
		for (std::uint64_t divisor = 2; divisor <= remaining / divisor; ++divisor) {
			std::uint64_t count = 0;
			while (remaining % divisor == 0) {
				remaining /= divisor;
				++count;
			}
			if (count != 0) expected.push_back({divisor, count});
		}
		if (remaining > 1) expected.push_back({remaining, 1});
		REQUIRE(atl::factorization(input) == expected);
		bool const prime = expected.size() == 1 && expected[0].prime == input && expected[0].exponent == 1;
		REQUIRE(atl::is_prime(input) == prime);
	});
}

TEMPLATE_TEST_CASE_SIG("modular fuzz: every free helper with 128-bit moduli", "[nt][fuzz][modular][wide]",
					   ((atl::uint128 Modulus), Modulus), nf::wide_even, nf::wide_odd, nf::wide_full) {
	auto const modulus = nf::words(Modulus);
	ff::sequence([&](auto &random, auto step) {
		auto const raw_first = nf::integer<atl::uint128>(random, step), raw_second = nf::integer<atl::uint128>(random, step + 3);
		auto const first = nf::remainder_wide(nf::words(raw_first), modulus), second = nf::remainder_wide(nf::words(raw_second), modulus);
		auto const left = nf::library_bits(first), right = nf::library_bits(second);
		REQUIRE(nf::words(atl::reduce_mod(raw_first, Modulus)) == first);
		REQUIRE(nf::words(atl::add_mod(raw_first, raw_second, Modulus)) == nf::add_wide(first, second, modulus));
		REQUIRE(nf::words(atl::sub_mod(raw_first, raw_second, Modulus)) == nf::subtract_wide(first, second, modulus));
		REQUIRE(nf::words(atl::mul_mod(raw_first, raw_second, Modulus)) == nf::multiply_wide(first, second, modulus));
		REQUIRE(nf::words(atl::add_mod_unchecked(left, right, Modulus)) == nf::add_wide(first, second, modulus));
		REQUIRE(nf::words(atl::sub_mod_unchecked(left, right, Modulus)) == nf::subtract_wide(first, second, modulus));
		REQUIRE(nf::words(atl::mul_mod_unchecked(left, right, Modulus)) == nf::multiply_wide(first, second, modulus));
		REQUIRE(nf::words(atl::mul_mod_binary(left, right, Modulus)) == nf::multiply_wide(first, second, modulus));
		REQUIRE(nf::words(atl::neg_mod(left, Modulus)) == nf::subtract_wide({}, first, modulus));
		REQUIRE(nf::words(atl::incr_mod(left, Modulus)) == nf::add_wide(first, {1, 0}, modulus));
		REQUIRE(nf::words(atl::decr_mod(left, Modulus)) == nf::subtract_wide(first, {1, 0}, modulus));
		auto const exp = nf::exponent(random, step);
		REQUIRE(nf::words(atl::pow_mod(raw_first, exp, Modulus)) == nf::power_wide(first, exp, modulus));
		if (nf::gcd_wide(first, modulus) == nf::two_words{1, 0}) {
			auto const inverse = atl::inverse_mod(raw_first, Modulus);
			REQUIRE(inverse < Modulus);
			REQUIRE(nf::multiply_wide(first, nf::words(inverse), modulus) == nf::two_words{1, 0});
		}
	});
}

TEST_CASE("power fuzz: 128-bit signed endpoints and unsigned wrapping", "[nt][fuzz][power][wide]") {
	ff::sequence([](auto &random, auto step) {
		auto const base = nf::integer<atl::uint128>(random, step);
		auto const exp = random() % 16;
		nf::two_words expected{1, 0};
		auto const base_bits = nf::words(base);
		for (std::uint64_t index = 0; index < exp; ++index) {
			auto const low_product = nf::product(expected.low, base_bits.low);
			expected = {low_product.low, low_product.high + expected.high * base_bits.low + expected.low * base_bits.high};
		}
		REQUIRE(nf::words(atl::power(base, exp)) == expected);
		REQUIRE(nf::words(atl::power(base, exp, atl::uint128(1))) == expected);
		auto const signed_base = nf::integer<atl::int128>(random, step);
		REQUIRE(atl::power(signed_base, 1u) == signed_base);
		REQUIRE(atl::power(signed_base, 0u) == atl::int128(1));
		// These fit, but the unused final squares would overflow signed int128.
		REQUIRE(atl::power(atl::int128(-2), 127u) == (std::numeric_limits<atl::int128>::min)());
		REQUIRE(atl::power(atl::int128(2), 126u) == atl::int128(atl::uint128(1) << 126));
	});
}
