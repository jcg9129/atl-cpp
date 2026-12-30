#include <atl/nt/basic.hpp>
#include <atl/nt/primality.hpp>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>
#include "../nt_fuzz_support.hpp"

namespace {
	namespace nf = atl_test::nt_fuzz;
	namespace ff = atl_test::fuzz;

	void check_factors(std::uint64_t input, std::vector<atl::prime_factor> const &expected) {
		CAPTURE(input);
		auto const actual = atl::factorization(input);
		REQUIRE(actual == expected);
		std::uint64_t rebuilt = 1, previous = 0;
		for (auto const &factor : actual) {
			REQUIRE(factor.prime > previous);
			REQUIRE(factor.exponent > 0u);
			// Trial division of a 32-bit factor needs at most 65535 candidates.
			// Larger factors in this test are explicitly known primes below.
			if (factor.prime <= (std::numeric_limits<std::uint32_t>::max)()) REQUIRE(nf::trial_prime(factor.prime));
			for (std::uint64_t copy = 0; copy < factor.exponent; ++copy) {
				REQUIRE(rebuilt <= input / factor.prime);
				rebuilt *= factor.prime;
			}
			previous = factor.prime;
		}
		REQUIRE(rebuilt == (input == 0 ? 1u : input));
	}
}

TEMPLATE_TEST_CASE("primality fuzz: trial division and multiplicities for small shaped values", "[nt][fuzz][primality]",
				   std::uint32_t, std::uint64_t, std::size_t) {
	ff::sequence([](auto &random, auto step) {
		std::uint64_t input = random() % 10'000'001;
		if (step % 5 == 0) input = step % 4; // Includes 0, 1 and 2, all accepted by both entry points.
		if (step % 5 == 1) {
			constexpr std::array<std::uint64_t, 6> bases{2, 3, 5, 17, 97, 257};
			auto const base = bases[std::size_t(random() % bases.size())];
			input = 1;
			for (auto copies = random() % 8; copies != 0 && input <= 10'000'000 / base; --copies) input *= base;
		}
		auto const narrowed = TestType(input);
		REQUIRE(atl::is_prime(narrowed) == nf::trial_prime(input));
		check_factors(narrowed, nf::trial_factors(input));
	});
}

TEST_CASE("primality fuzz: Carmichael numbers, strong pseudoprimes and full word boundaries", "[nt][fuzz][primality]") {
	// Fixed known values, including the largest uint32 and uint64 primes.
	for (std::uint64_t prime : {2ull, 3ull, 97ull, 65537ull, 4294967279ull, 4294967291ull, 4294967311ull,
								2305843009213693951ull, 4179340454199820289ull, 18446744069414584321ull, 18446744073709551557ull}) {
		CAPTURE(prime);
		REQUIRE(atl::is_prime(prime));
		check_factors(prime, {{prime, 1}});
		if (prime <= (std::numeric_limits<std::uint32_t>::max)()) REQUIRE(atl::is_prime(std::uint32_t(prime)));
	}
	for (std::uint64_t composite : {0ull, 1ull, 4ull, 561ull, 1105ull, 1729ull, 2465ull, 2821ull, 6601ull,
									41041ull, 825265ull, 321197185ull, 2047ull, 1373653ull, 25326001ull, 3215031751ull,
									4759123141ull, 2152302898747ull, 3474749660383ull, 341550071728321ull, 3825123056546413051ull,
									4294967295ull, 4294967296ull, 4294967297ull, 18446744069414584320ull,
									18446744069414584322ull, 18446744073709551556ull, 18446744073709551558ull,
									18446744073709551614ull, 18446744073709551615ull}) {
		CAPTURE(composite);
		REQUIRE_FALSE(atl::is_prime(composite));
		if (composite <= (std::numeric_limits<std::uint32_t>::max)()) REQUIRE_FALSE(atl::is_prime(std::uint32_t(composite)));
	}
	for (std::uint64_t prime : {257ull, 65537ull, 1000003ull}) {
		REQUIRE(nf::trial_prime(prime));
		check_factors(prime * prime, {{prime, 2}});
		check_factors(prime * prime * prime, {{prime, 3}});
		REQUIRE_FALSE(atl::is_prime(prime * prime));
		REQUIRE_FALSE(atl::is_prime(prime * prime * prime));
	}
	std::uint64_t const near_word = 4294967291ull;
	check_factors(near_word * near_word, {{near_word, 2}});
	check_factors(near_word * 4294967279ull, {{4294967279ull, 1}, {near_word, 1}});
	REQUIRE_FALSE(atl::is_prime(near_word * 4294967279ull));
	check_factors((std::numeric_limits<std::uint64_t>::max)(), {{3, 1}, {5, 1}, {17, 1}, {257, 1}, {641, 1}, {65537, 1}, {6700417, 1}});
}

TEST_CASE("primality fuzz: factorization allocation failures and retry", "[nt][fuzz][primality][allocation]") {
	std::uint64_t const input = std::uint64_t(2) * 2 * 3 * 257 * 1009 * 1013;
	auto const expected = nf::trial_factors(input);
	nf::sweep_vector([&] { return atl::factorization(input); }, expected);
}
