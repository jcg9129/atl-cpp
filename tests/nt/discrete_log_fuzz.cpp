#include <atl/nt/discrete_log.hpp>
#include <atl/nt/multiplicative_order.hpp>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>
#include "../nt_fuzz_support.hpp"

namespace {
	namespace nf = atl_test::nt_fuzz;
	namespace ff = atl_test::fuzz;

	/** @brief Stop at the first repeated residue: every later power repeats the same tail. */
	std::optional<std::uint64_t> direct_log(std::uint64_t base, std::uint64_t target, std::uint64_t modulus) {
		std::vector<bool> visited(std::size_t(modulus), false);
		std::uint64_t residue = 1 % modulus;
		for (std::uint64_t exponent = 0; !visited[std::size_t(residue)]; ++exponent) {
			if (residue == target % modulus) return exponent;
			visited[std::size_t(residue)] = true;
			residue = residue * (base % modulus) % modulus;
		}
		return std::nullopt;
	}

	std::uint64_t direct_order(std::uint64_t base, std::uint64_t modulus) {
		std::uint64_t residue = 1 % modulus;
		for (std::uint64_t exponent = 1; exponent <= modulus; ++exponent) {
			residue = residue * (base % modulus) % modulus;
			if (residue == 1 % modulus) return exponent;
		}
		FAIL("unit powers must return to one within the modulus");
		return 0;
	}
}

TEMPLATE_TEST_CASE("discrete log fuzz: least exponents including nonunits and unreduced inputs", "[nt][fuzz][discrete_log]",
				   std::uint32_t, std::uint64_t, std::size_t) {
	ff::sequence([](auto &random, auto step) {
		auto const modulus = TestType(step % 8 == 0 ? 1 : 1 + random() % 160);
		auto const base = TestType(step % 8 == 1 ? 0 : nf::integer<TestType>(random, step));
		auto const target = TestType(step % 8 == 2 ? 1 : nf::integer<TestType>(random, step / 8));
		auto const expected = direct_log(base, target, modulus);
		auto const actual = atl::discrete_log(base, target, modulus);
		REQUIRE(actual == expected);
		std::uint64_t unit = base % modulus;
		while (nf::gcd(unit, modulus) != 1) ++unit;
		auto const expected_order = direct_order(unit, modulus);
		auto const actual_order = atl::multiplicative_order(unit, modulus);
		REQUIRE(actual_order == expected_order);
	});
}

TEST_CASE("discrete log fuzz: least primitive roots by enumerating unit powers", "[nt][fuzz][multiplicative_order]") {
	auto const primes = nf::trial_primes(200);
	ff::sequence([&](auto &random, auto) {
		auto const prime = primes[std::size_t(random() % primes.size())];
		std::uint64_t expected = 1;
		while (direct_order(expected, prime) != prime - 1) ++expected;
		REQUIRE(atl::primitive_root(prime) == expected);
		auto const base = 1 + random() % (prime - 1);
		auto const expected_order = direct_order(base, prime);
		auto const actual_order = atl::multiplicative_order(base, prime);
		REQUIRE(actual_order == expected_order);
	});
}

TEST_CASE("discrete log fuzz: short known cycles across full width arithmetic engines", "[nt][fuzz][discrete_log]") {
	// Orders at most two avoid large baby-step tables even at the uint64 limit.
	for (std::uint64_t modulus : {std::uint64_t(1), std::uint64_t(2), std::uint64_t(4294967291ull),
								  std::uint64_t(1) << 32, (std::uint64_t(1) << 32) + 1, std::uint64_t(1) << 63,
								  std::uint64_t(18446744073709551557ull), (std::numeric_limits<std::uint64_t>::max)()}) {
		CAPTURE(modulus);
		REQUIRE(atl::discrete_log(0, 1, modulus) == 0u);
		REQUIRE(atl::discrete_log(0, 0, modulus) == (modulus == 1 ? 0u : 1u));
		REQUIRE(atl::multiplicative_order(1, modulus) == 1u);
		REQUIRE(atl::multiplicative_order(modulus - 1, modulus) == (modulus <= 2 ? 1u : 2u));
		REQUIRE(atl::discrete_log(modulus - 1, modulus - 1, modulus) == (modulus <= 2 ? 0u : 1u));
		if (modulus > 2) {
			REQUIRE_FALSE(atl::discrete_log(0, 2, modulus));
			REQUIRE_FALSE(atl::discrete_log(1, 0, modulus));
			REQUIRE_FALSE(atl::discrete_log(modulus - 1, 0, modulus));
		}
	}
	// Powers of two lose one factor per step: least solutions include the full nonunit tail.
	for (unsigned bits : {1u, 2u, 31u, 32u, 40u, 63u}) {
		auto const modulus = std::uint64_t(1) << bits;
		for (unsigned exponent = 0; exponent < bits; ++exponent) {
			auto const target = std::uint64_t(1) << exponent;
			REQUIRE(atl::discrete_log(2, target, modulus) == exponent);
		}
		REQUIRE(atl::discrete_log(2, 0, modulus) == bits);
		if (bits > 1) REQUIRE_FALSE(atl::discrete_log(2, 3, modulus));
	}
}
