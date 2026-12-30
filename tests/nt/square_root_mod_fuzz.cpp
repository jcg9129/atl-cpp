#include <atl/nt/mod_int.hpp>
#include <atl/nt/square_root_mod.hpp>
#include <atl/nt/square_root_mod_core.hpp>
#include <algorithm>
#include <cstdint>
#include <optional>
#include "../nt_fuzz_support.hpp"

namespace {
	namespace nf = atl_test::nt_fuzz;
	namespace ff = atl_test::fuzz;

	std::optional<std::uint64_t> direct_root(std::uint64_t input, std::uint64_t prime) {
		for (std::uint64_t candidate = 0; candidate < prime; ++candidate)
			if (candidate * candidate % prime == input) return candidate;
		return std::nullopt;
	}
}

TEMPLATE_TEST_CASE("square root fuzz: brute residues, known squares and Euler criterion", "[nt][fuzz][square_root_mod]",
				   atl::mod_int32<2>, atl::mod_int32<3>, atl::mod_int32<17>, atl::mod_int32<257>,
				   atl::mod_int32<998244353>, atl::mod_int32<1000000007>, atl::mod_int32<4294967291u>,
				   atl::mod_int64<4294967311ull>, atl::mod_int64<2305843009213693951ull>,
				   atl::mod_int64<4179340454199820289ull>, atl::mod_int64<18446744069414584321ull>,
				   atl::mod_int64<18446744073709551557ull>) {
	using RootField = TestType;
	constexpr std::uint64_t prime = RootField::mod();
	// The large 1 mod 8 primes include v2(p-1) = 23, 57 and 32.
	ff::sequence([](auto &random, auto step) {
		auto const candidate = nf::shaped(random, step, prime) % prime;
		bool const known_square = step % 2 == 0;
		auto const input = known_square ? nf::multiply(candidate, candidate, prime) : candidate;
		auto const raw = atl::square_root_mod(input, prime);
		auto const field = atl::square_root_mod(RootField(input));
		REQUIRE(field.has_value() == raw.has_value());
		if (field) REQUIRE(field->value() == *raw);
		if constexpr (prime <= 257) {
			auto const expected = direct_root(input, prime);
			REQUIRE(raw == expected);
		} else {
			bool const is_residue = input == 0 || nf::power(input, (prime - 1) / 2, prime) == 1;
			REQUIRE(raw.has_value() == is_residue);
		}
		if (known_square) {
			auto const expected = (std::min)(candidate, prime - candidate);
			REQUIRE(raw == expected);
		}
		if (raw) {
			REQUIRE(*raw <= prime / 2);
			REQUIRE(nf::multiply(*raw, *raw, prime) == input);
		}
	});
}

TEST_CASE("square root fuzz: every residue of small primes has the least brute force root", "[nt][fuzz][square_root_mod]") {
	for (auto prime : nf::trial_primes(130)) {
		for (std::uint64_t input = 0; input < prime; ++input) {
			CAPTURE(prime, input);
			auto const expected = direct_root(input, prime);
			auto const actual = atl::square_root_mod(input, prime);
			REQUIRE(actual == expected);
		}
	}
}
