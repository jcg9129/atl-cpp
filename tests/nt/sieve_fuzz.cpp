#include <atl/nt/multiplicative.hpp>
#include <atl/nt/sieve.hpp>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>
#include "../nt_fuzz_support.hpp"

namespace {
	namespace nf = atl_test::nt_fuzz;
	namespace ff = atl_test::fuzz;

	auto const mobius_rule = [](atl::uint64, atl::uint64 exponent, atl::uint64, std::vector<int> const &) {
		return exponent == 1 ? -1 : 0;
	};

	struct multiplicative_model {
		std::uint64_t phi = 1, count = 1, sum = 1, sigma = 1;
		int mu = 1;
	};

	multiplicative_model model(std::uint64_t input, std::uint64_t degree) {
		multiplicative_model result;
		result.phi = input;
		for (auto const &factor : nf::trial_factors(input)) {
			result.phi = result.phi / factor.prime * (factor.prime - 1);
			result.count *= factor.exponent + 1;
			result.mu *= factor.exponent == 1 ? -1 : 0;
			std::uint64_t prime_power = 1, geometric = 1, power_geometric = 1;
			for (std::uint64_t copy = 0; copy < factor.exponent; ++copy) {
				prime_power *= factor.prime;
				geometric += prime_power;
				std::uint64_t term = 1;
				for (std::uint64_t power_index = 0; power_index < degree; ++power_index) term *= prime_power;
				power_geometric += term;
			}
			result.sum *= geometric;
			result.sigma *= power_geometric;
		}
		return result;
	}

	void check_sieve(atl::sieve const &table, std::vector<atl::uint32> const &expected) {
		REQUIRE(table.primes() == expected);
		for (std::size_t input = 0; input < table.size(); ++input) REQUIRE(table.is_prime(input) == nf::trial_prime(input));
	}
}

TEST_CASE("sieve fuzz: lists, least factors, divisors and rebuilds against trial division", "[nt][fuzz][sieve]") {
	atl::sieve reusable(0);
	ff::sequence([&](auto &random, auto step) {
		auto const bound = std::size_t(step % 8 == 0 ? (step / 8) % 4 : random() % 96);
		auto const expected = nf::trial_primes(bound);
		auto const listed = atl::prime_range(bound);
		REQUIRE(listed == expected);
		atl::sieve const fresh(bound);
		reusable = fresh;
		REQUIRE(reusable.size() == bound);
		check_sieve(reusable, expected);
		auto const info = atl::sieve_info(bound);
		REQUIRE(info.size() == bound);
		if (bound > 0) REQUIRE(info[0] == atl::sieve_item_info{0, 0, 0});
		if (bound > 1) REQUIRE(info[1] == atl::sieve_item_info{1, 0, 1});
		// One independently factored query per build keeps the random sequence short.
		if (bound <= 1) return;
		auto const input = std::size_t(1 + random() % (bound - 1));
		auto const factors = nf::trial_factors(input);
		auto const actual = reusable.factorization(input);
		REQUIRE(std::ranges::equal(actual, factors));
		std::vector<atl::uint32> bases;
		for (auto const &factor : factors) bases.push_back(atl::uint32(factor.prime));
		auto const actual_bases = reusable.prime_factors(input);
		REQUIRE(std::ranges::equal(actual_bases, bases));
		auto const divisors = reusable.divisors(input);
		REQUIRE(divisors == nf::trial_divisors(std::uint32_t(input)));
		if (input > 1) {
			auto const &least = factors.front();
			std::uint64_t prime_power = 1;
			for (std::uint64_t copy = 0; copy < least.exponent; ++copy) prime_power *= least.prime;
			REQUIRE(reusable.min_prime_factor(input) == least.prime);
			REQUIRE(info[input] == atl::sieve_item_info{atl::uint32(least.prime), atl::uint32(least.exponent), atl::uint32(prime_power)});
		}
	});
}

TEST_CASE("sieve fuzz: multiplicative tables against trial-factor products", "[nt][fuzz][multiplicative]") {
	ff::sequence([](auto &random, auto step) {
		auto const bound = std::size_t(step % 8 == 0 ? (step / 8) % 4 : random() % 64);
		auto const degree = random() % 5;
		auto const phi = atl::euler_totient_range(bound);
		auto const counts = atl::divisor_count_range(bound);
		auto const sums = atl::divisor_sum_range(bound);
		auto const sigma = atl::divisor_power_sum_range<std::uint64_t>(bound, degree);
		// Mu is expressed through the generic callback; there is no named mu API.
		auto const mu = atl::multiplicative_fn_range<int>(bound, mobius_rule);
		REQUIRE(phi.size() == bound);
		REQUIRE(counts.size() == bound);
		REQUIRE(sums.size() == bound);
		REQUIRE(sigma.size() == bound);
		REQUIRE(mu.size() == bound);
		if (bound != 0) {
			REQUIRE(phi[0] == 0u);
			REQUIRE(counts[0] == 0u);
			REQUIRE(sums[0] == 0u);
			REQUIRE(sigma[0] == 0u);
			REQUIRE(mu[0] == 0);
		}
		for (std::size_t input = 1; input < bound; ++input) {
			auto const expected = model(input, degree);
			REQUIRE(phi[input] == expected.phi);
			REQUIRE(counts[input] == expected.count);
			REQUIRE(sums[input] == expected.sum);
			REQUIRE(sigma[input] == expected.sigma);
			REQUIRE(mu[input] == expected.mu);
		}
		auto const rebuilt = atl::divisor_power_sum_range<std::uint64_t>(bound + 7, degree);
		REQUIRE(std::equal(sigma.begin(), sigma.end(), rebuilt.begin()));
	});
}

TEST_CASE("sieve fuzz: segmented enumeration across block and prime-square edges", "[nt][fuzz][sieve]") {
	auto const all_primes = nf::trial_primes(262150);
	for (std::size_t bound : {361u, 362u, 131071u, 131072u, 131073u, 131074u, 262143u, 262144u, 262145u, 262146u}) {
		CAPTURE(bound);
		auto const stop = std::lower_bound(all_primes.begin(), all_primes.end(), bound);
		std::vector<atl::uint32> const expected(all_primes.begin(), stop);
		auto const actual = atl::prime_range(bound);
		REQUIRE(actual == expected);
	}
	// List length is the available prime-count interface (pi(1000) = 168).
	auto const thousand = atl::prime_range(1001);
	REQUIRE(thousand.size() == 168u);
}

TEST_CASE("sieve fuzz: every allocating build and query survives allocation failures", "[nt][fuzz][sieve][allocation]") {
	std::size_t const bound = 97;
	auto const primes = nf::trial_primes(bound);
	for (unsigned mode = 0; mode < 3; ++mode) {
		atl::sieve const source(bound);
		auto const perform = [&](auto &state) {
			if (mode == 0) {
				atl::sieve next(bound);
				state.swap(next);
			} else if (mode == 1) {
				atl::sieve next(source);
				state.swap(next);
			} else
				state = source;
		};
		ff::allocation_sweep([] { return atl::sieve(8); }, perform, [&](auto &state, bool failed) {
			REQUIRE(state.size() == (failed ? 8u : bound));
			check_sieve(state, failed ? nf::trial_primes(8) : primes);
			check_sieve(source, primes);
			perform(state);
			REQUIRE(state.size() == bound);
			check_sieve(state, primes); });
	}
	nf::sweep_vector([&] { return atl::prime_range(bound); }, primes);
	auto const info = atl::sieve_info(bound);
	nf::sweep_vector([&] { return atl::sieve_info(bound); }, info);
	atl::sieve const table(bound);
	nf::sweep_vector([&] { return table.divisors(72); }, nf::trial_divisors(72));
	REQUIRE(table.is_prime(89));
	// Expected vectors use only the independent factor model, including index zero.
	std::vector<atl::uint32> phi(bound), counts(bound);
	std::vector<atl::uint64> sums(bound), sigma(bound);
	std::vector<int> mu(bound);
	for (std::size_t input = 1; input < bound; ++input) {
		auto const expected = model(input, 3);
		phi[input] = atl::uint32(expected.phi);
		counts[input] = atl::uint32(expected.count);
		sums[input] = expected.sum;
		sigma[input] = expected.sigma;
		mu[input] = expected.mu;
	}
	nf::sweep_vector([&] { return atl::euler_totient_range(bound); }, phi);
	nf::sweep_vector([&] { return atl::divisor_count_range(bound); }, counts);
	nf::sweep_vector([&] { return atl::divisor_sum_range(bound); }, sums);
	nf::sweep_vector([&] { return atl::divisor_power_sum_range<atl::uint64>(bound, 3); }, sigma);
	nf::sweep_vector([&] { return atl::multiplicative_fn_range<int>(bound, mobius_rule); }, mu);
}
