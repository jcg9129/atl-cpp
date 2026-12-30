#include <atl/nt/crt.hpp>
#include <algorithm>
#include <array>
#include <limits>
#include <optional>
#include <span>
#include <vector>
#include "../nt_fuzz_support.hpp"
#include "audit_ranges.hpp"
#include "input_only.hpp"

namespace {
	namespace nf = atl_test::nt_fuzz;
	namespace ff = atl_test::fuzz;

	/** @brief Enumerate the complete combined range; tiny moduli keep this short. */
	template<typename Word>
	std::optional<atl::congruence<Word>> brute(std::span<atl::congruence<Word> const> system) {
		std::uint64_t combined = 1;
		for (auto const &entry : system) combined = combined / nf::gcd(combined, std::uint64_t(entry.modulus)) * std::uint64_t(entry.modulus);
		for (std::uint64_t candidate = 0; candidate < combined; ++candidate) {
			bool matches = true;
			for (auto const &entry : system) matches = matches && candidate % entry.modulus == entry.residue;
			if (matches) return atl::congruence<Word>{Word(candidate), Word(combined)};
		}
		return std::nullopt;
	}

	template<typename Word>
	void small_system(std::mt19937_64 &random, std::uint64_t step) {
		std::vector<atl::congruence<Word>> system;
		std::uint64_t combined = 1;
		auto const known = random();
		for (std::size_t index = 0, count = std::size_t(step % 5); index < count; ++index) {
			auto const modulus = random() % 9 + 1;
			// A uint8 class must be able to hold every running lcm, even on failure.
			auto const next_combined = combined / nf::gcd(combined, modulus) * modulus;
			if (next_combined > (std::numeric_limits<Word>::max)()) continue;
			combined = next_combined;
			system.push_back({Word((step % 3 == 0 ? known : random()) % modulus), Word(modulus)});
		}
		auto const expected = brute<Word>(system);
		REQUIRE(atl::chinese_remainder(system) == expected);
		atl_test::input_only<atl::congruence<Word>> const single_pass(system);
		REQUIRE(atl::chinese_remainder(single_pass) == expected);
		if (system.size() == 2) REQUIRE(atl::chinese_remainder(system[0], system[1]) == expected);
		std::reverse(system.begin(), system.end());
		REQUIRE(atl::chinese_remainder(system) == expected);
		bool pairwise_coprime = true;
		for (std::size_t first = 0; first < system.size(); ++first)
			for (std::size_t second = 0; second < first; ++second)
				pairwise_coprime = pairwise_coprime && nf::gcd(system[first].modulus, system[second].modulus) == 1;
		if (pairwise_coprime) {
			REQUIRE(expected.has_value());
			auto const target = Word(random() % 251 + 1);
			REQUIRE(atl::chinese_remainder_mod(single_pass, target) == Word(expected->residue % target));
			REQUIRE(atl::chinese_remainder_mod(system, Word(1)) == Word(0));
		}
	}

	template<typename Word, typename Integer>
	void linear(std::mt19937_64 &random, std::uint64_t step) {
		auto const modulus = Word(random() % 40 + 1);
		auto const coefficient = nf::integer<Integer>(random, step), constant = nf::integer<Integer>(random, step / 8);
		auto const first = nf::normalize(coefficient, modulus), second = nf::normalize(constant, modulus);
		std::optional<atl::congruence<Word>> expected;
		std::uint64_t count = 0;
		for (std::uint64_t candidate = 0; candidate < modulus; ++candidate)
			if (first * candidate % modulus == second) {
				if (!expected) expected = atl::congruence<Word>{Word(candidate), Word(0)};
				++count;
			}
		if (expected) expected->modulus = Word(modulus / count);
		REQUIRE(atl::solve_linear_congruence(coefficient, constant, modulus) == expected);
	}
}

TEMPLATE_TEST_CASE("CRT fuzz: brute-force systems, empty folds and small Garner", "[nt][fuzz][crt]",
				   unsigned char, unsigned short, unsigned, unsigned long, unsigned long long, std::size_t) {
	ff::sequence([](auto &random, auto step) { small_system<TestType>(random, step); });
}

TEST_CASE("CRT fuzz: linear equations for every signed and unsigned coefficient type", "[nt][fuzz][crt]") {
	nf::integer_types([]<typename Integer>() {
		ff::sequence([](auto &random, auto step) { linear<std::uint64_t, Integer>(random, step); });
	});
}

TEMPLATE_TEST_CASE("CRT fuzz: large coprime and shared-factor intersections near word limits", "[nt][fuzz][crt]",
				   std::uint32_t, std::uint64_t) {
	using Word = TestType;
	ff::sequence([](auto &random, auto step) {
		Word const maximum = (std::numeric_limits<Word>::max)();
		// Consecutive factors are coprime. A common factor makes a second family.
		auto const limit = sizeof(Word) == 4 ? std::uint64_t(65535) : std::uint64_t(4294967295ull);
		auto const factor = limit - random() % 1024;
		auto const shared = step % 2 == 0 ? std::uint64_t(1) : std::uint64_t(6);
		auto const reduced_factor = factor / shared;
		auto const first_modulus = Word(shared * reduced_factor), second_modulus = Word(shared * (reduced_factor - 1));
		auto const combined = std::uint64_t(first_modulus) * (std::uint64_t(second_modulus) / shared);
		REQUIRE(combined <= maximum);
		auto const known = random() % combined;
		atl::congruence<Word> const first{Word(known % first_modulus), first_modulus}, second{Word(known % second_modulus), second_modulus};
		auto const result = atl::chinese_remainder(first, second);
		REQUIRE(result.has_value());
		REQUIRE(result->modulus == combined);
		REQUIRE(result->residue < result->modulus);
		REQUIRE(result->residue % first_modulus == first.residue);
		REQUIRE(result->residue % second_modulus == second.residue);
		REQUIRE(result->residue == known);
		if (shared != 1) {
			auto perturbed = second;
			perturbed.residue = Word((std::uint64_t(perturbed.residue) + 1) % second_modulus);
			REQUIRE_FALSE(atl::chinese_remainder(first, perturbed).has_value());
		} else {
			std::array const system{first, second};
			auto const target = Word(nf::shaped(random, step, maximum) % maximum + 1);
			REQUIRE(atl::chinese_remainder_mod(system, target) == known % target);
		}
		// A full-width class intersected with one of its divisors retains its modulus.
		Word const modulus = step % 2 == 0 ? maximum : Word(std::uint64_t(1) << (sizeof(Word) * 8 - 1));
		Word const divisor = step % 2 == 0 ? Word(3) : Word(2);
		Word const residue = Word(random() % modulus);
		std::array const nested{atl::congruence<Word>{residue, modulus}, atl::congruence<Word>{Word(residue % divisor), divisor}};
		REQUIRE(atl::chinese_remainder(nested) == std::optional(nested[0]));
	});
}

TEST_CASE("CRT fuzz: wide linear equations and inconsistencies before overflowing lcm", "[nt][fuzz][crt]") {
	ff::sequence([](auto &random, auto step) {
		auto const modulus = nf::moduli[std::size_t(step % nf::moduli.size())];
		auto const coefficient = nf::shaped(random, step, modulus), constant = random();
		auto const divisor = nf::gcd(coefficient, modulus);
		auto const result = atl::solve_linear_congruence(coefficient, constant, modulus);
		REQUIRE(result.has_value() == (constant % divisor == 0));
		if (result) {
			REQUIRE(result->modulus == modulus / divisor);
			REQUIRE(result->residue < result->modulus);
			REQUIRE(nf::multiply(coefficient, result->residue, modulus) == constant % modulus);
		}
		std::uint64_t const maximum = (std::numeric_limits<std::uint64_t>::max)();
		// gcd(max-1,max-3)=2; the residues disagree modulo 2. Its lcm does not fit.
		REQUIRE_FALSE(atl::chinese_remainder(atl::congruence<std::uint64_t>{0, maximum - 1}, atl::congruence<std::uint64_t>{1, maximum - 3}).has_value());
	});
}

TEST_CASE("CRT fuzz: 128-bit intersections and Garner with a product past 128 bits", "[nt][fuzz][crt][wide]") {
	ff::sequence([](auto &random, auto step) {
		// Consecutive large moduli are coprime; their product fits in 128 bits.
		auto const first_modulus = (std::numeric_limits<std::uint64_t>::max)() - random() % 1024;
		auto const second_modulus = first_modulus - 1;
		auto const combined = nf::product(first_modulus, second_modulus);
		nf::two_words const raw{random(), random()};
		auto const known = nf::remainder_wide(raw, combined);
		std::array const system{
			atl::congruence<atl::uint128>{nf::remainder(known, first_modulus), first_modulus},
			atl::congruence<atl::uint128>{nf::remainder(known, second_modulus), second_modulus}};
		auto const result = atl::chinese_remainder(system);
		REQUIRE(result.has_value());
		REQUIRE(nf::words(result->modulus) == combined);
		REQUIRE(nf::words(result->residue) == known);
		for (auto const &entry : system) REQUIRE(result->residue % entry.modulus == entry.residue);
		// Five pairwise-coprime ~2^32 moduli have a product beyond 128 bits.
		// Choose a solution below their product: its canonical representative is known.
		auto const witness = nf::shaped(random, step, first_modulus);
		std::vector<atl::congruence<std::uint64_t>> garner;
		for (std::uint64_t modulus : {4294967291ull, 4294967279ull, 4294967231ull, 4294967197ull, 4294967189ull}) {
			for (auto const &previous : garner) REQUIRE(nf::gcd(previous.modulus, modulus) == 1u);
			garner.push_back({witness % modulus, modulus});
		}
		auto const target = nf::moduli[std::size_t(step % nf::moduli.size())];
		REQUIRE(atl::chinese_remainder_mod(garner, target) == witness % target);
	});
}

TEST_CASE("CRT fuzz: ranges customization points use the canonical element", "[nt][fuzz][crt]") {
	ff::sequence([](auto &random, auto step) {
		auto const modulus = nf::moduli[std::size_t(step % nf::moduli.size())];
		audit_ranges::split_range<atl::congruence<std::uint64_t>> const range{{random() % modulus, modulus}};
		REQUIRE(atl::chinese_remainder(range) == std::optional(range.value));
		REQUIRE(atl::chinese_remainder_mod(range, modulus) == range.value.residue);
	});
}
