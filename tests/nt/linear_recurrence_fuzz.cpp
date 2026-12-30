#include <atl/nt/linear_recurrence.hpp>
#include <atl/nt/linear_recurrence_native.hpp>
#include <atl/nt/mod_int.hpp>
#include <ranges>
#include <span>
#include "../nt_fuzz_support.hpp"

namespace {
	namespace nf = atl_test::nt_fuzz;
	namespace ff = atl_test::fuzz;

	/** @brief Iterate the defining recurrence; deliberately ignore initial terms beyond the order. */
	template<typename Element>
	std::vector<Element> generate(std::vector<Element> const &coefficients, std::vector<Element> const &initial, std::size_t count) {
		std::vector<Element> result(count);
		for (std::size_t index = 0; index < count && index < coefficients.size(); ++index) result[index] = initial[index];
		for (std::size_t index = coefficients.size(); index < count; ++index)
			for (std::size_t offset = 0; offset < coefficients.size(); ++offset)
				result[index] = nf::field_add(result[index], nf::field_multiply(coefficients[offset], result[index - offset - 1]));
		return result;
	}

	template<typename Element>
	bool satisfies(std::vector<Element> const &input, std::vector<Element> const &coefficients) {
		for (std::size_t index = coefficients.size(); index < input.size(); ++index) {
			Element expected(0);
			for (std::size_t offset = 0; offset < coefficients.size(); ++offset)
				expected = nf::field_add(expected, nf::field_multiply(coefficients[offset], input[index - offset - 1]));
			if (input[index] != expected) return false;
		}
		return true;
	}

	/** @brief Enumerate every shorter coefficient vector over a tiny field; length N always fits N samples. */
	template<typename Element>
	std::size_t shortest(std::vector<Element> const &input) {
		std::uint64_t possibilities = 1;
		for (std::size_t order = 0; order < input.size(); ++order) {
			std::vector<Element> coefficients(order);
			for (std::uint64_t code = 0; code < possibilities; ++code) {
				auto remaining = code;
				for (auto &value : coefficients) {
					value = Element(remaining % Element::mod());
					remaining /= Element::mod();
				}
				if (satisfies(input, coefficients)) return order;
			}
			possibilities *= Element::mod();
		}
		return input.size();
	}

	template<typename Element>
	void compare_term(std::vector<Element> const &coefficients, std::vector<Element> const &initial, std::size_t index) {
		auto const generated = generate(coefficients, initial, index + 1);
		auto const expected = generated[index];
		REQUIRE(atl::linear_recurrence_term(coefficients, initial, std::uint64_t(index)) == expected);
		REQUIRE(atl::linear_recurrence_term(std::span<Element const>(coefficients), initial | std::views::all, std::uint64_t(index)) == expected);
	}
}

TEMPLATE_TEST_CASE("linear recurrence fuzz: stepping, rational triangular solve and inferred generators", "[nt][fuzz][linear_recurrence]",
				   atl::mod_int32<2>, atl::mod_int32<3>, atl::mod_int32<7>, atl::mod_int32<998244353>,
				   atl::mod_int32<167772161>, atl::mod_int32<469762049>, atl::mod_int32<1000000007>, atl::mod_int32<4294967291u>,
				   atl::mod_int64<18446744073709551557ull>) {
	ff::sequence([](auto &random, auto step) {
		auto order = nf::series_size(random, step);
		// The recurrence API uses convolution directly, whose Garner bound does
		// not admit arbitrary full-width residues above the schoolbook cutoff.
		if constexpr (TestType::mod() > (std::numeric_limits<std::uint32_t>::max)())
			order = (std::min)(order, std::size_t(31));
		auto const coefficients = nf::polynomial<TestType>(random, order, step);
		auto const initial = nf::polynomial<TestType>(random, order + std::size_t(random() % 3), step + 3);
		auto const index = step % 7 == 0 ? 0 : std::size_t(random() % 200);
		compare_term(coefficients, initial, index);
		auto const generated = generate(coefficients, initial, 2 * order + 15);
		std::span<TestType const> const prefix(generated.data(), 2 * order);
		auto const inferred = atl::berlekamp_massey(prefix);
		REQUIRE(inferred.size() <= order);
		REQUIRE(satisfies(generated, inferred));
		auto const all_inferred = atl::berlekamp_massey(generated | std::views::all);
		REQUIRE(all_inferred.size() == inferred.size());
		REQUIRE(satisfies(generated, all_inferred));
		auto const numerator = nf::polynomial<TestType>(random, std::size_t(random() % 20), step + 2);
		auto denominator = nf::polynomial<TestType>(random, 1 + std::size_t(random() % 16), step + 4);
		if (denominator[0].value() == 0) denominator[0] = TestType(1);
		auto const quotient = nf::series_quotient(numerator, denominator, index + 1);
		REQUIRE(atl::rational_series_coefficient(std::span<TestType const>(numerator), denominator | std::views::all, std::uint64_t(index)) == quotient[index]);
	});
}

TEMPLATE_TEST_CASE("linear recurrence fuzz: minimal order by tiny exhaustive search", "[nt][fuzz][linear_recurrence]",
				   atl::mod_int32<2>, atl::mod_int32<3>, atl::mod_int32<7>) {
	ff::sequence([](auto &random, auto step) {
		constexpr std::size_t bound = TestType::mod() == 7 ? 5 : 8;
		auto const input = nf::polynomial<TestType>(random, std::size_t(random() % bound), step);
		auto const expected_order = shortest(input);
		auto const inferred = atl::berlekamp_massey(input);
		REQUIRE(inferred.size() == expected_order);
		REQUIRE(satisfies(input, inferred));
	});
}

TEMPLATE_TEST_CASE("linear recurrence fuzz: order cutoffs, huge indices and reused caller buffers", "[nt][fuzz][linear_recurrence]",
				   atl::mod_int32<2>, atl::mod_int32<3>, atl::mod_int32<7>, atl::mod_int32<998244353>,
				   atl::mod_int32<1000000007>, atl::mod_int32<4294967291u>, atl::mod_int64<18446744073709551557ull>) {
	std::mt19937_64 random(0x726563757272656e);
	std::vector<TestType> coefficients, initial, denominator;
	for (std::size_t order : {0u, 1u, 2u, 31u, 32u, 33u, 47u, 48u, 49u, 63u, 64u, 65u, 127u, 128u, 129u}) {
		CAPTURE(order);
		if constexpr (TestType::mod() > (std::numeric_limits<std::uint32_t>::max)())
			if (order > 31) continue;
		coefficients = nf::polynomial<TestType>(random, order, 3);
		initial = nf::polynomial<TestType>(random, order + 3, 4);
		for (std::size_t index : {std::size_t(0), order == 0 ? 0 : order - 1, order, order + 1, 2 * order + 3})
			compare_term(coefficients, initial, index);
		// a[k] = a[k-order] gives a direct independent oracle for full-width indices.
		std::fill(coefficients.begin(), coefficients.end(), TestType(0));
		if (order != 0) coefficients.back() = TestType(1);
		denominator.assign(order + 1, TestType(0));
		denominator[0] = TestType(1);
		if (order != 0) denominator.back() = TestType(TestType::mod() - 1);
		for (auto index : {std::uint64_t(0), std::uint64_t(1) << 32, std::uint64_t(1) << 63, (std::numeric_limits<std::uint64_t>::max)()}) {
			auto const expected = order == 0 ? TestType(0) : initial[std::size_t(index % order)];
			REQUIRE(atl::linear_recurrence_term(coefficients, initial, index) == expected);
			auto const at_node = order == 0 ? index == 0 : index % order == 0;
			auto const expected_rational = TestType(at_node ? 1u : 0u);
			REQUIRE(atl::rational_series_coefficient(std::vector<TestType>{1}, denominator, index) == expected_rational);
		}
		coefficients.clear();
		compare_term(coefficients, initial, 1);
		initial.clear();
		REQUIRE(atl::berlekamp_massey(initial).empty());
		REQUIRE(atl::rational_series_coefficient(initial, denominator, 0) == TestType(0));
	}
	// Order one is geometric, including zero multiplier and every uint64 exponent bit.
	for (auto multiplier : {TestType(0), TestType(1), TestType(TestType::mod() - 1), TestType(3)})
		for (auto index : {std::uint64_t(0), std::uint64_t(1), std::uint64_t(1) << 63, (std::numeric_limits<std::uint64_t>::max)()}) {
			auto const expected = TestType(nf::multiply(5 % TestType::mod(), nf::power(multiplier.value(), index, TestType::mod()), TestType::mod()));
			REQUIRE(atl::linear_recurrence_term(std::vector<TestType>{multiplier}, std::vector<TestType>{TestType(5), TestType(99)}, index) == expected);
		}
}

TEMPLATE_TEST_CASE("linear recurrence fuzz: allocation failure and retry at every allocating entry", "[nt][fuzz][allocation]",
				   atl::mod_int32<2>, atl::mod_int32<7>, atl::mod_int32<998244353>, atl::mod_int32<1000000007>, atl::mod_int32<4294967291u>,
				   atl::mod_int64<18446744073709551557ull>) {
	std::mt19937_64 random(0x616c6c6f63);
	for (std::size_t requested_order : {1u, 7u, 65u}) {
		auto order = requested_order;
		if constexpr (TestType::mod() > (std::numeric_limits<std::uint32_t>::max)())
			order = (std::min)(order, std::size_t(31));
		auto const coefficients = nf::polynomial<TestType>(random, order, 3);
		auto const initial = nf::polynomial<TestType>(random, order + 2, 4);
		auto const generated = generate(coefficients, initial, 2 * order + 9);
		std::span<TestType const> const prefix(generated.data(), 2 * order);
		nf::sweep_checked([&] { return atl::berlekamp_massey(prefix); }, [&](auto const &result) {
			REQUIRE(result.size() <= order);
			REQUIRE(satisfies(generated, result)); });
		auto const expected = generated.back();
		nf::sweep_checked([&] { return atl::linear_recurrence_term(coefficients, initial, std::uint64_t(generated.size() - 1)); }, [&](auto const &result) { REQUIRE(result == expected); });
		auto const numerator = nf::polynomial<TestType>(random, order + 3, 3);
		auto denominator = nf::polynomial<TestType>(random, order + 1, 4);
		denominator[0] = TestType(1);
		for (auto index : {std::size_t(0), 2 * order + 1}) {
			auto const quotient = nf::series_quotient(numerator, denominator, index + 1);
			nf::sweep_checked([&] { return atl::rational_series_coefficient(numerator, denominator, std::uint64_t(index)); }, [&](auto const &result) { REQUIRE(result == quotient[index]); });
		}
	}
}
