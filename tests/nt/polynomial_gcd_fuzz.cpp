#include <atl/nt/mod_int.hpp>
#include <atl/nt/polynomial_gcd.hpp>
#include <atl/nt/polynomial_gcd_native.hpp>
#include <atl/nt/polynomial_gcd_ntt.hpp>
#include <ranges>
#include <span>
#include "../nt_fuzz_support.hpp"
#include "input_only.hpp"

namespace {
	namespace nf = atl_test::nt_fuzz;
	namespace ff = atl_test::fuzz;

	template<typename Element>
	void check_bezout(std::vector<Element> const &first, std::vector<Element> const &second,
					  std::vector<Element> const &expected, atl::polynomial_extended_gcd_result<Element> const &result) {
		REQUIRE(result.gcd == expected);
		auto const first_term = nf::schoolbook(first, result.first_cofactor);
		auto const second_term = nf::schoolbook(second, result.second_cofactor);
		auto const combined = nf::polynomial_sum(first_term, second_term);
		REQUIRE(combined == expected);
		for (auto const &part : {result.gcd, result.first_cofactor, result.second_cofactor}) {
			auto normalized = part;
			nf::trim_polynomial(normalized);
			REQUIRE(normalized == part);
		}
		auto normalized_first = first, normalized_second = second;
		nf::trim_polynomial(normalized_first);
		nf::trim_polynomial(normalized_second);
		if (normalized_first.empty()) REQUIRE(result.first_cofactor.empty());
		if (normalized_second.empty()) REQUIRE(result.second_cofactor.empty());
		if (!expected.empty() && !normalized_first.empty() && !normalized_second.empty()) {
			if (normalized_second.size() == expected.size()) {
				REQUIRE(result.first_cofactor.empty());
				REQUIRE(result.second_cofactor == std::vector<Element>{nf::field_inverse(normalized_second.back())});
			} else if (normalized_first.size() == expected.size()) {
				REQUIRE(result.second_cofactor.empty());
				REQUIRE(result.first_cofactor == std::vector<Element>{nf::field_inverse(normalized_first.back())});
			}
		}
		if (normalized_second.size() > expected.size())
			REQUIRE(result.first_cofactor.size() <= normalized_second.size() - expected.size());
		if (normalized_first.size() > expected.size())
			REQUIRE(result.second_cofactor.size() <= normalized_first.size() - expected.size());
	}

	template<typename Element>
	void check_inverse(std::vector<Element> const &input, std::vector<Element> const &modulus,
					   std::optional<std::vector<Element>> const &result) {
		auto const divisor = nf::euclidean_gcd(input, modulus);
		REQUIRE(result.has_value() == (divisor == std::vector<Element>{1}));
		if (result) {
			auto normalized_modulus = modulus;
			nf::trim_polynomial(normalized_modulus);
			REQUIRE(result->size() < normalized_modulus.size());
			auto const multiplied = nf::schoolbook(input, *result);
			auto const residue = nf::long_division(multiplied, modulus).second;
			REQUIRE(residue == std::vector<Element>{1});
			auto normalized = *result;
			nf::trim_polynomial(normalized);
			REQUIRE(normalized == *result);
		}
	}

	template<typename Element>
	void compare_gcd(std::vector<Element> const &first, std::vector<Element> const &second) {
		auto const expected = nf::euclidean_gcd(first, second);
		REQUIRE(atl::polynomial_gcd(first, second) == expected);
		REQUIRE(atl::polynomial_gcd(atl_test::input_only<Element>(first), std::span<Element const>(second)) == expected);
		auto const extended = atl::polynomial_extended_gcd(first | std::views::all, atl_test::input_only<Element>(second));
		check_bezout(first, second, expected, extended);
		auto modulus = second;
		nf::trim_polynomial(modulus);
		if (modulus.size() < 2) modulus = {1, 0, 1};
		auto const inverse = atl::polynomial_inverse_mod(atl_test::input_only<Element>(first), modulus);
		check_inverse(first, modulus, inverse);
	}

	/** @brief Solve the d linear equations for Q[1..d] by ordinary Gaussian elimination, then cancel gcd(P,Q). */
	template<typename Element>
	auto pade_model(std::vector<Element> input, std::size_t numerator_degree, std::size_t denominator_degree)
		-> std::optional<std::pair<std::vector<Element>, std::vector<Element>>> {
		input.resize(numerator_degree + denominator_degree + 1);
		std::vector<std::vector<Element>> equations(denominator_degree, std::vector<Element>(denominator_degree + 1));
		for (std::size_t row = 0; row < denominator_degree; ++row) {
			auto const degree = numerator_degree + 1 + row;
			for (std::size_t column = 0; column < denominator_degree; ++column)
				if (degree > column) equations[row][column] = input[degree - column - 1];
			equations[row].back() = nf::field_subtract(Element(0), input[degree]);
		}
		std::vector<std::size_t> pivots;
		for (std::size_t column = 0; column < denominator_degree; ++column) {
			auto row = pivots.size();
			while (row < denominator_degree && equations[row][column].value() == 0) ++row;
			if (row == denominator_degree) continue;
			std::swap(equations[row], equations[pivots.size()]);
			auto &pivot = equations[pivots.size()];
			auto const reciprocal = nf::field_inverse(pivot[column]);
			for (auto &value : pivot) value = nf::field_multiply(value, reciprocal);
			for (std::size_t other = 0; other < denominator_degree; ++other) {
				if (other == pivots.size()) continue;
				auto const scale = equations[other][column];
				for (std::size_t index = 0; index <= denominator_degree; ++index)
					equations[other][index] = nf::field_subtract(equations[other][index], nf::field_multiply(scale, pivot[index]));
			}
			pivots.push_back(column);
		}
		for (std::size_t row = pivots.size(); row < denominator_degree; ++row)
			if (equations[row].back().value() != 0) return std::nullopt;
		std::vector<Element> denominator(denominator_degree + 1);
		denominator[0] = Element(1);
		for (std::size_t row = 0; row < pivots.size(); ++row) denominator[pivots[row] + 1] = equations[row].back();
		auto numerator = nf::truncated_product(input, denominator, numerator_degree + 1);
		auto const common = nf::euclidean_gcd(numerator, denominator);
		numerator = nf::long_division(numerator, common).first;
		denominator = nf::long_division(denominator, common).first;
		auto const scale = nf::field_inverse(denominator[0]);
		for (auto &value : numerator) value = nf::field_multiply(value, scale);
		for (auto &value : denominator) value = nf::field_multiply(value, scale);
		return std::pair{std::move(numerator), std::move(denominator)};
	}

	template<typename Element>
	void compare_pade(std::vector<Element> const &input, std::size_t numerator_degree, std::size_t denominator_degree) {
		auto const expected = pade_model(input, numerator_degree, denominator_degree);
		auto const actual = atl::pade_approximant(atl_test::input_only<Element>(input), numerator_degree, denominator_degree);
		REQUIRE(actual.has_value() == expected.has_value());
		if (actual) {
			REQUIRE(actual->numerator == expected->first);
			REQUIRE(actual->denominator == expected->second);
		}
	}
}

TEMPLATE_TEST_CASE("polynomial gcd fuzz: Euclid, Bezout, modular inverses and Pade systems", "[nt][fuzz][polynomial_gcd]",
				   atl::mod_int32<2>, atl::mod_int32<3>, atl::mod_int32<7>, atl::mod_int32<998244353>,
				   atl::mod_int32<167772161>, atl::mod_int32<469762049>, atl::mod_int32<1000000007>, atl::mod_int32<4294967291u>,
				   atl::mod_int64<18446744073709551557ull>) {
	ff::sequence([](auto &random, auto step) {
		auto first = nf::polynomial<TestType>(random, nf::series_size(random, step), step);
		auto second = nf::polynomial<TestType>(random, std::size_t(random() % 19), step + 3);
		if (step % 8 == 0) first.clear();
		if (step % 8 == 1) second.clear();
		if (step % 8 == 2) second = first;
		if (step % 8 == 3) {
			auto const common = nf::polynomial<TestType>(random, 4, 4);
			first = nf::schoolbook(first, common);
			second = nf::schoolbook(second, common);
		}
		if (step % 8 == 4) {
			second = first;
			if (second.empty()) second.push_back(TestType(0));
			second[0] = nf::field_add(second[0], TestType(1));
		}
		if (step % 8 == 5) {
			first.push_back(TestType(0));
			second.push_back(TestType(0));
		}
		compare_gcd(first, second);
		auto const input = nf::polynomial<TestType>(random, std::size_t(random() % 10), step + 4);
		compare_pade(input, std::size_t(random() % 4), std::size_t(random() % 4));
	});
}

TEMPLATE_TEST_CASE("polynomial gcd fuzz: half-gcd cutoffs and shorter reused caller storage", "[nt][fuzz][polynomial_gcd]",
				   atl::mod_int32<2>, atl::mod_int32<7>, atl::mod_int32<998244353>, atl::mod_int32<1000000007>, atl::mod_int32<4294967291u>,
				   atl::mod_int64<18446744073709551557ull>) {
	std::mt19937_64 random(0x6575636c6964);
	std::vector<TestType> first, second;
	for (std::size_t count : {31u, 32u, 33u, 63u, 64u, 65u, 127u, 128u, 129u}) {
		CAPTURE(count);
		if constexpr (TestType::mod() > (std::numeric_limits<std::uint32_t>::max)())
			if (count > 65) continue;
		first = nf::polynomial<TestType>(random, count, 3);
		second = nf::polynomial<TestType>(random, count - 1, 4);
		first.back() = TestType(1);
		second.back() = TestType(1);
		compare_gcd(first, second);
		auto const common = std::vector<TestType>{0, 1, 1};
		first = nf::schoolbook(first, common);
		second = nf::schoolbook(second, common);
		first.resize(first.size() + 3);
		second.resize(second.size() + 5);
		compare_gcd(first, second);
		first.clear();
		second.resize(1);
		compare_gcd(first, second);
		first = {1};
		compare_gcd(first, second);
	}
	using Elements = std::vector<TestType>;
	for (Elements const &first_shape : {Elements{}, Elements{0}, Elements{1}, Elements{0, 0, 1}, Elements{1, 1, 0, 0}})
		for (Elements const &second_shape : {Elements{}, Elements{0}, Elements{1}, Elements{0, 1}, Elements{1, 1, 0}})
			compare_gcd(first_shape, second_shape);
}

TEMPLATE_TEST_CASE("polynomial gcd fuzz: allocation failures at every allocating entry", "[nt][fuzz][allocation]",
				   atl::mod_int32<2>, atl::mod_int32<7>, atl::mod_int32<998244353>, atl::mod_int32<1000000007>, atl::mod_int32<4294967291u>,
				   atl::mod_int64<18446744073709551557ull>) {
	std::mt19937_64 random(0x62657a6f7574);
	for (std::size_t count : {7u, 65u}) {
		auto first = nf::polynomial<TestType>(random, count, 3);
		auto second = nf::polynomial<TestType>(random, count - 1, 4);
		first.back() = TestType(1);
		second.back() = TestType(1);
		auto const expected = nf::euclidean_gcd(first, second);
		nf::sweep_vector([&] { return atl::polynomial_gcd(first, second); }, expected);
		nf::sweep_checked([&] { return atl::polynomial_extended_gcd(first, second); }, [&](auto const &result) { check_bezout(first, second, expected, result); });
		nf::sweep_checked([&] { return atl::polynomial_inverse_mod(first, second); }, [&](auto const &result) { check_inverse(first, second, result); });
		auto const common = std::vector<TestType>{1, 1};
		first = nf::schoolbook(first, common);
		second = nf::schoolbook(second, common);
		nf::sweep_checked([&] { return atl::polynomial_inverse_mod(first, second); }, [&](auto const &result) { REQUIRE(!result.has_value()); });
		std::vector<TestType> input(count, TestType(1));
		auto const check_pade = [](auto const &result) {
			REQUIRE(result.has_value());
			std::vector<TestType> const one(1, TestType(1));
			auto const leading = result->numerator.empty() ? std::uint64_t(0) : std::uint64_t(result->numerator.front().value());
			CAPTURE(result->numerator.size(), result->denominator.size(), leading);
			REQUIRE(result->numerator == one);
			REQUIRE(result->denominator == std::vector<TestType>{TestType(1), TestType(TestType::mod() - 1)});
		};
		nf::sweep_checked([&] { return atl::pade_approximant(input, count / 2, count / 2); }, check_pade);
	}
}
