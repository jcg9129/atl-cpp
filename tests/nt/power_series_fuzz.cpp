#include <atl/nt/mod_int.hpp>
#include <atl/nt/power_series.hpp>
#include <atl/nt/power_series_native.hpp>
#include <atl/nt/power_series_ntt.hpp>
#include <atl/nt/power_series_wide.hpp>
#include <atl/nt/series_calculus.hpp>
#include <atl/nt/series_calculus_core.hpp>
#include <ranges>
#include <span>
#include "../nt_fuzz_support.hpp"
#include "input_only.hpp"

namespace {
	namespace nf = atl_test::nt_fuzz;
	namespace ff = atl_test::fuzz;

	template<typename Element>
	void compare_inverse(std::vector<Element> const &input, std::vector<Element> const &numerator, std::size_t count) {
		auto const expected = nf::series_quotient(std::vector<Element>{1}, input, count);
		auto const actual = atl::series_inverse(std::span<Element const>(input), count);
		REQUIRE(actual == expected);
		REQUIRE(atl::series_inverse_sparse(atl_test::input_only<Element>(input), count) == expected);
		std::vector<Element> unit(count);
		if (count != 0) unit[0] = Element(1);
		auto const multiplied = nf::truncated_product(input, actual, count);
		REQUIRE(multiplied == unit);
		auto const quotient = nf::series_quotient(numerator, input, count);
		REQUIRE(atl::series_division(numerator | std::views::all, input, count) == quotient);
		REQUIRE(atl::series_division_sparse(numerator, input, count) == quotient);
	}

	template<typename Element>
	void compare_calculus(std::vector<Element> const &input) {
		auto const differentiated = nf::derivative(input);
		REQUIRE(atl::series_derivative(input) == differentiated);
		REQUIRE(atl::series_derivative(atl_test::input_only<Element>(input)) == differentiated);
		if (input.size() < Element::mod()) {
			auto const integrated = nf::integral(input);
			REQUIRE(atl::series_integral(std::span<Element const>(input)) == integrated);
			REQUIRE(atl::series_integral(atl_test::input_only<Element>(input)) == integrated);
			REQUIRE(atl::series_derivative(integrated) == input);
		}
	}

	template<typename Element>
	void compare_log_exp(std::vector<Element> input, std::size_t count) {
		if (count > Element::mod()) return;
		// Missing coefficients and tails beyond the requested precision remain significant test shapes.
		if (input.empty() && count != 0) input.push_back(Element(1));
		if (!input.empty()) input[0] = Element(1);
		std::vector<Element> logarithm;
		if (count != 0) {
			auto prefix = input;
			prefix.resize(count);
			logarithm = nf::integral(nf::series_quotient(nf::derivative(prefix), prefix, count - 1));
		}
		REQUIRE(atl::series_logarithm(input, count) == logarithm);
		REQUIRE(atl::series_logarithm_sparse(atl_test::input_only<Element>(input), count) == logarithm);
		auto padded = input;
		padded.resize(count);
		REQUIRE(atl::series_exponential(logarithm, count) == padded);
		if (!input.empty()) input[0] = Element(0);
		auto const exponential = nf::exponential(input, count);
		REQUIRE(atl::series_exponential(atl_test::input_only<Element>(input), count) == exponential);
		REQUIRE(atl::series_exponential_sparse(input | std::views::all, count) == exponential);
		padded = input;
		padded.resize(count);
		REQUIRE(atl::series_logarithm(exponential, count) == padded);
	}

	/** @brief Schoolbook repeated squaring is used only for the full-width exponent checks. */
	template<typename Element>
	std::vector<Element> binary_power_model(std::vector<Element> input, std::uint64_t exponent, std::size_t count) {
		std::vector<Element> result(count);
		if (count != 0) result[0] = Element(1);
		while (exponent != 0) {
			if ((exponent & 1u) != 0) result = nf::truncated_product(result, input, count);
			exponent >>= 1;
			if (exponent != 0) input = nf::truncated_product(input, input, count);
		}
		return result;
	}

	template<typename Element>
	void compare_power(std::vector<Element> const &input, std::uint64_t exponent, std::size_t count) {
		std::vector<Element> expected(count);
		if (count != 0) expected[0] = Element(1);
		for (std::uint64_t iteration = 0; iteration < exponent; ++iteration) expected = nf::truncated_product(expected, input, count);
		REQUIRE(atl::series_power(atl_test::input_only<Element>(input), exponent, count) == expected);
		if (count <= Element::mod() || exponent == 0)
			REQUIRE(atl::series_power_sparse(input, exponent, count) == expected);
	}

	/** @brief Plant a root, then apply exactly the documented canonical sign and undetermined-tail rules. */
	template<typename Element>
	void compare_square(std::vector<Element> root, std::size_t count) {
		root.resize(count);
		auto const squared = nf::truncated_product(root, root, count);
		auto expected = root;
		std::size_t valuation = 0;
		while (valuation < count && squared[valuation].value() == 0) ++valuation;
		if (valuation == count)
			expected.assign(count, Element(0));
		else if constexpr (Element::mod() == 2) {
			for (std::size_t index = (count + 1) / 2; index < count; ++index) expected[index] = Element(0);
		} else {
			if (root[valuation / 2].value() > Element::mod() / 2)
				for (auto &value : expected) value = nf::field_subtract(Element(0), value);
			for (std::size_t index = count - valuation / 2; index < count; ++index) expected[index] = Element(0);
		}
		auto const actual = atl::series_square_root(atl_test::input_only<Element>(squared), count);
		REQUIRE(actual.has_value());
		REQUIRE(*actual == expected);
		auto const recovered = nf::truncated_product(*actual, *actual, count);
		REQUIRE(recovered == squared);
		if constexpr (Element::mod() == 2) {
			REQUIRE(atl::series_square_root_sparse(squared, count) == actual);
		} else if (count - valuation <= Element::mod()) {
			REQUIRE(atl::series_square_root_sparse(std::span<Element const>(squared), count) == actual);
		}
	}
}

TEMPLATE_TEST_CASE("power series fuzz: triangular models, calculus, powers and canonical roots", "[nt][fuzz][power_series]",
				   atl::mod_int32<2>, atl::mod_int32<3>, atl::mod_int32<7>, atl::mod_int32<998244353>,
				   atl::mod_int32<167772161>, atl::mod_int32<469762049>, atl::mod_int32<1000000007>, atl::mod_int32<4294967291u>,
				   atl::mod_int64<18446744073709551557ull>) {
	ff::sequence([](auto &random, auto step) {
		auto const count = nf::series_size(random, step);
		auto input = nf::polynomial<TestType>(random, std::size_t(random() % 19), step);
		auto const numerator = nf::polynomial<TestType>(random, count + std::size_t(step % 3), step + 3);
		compare_calculus(input);
		compare_log_exp(input, count);
		compare_power(input, random() % 5, count);
		auto root = input;
		for (std::size_t index = 0; index < root.size() && index < step % 4; ++index) root[index] = TestType(0);
		compare_square(root, count);
		if (input.empty()) input.push_back(TestType(1));
		if (input[0].value() == 0) input[0] = TestType(1);
		compare_inverse(input, numerator, count);
		auto const expected_division = nf::long_division(numerator, input);
		auto const divided = atl::polynomial_division(atl_test::input_only<TestType>(numerator), std::span<TestType const>(input));
		REQUIRE(divided.quotient == expected_division.first);
		REQUIRE(divided.remainder == expected_division.second);
	});
}

TEMPLATE_TEST_CASE("power series fuzz: dense cutoffs, truncation and reused caller vectors", "[nt][fuzz][power_series]",
				   atl::mod_int32<2>, atl::mod_int32<7>, atl::mod_int32<998244353>, atl::mod_int32<1000000007>, atl::mod_int32<4294967291u>,
				   atl::mod_int64<18446744073709551557ull>) {
	std::mt19937_64 random(0x736572696573);
	std::vector<TestType> input, numerator;
	for (std::size_t count : {47u, 48u, 49u, 63u, 64u, 65u, 127u, 128u, 129u}) {
		CAPTURE(count);
		if constexpr (TestType::mod() > (std::numeric_limits<std::uint32_t>::max)())
			if (count > 65) continue;
		input = nf::polynomial<TestType>(random, count + 5, 3);
		numerator = nf::polynomial<TestType>(random, 2 * count + 3, 4);
		input[0] = TestType(1);
		input.back() = TestType(1);
		compare_inverse(input, numerator, count);
		compare_log_exp(input, count);
		compare_square(input, count);
		compare_power(input, 3, count);
		auto const expected = nf::long_division(numerator, input);
		auto const divided = atl::polynomial_division(numerator, input);
		REQUIRE(divided.quotient == expected.first);
		REQUIRE(divided.remainder == expected.second);
		// Retain caller capacity while shrinking both the input and result precision.
		// erase, not resize(1): GCC -O3 misreads resize's growth path here (-Warray-bounds, -Wstringop-overflow).
		input.erase(input.begin() + 1, input.end());
		numerator.clear();
		compare_inverse(input, numerator, 1);
		compare_log_exp(input, 1);
		compare_square(input, 1);
	}
}

TEMPLATE_TEST_CASE("power series fuzz: huge powers and square-root rejection boundaries", "[nt][fuzz][power_series]",
				   atl::mod_int32<2>, atl::mod_int32<3>, atl::mod_int32<7>, atl::mod_int32<998244353>,
				   atl::mod_int32<1000000007>, atl::mod_int32<4294967291u>, atl::mod_int64<18446744073709551557ull>) {
	using Elements = std::vector<TestType>;
	for (auto exponent : {std::uint64_t(0), std::uint64_t(1), std::uint64_t(1) << 63, (std::numeric_limits<std::uint64_t>::max)()}) {
		for (Elements const &input : {Elements{}, Elements{0}, Elements{0, 0, 1}, Elements{TestType(TestType::mod() - 1)}}) {
			Elements expected(9);
			if (exponent == 0)
				expected[0] = TestType(1);
			else if (input.size() == 1)
				expected[0] = TestType(nf::power(input[0].value(), exponent, TestType::mod()));
			else if (input.size() == 3 && exponent < 5)
				expected[2 * std::size_t(exponent)] = TestType(1);
			REQUIRE(atl::series_power(input, exponent, 9) == expected);
			// Apply the sparse characteristic bound only when its recurrence runs.
			if (input.empty() || (input.size() == 1 && input[0].value() == 0) || exponent == 0
				|| (input.size() == 3 && (exponent >= 5 || 9 - 2 * exponent <= TestType::mod()))
				|| 9 <= TestType::mod())
				REQUIRE(atl::series_power_sparse(input, exponent, 9) == expected);
		}
		for (Elements const &input : {Elements{1, 1}, Elements{TestType(TestType::mod() - 1), 1, 1}, Elements{0, 1, 1}}) {
			auto const expected = binary_power_model(input, exponent, 9);
			REQUIRE(atl::series_power(input, exponent, 9) == expected);
			if (9 <= TestType::mod() || exponent == 0 || (input[0].value() == 0 && exponent >= 9))
				REQUIRE(atl::series_power_sparse(input, exponent, 9) == expected);
		}
	}
	for (auto count : {0u, 1u}) {
		compare_inverse(Elements{0}, Elements{}, 0);
		compare_log_exp(Elements{}, count);
		compare_square(Elements{}, count);
	}
	if constexpr (TestType::mod() <= 7) {
		std::size_t const count = std::size_t(TestType::mod()) + 6;
		Elements const input{0, 0, 1, 1};
		auto const expected = binary_power_model(input, 3, count);
		REQUIRE(atl::series_power_sparse(input, 3, count) == expected);
	}
	REQUIRE(atl::series_inverse(Elements{}, 0).empty());
	REQUIRE(atl::series_division(Elements{}, Elements{}, 0).empty());
	REQUIRE(atl::series_logarithm(Elements{}, 0).empty());
	REQUIRE(atl::series_exponential(Elements{1}, 0).empty());
	REQUIRE(atl::series_inverse_sparse(Elements{}, 0).empty());
	REQUIRE(atl::series_division_sparse(Elements{}, Elements{}, 0).empty());
	REQUIRE(atl::series_logarithm_sparse(Elements{}, 0).empty());
	REQUIRE(atl::series_exponential_sparse(Elements{1}, 0).empty());
	REQUIRE(!atl::series_square_root(Elements{0, 1}, 2).has_value());
	REQUIRE(!atl::series_square_root_sparse(Elements{0, 1}, 2).has_value());
	if constexpr (TestType::mod() != 2) {
		std::uint64_t nonsquare = 2;
		while (nf::power(nonsquare, (TestType::mod() - 1) / 2, TestType::mod()) != TestType::mod() - 1) ++nonsquare;
		REQUIRE(!atl::series_square_root(Elements{TestType(nonsquare)}, 9).has_value());
		REQUIRE(!atl::series_square_root_sparse(Elements{TestType(nonsquare)}, 9).has_value());
		// A sparse recurrence may exceed p in total length when its known unit part does not.
		std::size_t const count = 10;
		Elements shifted(count);
		shifted[8] = TestType(1);
		Elements expected(count);
		expected[4] = TestType(1);
		auto const actual = atl::series_square_root_sparse(shifted, count);
		REQUIRE(actual.has_value());
		REQUIRE(*actual == expected);
	} else {
		REQUIRE(!atl::series_square_root(Elements{1, 0, 1, 1}, 4).has_value());
	}
}

TEMPLATE_TEST_CASE("power series fuzz: allocation failures at every allocating entry", "[nt][fuzz][allocation]",
				   atl::mod_int32<2>, atl::mod_int32<7>, atl::mod_int32<998244353>, atl::mod_int32<1000000007>, atl::mod_int32<4294967291u>,
				   atl::mod_int64<18446744073709551557ull>) {
	std::mt19937_64 random(0x616c6c6f63);
	for (std::size_t count : {7u, 65u}) {
		auto input = nf::polynomial<TestType>(random, count, 3);
		auto const numerator = nf::polynomial<TestType>(random, 2 * count + 1, 4);
		input[0] = TestType(1);
		input.back() = TestType(1);
		auto const inverse = nf::series_quotient(std::vector<TestType>{1}, input, count);
		nf::sweep_vector([&] { return atl::series_inverse(input, count); }, inverse);
		nf::sweep_vector([&] { return atl::series_inverse_sparse(input, count); }, inverse);
		auto const quotient = nf::series_quotient(numerator, input, count);
		nf::sweep_vector([&] { return atl::series_division(numerator, input, count); }, quotient);
		nf::sweep_vector([&] { return atl::series_division_sparse(numerator, input, count); }, quotient);
		auto const divided = nf::long_division(numerator, input);
		nf::sweep_checked([&] { return atl::polynomial_division(numerator, input); }, [&](auto const &result) {
			REQUIRE(result.quotient == divided.first);
			REQUIRE(result.remainder == divided.second); });
		auto const differentiated = nf::derivative(input);
		nf::sweep_vector([&] { return atl::series_derivative(input); }, differentiated);
		std::vector<TestType> powered(count);
		powered[0] = TestType(1);
		for (int repeat = 0; repeat < 3; ++repeat) powered = nf::truncated_product(powered, input, count);
		nf::sweep_vector([&] { return atl::series_power(input, 3, count); }, powered);
		auto const squared = nf::truncated_product(input, input, count);
		auto const check_root = [&](auto const &result) {
			REQUIRE(result.has_value());
			REQUIRE(*result == input);
		};
		// Characteristic two's canonical root has an additional zero tail.
		if constexpr (TestType::mod() != 2) {
			nf::sweep_checked([&] { return atl::series_square_root(squared, count); }, check_root);
			if (count <= TestType::mod()) nf::sweep_checked([&] { return atl::series_square_root_sparse(squared, count); }, check_root);
		} else {
			auto expected = input;
			for (std::size_t index = (count + 1) / 2; index < count; ++index) expected[index] = TestType(0);
			auto const check_binary_root = [&](auto const &result) { REQUIRE(result.has_value()); REQUIRE(*result == expected); };
			nf::sweep_checked([&] { return atl::series_square_root(squared, count); }, check_binary_root);
			nf::sweep_checked([&] { return atl::series_square_root_sparse(squared, count); }, check_binary_root);
		}
		auto const limited = (std::min)(count, std::size_t(TestType::mod()));
		// Bound by p before integration; m = p-1 and series precision p are valid endpoints.
		input.resize(limited);
		nf::sweep_vector([&] { return atl::series_power_sparse(input, 3, limited); }, [&] {
			std::vector<TestType> result(limited); result[0] = TestType(1);
			for (int repeat = 0; repeat < 3; ++repeat) result = nf::truncated_product(result, input, limited);
			return result; }());
		auto const logarithm = nf::integral(nf::series_quotient(nf::derivative(input), input, limited - 1));
		nf::sweep_vector([&] { return atl::series_logarithm(input, limited); }, logarithm);
		nf::sweep_vector([&] { return atl::series_logarithm_sparse(input, limited); }, logarithm);
		input[0] = TestType(0);
		auto const exponential = nf::exponential(input, limited);
		nf::sweep_vector([&] { return atl::series_exponential(input, limited); }, exponential);
		nf::sweep_vector([&] { return atl::series_exponential_sparse(input, limited); }, exponential);
		input.resize(limited - 1);
		auto const integrated = nf::integral(input);
		nf::sweep_vector([&] { return atl::series_integral(input); }, integrated);
	}
}
