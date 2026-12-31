#include <atl/nt/mod_int.hpp>
#include <atl/nt/series_composition.hpp>
#include <atl/nt/series_composition_native.hpp>
#include <atl/nt/series_composition_ntt.hpp>
#include <atl/nt/series_composition_ntt_core.hpp>
#include <ranges>
#include <span>
#include "../nt_fuzz_support.hpp"
#include "input_only.hpp"

namespace {
	namespace nf = atl_test::nt_fuzz;
	namespace ff = atl_test::fuzz;

	/** @brief Direct powers and scalar dot products, without any composition/projection algorithm. */
	template<typename Element>
	std::vector<Element> project(std::vector<Element> const &weights, std::vector<Element> const &input, std::size_t count) {
		std::vector<Element> result(count), raised(weights.size());
		if (weights.empty()) return result;
		raised[0] = Element(1);
		for (auto &value : result) {
			for (std::size_t index = 0; index < weights.size(); ++index) value = nf::field_add(value, nf::field_multiply(weights[index], raised[index]));
			raised = nf::truncated_product(raised, input, weights.size());
		}
		return result;
	}

	/** @brief Solve one coefficient at a time: f(g)[d] depends on g[d] only through f[1]*g[d]. */
	template<typename Element>
	std::vector<Element> revert(std::vector<Element> const &input, std::size_t count) {
		std::vector<Element> result(count);
		if (count < 2) return result;
		auto const reciprocal = nf::field_inverse(input[1]);
		for (std::size_t degree = 1; degree < count; ++degree) {
			auto const substituted = nf::compose(input, result, degree + 1);
			result[degree] = nf::field_multiply(nf::field_subtract(Element(degree == 1 ? 1 : 0), substituted[degree]), reciprocal);
		}
		return result;
	}

	template<typename Element>
	void compare_composition(std::vector<Element> const &outer, std::vector<Element> const &inner, std::size_t count) {
		auto const expected = nf::compose(outer, inner, count);
		REQUIRE(atl::series_composition(outer, inner, count) == expected);
		REQUIRE(atl::series_composition(std::span<Element const>(outer), inner | std::views::all, count) == expected);
		REQUIRE(atl::series_composition(atl_test::input_only<Element>(outer), atl_test::input_only<Element>(inner), count) == expected);
	}

	template<typename Element>
	void check_reversion(std::vector<Element> const &input, std::vector<Element> const &inverse, std::size_t count) {
		std::vector<Element> target(count);
		if (count > 1) target[1] = Element(1);
		REQUIRE(inverse.size() == count);
		auto const forward = nf::compose(input, inverse, count);
		auto const backward = nf::compose(inverse, input, count);
		REQUIRE(forward == target);
		REQUIRE(backward == target);
	}
}

TEMPLATE_TEST_CASE("series composition fuzz: finite Horner, projection and triangular reversion", "[nt][fuzz][series_composition]",
				   atl::mod_int32<2>, atl::mod_int32<3>, atl::mod_int32<7>, atl::mod_int32<998244353>,
				   atl::mod_int32<167772161>, atl::mod_int32<469762049>, atl::mod_int32<1000000007>, atl::mod_int32<4294967291u>,
				   atl::mod_int64<18446744073709551557ull>) {
	ff::sequence([](auto &random, auto step) {
		auto const count = nf::series_size(random, step);
		auto const outer = nf::polynomial<TestType>(random, std::size_t(random() % 18), step);
		auto inner = nf::polynomial<TestType>(random, std::size_t(random() % 16), step + 3);
		if (!inner.empty() && step % 3 != 0) inner[0] = TestType(0);
		compare_composition(outer, inner, count);
		auto const weights = nf::polynomial<TestType>(random, std::size_t(random() % 13), step + 1);
		auto const expected_projection = project(weights, inner, count);
		REQUIRE(atl::series_power_projection(weights, std::span<TestType const>(inner), count) == expected_projection);
		REQUIRE(atl::series_power_projection(atl_test::input_only<TestType>(weights), atl_test::input_only<TestType>(inner), count) == expected_projection);
		// The independent triangular reversion is deliberately confined to tiny precisions.
		auto const precision = (std::min)(count, std::size_t(10));
		inner.resize((std::max)(inner.size(), std::size_t(2)));
		inner[0] = TestType(0);
		if (inner[1].value() == 0) inner[1] = TestType(1);
		auto const expected_inverse = revert(inner, precision);
		auto const inverse = atl::series_compositional_inverse(atl_test::input_only<TestType>(inner), precision);
		REQUIRE(inverse == expected_inverse);
		check_reversion(inner, inverse, precision);
	});
}

TEMPLATE_TEST_CASE("series composition fuzz: cutoffs, nonzero constants, tails and reused buffers", "[nt][fuzz][series_composition]",
				   atl::mod_int32<2>, atl::mod_int32<3>, atl::mod_int32<7>, atl::mod_int32<998244353>,
				   atl::mod_int32<1000000007>, atl::mod_int32<4294967291u>, atl::mod_int64<18446744073709551557ull>) {
	std::mt19937_64 random(0x636f6d706f7365);
	std::vector<TestType> outer, inner, weights;
	for (std::size_t count : {7u, 8u, 9u, 15u, 16u, 17u, 31u, 32u, 33u, 63u, 64u, 65u, 127u, 128u, 129u}) {
		CAPTURE(count);
		if constexpr (TestType::mod() > (std::numeric_limits<std::uint32_t>::max)())
			if (count > 65) continue;
		outer = nf::polynomial<TestType>(random, 21, 3);
		inner = nf::polynomial<TestType>(random, count + 5, 4);
		inner[0] = TestType(0);
		inner[1] = TestType(1);
		compare_composition(outer, inner, count);
		inner[0] = TestType(1);
		compare_composition(outer, inner, count);
		// At precision one every outer term still contributes when the inner constant is nonzero.
		compare_composition(outer, inner, 1);
		weights = nf::polynomial<TestType>(random, (std::min)(count, std::size_t(65)), 3);
		auto const expected_projection = project(weights, inner, count);
		REQUIRE(atl::series_power_projection(weights, inner, count) == expected_projection);
		inner = {0, 1, 1};
		auto const inverse = atl::series_compositional_inverse(inner, count);
		check_reversion(inner, inverse, count);
		outer.resize(1);
		inner.clear();
		weights.resize(1);
		compare_composition(outer, inner, 1);
		auto const shorter_projection = project(weights, inner, 1);
		REQUIRE(atl::series_power_projection(weights, inner, 1) == shorter_projection);
	}
	using Elements = std::vector<TestType>;
	REQUIRE(atl::series_compositional_inverse(Elements{1}, 0).empty());
	REQUIRE(atl::series_compositional_inverse(Elements{}, 1) == Elements{0});
	for (Elements const &inner_shape : {Elements{}, Elements{1}, Elements{0, 0, 1}, Elements{0, 0, 0, 0, 1}})
		compare_composition(Elements{1, 2, 3, 4, 5, 6}, inner_shape, 17);
}

TEMPLATE_TEST_CASE("series composition fuzz: allocation failure and retry", "[nt][fuzz][allocation]",
				   atl::mod_int32<2>, atl::mod_int32<7>, atl::mod_int32<998244353>, atl::mod_int32<1000000007>, atl::mod_int32<4294967291u>,
				   atl::mod_int64<18446744073709551557ull>) {
	std::mt19937_64 random(0x70726f6a656374);
	for (std::size_t count : {7u, 17u, 65u}) {
		if constexpr (TestType::mod() > (std::numeric_limits<std::uint32_t>::max)())
			if (count > 17) continue;
		auto const outer = nf::polynomial<TestType>(random, 19, 3);
		auto inner = nf::polynomial<TestType>(random, count + 3, 4);
		inner[0] = TestType(1);
		auto const expected = nf::compose(outer, inner, count);
		nf::sweep_vector([&] { return atl::series_composition(outer, inner, count); }, expected);
		auto const weights = nf::polynomial<TestType>(random, count, 3);
		auto const expected_projection = project(weights, inner, count);
		nf::sweep_vector([&] { return atl::series_power_projection(weights, inner, count); }, expected_projection);
		inner = {0, 1, 1};
		nf::sweep_checked([&] { return atl::series_compositional_inverse(inner, count); }, [&](auto const &result) { check_reversion(inner, result, count); });
	}
}
