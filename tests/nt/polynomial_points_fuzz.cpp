#include <atl/nt/mod_int.hpp>
#include <atl/nt/polynomial_points.hpp>
#include <atl/nt/polynomial_points_native.hpp>
#include <atl/nt/polynomial_points_ntt.hpp>
#include <ranges>
#include <span>
#include "../nt_fuzz_support.hpp"
#include "input_only.hpp"

namespace {
	namespace nf = atl_test::nt_fuzz;
	namespace ff = atl_test::fuzz;

	template<typename Element>
	std::vector<Element> evaluate(std::vector<Element> const &polynomial, std::vector<Element> const &points) {
		std::vector<Element> result;
		for (auto point : points) result.push_back(nf::horner(polynomial, point));
		return result;
	}

	template<typename Element>
	void compare_evaluation(std::vector<Element> const &polynomial, std::vector<Element> const &points) {
		auto const expected = evaluate(polynomial, points);
		REQUIRE(atl::polynomial_evaluation(polynomial, points) == expected);
		REQUIRE(atl::polynomial_evaluation(std::span<Element const>(polynomial), points | std::views::all) == expected);
		REQUIRE(atl::polynomial_evaluation(atl_test::input_only<Element>(polynomial), atl_test::input_only<Element>(points)) == expected);
		atl::polynomial_point_tree<Element> const tree{atl_test::input_only<Element>(points)};
		REQUIRE(tree.point_count() == points.size());
		REQUIRE(std::ranges::equal(tree.points(), points));
		REQUIRE(tree.evaluate(polynomial) == expected);
		std::vector<Element> const shorter{Element(1)};
		auto const short_expected = evaluate(shorter, points);
		REQUIRE(tree.evaluate(shorter) == short_expected);
		REQUIRE(tree.evaluate(std::vector<Element>{}) == std::vector<Element>(points.size()));
		REQUIRE(tree.evaluate(polynomial) == expected);
	}

	template<typename Element>
	void compare_interpolation(std::vector<Element> const &points, std::vector<Element> const &values) {
		auto const expected = nf::lagrange(points, values);
		REQUIRE(atl::polynomial_interpolation(points, values) == expected);
		REQUIRE(atl::polynomial_interpolation(atl_test::input_only<Element>(points), std::span<Element const>(values)) == expected);
		atl::polynomial_point_tree<Element> const tree(points);
		REQUIRE(tree.interpolate(values | std::views::all) == expected);
		auto const recovered = evaluate(expected, points);
		REQUIRE(recovered == values);
		REQUIRE(tree.interpolate(std::vector<Element>(points.size())) == std::vector<Element>(points.size()));
		REQUIRE(tree.interpolate(values) == expected);
	}

	/** @brief Horner at the polynomial x + shift, valid when factorials vanish as well. */
	template<typename Element>
	std::vector<Element> taylor(std::vector<Element> const &input, Element shift) {
		return nf::compose(input, std::vector<Element>{shift, Element(1)}, input.size());
	}

	template<typename Element>
	std::vector<Element> roots_product(std::vector<Element> const &roots) {
		std::vector<Element> result{Element(1)};
		for (auto root : roots) result = nf::schoolbook(result, std::vector<Element>{nf::field_subtract(Element(0), root), Element(1)});
		return result;
	}

	template<typename Element>
	std::vector<Element> geometric(std::vector<Element> const &input, Element first, Element ratio, std::size_t count) {
		std::vector<Element> result(count);
		for (auto &value : result) {
			value = nf::horner(input, first);
			first = nf::field_multiply(first, ratio);
		}
		return result;
	}

	template<typename Element>
	std::vector<Element> shifted_samples(std::vector<Element> const &input, Element shift, std::size_t count) {
		std::vector<Element> result(count);
		for (auto &value : result) {
			value = nf::horner(input, shift);
			shift = nf::field_add(shift, Element(1));
		}
		return result;
	}
}

TEMPLATE_TEST_CASE("polynomial points fuzz: Horner evaluation and quadratic Lagrange interpolation", "[nt][fuzz][polynomial_points]",
				   atl::mod_int32<2>, atl::mod_int32<3>, atl::mod_int32<7>, atl::mod_int32<998244353>,
				   atl::mod_int32<167772161>, atl::mod_int32<469762049>, atl::mod_int32<1000000007>, atl::mod_int32<4294967291u>,
				   atl::mod_int64<18446744073709551557ull>) {
	ff::sequence([](auto &random, auto step) {
		auto const polynomial = nf::polynomial<TestType>(random, nf::series_size(random, step), step);
		auto points = nf::polynomial<TestType>(random, std::size_t(random() % 19), step + 3);
		if (!points.empty()) points[0] = TestType(0);
		if (points.size() > 1 && step % 2 == 0) points[1] = points[0];
		compare_evaluation(polynomial, points);
		auto const count = std::size_t((std::min)(random() % 15, std::uint64_t(TestType::mod())));
		points.resize(count);
		auto const offset = TestType(random());
		for (std::size_t index = 0; index < count; ++index) points[index] = nf::field_add(offset, TestType(index));
		std::shuffle(points.begin(), points.end(), random);
		auto const values = nf::polynomial<TestType>(random, count, step + 4);
		compare_interpolation(points, values);
	});
}

TEMPLATE_TEST_CASE("polynomial points fuzz: shifts, products, geometric and sample evaluation", "[nt][fuzz][polynomial_points]",
				   atl::mod_int32<2>, atl::mod_int32<3>, atl::mod_int32<7>, atl::mod_int32<998244353>,
				   atl::mod_int32<1000000007>, atl::mod_int32<4294967291u>, atl::mod_int64<18446744073709551557ull>) {
	ff::sequence([](auto &random, auto step) {
		auto const input = nf::polynomial<TestType>(random, std::size_t(random() % 15), step);
		auto const shift = TestType(random());
		auto const expected_shift = taylor(input, shift);
		REQUIRE(atl::polynomial_taylor_shift(atl_test::input_only<TestType>(input), shift) == expected_shift);
		auto const roots = nf::polynomial<TestType>(random, std::size_t(random() % 15), step + 3);
		auto const expected_roots = roots_product(roots);
		REQUIRE(atl::polynomial_from_roots(std::span<TestType const>(roots)) == expected_roots);
		std::vector<std::vector<TestType>> factors;
		std::vector<TestType> expected_product{TestType(1)};
		for (std::size_t index = 0, count = std::size_t(random() % 5); index < count; ++index) {
			factors.push_back(nf::polynomial<TestType>(random, std::size_t(random() % 6), step + index));
			expected_product = nf::schoolbook(expected_product, factors.back());
			nf::trim_polynomial(expected_product);
		}
		REQUIRE(atl::polynomial_product(factors | std::views::all) == expected_product);
		auto const first = TestType(step % 3 == 0 ? 0 : random());
		auto const ratio = TestType(step % 4 == 0 ? 0 : step % 4 == 1 ? 1
																	  : random());
		auto const count = std::size_t(random() % 22);
		auto const expected_geometric = geometric(input, first, ratio, count);
		REQUIRE(atl::polynomial_geometric_evaluation(input, first, ratio, count) == expected_geometric);
		auto source = input;
		source.resize((std::min)(source.size(), std::size_t(TestType::mod())));
		std::vector<TestType> nodes(source.size());
		for (std::size_t index = 0; index < nodes.size(); ++index) nodes[index] = TestType(index);
		auto const samples = evaluate(source, nodes);
		auto const expected_samples = shifted_samples(source, shift, count);
		REQUIRE(atl::sample_point_shift(atl_test::input_only<TestType>(samples), shift, count) == expected_samples);
	});
}

TEMPLATE_TEST_CASE("polynomial points fuzz: tree boundaries and repeated or zero nodes", "[nt][fuzz][polynomial_points]",
				   atl::mod_int32<2>, atl::mod_int32<3>, atl::mod_int32<7>, atl::mod_int32<998244353>,
				   atl::mod_int32<1000000007>, atl::mod_int32<4294967291u>, atl::mod_int64<18446744073709551557ull>) {
	std::mt19937_64 random(0x706f696e7473);
	std::vector<TestType> polynomial, nodes;
	for (std::size_t count : {31u, 32u, 33u, 47u, 48u, 49u, 63u, 64u, 65u, 127u, 128u, 129u}) {
		CAPTURE(count);
		if constexpr (TestType::mod() > (std::numeric_limits<std::uint32_t>::max)())
			if (count > 65) continue;
		nodes = nf::polynomial<TestType>(random, count, 3);
		nodes[0] = TestType(0);
		nodes[1] = TestType(0);
		nodes.back() = nodes[2];
		for (auto length : {count / 2, count, 2 * count + 1}) {
			polynomial = nf::polynomial<TestType>(random, length, 4);
			polynomial.back() = TestType(0);
			compare_evaluation(polynomial, nodes);
		}
		auto const distinct_count = (std::min)(count, std::size_t(TestType::mod()));
		nodes.resize(distinct_count);
		for (std::size_t index = 0; index < nodes.size(); ++index) nodes[index] = TestType(index);
		std::shuffle(nodes.begin(), nodes.end(), random);
		auto const values = nf::polynomial<TestType>(random, nodes.size(), 3);
		compare_interpolation(nodes, values);
		auto const shifted = taylor(polynomial, TestType(1));
		REQUIRE(atl::polynomial_taylor_shift(polynomial, TestType(1)) == shifted);
		auto const expected_roots = roots_product(nodes);
		REQUIRE(atl::polynomial_from_roots(nodes) == expected_roots);
		nodes.resize(1);
		polynomial.clear();
		compare_evaluation(polynomial, nodes);
		compare_interpolation(nodes, std::vector<TestType>{0});
	}
}

TEMPLATE_TEST_CASE("polynomial points fuzz: allocation failure and reusable trees", "[nt][fuzz][allocation]",
				   atl::mod_int32<2>, atl::mod_int32<7>, atl::mod_int32<998244353>, atl::mod_int32<1000000007>, atl::mod_int32<4294967291u>,
				   atl::mod_int64<18446744073709551557ull>) {
	using PointTree = atl::polynomial_point_tree<TestType>;
	std::mt19937_64 random(0x74726565);
	for (std::size_t count : {7u, 33u, 65u}) {
		auto const polynomial = nf::polynomial<TestType>(random, 2 * count + 1, 3);
		auto nodes = nf::polynomial<TestType>(random, count, 4);
		nodes[0] = TestType(0);
		nodes.back() = TestType(0);
		auto const expected = evaluate(polynomial, nodes);
		nf::sweep_vector([&] { return atl::polynomial_evaluation(polynomial, nodes); }, expected);
		PointTree const repeated(nodes);
		nf::sweep_vector([&] { return repeated.evaluate(polynomial); }, expected);
		auto const check_tree = [&](auto const &tree) {
			REQUIRE(std::ranges::equal(tree.points(), nodes));
			REQUIRE(tree.evaluate(polynomial) == expected);
		};
		nf::sweep_checked([&] { return PointTree(nodes); }, check_tree);
		nf::sweep_checked([&] { return PointTree(repeated); }, check_tree);
		std::vector<TestType> const old_points{TestType(1)};
		ff::allocation_sweep([&] { return PointTree(old_points); }, [&](auto &tree) { tree = repeated; }, [&](auto &tree, bool failed) {
			if (failed) {
				REQUIRE(std::ranges::equal(tree.points(), old_points));
				auto const old_expected = evaluate(polynomial, old_points);
				REQUIRE(tree.evaluate(polynomial) == old_expected);
			} else check_tree(tree);
			tree = repeated;
			check_tree(tree); });
		nodes.resize((std::min)(count, std::size_t(TestType::mod())));
		for (std::size_t index = 0; index < nodes.size(); ++index) nodes[index] = TestType(index);
		auto const values = nf::polynomial<TestType>(random, nodes.size(), 3);
		auto const interpolated = nf::lagrange(nodes, values);
		nf::sweep_vector([&] { return atl::polynomial_interpolation(nodes, values); }, interpolated);
		PointTree const distinct(nodes);
		nf::sweep_vector([&] { return distinct.interpolate(values); }, interpolated);
		REQUIRE(std::ranges::equal(distinct.points(), nodes));
		auto const shifted = taylor(polynomial, TestType(1));
		nf::sweep_vector([&] { return atl::polynomial_taylor_shift(polynomial, TestType(1)); }, shifted);
		auto const from_roots = roots_product(nodes);
		nf::sweep_vector([&] { return atl::polynomial_from_roots(nodes); }, from_roots);
		std::vector<std::vector<TestType>> const factors{polynomial, {1, 0, 1}, {1}};
		auto multiplied = nf::schoolbook(polynomial, std::vector<TestType>{1, 0, 1});
		nf::trim_polynomial(multiplied);
		nf::sweep_vector([&] { return atl::polynomial_product(factors); }, multiplied);
		auto const expected_geometric = geometric(polynomial, TestType(1), TestType(1), count);
		nf::sweep_vector([&] { return atl::polynomial_geometric_evaluation(polynomial, TestType(1), TestType(1), count); }, expected_geometric);
		auto source = polynomial;
		source.resize(nodes.size());
		auto const samples = evaluate(source, nodes);
		auto const expected_samples = shifted_samples(source, TestType(1), count);
		nf::sweep_vector([&] { return atl::sample_point_shift(samples, TestType(1), count); }, expected_samples);
	}
}
