#include <atl/nt/dynamic_mod_int.hpp>
#include <atl/nt/matrix.hpp>
#include <atl/nt/mod_int.hpp>
#include <array>
#include <limits>
#include <ranges>
#include <tuple>
#include <type_traits>
#include "../linear_algebra_fuzz_support.hpp"

namespace {
	namespace lf = atl_test::linear_fuzz;
	namespace fuzz = atl_test::fuzz;
	using ordinary_elements = std::tuple<std::int32_t, std::int64_t, std::uint16_t, atl::int128, atl::uint128, double, lf::rational>;
	using modular_elements = std::tuple<atl::mod_int32<1>, atl::mod_int32<2>, atl::mod_int32<998244353>, atl::mod_int32<4294967291u>, atl::mod_int64<18446744073709551557ull>>;
	using power_elements = decltype(std::tuple_cat(std::declval<ordinary_elements>(), std::declval<modular_elements>()));

	template<typename Element>
	void check_product(atl::matrix<Element> const &left, atl::matrix<Element> const &right) {
		auto const actual = left * right;
		REQUIRE(actual.rows() == left.rows());
		REQUIRE(actual.columns() == right.columns());
		if constexpr (atl::modular_integer<Element>) {
			auto const expected = lf::residue_product(left, right);
			REQUIRE(std::ranges::equal(actual.entries(), expected, {}, [](auto const &entry) { return entry.value(); }));
		} else {
			lf::entries_equal(actual, lf::product(left, right));
		}
		auto assigned = left;
		assigned *= right;
		REQUIRE(assigned == actual);
	}

	template<typename Element>
	void check_access(atl::matrix<Element> &input) {
		auto const &constant = input;
		REQUIRE(constant.entries().size() == std::size_t(input.rows()) * input.columns());
		for (atl::uint32 row = 0; row < input.rows(); ++row) {
			REQUIRE(constant.row(row).size() == input.columns());
			REQUIRE(std::ranges::equal(input.row(row), constant.row(row)));
			for (atl::uint32 column = 0; column < input.columns(); ++column) {
				REQUIRE(&input(row, column) == &input.row(row)[column]);
				REQUIRE(&constant(row, column) == &constant.entries()[std::size_t(row) * input.columns() + column]);
			}
		}
		auto const transposed = input.transpose();
		REQUIRE(transposed.rows() == input.columns());
		REQUIRE(transposed.columns() == input.rows());
		for (atl::uint32 row = 0; row < input.rows(); ++row)
			for (atl::uint32 column = 0; column < input.columns(); ++column) REQUIRE(transposed(column, row) == input(row, column));
		REQUIRE(transposed.transpose() == input);
	}
}

TEMPLATE_LIST_TEST_CASE("matrix fuzz: shapes, access, arithmetic and reuse", "[nt][matrix][fuzz]", ordinary_elements) {
	fuzz::sequence([](auto &random, auto step) {
		atl::uint32 const rows = atl::uint32(random() % 6), inner = atl::uint32(random() % 6), columns = atl::uint32(random() % 6);
		atl::matrix<TestType> left(rows, inner), right(inner, columns), other(rows, inner);
		auto sample = [&] {
			if constexpr (atl::unsigned_integral<TestType>)
				return TestType(random() % 4);
			else
				return TestType(std::int64_t(random() % 7) - 3);
		};
		REQUIRE(std::ranges::all_of(left.entries(), [](auto const &entry) { return entry == TestType(0); }));
		auto const fill = sample();
		atl::matrix<TestType> const filled(rows, inner, fill);
		REQUIRE(std::ranges::all_of(filled.entries(), [&](auto const &entry) { return entry == fill; }));
		for (auto &entry : left.entries()) entry = step % 5 == 0 ? TestType(0) : sample();
		for (auto &entry : right.entries()) entry = sample();
		for (auto &entry : other.entries()) entry = sample();
		check_access(left);
		check_product(left, right);
		auto const sum = left + other;
		auto accumulated = left;
		accumulated += other;
		REQUIRE(accumulated == sum);
		for (std::size_t index = 0; index < left.entries().size(); ++index) REQUIRE(sum.entries()[index] == TestType(left.entries()[index] + other.entries()[index]));
		accumulated = left;
		accumulated += accumulated;
		for (std::size_t index = 0; index < left.entries().size(); ++index) REQUIRE(accumulated.entries()[index] == TestType(left.entries()[index] + left.entries()[index]));

		std::vector<TestType> vector(inner, TestType(2));
		auto const expected = lf::apply(left, std::span<TestType const>(vector));
		auto const actual = left * std::span<TestType const>(vector);
		REQUIRE(actual == expected);
		// A subrange, not views::take: libc++ rejects take over __int128 elements (iota_view difference type).
		auto const contiguous = std::ranges::subrange(vector.begin(), vector.begin() + std::ptrdiff_t(inner));
		auto const from_view = left * std::span<TestType const>(contiguous);
		REQUIRE(from_view == expected);

		atl::matrix<TestType> reused(9, 10, TestType(7));
		reused = left;
		REQUIRE(reused == left);
		auto moved = std::move(reused);
		REQUIRE(moved == left);
		REQUIRE(reused.rows() == 0u);
		REQUIRE(reused.columns() == 0u);
		REQUIRE(reused.entries().empty());
		reused = std::move(moved);
		REQUIRE(moved.rows() == 0u);
		REQUIRE(moved.columns() == 0u);
		REQUIRE(moved.entries().empty());
		auto const &alias = reused;
		reused = alias;
		REQUIRE(reused == left);
		reused.swap(right);
		REQUIRE(right == left);
		reused = atl::matrix<TestType>(1, 0);
		REQUIRE(reused.rows() == 1u);
		REQUIRE(reused.entries().empty());
	},
				   1000);
}

TEMPLATE_LIST_TEST_CASE("matrix fuzz: modular products against plain residues", "[nt][matrix][fuzz]", modular_elements) {
	fuzz::sequence([](auto &random, auto step) {
		atl::uint32 const rows = atl::uint32(random() % 7), inner = atl::uint32(random() % 7), columns = atl::uint32(random() % 7);
		atl::matrix<TestType> left(rows, inner), right(inner, columns);
		for (auto &entry : left.entries()) entry = step % 3 == 0 ? TestType(-1) : TestType(random());
		for (auto &entry : right.entries()) entry = step % 3 == 0 ? TestType(-1) : TestType(random());
		check_product(left, right);
	},
				   1000);
}

TEMPLATE_LIST_TEST_CASE("matrix fuzz: small powers by repeated triple loops", "[nt][matrix][fuzz]", power_elements) {
	fuzz::sequence([](auto &random, auto step) {
		atl::uint32 const length = atl::uint32(random() % 5);
		atl::matrix<TestType> input(length, length), expected(length, length);
		for (auto &entry : input.entries()) entry = TestType(std::int64_t(random() % 3));
		for (atl::uint32 index = 0; index < length; ++index) expected(index, index) = TestType(1);
		REQUIRE(atl::matrix<TestType>::identity(length) == expected);
		auto const exponent = step % 7;
		for (std::uint64_t count = 0; count < exponent; ++count) {
			if constexpr (atl::modular_integer<TestType>) {
				auto const next = lf::residue_product(expected, input);
				std::ranges::transform(next, expected.entries().begin(), [](auto value) { return TestType(value); });
			} else {
				auto const next = lf::product(expected, input);
				std::ranges::copy(next, expected.entries().begin());
			}
		}
		REQUIRE(atl::power(input, exponent) == expected);
		auto squared = input;
		squared *= squared;
		lf::entries_equal(squared, lf::product(input, input));
	},
				   1000);
}

TEST_CASE("matrix fuzz: long reduction batches, dynamic modulus and large powers", "[nt][matrix][fuzz]") {
	using batch_element = atl::mod_int32<998244353>;
	for (atl::uint32 inner : {0u, 1u, 17u, 18u, 19u, 37u, 65u, 129u}) {
		atl::matrix<batch_element> const left(2, inner, batch_element(-1)), right(inner, 3, batch_element(-1));
		check_product(left, right);
	}
	using dynamic_element = atl::dynamic_mod_int32<739>;
	dynamic_element::set_mod(101);
	fuzz::sequence([](auto &random, auto) {
		atl::matrix<dynamic_element> left(3, 5), right(5, 2);
		for (auto &entry : left.entries()) entry = dynamic_element(random());
		for (auto &entry : right.entries()) entry = dynamic_element(random());
		check_product(left, right);
	},
				   1000);

	atl::matrix<std::int64_t> const involution{{0, -1}, {-1, 0}};
	std::uint64_t const large = (std::uint64_t(1) << 63) + 37;
	REQUIRE(atl::power(involution, large) == involution);
	auto const even_power = atl::power(involution, large - 1);
	REQUIRE(even_power == atl::matrix<std::int64_t>::identity(2));
	atl::matrix<std::int64_t> const unipotent{{1, 1}, {0, 1}};
	auto const large_power = atl::power(unipotent, std::uint64_t(1) << 40);
	REQUIRE(large_power == atl::matrix<std::int64_t>{{1, std::int64_t(std::uint64_t(1) << 40)}, {0, 1}});

	atl::matrix<std::int64_t> const empty_rows{{}, {}};
	REQUIRE(empty_rows.rows() == 2u);
	REQUIRE(empty_rows.columns() == 0u);
	REQUIRE(empty_rows.entries().empty());
	std::array<std::int64_t, 2> const array{2, -3};
	std::int64_t const raw[]{2, -3};
	auto const array_product = involution * std::span<std::int64_t const>(array);
	auto const raw_product = involution * std::span<std::int64_t const>(raw);
	REQUIRE(array_product == std::vector<std::int64_t>{3, -2});
	REQUIRE(raw_product == array_product);
}

TEST_CASE("matrix fuzz: all numeric semirings against walk DP", "[nt][matrix][fuzz]") {
	using shortest_policy = atl::min_plus_semiring<std::int64_t>;
	using longest_policy = atl::max_plus_semiring<std::int64_t>;
	using widest_policy = atl::max_min_semiring<std::int64_t>;
	fuzz::sequence([](auto &random, auto step) {
		auto check = [&]<typename Policy>() {
			atl::uint32 const length = atl::uint32(random() % 5);
			atl::matrix<std::int64_t, Policy> input(length, length), expected(length, length);
			for (auto &entry : input.entries())
				if (random() % 3 != 0) entry = std::int64_t(random() % 11) - 5;
			for (atl::uint32 index = 0; index < length; ++index) expected(index, index) = Policy::one();
			for (std::uint64_t count = 0; count < step % 5; ++count) {
				atl::matrix<std::int64_t, Policy> next(length, length);
				for (atl::uint32 row = 0; row < length; ++row)
					for (atl::uint32 column = 0; column < length; ++column)
						for (atl::uint32 inner = 0; inner < length; ++inner) {
							auto const first = expected(row, inner), second = input(inner, column);
							if (first == Policy::zero() || second == Policy::zero()) continue;
							if constexpr (std::same_as<Policy, widest_policy>)
								next(row, column) = (std::max)(next(row, column), (std::min)(first, second));
							else if constexpr (std::same_as<Policy, shortest_policy>)
								next(row, column) = (std::min)(next(row, column), first + second);
							else
								next(row, column) = (std::max)(next(row, column), first + second);
						}
				expected = std::move(next);
			}
			REQUIRE(atl::power(input, step % 5) == expected);
			REQUIRE(input * atl::matrix<std::int64_t, Policy>::identity(length) == input);
			auto doubled = input;
			doubled += input;
			REQUIRE(doubled == input); // min/max addition is idempotent
		};
		check.template operator()<shortest_policy>();
		check.template operator()<longest_policy>();
		check.template operator()<widest_policy>();
	},
				   1000);
}

TEST_CASE("matrix fuzz: allocating entry points and retry", "[nt][matrix][fuzz][allocation]") {
	auto check = []<typename Element>() {
		using matrix_type = atl::matrix<Element>;
		matrix_type const source{{1, 2}, {3, 4}};
		auto sweep = [&](auto operation, matrix_type const &expected) {
			lf::allocating_result(source, operation, [&](auto const &result) { REQUIRE(result == expected); });
		};
		sweep([](auto const &) { return matrix_type(3, 4); }, matrix_type(3, 4));
		sweep([](auto const &) { return matrix_type(3, 4, Element(7)); }, matrix_type(3, 4, Element(7)));
		sweep([](auto const &) { return matrix_type{{1, 2}, {3, 4}}; }, source);
		sweep([](auto const &input) { return matrix_type(input); }, source);
		sweep([](auto const &input) { return input + input; }, matrix_type{{2, 4}, {6, 8}});
		sweep([](auto const &input) { return input * input; }, matrix_type{{7, 10}, {15, 22}});
		sweep([](auto const &input) { return input.transpose(); }, matrix_type{{1, 3}, {2, 4}});
		sweep([](auto const &) { return matrix_type::identity(3); }, matrix_type{{1, 0, 0}, {0, 1, 0}, {0, 0, 1}});
		sweep([](auto const &input) { return atl::power(input, 3u); }, matrix_type{{37, 54}, {81, 118}});
		std::array<Element, 2> const vector{Element(2), Element(3)};
		lf::allocating_result(source, [&](auto const &input) { return input * std::span<Element const>(vector); }, [](auto const &result) { REQUIRE(result == std::vector<Element>{Element(8), Element(18)}); });

		for (bool multiply : {false, true}) {
			matrix_type const initial(multiply ? 1u : 5u, multiply ? 2u : 7u, Element(9));
			matrix_type const expected = multiply ? initial * source : source;
			fuzz::allocation_sweep([&] { return initial; }, [&](auto &target) {
				if (multiply) target *= source;
				else target = source; }, [&](auto &target, bool failed) {
				REQUIRE(target == (failed ? initial : expected));
				if (failed) {
					if (multiply) target *= source;
					else target = source;
				}
				REQUIRE(target == expected); });
		}
	};
	check.template operator()<std::int64_t>();
	check.template operator()<atl::mod_int32<998244353>>();
}
