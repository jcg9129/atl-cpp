#include <atl/nt/exact_field.hpp>
#include <atl/nt/gaussian_elimination.hpp>
#include <atl/nt/mod_int.hpp>
#include <bit>
#include "../linear_algebra_fuzz_support.hpp"

namespace audit_exact_field_fuzz {
	struct incomplete_field {
		incomplete_field(int = 0);
		friend bool operator==(incomplete_field const &, incomplete_field const &) = default;
		friend incomplete_field operator+(incomplete_field, incomplete_field);
		friend incomplete_field operator-(incomplete_field, incomplete_field);
		friend incomplete_field operator*(incomplete_field, incomplete_field);
	};
}

namespace {
	namespace lf = atl_test::linear_fuzz;
	namespace fuzz = atl_test::fuzz;
	using fraction_element = lf::rational;

	static_assert(atl::exact_field<fraction_element>);
	static_assert(atl::exact_field<atl::mod_int32<101>>);
	// The concept checks syntax; prime modulus and the field laws remain preconditions.
	static_assert(atl::exact_field<atl::mod_int32<4>>);
	static_assert(!atl::exact_field<audit_exact_field_fuzz::incomplete_field>);
	static_assert(!atl::exact_field<std::int64_t>);
	static_assert(!atl::exact_field<atl::int128>);
	static_assert(!atl::exact_field<double>);

	void check_fraction(fraction_element const &actual, lf::reference_integer numerator, lf::reference_integer denominator) {
		REQUIRE(actual.denominator > 0);
		REQUIRE(std::gcd(actual.numerator, actual.denominator) == 1);
		REQUIRE(lf::reference_integer(actual.numerator) * denominator == numerator * actual.denominator);
		if (actual.numerator == 0) REQUIRE(actual.denominator == 1);
	}

	// Clear denominators independently in each row. Multiplying a row by a
	// nonzero integer preserves rank, and scales determinants by that integer.
	std::pair<std::vector<std::vector<std::int64_t>>, std::int64_t> clear_rows(atl::matrix<fraction_element> const &input) {
		std::vector<std::vector<std::int64_t>> result(input.rows(), std::vector<std::int64_t>(input.columns()));
		std::int64_t total_scale = 1;
		for (atl::uint32 row = 0; row < input.rows(); ++row) {
			std::int64_t scale = 1;
			for (auto const &entry : input.row(row)) scale = std::lcm(scale, entry.denominator);
			total_scale *= scale;
			for (atl::uint32 column = 0; column < input.columns(); ++column) result[row][column] = input(row, column).numerator * (scale / input(row, column).denominator);
		}
		return {std::move(result), total_scale};
	}

	// Largest nonzero minor; bounded to at most 3 rows and 4 columns. This
	// shares no pivoting or rational division with the library rank algorithm.
	atl::uint32 minor_rank(atl::matrix<fraction_element> const &input) {
		auto const [integers, ignored_scale] = clear_rows(input);
		(void)ignored_scale;
		atl::uint32 result = 0;
		for (unsigned row_mask = 1; row_mask < (1u << input.rows()); ++row_mask)
			for (unsigned column_mask = 1; column_mask < (1u << input.columns()); ++column_mask) {
				auto const count = atl::uint32(std::popcount(row_mask));
				if (count <= result || count != atl::uint32(std::popcount(column_mask))) continue;
				std::vector<std::vector<std::int64_t>> minor;
				for (atl::uint32 row = 0; row < input.rows(); ++row)
					if ((row_mask & (1u << row)) != 0) {
						std::vector<std::int64_t> entries;
						for (atl::uint32 column = 0; column < input.columns(); ++column)
							if ((column_mask & (1u << column)) != 0) entries.push_back(integers[row][column]);
						minor.push_back(std::move(entries));
					}
				if (lf::leibniz(minor) != 0) result = count;
			}
		return result;
	}

	void check_rational_system(atl::matrix<fraction_element> const &input, std::vector<fraction_element> const &rhs) {
		auto const expected_rank = minor_rank(input);
		REQUIRE(atl::rank(input) == expected_rank);
		atl::matrix<fraction_element> augmented(input.rows(), std::size_t(input.columns()) + 1);
		for (atl::uint32 row = 0; row < input.rows(); ++row) {
			std::ranges::copy(input.row(row), augmented.row(row).begin());
			augmented(row, input.columns()) = rhs[row];
		}
		bool const consistent = minor_rank(augmented) == expected_rank;
		auto const actual = atl::solve_linear_system(input, rhs);
		REQUIRE(actual.is_solvable == consistent);
		REQUIRE(actual.is_unique() == (consistent && expected_rank == input.columns()));
		REQUIRE(actual.null_space.rows() == input.columns() - expected_rank);
		REQUIRE(actual.null_space.columns() == input.columns());
		REQUIRE(minor_rank(actual.null_space) == actual.null_space.rows());
		if (consistent)
			REQUIRE(lf::apply(input, std::span<fraction_element const>(actual.particular)) == rhs);
		else
			REQUIRE(actual.particular.empty());
		std::vector<fraction_element> const zero(input.rows());
		for (atl::uint32 row = 0; row < actual.null_space.rows(); ++row) REQUIRE(lf::apply(input, actual.null_space.row(row)) == zero);
	}
}

TEST_CASE("exact field fuzz: normalized rational arithmetic and comparison", "[nt][exact_field][fuzz]") {
	fuzz::sequence([](auto &random, auto) {
		std::int64_t const left_top = std::int64_t(random() % 41) - 20, right_top = std::int64_t(random() % 41) - 20;
		std::int64_t const left_bottom = (std::int64_t(random() % 7) + 1) * (random() % 2 == 0 ? 1 : -1);
		std::int64_t const right_bottom = (std::int64_t(random() % 7) + 1) * (random() % 2 == 0 ? 1 : -1);
		fraction_element const left(left_top, left_bottom), right(right_top, right_bottom);
		check_fraction(left, left_top, left_bottom);
		check_fraction(right, right_top, right_bottom);
		check_fraction(left + right, lf::reference_integer(left_top) * right_bottom + lf::reference_integer(right_top) * left_bottom, lf::reference_integer(left_bottom) * right_bottom);
		check_fraction(left - right, lf::reference_integer(left_top) * right_bottom - lf::reference_integer(right_top) * left_bottom, lf::reference_integer(left_bottom) * right_bottom);
		check_fraction(left * right, lf::reference_integer(left_top) * right_top, lf::reference_integer(left_bottom) * right_bottom);
		if (right_top != 0) check_fraction(left / right, lf::reference_integer(left_top) * right_bottom, lf::reference_integer(left_bottom) * right_top);
		auto const first_cross = lf::reference_integer(left.numerator) * right.denominator;
		auto const second_cross = lf::reference_integer(right.numerator) * left.denominator;
		REQUIRE((left == right) == (first_cross == second_cross));
		REQUIRE((left < right) == (first_cross < second_cross));
		REQUIRE((left <= right) == (first_cross <= second_cross));
		REQUIRE((left > right) == (first_cross > second_cross));
		REQUIRE((left >= right) == (first_cross >= second_cross));
		REQUIRE(fraction_element(left_top * 3, left_bottom * 3) == left);
		REQUIRE(left - left == fraction_element(0));
		REQUIRE(left + fraction_element(0) == left);
		REQUIRE(left * fraction_element(1) == left);
		if (left_top != 0) REQUIRE(left / left == fraction_element(1));
	},
				   1000);
}

TEST_CASE("exact field fuzz: rational matrices, minors and scaled determinants", "[nt][exact_field][fuzz]") {
	fuzz::sequence([](auto &random, auto step) {
		atl::uint32 const rows = atl::uint32(random() % 4), columns = atl::uint32(random() % 4);
		atl::matrix<fraction_element> input(rows, columns), right(columns, rows);
		// With at most 3 rows/columns, entries [-2,2]/[1,3], all
		// unreduced arithmetic intermediates fit int64, including elimination.
		for (auto &entry : input.entries()) entry = fraction_element(std::int64_t(random() % 5) - 2, std::int64_t(random() % 3) + 1);
		for (auto &entry : right.entries()) entry = fraction_element(std::int64_t(random() % 5) - 2, std::int64_t(random() % 3) + 1);
		if (step % 4 == 0 && rows > 1) std::ranges::copy(input.row(0), input.row(rows - 1).begin());
		if (step % 4 == 1 && rows != 0) std::ranges::fill(input.row(rows - 1), fraction_element(0));
		auto const multiplied = input * right;
		for (atl::uint32 row = 0; row < rows; ++row)
			for (atl::uint32 column = 0; column < rows; ++column) {
				lf::reference_integer numerator = 0, denominator = 1;
				for (atl::uint32 inner = 0; inner < columns; ++inner) {
					auto const left_entry = input(row, inner), right_entry = right(inner, column);
					auto const next_denominator = lf::reference_integer(left_entry.denominator) * right_entry.denominator;
					numerator = numerator * next_denominator + lf::reference_integer(left_entry.numerator) * right_entry.numerator * denominator;
					denominator *= next_denominator;
				}
				check_fraction(multiplied(row, column), numerator, denominator);
			}
		std::vector<fraction_element> rhs(rows);
		for (auto &entry : rhs) entry = fraction_element(std::int64_t(random() % 5) - 2, std::int64_t(random() % 3) + 1);
		check_rational_system(input, rhs);
		rhs = lf::apply(input, std::span<fraction_element const>(std::vector<fraction_element>(columns, fraction_element(1))));
		check_rational_system(input, rhs);
		if (rows == columns) {
			auto const [integers, scale] = clear_rows(input);
			auto const exact = lf::leibniz(integers);
			check_fraction(atl::determinant(input), exact, scale);
			auto const inverted = atl::inverse(input);
			REQUIRE(inverted.has_value() == (exact != 0));
			if (inverted) {
				REQUIRE(inverted->rows() == rows);
				REQUIRE(inverted->columns() == columns);
				auto const unit = atl::matrix<fraction_element>::identity(rows);
				lf::entries_equal(unit, lf::product(input, *inverted));
				lf::entries_equal(unit, lf::product(*inverted, input));
			}
		}
	},
				   1000);
}

TEST_CASE("exact field fuzz: allocating rational matrix operations can retry", "[nt][exact_field][fuzz][allocation]") {
	using matrix_type = atl::matrix<fraction_element>;
	matrix_type const source{{fraction_element(1, 2), fraction_element(1, 3)}, {fraction_element(2), fraction_element(1)}};
	lf::allocating_result(source, [](auto const &input) { return input * input; }, [](auto const &result) { REQUIRE(result == matrix_type{{fraction_element(11, 12), fraction_element(1, 2)}, {fraction_element(3), fraction_element(5, 3)}}); });
	lf::allocating_result(source, [](auto const &input) { return atl::rank(input); }, [](auto result) { REQUIRE(result == 2u); });
	lf::allocating_result(source, [](auto const &input) { return atl::determinant(input); }, [](auto const &result) { REQUIRE(result == fraction_element(-1, 6)); });
	lf::allocating_result(source, [](auto const &input) { return atl::inverse(input); }, [](auto const &result) {
		REQUIRE(result.has_value());
		REQUIRE(*result == matrix_type{{-6, 2}, {12, -3}}); });
	std::vector<fraction_element> const rhs{fraction_element(2, 3), fraction_element(3)};
	lf::allocating_result(source, [&](auto const &input) { return atl::solve_linear_system(input, rhs); }, [](auto const &result) {
		REQUIRE(result.is_unique());
		REQUIRE(result.particular == std::vector<fraction_element>{fraction_element(2), fraction_element(-1)});
		REQUIRE(result.null_space.rows() == 0u);
		REQUIRE(result.null_space.columns() == 2u); });
}
