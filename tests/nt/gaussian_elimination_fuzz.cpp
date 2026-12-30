#include <atl/nt/dynamic_mod_int.hpp>
#include <atl/nt/gaussian_elimination.hpp>
#include <atl/nt/mod_int.hpp>
#include <array>
#include <cmath>
#include <tuple>
#include "../linear_algebra_fuzz_support.hpp"

namespace {
	namespace lf = atl_test::linear_fuzz;
	namespace fuzz = atl_test::fuzz;
	using small_field = atl::mod_int32<3>;
	using determinant_elements = std::tuple<atl::mod_int32<1>, atl::mod_int32<4>, atl::mod_int32<12>, atl::mod_int32<998244353>, atl::mod_int32<4294967295u>, atl::mod_int64<18446744073709551614ull>>;

	std::uint64_t small_power(atl::uint32 exponent) {
		std::uint64_t result = 1;
		for (atl::uint32 index = 0; index < exponent; ++index) result *= 3;
		return result;
	}

	// All assignments to the first 'columns' variables, encoded in base 3.
	// Plain small residues make this independent of both field arithmetic and elimination.
	std::vector<std::uint64_t> solutions(atl::matrix<small_field> const &input, std::vector<small_field> const &rhs, atl::uint32 columns) {
		std::vector<std::uint64_t> result;
		for (std::uint64_t code = 0; code < small_power(columns); ++code) {
			bool matches = true;
			for (atl::uint32 row = 0; row < input.rows(); ++row) {
				auto remaining = code;
				std::uint64_t sum = 0;
				for (atl::uint32 column = 0; column < columns; ++column) {
					sum += input(row, column).value() * (remaining % 3);
					remaining /= 3;
				}
				if (sum % 3 != rhs[row].value()) matches = false;
			}
			if (matches) result.push_back(code);
		}
		return result;
	}

	atl::uint32 rank_from_kernel(std::size_t count, atl::uint32 columns) {
		while (count > 1) {
			REQUIRE(count % 3 == 0);
			count /= 3;
			--columns;
		}
		return columns;
	}

	std::uint64_t encode(std::span<small_field const> vector) {
		std::uint64_t code = 0, place = 1;
		for (auto const &entry : vector) code += entry.value() * place, place *= 3;
		return code;
	}

	void check_system(atl::matrix<small_field> const &input, std::vector<small_field> const &rhs) {
		auto const expected = solutions(input, rhs, input.columns());
		std::vector<small_field> const zero(input.rows());
		auto const kernel = solutions(input, zero, input.columns());
		auto const expected_rank = rank_from_kernel(kernel.size(), input.columns());
		REQUIRE(atl::rank(input) == expected_rank);
		auto const actual = atl::solve_linear_system(input, rhs);
		REQUIRE(actual.is_solvable == !expected.empty());
		REQUIRE(actual.is_unique() == (expected.size() == 1));
		REQUIRE(actual.null_space.rows() == input.columns() - expected_rank);
		REQUIRE(actual.null_space.columns() == input.columns());
		if (actual.is_solvable) {
			REQUIRE(actual.particular.size() == input.columns());
			REQUIRE(lf::apply(input, std::span<small_field const>(actual.particular)) == rhs);
		} else {
			REQUIRE(actual.particular.empty());
		}
		for (atl::uint32 row = 0; row < actual.null_space.rows(); ++row) REQUIRE(lf::apply(input, actual.null_space.row(row)) == zero);

		// Prefix ranks independently identify pivot/free columns. The particular
		// solution has zero free coordinates; any independent kernel basis is valid.
		std::vector<atl::uint32> free_columns, pivot_columns;
		atl::uint32 previous_rank = 0;
		for (atl::uint32 columns = 1; columns <= input.columns(); ++columns) {
			auto const prefix_kernel = solutions(input, zero, columns);
			auto const prefix_rank = rank_from_kernel(prefix_kernel.size(), columns);
			if (prefix_rank == previous_rank)
				free_columns.push_back(columns - 1);
			else
				pivot_columns.push_back(columns - 1);
			previous_rank = prefix_rank;
		}
		for (std::size_t index = 0; index < free_columns.size(); ++index) {
			if (actual.is_solvable) REQUIRE(actual.particular[free_columns[index]] == small_field(0));
		}

		std::vector<std::uint64_t> generated_kernel, generated_solutions;
		for (std::uint64_t code = 0; code < small_power(actual.null_space.rows()); ++code) {
			auto remaining = code;
			std::vector<small_field> vector(input.columns());
			for (atl::uint32 row = 0; row < actual.null_space.rows(); ++row) {
				small_field const coefficient(remaining % 3);
				remaining /= 3;
				for (atl::uint32 column = 0; column < input.columns(); ++column) vector[column] += coefficient * actual.null_space(row, column);
			}
			generated_kernel.push_back(encode(vector));
			if (actual.is_solvable) {
				for (atl::uint32 column = 0; column < input.columns(); ++column) vector[column] += actual.particular[column];
				generated_solutions.push_back(encode(vector));
			}
		}
		std::ranges::sort(generated_kernel);
		std::ranges::sort(generated_solutions);
		REQUIRE(generated_kernel == kernel); // equality also excludes dependent/duplicate basis vectors
		REQUIRE(generated_solutions == expected);

		auto check_echelon = [&]<bool Reduced>() {
			auto transformed = input;
			auto const form = atl::detail::eliminate<Reduced>(transformed, input.columns(), atl::detail::first_nonzero_pivot{});
			REQUIRE(form.pivot_columns == pivot_columns);
			for (atl::uint32 row = 0; row < transformed.rows(); ++row) {
				for (atl::uint32 column = 0; column < transformed.columns(); ++column)
					if (row >= pivot_columns.size() || column < pivot_columns[row]) REQUIRE(transformed(row, column) == small_field(0));
				if (row < pivot_columns.size()) {
					REQUIRE(transformed(row, pivot_columns[row]) != small_field(0));
					if constexpr (Reduced) {
						REQUIRE(transformed(row, pivot_columns[row]) == small_field(1));
						for (atl::uint32 other = 0; other < transformed.rows(); ++other)
							if (other != row) REQUIRE(transformed(other, pivot_columns[row]) == small_field(0));
					}
				}
			}
			REQUIRE(solutions(transformed, zero, input.columns()) == kernel);
		};
		check_echelon.template operator()<false>();
		check_echelon.template operator()<true>();
	}

	template<typename Element>
	Element reduced_integer(lf::reference_integer value) {
		// These bounded determinants fit int64. Reduce the unsigned magnitude
		// so a modulus above INT64_MAX also works without native int128.
		auto const modulus = std::uint64_t(Element::mod());
		auto residue = std::uint64_t(value < 0 ? -value : value) % modulus;
		if (value < 0 && residue != 0) residue = modulus - residue;
		return Element(residue);
	}
}

TEST_CASE("gaussian fuzz: exhaustive solution spaces and echelon forms", "[nt][gaussian_elimination][fuzz]") {
	fuzz::sequence([](auto &random, auto step) {
		atl::uint32 const rows = atl::uint32(random() % 5), columns = atl::uint32(random() % 5);
		atl::matrix<small_field> input(rows, columns);
		for (auto &entry : input.entries()) entry = small_field(random() % 3);
		if (step % 5 == 0) std::ranges::fill(input.entries(), small_field(0));
		if (step % 5 == 1 && rows > 1) std::ranges::copy(input.row(0), input.row(rows - 1).begin());
		if (step % 5 == 2 && rows != 0) std::ranges::fill(input.row(rows - 1), small_field(0));
		if (step % 5 == 3 && rows != 0 && columns != 0) {
			atl::matrix<small_field> left(rows, 1), right(1, columns);
			for (auto &entry : left.entries()) entry = small_field(random() % 3);
			for (auto &entry : right.entries()) entry = small_field(random() % 3);
			auto const entries = lf::product(left, right);
			std::ranges::copy(entries, input.entries().begin());
		}
		std::vector<small_field> rhs(rows);
		for (auto &entry : rhs) entry = small_field(random() % 3);
		check_system(input, rhs);
		// Same coefficient object, alternating arbitrary and guaranteed-consistent RHS.
		rhs = lf::apply(input, std::span<small_field const>(std::vector<small_field>(columns, small_field(1))));
		check_system(input, rhs);
	},
				   1000);
}

TEMPLATE_LIST_TEST_CASE("gaussian fuzz: Euclidean determinants against Leibniz", "[nt][gaussian_elimination][fuzz]", determinant_elements) {
	fuzz::sequence([](auto &random, auto step) {
		atl::uint32 const length = atl::uint32(random() % 7);
		std::vector<std::vector<std::int64_t>> integers(length, std::vector<std::int64_t>(length));
		atl::matrix<TestType> input(length, length);
		for (atl::uint32 row = 0; row < length; ++row)
			for (atl::uint32 column = 0; column < length; ++column) {
				integers[row][column] = step % 4 == 0 ? -1 : std::int64_t(random() % 5) - 2;
				input(row, column) = TestType(integers[row][column]);
			}
		if (length > 1 && step % 4 == 1) {
			integers.back() = integers.front();
			std::ranges::copy(input.row(0), input.row(length - 1).begin());
		}
		auto const exact = lf::leibniz(integers);
		REQUIRE(lf::bareiss(integers) == exact);
		REQUIRE(atl::determinant_any_modulus(input) == reduced_integer<TestType>(exact));
		if constexpr (TestType::mod() == 998244353) REQUIRE(atl::determinant(input) == reduced_integer<TestType>(exact));
	},
				   1000);
}

TEST_CASE("gaussian fuzz: larger Bareiss determinants and inverse identities", "[nt][gaussian_elimination][fuzz]") {
	using prime_element = atl::mod_int32<101>;
	fuzz::sequence([](auto &random, auto step) {
		atl::uint32 const length = atl::uint32(random() % 9);
		atl::matrix<prime_element> input(length, length);
		std::vector<std::vector<std::int64_t>> integers(length, std::vector<std::int64_t>(length));
		for (atl::uint32 row = 0; row < length; ++row)
			for (atl::uint32 column = 0; column < length; ++column) {
				integers[row][column] = std::int64_t(random() % 5) - 2;
				input(row, column) = prime_element(integers[row][column]);
			}
		if (length > 1 && step % 3 == 0) {
			integers.back() = integers.front();
			std::ranges::copy(input.row(0), input.row(length - 1).begin());
		}
		auto const expected = reduced_integer<prime_element>(lf::bareiss(integers));
		REQUIRE(atl::determinant(input) == expected);
		auto const inverted = atl::inverse(input);
		REQUIRE(inverted.has_value() == (expected != prime_element(0)));
		if (inverted) {
			REQUIRE(inverted->rows() == length);
			REQUIRE(inverted->columns() == length);
			auto const unit = atl::matrix<prime_element>::identity(length);
			lf::entries_equal(unit, lf::product(input, *inverted));
			lf::entries_equal(unit, lf::product(*inverted, input));
		}
	},
				   1000);

	// Larger reference eliminations remain bounded even without native int128:
	// signed permutation matrices have only 0 and +/-1 minors.
	for (atl::uint32 length : {10u, 20u, 40u}) {
		std::vector<std::vector<std::int64_t>> integers(length, std::vector<std::int64_t>(length));
		atl::matrix<prime_element> input(length, length);
		for (atl::uint32 row = 0; row < length; ++row) {
			integers[row][length - 1 - row] = row % 2 == 0 ? -1 : 1;
			input(row, length - 1 - row) = prime_element(integers[row][length - 1 - row]);
		}
		REQUIRE(atl::rank(input) == length);
		auto const expected = reduced_integer<prime_element>(lf::bareiss(integers));
		REQUIRE(atl::determinant(input) == expected);
		REQUIRE(atl::inverse(input).has_value());
	}

	using dynamic_element = atl::dynamic_mod_int32<741>;
	dynamic_element::set_mod(12);
	REQUIRE(atl::determinant_any_modulus(atl::matrix<dynamic_element>{{2, 1}, {4, 3}}) == dynamic_element(2));
	dynamic_element::set_mod(101);
	REQUIRE(atl::determinant(atl::matrix<dynamic_element>{{2, 1}, {4, 3}}) == dynamic_element(2));
}

TEST_CASE("gaussian fuzz: allocation failures preserve reusable inputs", "[nt][gaussian_elimination][fuzz][allocation]") {
	using prime_element = atl::mod_int32<101>;
	using matrix_type = atl::matrix<prime_element>;
	matrix_type const source{{1, 2}, {3, 5}};
	lf::allocating_result(source, [](auto const &input) { return atl::rank(input); }, [](auto result) { REQUIRE(result == 2u); });
	lf::allocating_result(source, [](auto const &input) { return atl::determinant(input); }, [](auto result) { REQUIRE(result == prime_element(-1)); });
	lf::allocating_result(source, [](auto const &input) { return atl::determinant_any_modulus(input); }, [](auto result) { REQUIRE(result == prime_element(-1)); });
	lf::allocating_result(source, [](auto const &input) { return atl::inverse(input); }, [&](auto const &result) {
		REQUIRE(result.has_value());
		REQUIRE(*result == matrix_type{{-5, 2}, {3, -1}});
		lf::entries_equal(matrix_type::identity(2), lf::product(source, *result)); });
	std::vector<prime_element> const rhs{8, 21};
	lf::allocating_result(source, [&](auto const &input) { return atl::solve_linear_system(input, rhs); }, [](auto const &result) {
		REQUIRE(result.is_unique());
		REQUIRE(result.particular == std::vector<prime_element>{2, 3});
		REQUIRE(result.null_space.rows() == 0u);
		REQUIRE(result.null_space.columns() == 2u); });
	matrix_type const singular{{1, 2, 0}, {2, 4, 0}};
	for (bool consistent : {false, true}) {
		std::vector<prime_element> const dependent_rhs{3, consistent ? 6 : 7};
		lf::allocating_result(singular, [&](auto const &input) { return atl::solve_linear_system(input, dependent_rhs); }, [&](auto const &result) {
			REQUIRE(result.is_solvable == consistent);
			REQUIRE_FALSE(result.is_unique());
			REQUIRE(result.null_space.rows() == 2u);
			REQUIRE(result.null_space.columns() == 3u);
			std::vector<prime_element> const zero(2);
			for (atl::uint32 row = 0; row < 2; ++row) REQUIRE(lf::apply(singular, result.null_space.row(row)) == zero);
			auto const first = result.null_space(0, 1) * result.null_space(1, 2);
			auto const second = result.null_space(0, 2) * result.null_space(1, 1);
			REQUIRE(first != second);
			if (consistent) REQUIRE(result.particular == std::vector<prime_element>{3, 0, 0});
			else REQUIRE(result.particular.empty()); });
	}
	matrix_type const square_singular{{1, 2}, {2, 4}};
	lf::allocating_result(square_singular, [](auto const &input) { return atl::inverse(input); }, [](auto const &result) { REQUIRE_FALSE(result.has_value()); });

	atl::matrix<double> const floating_source{{1, 2}, {3, 5}};
	lf::allocating_result(floating_source, [](auto const &input) { return atl::rank(input, 1e-10); }, [](auto result) { REQUIRE(result == 2u); });
	lf::allocating_result(floating_source, [](auto const &input) { return atl::determinant(input); }, [](auto result) { REQUIRE(std::abs(result + 1) < 1e-10); });
	lf::allocating_result(floating_source, [](auto const &input) { return atl::inverse(input, 1e-10); }, [&](auto const &result) {
		REQUIRE(result.has_value());
		auto const multiplied = lf::product(floating_source, *result);
		std::array<double, 4> const unit{1, 0, 0, 1};
		for (std::size_t index = 0; index < unit.size(); ++index) REQUIRE(std::abs(multiplied[index] - unit[index]) < 1e-10); });
	std::vector<double> const floating_rhs{8, 21};
	lf::allocating_result(floating_source, [&](auto const &input) { return atl::solve_linear_system(input, floating_rhs, 1e-10); }, [](auto const &result) {
		REQUIRE(result.is_unique());
		REQUIRE(result.particular.size() == 2u);
		REQUIRE(std::abs(result.particular[0] - 2) < 1e-10);
		REQUIRE(std::abs(result.particular[1] - 3) < 1e-10); });
}

TEST_CASE("gaussian fuzz: floating overloads on bounded integer systems", "[nt][gaussian_elimination][fuzz]") {
	fuzz::sequence([](auto &random, auto) {
		atl::uint32 const rows = atl::uint32(random() % 6), columns = atl::uint32(random() % 6);
		atl::uint32 const expected_rank = atl::uint32(random() % ((std::min)(rows, columns) + 1));
		atl::matrix<double> input(rows, columns);
		for (atl::uint32 row = 0; row < expected_rank; ++row) {
			input(row, row) = random() % 2 == 0 ? 1.0 : -1.0;
			for (atl::uint32 column = row + 1; column < columns; ++column) input(row, column) = double(std::int64_t(random() % 5) - 2);
		}
		// Invertible row operations preserve the known rank; keep the zero
		// rows at the end so an inconsistent RHS can be constructed exactly.
		if (expected_rank > 1) {
			std::ranges::swap_ranges(input.row(0), input.row(expected_rank - 1));
			for (atl::uint32 column = 0; column < columns; ++column) input(1, column) += input(0, column);
		}
		REQUIRE(atl::rank(input, 1e-10) == expected_rank);
		std::vector<double> vector(columns);
		for (auto &entry : vector) entry = double(std::int64_t(random() % 5) - 2);
		auto rhs = lf::apply(input, std::span<double const>(vector));
		auto const result = atl::solve_linear_system(input, rhs, 1e-10);
		REQUIRE(result.is_solvable);
		REQUIRE(result.is_unique() == (expected_rank == columns));
		REQUIRE(result.null_space.rows() == columns - expected_rank);
		REQUIRE(result.null_space.columns() == columns);
		auto const residual = lf::apply(input, std::span<double const>(result.particular));
		for (atl::uint32 row = 0; row < rows; ++row) REQUIRE(std::abs(residual[row] - rhs[row]) < 1e-8);
		for (atl::uint32 basis = 0; basis < result.null_space.rows(); ++basis) {
			auto const zero = lf::apply(input, result.null_space.row(basis));
			for (double entry : zero) REQUIRE(std::abs(entry) < 1e-8);
		}
		if (rows > expected_rank) {
			rhs.back() = 1.0;
			auto const inconsistent = atl::solve_linear_system(input, rhs, 1e-10);
			REQUIRE_FALSE(inconsistent.is_solvable);
			REQUIRE(inconsistent.particular.empty());
			REQUIRE(inconsistent.null_space.rows() == columns - expected_rank);
		}
		if (rows == columns) {
			std::vector<std::vector<std::int64_t>> integers(rows, std::vector<std::int64_t>(columns));
			for (atl::uint32 row = 0; row < rows; ++row)
				for (atl::uint32 column = 0; column < columns; ++column) integers[row][column] = std::int64_t(input(row, column));
			auto const exact = double(lf::leibniz(integers));
			REQUIRE(std::abs(atl::determinant(input) - exact) < 1e-8);
			auto const inverted = atl::inverse(input, 1e-10);
			REQUIRE(inverted.has_value() == (expected_rank == rows));
			if (inverted) {
				REQUIRE(inverted->rows() == rows);
				REQUIRE(inverted->columns() == columns);
				auto const multiplied = lf::product(input, *inverted);
				for (atl::uint32 row = 0; row < rows; ++row)
					for (atl::uint32 column = 0; column < columns; ++column) REQUIRE(std::abs(multiplied[std::size_t(row) * columns + column] - (row == column ? 1.0 : 0.0)) < 1e-8);
			}
		}
	},
				   1000);
}
