#include <atl/nt/bit_matrix.hpp>
#include <array>
#include <bit>
#include "../linear_algebra_fuzz_support.hpp"

namespace {
	namespace lf = atl_test::linear_fuzz;
	namespace fuzz = atl_test::fuzz;

	void check_binary_system(atl::bit_matrix const &input, lf::bit_rows const &model, std::vector<bool> const &rhs) {
		auto reduced = model;
		for (std::size_t row = 0; row < reduced.size(); ++row) reduced[row].push_back(rhs[row]);
		auto const pivots = lf::bit_reduce(reduced, input.columns());
		REQUIRE(atl::rank(input) == pivots.size());
		bool consistent = true;
		for (std::size_t row = pivots.size(); row < reduced.size(); ++row)
			if (reduced[row].back()) consistent = false;
		auto const result = atl::solve_linear_system(input, rhs);
		REQUIRE(result.is_solvable == consistent);
		REQUIRE(result.is_unique() == (consistent && pivots.size() == input.columns()));
		REQUIRE(result.null_space.rows() == input.columns() - pivots.size());
		REQUIRE(result.null_space.columns() == input.columns());
		std::vector<bool> expected_particular;
		if (consistent) {
			expected_particular.resize(input.columns());
			for (std::size_t row = 0; row < pivots.size(); ++row) expected_particular[pivots[row]] = reduced[row].back();
			REQUIRE(lf::bit_apply(model, result.particular) == rhs);
		}
		REQUIRE(result.particular == expected_particular);

		auto const actual_basis = lf::unpack(result.null_space);
		std::vector<bool> const zero(input.rows());
		for (auto const &vector : actual_basis) REQUIRE(lf::bit_apply(model, vector) == zero);
		// Project onto free coordinates: this is an isomorphism on the kernel.
		// Its rank checks independence without prescribing basis order.
		lf::bit_rows projection(actual_basis.size(), std::vector<bool>(actual_basis.size()));
		std::size_t free_index = 0;
		for (atl::uint32 column = 0; column < input.columns(); ++column)
			if (std::ranges::find(pivots, column) == pivots.end()) {
				for (std::size_t row = 0; row < actual_basis.size(); ++row) projection[row][free_index] = actual_basis[row][column];
				++free_index;
			}
		auto const basis_pivots = lf::bit_reduce(projection, result.null_space.rows());
		REQUIRE(basis_pivots.size() == actual_basis.size());

		// Check the packed echelon implementation against individual bool rows.
		auto echelon = input;
		auto const actual_pivots = atl::detail::eliminate<true>(echelon, input.columns());
		REQUIRE(actual_pivots == pivots);
		for (auto &row : reduced) row.pop_back();
		REQUIRE(lf::unpack(echelon) == reduced);
		auto forward = input;
		auto const forward_pivots = atl::detail::eliminate<false>(forward, input.columns());
		REQUIRE(forward_pivots == pivots);
		for (std::size_t pivot = 0; pivot < pivots.size(); ++pivot)
			for (atl::uint32 row = atl::uint32(pivot + 1); row < input.rows(); ++row) REQUIRE_FALSE(forward.test(row, pivots[pivot]));
	}

	void check_words(atl::bit_matrix const &input, lf::bit_rows const &model) {
		REQUIRE(lf::unpack(input) == model);
		for (atl::uint32 row = 0; row < input.rows(); ++row) {
			auto const words = input.row_words(row);
			REQUIRE(words.size() == (std::size_t(input.columns()) + 63) / 64);
			for (std::size_t word = 0; word < words.size(); ++word) {
				std::uint64_t expected = 0;
				for (unsigned bit = 0; bit < 64; ++bit) {
					auto const column = word * 64 + bit;
					if (column < input.columns() && model[row][column]) expected |= std::uint64_t(1) << bit;
				}
				REQUIRE(words[word] == expected); // also verifies that padding bits stay zero
			}
		}
	}
}

TEST_CASE("bit matrix fuzz: exhaustive small systems and packed row operations", "[nt][bit_matrix][fuzz]") {
	fuzz::sequence([](auto &random, auto step) {
		atl::uint32 const rows = atl::uint32(random() % 7), columns = atl::uint32(random() % 8);
		atl::bit_matrix input(rows, columns);
		lf::bit_rows model(rows, std::vector<bool>(columns));
		for (atl::uint32 row = 0; row < rows; ++row)
			for (atl::uint32 column = 0; column < columns; ++column) {
				bool const value = step % 5 == 0 ? false : random() % 2 != 0;
				input.set(row, column, value);
				model[row][column] = value;
			}
		if (rows > 1 && step % 5 == 1) {
			std::ranges::copy(input.row_words(0), input.row_words(rows - 1).begin());
			model.back() = model.front();
		}
		if (rows != 0 && columns != 0) {
			auto const row = atl::uint32(random() % rows), column = atl::uint32(random() % columns);
			input.flip(row, column);
			model[row][column] = !model[row][column];
			input.set(row, column, false);
			model[row][column] = false;
		}
		check_words(input, model);
		std::vector<bool> rhs(rows);
		for (atl::uint32 row = 0; row < rows; ++row) rhs[row] = random() % 2 != 0;
		check_binary_system(input, model, rhs);

		// Enumerate all actual solutions and all affine combinations. Equality
		// verifies completeness, independence, and the inconsistent result.
		std::vector<std::uint64_t> expected, generated;
		std::vector<bool> vector(columns);
		for (std::uint64_t code = 0; code < (std::uint64_t(1) << columns); ++code) {
			for (atl::uint32 column = 0; column < columns; ++column) vector[column] = ((code >> column) & 1) != 0;
			if (lf::bit_apply(model, vector) == rhs) expected.push_back(code);
		}
		auto const result = atl::solve_linear_system(input, rhs);
		if (result.is_solvable)
			for (std::uint64_t code = 0; code < (std::uint64_t(1) << result.null_space.rows()); ++code) {
				auto candidate = result.particular;
				for (atl::uint32 row = 0; row < result.null_space.rows(); ++row)
					if (((code >> row) & 1) != 0)
						for (atl::uint32 column = 0; column < columns; ++column) candidate[column] = candidate[column] != result.null_space.test(row, column);
				std::uint64_t encoded = 0;
				for (atl::uint32 column = 0; column < columns; ++column)
					if (candidate[column]) encoded |= std::uint64_t(1) << column;
				generated.push_back(encoded);
			}
		std::ranges::sort(generated);
		REQUIRE(generated == expected);

		if (rows > 1) {
			auto const before = atl::rank(input);
			std::ranges::swap_ranges(input.row_words(0), input.row_words(rows - 1));
			std::swap(model.front(), model.back());
			for (std::size_t word = 0; word < input.row_words(0).size(); ++word) input.row_words(0)[word] ^= input.row_words(1)[word];
			for (atl::uint32 column = 0; column < columns; ++column) model[0][column] = model[0][column] != model[1][column];
			check_words(input, model);
			REQUIRE(atl::rank(input) == before);
		}
		atl::bit_matrix reused(10, 129);
		reused.set(9, 128);
		reused = input;
		REQUIRE(reused == input);
		auto moved = std::move(reused);
		REQUIRE(moved == input);
		REQUIRE(reused == atl::bit_matrix{});
		reused = std::move(moved);
		REQUIRE(moved == atl::bit_matrix{});
		rhs = lf::bit_apply(model, std::vector<bool>(columns, true));
		check_binary_system(reused, model, rhs);
	},
				   1000);
}

TEST_CASE("bit matrix fuzz: widths around 64 and 128 with augmented boundary bits", "[nt][bit_matrix][fuzz]") {
	fuzz::sequence([](auto &random, auto step) {
		constexpr std::array<atl::uint32, 8> widths{0, 1, 63, 64, 65, 127, 128, 129};
		auto const columns = widths[std::size_t(step % widths.size())];
		// Few rows keep the default 1000 comparisons cheap even when the
		// returned null-space basis is almost 129x129.
		atl::uint32 const rows = atl::uint32(random() % 4);
		atl::bit_matrix input(rows, columns);
		lf::bit_rows model(rows, std::vector<bool>(columns));
		for (atl::uint32 row = 0; row < rows; ++row)
			for (atl::uint32 column = 0; column < columns; ++column) {
				bool const value = random() % 2 != 0;
				input.set(row, column, value);
				model[row][column] = value;
			}
		if (rows > 1) {
			std::ranges::swap_ranges(input.row_words(0), input.row_words(1));
			std::swap(model[0], model[1]);
			for (std::size_t word = 0; word < input.row_words(0).size(); ++word) input.row_words(0)[word] ^= input.row_words(1)[word];
			for (atl::uint32 column = 0; column < columns; ++column) model[0][column] = model[0][column] != model[1][column];
		}
		check_words(input, model);
		auto rhs = lf::bit_apply(model, std::vector<bool>(columns, true));
		if (step % 2 != 0)
			for (atl::uint32 row = 0; row < rows; ++row) rhs[row] = random() % 2 != 0;
		check_binary_system(input, model, rhs);
	},
				   1000);

	// Full-rank square and deliberately singular systems at every boundary.
	for (atl::uint32 length : {1u, 63u, 64u, 65u, 127u, 128u, 129u}) {
		atl::bit_matrix input(length, length);
		lf::bit_rows model(length, std::vector<bool>(length));
		for (atl::uint32 row = 0; row < length; ++row) {
			input.set(row, length - 1 - row);
			model[row][length - 1 - row] = true;
		}
		check_binary_system(input, model, std::vector<bool>(length, true));
		input.set(0, length - 1, false);
		model[0][length - 1] = false;
		check_binary_system(input, model, std::vector<bool>(length, true));
		check_binary_system(input, model, std::vector<bool>(length, false));
	}
}

TEST_CASE("bit matrix fuzz: allocation sweeps, assignment and retry", "[nt][bit_matrix][fuzz][allocation]") {
	atl::bit_matrix source(3, 65);
	source.set(0, 0);
	source.set(1, 64);
	source.set(2, 0);
	lf::allocating_result(source, [](auto const &) { return atl::bit_matrix(4, 129); }, [](auto const &result) { REQUIRE(result == atl::bit_matrix(4, 129)); });
	lf::allocating_result(source, [](auto const &input) { return atl::bit_matrix(input); }, [&](auto const &result) { REQUIRE(result == source); });
	lf::allocating_result(source, [](auto const &input) { return atl::rank(input); }, [](auto result) { REQUIRE(result == 2u); });
	for (bool consistent : {false, true}) {
		std::vector<bool> const rhs{true, false, consistent};
		lf::allocating_result(source, [&](auto const &input) { return atl::solve_linear_system(input, rhs); }, [&](auto const &result) {
			REQUIRE(result.is_solvable == consistent);
			REQUIRE(result.null_space.rows() == 63u);
			REQUIRE(result.null_space.columns() == 65u);
			if (consistent) {
				std::vector<bool> expected(65);
				expected[0] = true;
				REQUIRE(result.particular == expected);
			} else REQUIRE(result.particular.empty());
			auto const basis = lf::unpack(result.null_space);
			lf::bit_rows projection(basis.size(), std::vector<bool>(63));
			auto const model = lf::unpack(source);
			std::vector<bool> const zero(3);
			for (std::size_t row = 0; row < basis.size(); ++row) {
				REQUIRE(lf::bit_apply(model, basis[row]) == zero);
				for (std::size_t column = 0; column < 63; ++column) projection[row][column] = basis[row][column + 1];
			}
			auto const pivots = lf::bit_reduce(projection, 63);
			REQUIRE(pivots.size() == 63u); });
	}
	atl::bit_matrix const initial(1, 1);
	fuzz::allocation_sweep([&] { return initial; }, [&](auto &target) { target = source; }, [&](auto &target, bool failed) {
		REQUIRE(target == (failed ? initial : source));
		target = source;
		REQUIRE(target == source);
		target = atl::bit_matrix(1, 1);
		REQUIRE(target == initial); });
}
