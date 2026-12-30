#include <atl/dp/row_minima.hpp>
#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
#include <span>
#include "../fuzz_support.hpp"
#include "monge_costs.hpp"

namespace {
	namespace fz = atl_test::fuzz;

	template<typename Compare>
	void check_rows(atl_test::matrix const &matrix, std::size_t columns, Compare compare) {
		auto const observe = [&] { return matrix.size(); };
		auto cost = fz::reentrant_callback(observe, [&](atl::uint32 row, atl::uint32 column) {
			return std::span<atl::int64 const>(matrix[row])[column];
		});
		auto order = [&, compare](atl::int64 const &left, atl::int64 const &right) {
			auto const before = observe();
			bool const result = compare(left, right);
			REQUIRE(observe() == before);
			return result;
		};
		auto const divided = atl::monotone_row_minima(matrix.size(), columns, cost, order);
		auto const smawk = atl::totally_monotone_row_minima(matrix.size(), columns, cost, order);
		REQUIRE(divided.column.size() == matrix.size());
		REQUIRE(divided.value.size() == matrix.size());
		REQUIRE(smawk.column == divided.column);
		REQUIRE(smawk.value == divided.value);
		for (std::size_t row = 0; row < matrix.size(); ++row) {
			std::size_t best = 0;
			for (std::size_t column = 1; column < columns; ++column)
				if (compare(matrix[row][column], matrix[row][best])) best = column;
			REQUIRE(divided.column[row] == best);
			REQUIRE(divided.value[row] == matrix[row][best]);
		}
	}
}

TEST_CASE("row minima fuzz: rectangular Monge and totally monotone shapes", "[dp][fuzz][row_minima]") {
	fz::sequence([](auto &random, auto step) {
		std::size_t const rows = step % 7 == 0 ? 0 : std::size_t(random() % 10);
		std::size_t const columns = rows == 0 ? std::size_t(random() % 10) : 1 + std::size_t(random() % 10);
		auto matrix = atl_test::random_monge(rows, columns, random, step % 4 == 0 ? 0 : 3, 10);
		if (step % 4 == 0)
			for (auto &row : matrix) std::ranges::fill(row, -7);
		if (step % 4 == 1) {
			// Increasing row scales preserve total monotonicity of squared
			// distance to ordered centers, but need not preserve Monge costs.
			std::vector<std::size_t> centers(rows);
			for (auto &center : centers) center = std::size_t(random() % columns);
			std::ranges::sort(centers);
			for (std::size_t row = 0; row < rows; ++row)
				for (std::size_t column = 0; column < columns; ++column) {
					auto const distance = atl::int64(column) - atl::int64(centers[row]);
					matrix[row][column] = atl::int64(row + 1) * distance * distance;
				}
		}
		check_rows(matrix, columns, std::less<>{});
		for (auto &row : matrix)
			for (auto &value : row) value = -value;
		check_rows(matrix, columns, std::greater<>{});
	},
				 1000);
}

TEST_CASE("row minima fuzz: monotonicity alone and large values", "[dp][fuzz][row_minima]") {
	fz::sequence([](auto &random, auto step) {
		std::size_t const rows = std::size_t(random() % 9), columns = 1 + std::size_t(random() % 9);
		std::vector<std::size_t> centers(rows);
		for (auto &center : centers) center = std::size_t(random() % columns);
		std::ranges::sort(centers);
		atl_test::matrix matrix(rows, std::vector<atl::int64>(columns));
		auto const base = step % 2 == 0 ? (std::numeric_limits<atl::int64>::max)() - 50 : (std::numeric_limits<atl::int64>::min)();
		for (std::size_t row = 0; row < rows; ++row) {
			for (auto &value : matrix[row]) value = base + 1 + atl::int64(random() % 20);
			matrix[row][centers[row]] = base;
		}
		auto cost = [&](atl::uint32 row, atl::uint32 column) { return matrix[row][column]; };
		auto const actual = atl::monotone_row_minima(rows, columns, cost);
		REQUIRE(actual.column.size() == rows);
		for (std::size_t row = 0; row < rows; ++row) {
			REQUIRE(actual.column[row] == centers[row]);
			REQUIRE(actual.value[row] == base);
		}
	},
				 1000);
}

TEST_CASE("row minima fuzz: allocation sweeps retain reusable outputs", "[dp][fuzz][row_minima][allocation]") {
	auto const cost = [](atl::uint32 row, atl::uint32 column) {
		auto const distance = atl::int64(row) - atl::int64(column);
		return distance * distance;
	};
	for (bool smawk : {false, true}) {
		auto run = [&](atl::row_minima_result<atl::int64> &output) {
			output = smawk ? atl::totally_monotone_row_minima(9, 7, cost) : atl::monotone_row_minima(9, 7, cost);
		};
		fz::allocation_sweep([] { return atl::row_minima_result<atl::int64>{{7}, {42}}; }, run, [&](auto &output, bool failed) {
			if (failed) {
				REQUIRE(output.value == std::vector<atl::int64>{42});
				REQUIRE(output.column == std::vector<atl::uint32>{7});
				run(output);
			}
			REQUIRE(output.column == std::vector<atl::uint32>{0, 1, 2, 3, 4, 5, 6, 6, 6});
			REQUIRE(output.value == std::vector<atl::int64>{0, 0, 0, 0, 0, 0, 0, 1, 4});
			output = atl::monotone_row_minima(1, 1, cost);
			REQUIRE(output.value == std::vector<atl::int64>{0}); });
	}
}
