#include <atl/graph/assignment.hpp>
#include <array>
#include <compare>
#include <forward_list>
#include <limits>
#include <ranges>
#include <span>
#include <vector>
#include "../expect_abort.hpp"
#include "../graph_fuzz_support.hpp"

namespace gf = atl_test::graph_fuzz;
namespace fuzz = atl_test::fuzz;
namespace g = atl::graph;
using gf::I;
using gf::W;

namespace {
	template<typename C, typename S>
	void certify(std::vector<std::vector<C>> const &costs, g::assignment_result<S> const &result, W expected) {
		std::size_t const rows = costs.size(), cols = rows ? costs[0].size() : 0;
		REQUIRE(result.row_to_col.size() == rows);
		REQUIRE(result.col_to_row.size() == cols);
		REQUIRE(result.row_potential.size() == rows);
		REQUIRE(result.col_potential.size() == cols);
		std::size_t count = 0;
		W objective = 0, dual = 0;
		for (std::size_t i = 0; i < rows; ++i) {
			auto const j = result.row_to_col[i];
			dual += W(result.row_potential[i]);
			if (rows > cols) {
				REQUIRE(result.row_potential[i] <= 0);
				if (j == g::none) REQUIRE(result.row_potential[i] == 0);
			}
			if (j == g::none) {
				REQUIRE(rows > cols);
				continue;
			}
			REQUIRE(j < cols);
			REQUIRE(result.col_to_row[j] == i);
			objective += W(costs[i][j]);
			++count;
		}
		for (std::size_t j = 0; j < cols; ++j) {
			auto const i = result.col_to_row[j];
			dual += W(result.col_potential[j]);
			if (cols > rows) {
				REQUIRE(result.col_potential[j] <= 0);
				if (i == g::none) REQUIRE(result.col_potential[j] == 0);
			}
			if (i == g::none) {
				REQUIRE(cols > rows);
				continue;
			}
			REQUIRE(i < rows);
			REQUIRE(result.row_to_col[i] == j);
		}
		REQUIRE(count == (std::min)(rows, cols));
		REQUIRE(objective == W(result.cost));
		REQUIRE(objective == expected);
		REQUIRE(dual == objective);
		for (std::size_t i = 0; i < rows; ++i)
			for (std::size_t j = 0; j < cols; ++j) {
				W const price = W(result.row_potential[i]) + W(result.col_potential[j]);
				REQUIRE(price <= W(costs[i][j]));
				if (result.row_to_col[i] == j) REQUIRE(price == W(costs[i][j]));
			}
	}

	template<typename R>
	concept accepts_matrix = requires(R const &range) { g::assignment<I>(range); };
	static_assert(!accepts_matrix<std::forward_list<std::vector<int>>>);
	static_assert(!accepts_matrix<std::vector<std::forward_list<int>>>);

	/** @brief Small storage with a wide size: exercise rejection before size_t narrowing or allocation. */
	template<typename T>
	struct Oversized {
		std::array<T, 1> data{};

		auto begin() const { return data.begin(); }

		auto end() const { return data.end(); }

		atl::uint64 size() const { return atl::uint64(1) << 32; }

		auto const &operator[](std::size_t) const { return data[0]; }
	};
}

TEST_CASE("assignment fuzz: exhaustive injections in both orientations", "[graph][fuzz]") {
	fuzz::sequence([](auto &random, std::uint64_t step) {
		std::size_t const rows = std::size_t(random() % 8), cols = std::size_t(random() % 8);
		std::vector<std::vector<I>> costs(rows, std::vector<I>(cols));
		for (auto &row : costs)
			for (auto &cell : row) cell = I(random() % (step % 2 ? 3 : 31)) - (step % 2 ? 1 : 15);
		auto const expected = gf::brute_assignment(costs);
		certify(costs, g::assignment(costs), expected);
		std::vector<std::vector<atl::int32>> narrow(rows, std::vector<atl::int32>(cols));
		for (std::size_t i = 0; i < rows; ++i)
			for (std::size_t j = 0; j < cols; ++j) narrow[i][j] = atl::int32(costs[i][j]);
		certify(narrow, g::assignment(narrow), expected);
		certify(narrow, g::assignment<I>(narrow), expected);
	},
				   1000);
}

TEST_CASE("assignment fuzz: Monge anti-Monge ties plateaus and unbalanced matrices", "[graph][fuzz]") {
	for (std::size_t rows : {std::size_t(1), std::size_t(3), std::size_t(8)})
		for (std::size_t cols : {std::size_t(0), std::size_t(1), std::size_t(3), std::size_t(8)})
			for (unsigned shape = 0; shape < 5; ++shape) {
				std::vector<std::vector<I>> costs(rows, std::vector<I>(cols));
				for (std::size_t i = 0; i < rows; ++i)
					for (std::size_t j = 0; j < cols; ++j) {
						I const delta = I(i) - I(j);
						if (shape == 0) costs[i][j] = delta * delta - 4;
						if (shape == 1) costs[i][j] = -delta * delta;
						if (shape == 2) costs[i][j] = -7;
						if (shape == 3) costs[i][j] = (j == i || j == (i + 1) % cols) ? -1 : 0;
						if (shape == 4) costs[i][j] = I((i * 13 + j * 7) % 5) - 2;
					}
				auto const expected = gf::brute_assignment(costs);
				certify(costs, g::assignment(costs), expected);
				std::ranges::reverse(costs);
				certify(costs, g::assignment(costs), expected);
			}
}

TEST_CASE("assignment fuzz: spans generated rows cells and read-only callbacks", "[graph][fuzz]") {
	for (auto costs : {std::vector<std::vector<I>>{{-2, 1, -2}, {0, -3, 0}}, {{-2, 0}, {1, -3}, {-2, 0}}}) {
		auto const original = costs;
		auto const expected = gf::brute_assignment(costs);
		certify(costs, g::assignment(std::span(costs)), expected);
		std::vector<std::span<I const>> spans;
		for (auto const &row : costs) spans.emplace_back(row);
		certify(costs, g::assignment(std::span(spans)), expected);
		auto read_row = fuzz::reentrant_callback([&] { return costs[0][0]; }, [&](std::size_t i) { return std::span<I const>(costs[i]); });
		auto const generated_rows = std::views::iota(std::size_t(0), costs.size()) | std::views::transform(std::ref(read_row));
		certify(costs, g::assignment(generated_rows), expected);
		auto read_cell = fuzz::reentrant_callback([&] { return costs.back().back(); }, [&](std::size_t i, std::size_t j) { return costs[i][j]; });
		auto const generated_cells = std::views::iota(std::size_t(0), costs.size()) | std::views::transform([&](std::size_t i) {
										 return std::views::iota(std::size_t(0), costs[i].size()) | std::views::transform([&, i](std::size_t j) { return read_cell(i, j); });
									 });
		certify(costs, g::assignment(generated_cells), expected);
		REQUIRE(costs == original);
	}
	std::array<std::array<int, 3>, 2> const fixed{{{{-2, 1, -2}}, {{0, -3, 0}}}};
	certify(std::vector<std::vector<int>>{{-2, 1, -2}, {0, -3, 0}}, g::assignment(fixed), -5);
	std::vector<std::vector<bool>> const packed{{true, false, true}, {false, true, true}};
	certify(packed, g::assignment<I>(packed), 0);
	std::vector<std::vector<double>> const exact{{-2, 1}, {0, -3}, {-2, 0}};
	certify(exact, g::assignment<I>(exact), -5);
}

TEST_CASE("assignment fuzz: conservative limits unsigned cells and 128-bit sums", "[graph][fuzz]") {
	I const d = (std::numeric_limits<I>::max)() / 64;
	std::vector<std::vector<I>> const costs{{d, -d, 0}, {-d, 0, d}, {0, d, -d}};
	certify(costs, g::assignment(costs), gf::brute_assignment(costs));
	std::vector<std::vector<atl::uint32>> const unsigned_costs{{4'000'000'000u, 3'000'000'000u}, {3'000'000'000u, 4'000'000'000u}, {3'500'000'000u, 3'500'000'000u}};
	certify(unsigned_costs, g::assignment<I>(unsigned_costs), gf::brute_assignment(unsigned_costs));
	I const huge = (std::numeric_limits<I>::max)();
	std::vector<std::vector<I>> const wide{{huge, huge - 1}, {huge - 1, huge}, {huge, huge}};
	certify(wide, g::assignment<W>(wide), gf::brute_assignment(wide));
	REQUIRE(atl_test::aborts([] { (void)g::assignment(Oversized<std::array<int, 1>>{}); }));
	REQUIRE(atl_test::aborts([] { (void)g::assignment(std::array<Oversized<int>, 1>{}); }));
}

TEST_CASE("assignment fuzz: repeated results shrink and allocation failures retry", "[graph][fuzz][allocations]") {
	std::vector<std::vector<I>> const large{{2, -1, 0}, {-3, 2, 1}, {1, 0, -1}, {0, 0, 0}};
	auto result = g::assignment(large);
	for (auto const &small : {std::vector<std::vector<I>>{{-7}}, {{}, {}}, {}}) {
		for (int repeat = 0; repeat < 2; ++repeat) {
			result = g::assignment(small);
			certify(small, result, gf::brute_assignment(small));
		}
	}
	for (auto const &costs : {large, std::vector<std::vector<I>>{{2, -3, 1, 0}, {-1, 2, 0, 0}}, {{2, -1, 0}, {1, 2, -3}, {-2, 1, 2}}}) {
		auto const expected = gf::brute_assignment(costs);
		gf::allocation_retry([&] { return g::assignment(costs); }, [&](auto const &r) { certify(costs, r, expected); });
	}
}

namespace {
	/** @brief A sum wrapper converting both ways with int: every comparison with a literal must stay in Sum. */
	struct two_way_sum {
		int value;

		constexpr two_way_sum(int x = 0) : value(x) {}

		constexpr operator int() const { return value; }

		constexpr auto operator<=>(two_way_sum const &) const = default;

		constexpr two_way_sum &operator+=(two_way_sum b) {
			value += b.value;
			return *this;
		}

		constexpr two_way_sum &operator-=(two_way_sum b) {
			value -= b.value;
			return *this;
		}

		friend constexpr two_way_sum operator+(two_way_sum a, two_way_sum b) { return a += b; }

		friend constexpr two_way_sum operator-(two_way_sum a, two_way_sum b) { return a -= b; }

		constexpr two_way_sum operator-() const { return -value; }

		constexpr two_way_sum operator/(int d) const { return value / d; }
	};
}

template<>
struct std::numeric_limits<two_way_sum> : std::numeric_limits<int> {
	static constexpr two_way_sum min() noexcept { return (std::numeric_limits<int>::min)(); }

	static constexpr two_way_sum max() noexcept { return (std::numeric_limits<int>::max)(); }

	static constexpr two_way_sum lowest() noexcept { return std::numeric_limits<int>::lowest(); }
};

TEST_CASE("assignment fuzz: sum types converting both ways with int", "[graph][fuzz][regression]") {
	STATIC_REQUIRE(atl::graph::assignment_sum<two_way_sum>);
	int const wide[1][2] = {{3, 1}};
	REQUIRE(atl::graph::assignment<two_way_sum>(wide).cost.value == 1);
	std::vector<std::vector<int>> const square{{4, 1, 3}, {2, 0, 5}, {3, 2, 2}};
	REQUIRE(atl::graph::assignment<two_way_sum>(square).cost.value == 5);
}
