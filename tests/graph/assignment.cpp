#include <atl/experimental/graph/assignment_variants.hpp>
#include <atl/graph/assignment.hpp>
#include <atl/graph/min_cost_flow.hpp>
#include <algorithm>
#include <array>
#include <catch2/catch.hpp>
#include <compare>
#include <cstddef>
#include <iterator>
#include <limits>
#include <numeric>
#include <random>
#include <ranges>
#include <span>
#include <string>
#include <utility>
#include <vector>
#include "../expect_abort.hpp"

namespace g = atl::graph;
namespace ex = atl::experimental;
using atl::int64;
using atl::uint32;
using atl::uint64;

namespace {
	/** @brief Matching validity + cost + the dual certificate (feasible everywhere,
	 * tight on matched, and on a rectangular matrix the larger side's
	 * potentials <= 0 with 0 on its unmatched vertices — an optimality proof
	 * for every shape by LP duality). */
	void certify(std::vector<std::vector<int64>> const &cost,
				 g::assignment_result<int64> const &r) {
		std::size_t const rows = cost.size(), cols = rows ? cost[0].size() : 0;
		std::vector<atl::uint8> used(cols, 0);
		int64 total = 0;
		std::size_t matched = 0;
		for (uint32 i = 0; i < rows; ++i) {
			uint32 const j = r.row_to_col[i];
			if (j == g::none) continue;
			REQUIRE(j < cols);
			REQUIRE(!used[j]);
			REQUIRE(r.col_to_row[j] == i);
			used[j] = 1;
			total += cost[i][j];
			++matched;
		}
		REQUIRE(matched == std::min(rows, cols));
		REQUIRE(total == r.cost);
		for (uint32 i = 0; i < rows; ++i)
			for (uint32 j = 0; j < cols; ++j) {
				REQUIRE(r.row_potential[i] + r.col_potential[j] <= cost[i][j]);
				if (r.row_to_col[i] == j)
					REQUIRE(r.row_potential[i] + r.col_potential[j] == cost[i][j]);
			}
		if (rows < cols)
			for (uint32 j = 0; j < cols; ++j) {
				REQUIRE(r.col_potential[j] <= 0);
				if (r.col_to_row[j] == g::none) REQUIRE(r.col_potential[j] == 0);
			}
		if (rows > cols)
			for (uint32 i = 0; i < rows; ++i) {
				REQUIRE(r.row_potential[i] <= 0);
				if (r.row_to_col[i] == g::none) REQUIRE(r.row_potential[i] == 0);
			}
	}

	/** @brief The auction's contract: a valid matching whose re-summed cost is the
	 * reported one (its duals are eps-approximate, so no certificate). */
	void check_matching(std::vector<std::vector<int64>> const &cost, g::assignment_result<int64> const &r) {
		std::size_t const n = cost.size();
		REQUIRE(r.row_to_col.size() == n);
		REQUIRE(r.col_to_row.size() == n);
		int64 total = 0;
		for (uint32 i = 0; i < n; ++i) {
			uint32 const j = r.row_to_col[i];
			REQUIRE(j < n);
			REQUIRE(r.col_to_row[j] == i);
			total += cost[i][j];
		}
		REQUIRE(total == r.cost);
	}

	void cross_check(std::vector<std::vector<int64>> const &cost, int64 want) {
		std::size_t const rows = cost.size(), cols = rows ? cost[0].size() : 0;
		if (rows <= cols) {
			auto const h = ex::assignment_by_shortest_augmenting_paths(cost);
			REQUIRE(h.cost == want);
			certify(cost, h);
		}
		if (rows == cols) {
			auto const a = ex::assignment_by_auction(cost);
			REQUIRE(a.cost == want);
			check_matching(cost, a);
		}
	}

	int64 brute(std::vector<std::vector<int64>> const &cost) {
		std::size_t const rows = cost.size(), cols = rows ? cost[0].size() : 0;
		std::size_t const k = std::min(rows, cols);
		std::vector<uint32> perm(std::max(rows, cols));
		std::iota(perm.begin(), perm.end(), 0);
		int64 best = std::numeric_limits<int64>::max();
		do {
			int64 sum = 0;
			for (std::size_t i = 0; i < k; ++i)
				sum += rows <= cols ? cost[i][perm[i]] : cost[perm[i]][i];
			best = std::min(best, sum);
		} while (std::ranges::next_permutation(perm).found);
		return best;
	}
}

static_assert(g::cost_matrix<std::vector<std::vector<int>>>);
static_assert(g::cost_matrix<std::vector<std::array<long, 4>>>);
static_assert(!g::cost_matrix<std::vector<int>>);
static_assert(!g::cost_matrix<std::vector<std::vector<std::string>>>);

namespace {
	template<typename Matrix, typename Sum = void>
	concept assignable = requires(Matrix const &m) { g::assignment<Sum>(m); };

	/** @brief A row type with random access but no size. */
	struct unsized_row {
		int const *data;

		int const *begin() const { return data; }

		std::unreachable_sentinel_t end() const { return {}; }
	};
}

static_assert(g::assignment_sum<int> && g::assignment_sum<int64>);
static_assert(!g::assignment_sum<uint32> && !g::assignment_sum<double> && !g::assignment_sum<char>
			  && !g::assignment_sum<bool>);
static_assert(!assignable<std::vector<std::vector<uint32>>>);
static_assert(assignable<std::vector<std::vector<uint32>>, int64>);
static_assert(!assignable<std::vector<std::vector<double>>>);
static_assert(!assignable<std::vector<std::string>>);
static_assert(!g::cost_matrix<std::vector<unsized_row>>);

TEST_CASE("assignment: random matrices certified against brute", "[graph]") {
	auto seed = GENERATE(take(12, random(uint64(0), std::numeric_limits<uint64>::max())));
	std::mt19937_64 rng(seed);
	std::size_t const rows = 1 + std::size_t(rng() % 7), cols = 1 + std::size_t(rng() % 7);
	int64 const range = rng() % 2 ? 10 : 1000000000;
	std::vector<std::vector<int64>> cost(rows, std::vector<int64>(cols));
	for (auto &row : cost)
		for (auto &x : row) x = int64(rng() % range) - range / 3;

	auto const r = g::assignment(cost);
	certify(cost, r);
	REQUIRE(r.cost == brute(cost));
	cross_check(cost, r.cost);
}

namespace {
	template<typename Matrix>
	concept auction_accepts = requires(Matrix const &m) { ex::assignment_by_auction(m); };
}

static_assert(auction_accepts<std::vector<std::vector<int>>>);
static_assert(!auction_accepts<std::vector<std::vector<double>>>);

TEST_CASE("assignment: auction sums an int32 matrix in a wider Sum", "[graph]") {
	auto seed = GENERATE(take(4, random(uint64(0), std::numeric_limits<uint64>::max())));
	std::mt19937_64 rng(seed);
	std::size_t const n = 1 + std::size_t(rng() % 40);
	// 1e9-range costs: (n+1) * cost overflows int32 at once, so only Sum = int64 is defined
	std::vector<std::vector<atl::int32>> cost(n, std::vector<atl::int32>(n));
	for (auto &row : cost)
		for (auto &x : row) x = atl::int32(int64(rng() % 2'000'000'001) - 1'000'000'000);
	REQUIRE(ex::assignment_by_auction<int64>(cost).cost == g::assignment<int64>(cost).cost);
}

TEST_CASE("assignment: independent-engine cross-check at mid size", "[graph]") {
	auto seed = GENERATE(take(3, random(uint64(0), std::numeric_limits<uint64>::max())));
	std::mt19937_64 rng(seed);
	std::size_t const n = 30 + std::size_t(rng() % 20);
	std::vector<std::vector<int64>> cost(n, std::vector<int64>(n));
	for (auto &row : cost)
		for (auto &x : row) x = int64(rng() % 100000) - 30000;

	auto const r = g::assignment(cost);
	certify(cost, r);
	std::vector<int64> b(2 * n);
	std::vector<g::flow_arc<int64, int64>> arcs;
	for (uint32 i = 0; i < n; ++i) b[i] = 1;
	for (uint32 j = 0; j < n; ++j) b[n + j] = -1;
	for (uint32 i = 0; i < n; ++i)
		for (uint32 j = 0; j < n; ++j) arcs.push_back({i, uint32(n + j), 1, cost[i][j]});
	REQUIRE(r.cost == g::min_cost_feasible_flow(2 * n, arcs, b)->cost);
	cross_check(cost, r.cost);
}

TEST_CASE("assignment: rectangular cross-check against min-cost flow", "[graph]") {
	auto seed = GENERATE(take(4, random(uint64(0), std::numeric_limits<uint64>::max())));
	std::mt19937_64 rng(seed);
	std::size_t const short_side = 30 + std::size_t(rng() % 21), large = 60 + std::size_t(rng() % 41);
	bool const is_wide = rng() % 2 != 0;
	std::size_t const rows = is_wide ? short_side : large, cols = is_wide ? large : short_side;
	std::vector<std::vector<int64>> cost(rows, std::vector<int64>(cols));
	for (auto &row : cost)
		for (auto &x : row) x = int64(rng() % 100000) - 30000;

	auto const r = g::assignment(cost);
	certify(cost, r);
	// rows -> cols, plus a hub vertex on the larger side: the smaller
	// side ships one unit per vertex, each larger-side vertex takes at most one
	std::size_t const n = rows + cols + 1;
	uint32 const hub = uint32(rows + cols);
	std::vector<int64> b(n, 0);
	std::vector<g::flow_arc<int64, int64>> arcs;
	for (uint32 i = 0; i < rows; ++i)
		for (uint32 j = 0; j < cols; ++j) arcs.push_back({i, uint32(rows + j), 1, cost[i][j]});
	if (is_wide) {
		for (uint32 i = 0; i < rows; ++i) b[i] = 1;
		for (uint32 j = 0; j < cols; ++j) arcs.push_back({uint32(rows + j), hub, 1, 0});
		b[hub] = -int64(rows);
	} else {
		// every column is matched: rows draw from a super source instead
		for (uint32 j = 0; j < cols; ++j) b[rows + j] = -1;
		for (uint32 i = 0; i < rows; ++i) arcs.push_back({hub, i, 1, 0});
		b[hub] = int64(cols);
	}
	REQUIRE(r.cost == g::min_cost_feasible_flow(n, arcs, b)->cost);
	cross_check(cost, r.cost);
}

TEST_CASE("assignment: canonical shapes", "[graph]") {
	std::vector<std::vector<int64>> diag{{0, 9, 9}, {9, 0, 9}, {9, 9, 0}};
	auto const d = g::assignment(diag);
	REQUIRE(d.cost == 0);
	REQUIRE(d.row_to_col == std::vector<uint32>{0, 1, 2});
	certify(diag, d);
	cross_check(diag, d.cost);

	std::vector<std::vector<int64>> wide{{5, 1, 8, 2}, {5, 1, 9, 4}};
	auto const w = g::assignment(wide);
	REQUIRE(w.cost == 1 + 2);
	certify(wide, w);
	cross_check(wide, w.cost);

	std::vector<std::vector<int64>> tall{{5, 5}, {1, 1}, {8, 9}, {2, 4}};
	auto const t = g::assignment(tall);
	REQUIRE(t.cost == 1 + 2);
	REQUIRE(t.row_to_col[2] == g::none);
	certify(tall, t);
	cross_check(tall, t.cost);

	std::vector<std::vector<int64>> flat(4, std::vector<int64>(4, 7));
	auto const f = g::assignment(flat);
	REQUIRE(f.cost == 28);
	certify(flat, f);
	cross_check(flat, f.cost);

	std::vector<std::vector<int64>> neg{{-5, -1}, {-2, -6}};
	auto const ng = g::assignment(neg);
	REQUIRE(ng.cost == -11);
	certify(neg, ng);
	cross_check(neg, ng.cost);

	REQUIRE(g::assignment(std::vector<std::vector<int64>>{}).cost == 0);

	std::vector<std::vector<int64>> one{{-42}};
	auto const single = g::assignment(one);
	REQUIRE(single.cost == -42);
	certify(one, single);
	cross_check(one, -42);

	// Monge (c = i*|4-j| is submodular): diagonal shortcut, certificate intact
	std::vector<std::vector<int64>> monge(5, std::vector<int64>(5));
	for (std::size_t i = 0; i < 5; ++i)
		for (std::size_t j = 0; j < 5; ++j) monge[i][j] = int64(i) * int64(j < 4 ? 4 - j : j - 4);
	auto const mg = g::assignment(monge);
	certify(monge, mg);
	cross_check(monge, mg.cost);
	REQUIRE(mg.cost == brute(monge));

	std::vector<std::vector<atl::int32>> narrow{{1000000000, -1000000000},
												{-1000000000, 999999999}};
	REQUIRE(g::assignment<int64>(narrow).cost == -2000000000);
}

TEST_CASE("assignment arithmetic at a conservative documented bound", "[graph]") {
	int64 const magnitude = std::numeric_limits<int64>::max() / 32;
	std::vector<std::vector<int64>> const costs{{magnitude, -magnitude, magnitude / 2},
												{-magnitude / 2, magnitude, 0},
												{0, magnitude / 2, -magnitude}};
	auto const r = g::assignment(costs);
	certify(costs, r);
	REQUIRE(r.cost == brute(costs));
	std::vector<std::vector<int64>> const empty_columns(3);
	auto const empty = g::assignment(empty_columns);
	REQUIRE(empty.cost == 0);
	REQUIRE(empty.row_to_col == std::vector<uint32>(3, g::none));
}

namespace assignment_audit {
	struct sum {
		int value;

		constexpr sum(int initial = 1) : value(initial) {}

		explicit constexpr sum(std::size_t initial) : value(static_cast<int>(initial)) {}

		constexpr operator int() const { return value; }

		sum &operator+=(sum other) {
			value += other.value;
			return *this;
		}

		sum &operator-=(sum other) {
			value -= other.value;
			return *this;
		}

		friend sum operator/(sum a, int b) { return a.value / b; }
	};

	struct row {
		int data[1]{7};

		int *begin() { return data; }

		int *end() { return data + 1; }

		int operator[](std::size_t index) const { return data[index]; }
	};

	struct row_proxy {
		int data[1]{7};
		int altered[1]{8};

		int *begin() { return data; }

		int *end() { return data + 1; }

		int const *begin() const { return altered; }

		int const *end() const { return altered + 1; }

		int operator[](std::size_t index) const { return data[index]; }
	};
}

template<>
struct std::numeric_limits<assignment_audit::sum> : std::numeric_limits<int> {
	static constexpr assignment_audit::sum(max)() noexcept { return (std::numeric_limits<int>::max)(); }
};

TEST_CASE("assignment: zero identity and runtime arithmetic honor the Sum contract", "[graph]") {
	int costs[1][2]{{7, 9}};
	STATIC_REQUIRE(atl::graph::assignment_sum<assignment_audit::sum>);
	REQUIRE(int(atl::graph::assignment<assignment_audit::sum>(costs).cost) == 7);
	std::vector<std::vector<int>> empty_columns(3);
	REQUIRE(int(atl::graph::assignment<assignment_audit::sum>(empty_columns).cost) == 0);
}

TEST_CASE("assignment: mutable generated rows retain their reference category", "[graph]") {
	assignment_audit::row row;
	std::span<assignment_audit::row> costs(&row, 1);
	REQUIRE(atl::graph::assignment(costs).cost == 7);
	auto generated = std::views::iota(0, 1) | std::views::transform([]([[maybe_unused]] int index) { return assignment_audit::row_proxy{}; });
	REQUIRE(atl::graph::assignment(generated).cost == 7);
}

namespace assignment_size_audit {
	struct row {
		int data[1]{7};

		int const *begin() const { return data; }

		int const *end() const { return data + 1; }

		atl::uint64 size() const { return atl::uint64(1) << 32; }

		int operator[]([[maybe_unused]] std::size_t index) const { return data[0]; }
	};

	struct matrix {
		std::array<int, 1> data[1]{{7}};

		auto begin() const { return data; }

		auto end() const { return data + 1; }

		atl::uint64 size() const { return atl::uint64(1) << 32; }

		auto const &operator[]([[maybe_unused]] std::size_t index) const { return data[0]; }
	};
}

TEST_CASE("assignment: dimensions are checked before narrowing to size_t", "[graph]") {
	REQUIRE(atl_test::aborts([] { assignment_size_audit::matrix costs; (void)g::assignment(costs); }));
	REQUIRE(atl_test::aborts([] { assignment_size_audit::row costs[1]; (void)g::assignment(costs); }));
}

namespace assignment_range_audit {
	struct stop {
		int const *position;

		friend bool operator!=(int const *it, stop last) { return it != last.position; }
	};

	struct row {
		int data[2]{7, 3};

		int const *begin() const { return data; }

		stop end() const { return {data + 1}; }

		friend int const *end(row const &range) { return range.data + 2; }

		std::size_t size() const { return 2; }

		int operator[](std::size_t index) const { return data[index]; }
	};
}

TEST_CASE("assignment: row iteration uses the range customization points", "[graph]") {
	assignment_range_audit::row costs[1];
	REQUIRE(g::assignment(costs).cost == 3);
}

namespace assignment_signed_size_audit {
	struct row {
		int data[2]{7, 3};

		auto begin() const { return data; }

		auto end() const { return data + 2; }

		int size() const { return 2; }

		int operator[](std::size_t index) const { return data[index]; }
	};

	struct matrix {
		row data[1];

		auto begin() const { return data; }

		auto end() const { return data + 1; }

		int size() const { return 1; }

		row const &operator[](std::size_t index) const { return data[index]; }
	};
}

TEST_CASE("assignment: signed range sizes remain valid before dimension narrowing", "[graph]") {
	assignment_signed_size_audit::matrix costs;
	REQUIRE(g::assignment(costs).cost == 3);
	REQUIRE_FALSE(g::detail::assignment_size_fits(-1));
	REQUIRE_FALSE(g::detail::assignment_size_equal(-1, 1));
}

namespace assignment_refix {
	struct const_row {
		unsigned short mutable_data[1]{};
		int actual_data[1]{-1};

		auto begin() { return mutable_data; }

		auto end() { return mutable_data + 1; }

		auto begin() const { return actual_data; }

		auto end() const { return actual_data + 1; }

		int operator[](std::size_t i) const { return actual_data[i]; }
	};

	struct matrix {
		std::array<int, 1> rows[2]{{{5}}, {{2}}};

		auto begin() const { return rows; }

		auto end() const { return rows + 2; }

		int const *operator[](std::size_t i) const { return rows[i].data(); }
	};

	struct sentinel {
		static inline unsigned copies = 0;
		int const *p{};
		std::vector<int> state{0};
		sentinel() = default;

		explicit sentinel(int const *q) : p(q) {}

		sentinel(sentinel const &other) : p(other.p), state(other.state) { ++copies; }

		sentinel(sentinel &&) = default;
		sentinel &operator=(sentinel const &) = default;

		friend bool operator==(int const *it, sentinel const &last) { return it == last.p; }
	};

	struct row {
		int data[8]{};

		auto begin() const { return data; }

		auto end() const { return sentinel(data + 8); }

		std::size_t size() const { return 8; }

		int operator[](std::size_t i) const { return data[i]; }
	};
}

TEST_CASE("assignment: costs and indexing follow the const iterator interface", "[graph]") {
	assignment_refix::const_row rows[1];
	STATIC_REQUIRE(g::cost_matrix<decltype(rows)>);
	REQUIRE(g::assignment<long long>(rows).cost == -1);
	REQUIRE(g::assignment(rows).cost == -1);
	assignment_refix::matrix matrix;
	STATIC_REQUIRE(g::cost_matrix<decltype(matrix)>);
	auto result = g::assignment(matrix);
	REQUIRE(result.cost == 2);
	REQUIRE(result.row_to_col == std::vector<uint32>{g::none, 0});
}

TEST_CASE("assignment: flattening does not copy allocating sentinels", "[graph]") {
	assignment_refix::row rows[8];
	assignment_refix::sentinel::copies = 0;
	auto result = g::assignment(rows);
	REQUIRE(result.cost == 0);
	REQUIRE(assignment_refix::sentinel::copies == 0);
}

TEST_CASE("assignment: empty columns retain row-sized results and Monge uncrossing improves cost", "[graph]") {
	std::vector<std::vector<int>> empty(16);
	auto result = g::assignment(empty);
	REQUIRE(result.row_to_col.size() == 16);
	REQUIRE(result.row_potential.size() == 16);
	REQUIRE(result.col_to_row.empty());
	int costs[2][2]{{0, 1}, {1, 0}};
	REQUIRE(g::assignment(costs).cost == costs[0][0] + costs[1][1]);
	REQUIRE(costs[0][0] + costs[1][1] < costs[0][1] + costs[1][0]);
}

namespace assignment_refix2 {
	struct cost_proxy {
		operator int() && { return 7; }

		operator int() const & { throw 1; }
	};

	struct cost_iterator {
		using value_type = int;
		using difference_type = std::ptrdiff_t;
		using iterator_concept = std::random_access_iterator_tag;

		difference_type p{};

		cost_proxy operator*() const & { return {}; }

		cost_proxy operator*() const && = delete;

		cost_proxy operator[](difference_type) const { return {}; }

		auto operator<=>(cost_iterator const &) const = default;

		cost_iterator &operator+=(difference_type n) {
			p += n;
			return *this;
		}

		cost_iterator &operator-=(difference_type n) {
			p -= n;
			return *this;
		}

		cost_iterator &operator++() { return *this += 1; }

		cost_iterator &operator--() { return *this -= 1; }

		cost_iterator operator++(int) {
			auto x = *this;
			++*this;
			return x;
		}

		cost_iterator operator--(int) {
			auto x = *this;
			--*this;
			return x;
		}

		friend cost_iterator operator+(cost_iterator x, difference_type n) { return x += n; }

		friend cost_iterator operator+(difference_type n, cost_iterator x) { return x += n; }

		friend cost_iterator operator-(cost_iterator x, difference_type n) { return x -= n; }

		friend difference_type operator-(cost_iterator a, cost_iterator b) {
			return a.p - b.p;
		}
	};

}

TEST_CASE("assignment: proxy conversion uses the dereference value category in both shapes", "[graph]") {
	using iterator = assignment_refix2::cost_iterator;
	auto row = std::ranges::subrange(iterator{0}, iterator{1});
	std::array square{row};
	STATIC_REQUIRE(g::cost_matrix<decltype(square)>);
	REQUIRE(g::assignment(square).cost == 7);
	std::array tall{row, row};
	STATIC_REQUIRE(g::cost_matrix<decltype(tall)>);
	auto const result = g::assignment(tall);
	REQUIRE(result.cost == 7);
	REQUIRE(result.col_to_row.size() == 1);
}

namespace assignment_refix3 {
	template<typename T>
	struct indexed_iterator {
		using value_type = T;
		using difference_type = std::ptrdiff_t;
		using iterator_concept = std::random_access_iterator_tag;
		using D = difference_type;

		static inline int increments = 0;
		T const *p{};

		T const &operator*() const { return *p; }

		T const &operator[](D n) const { return p[n]; }

		T const &operator[]([[maybe_unused]] std::size_t n) const { throw 1; }

		auto operator<=>(indexed_iterator const &) const = default;

		indexed_iterator &operator+=(D n) {
			p += n;
			return *this;
		}

		indexed_iterator &operator-=(D n) {
			p -= n;
			return *this;
		}

		indexed_iterator &operator++() {
			++increments;
			++p;
			return *this;
		}

		indexed_iterator &operator--() {
			--p;
			return *this;
		}

		indexed_iterator operator++(int) {
			auto x = *this;
			++*this;
			return x;
		}

		indexed_iterator operator--(int) {
			auto x = *this;
			--*this;
			return x;
		}

		friend indexed_iterator operator+(indexed_iterator i, D n) { return i += n; }

		friend indexed_iterator operator+(D n, indexed_iterator i) { return i += n; }

		friend indexed_iterator operator-(indexed_iterator i, D n) { return i -= n; }

		friend D operator-(indexed_iterator a, indexed_iterator b) { return a.p - b.p; }
	};

	struct cost {
		static inline unsigned moves = 0;
		int value = 0;
		cost() = default;

		explicit cost(int n) : value(n) {}

		cost(cost const &) = default;

		cost(cost &&other) noexcept : value(other.value) { ++moves; }

		cost &operator=(cost const &) = default;
		cost &operator=(cost &&) = default;

		operator long long() const { return value; }
	};
}

template<>
struct std::numeric_limits<assignment_refix3::cost> : std::numeric_limits<int> {};

TEST_CASE("assignment: tall transpose indexes rows without per-cell increments", "[graph]") {
	using iterator = assignment_refix3::indexed_iterator<int>;
	int values[]{1, 2};
	auto row = std::ranges::subrange(iterator{values}, iterator{values + 2});
	STATIC_REQUIRE(std::random_access_iterator<iterator>);
	for (int n : {3, 6, 12, 24, 65}) {
		std::vector<decltype(row)> matrix(std::size_t(n), row);
		STATIC_REQUIRE(g::cost_matrix<decltype(matrix)>);
		iterator::increments = 0;
		REQUIRE(g::assignment(matrix).cost == 3);
		REQUIRE(iterator::increments == 0);
	}
	// A second column tile must index from the beginning of the row too.
	std::vector<int> values_wide(40, 1);
	auto wide_row = std::ranges::subrange(iterator{values_wide.data()}, iterator{values_wide.data() + values_wide.size()});
	std::vector<decltype(wide_row)> matrix(65, wide_row);
	iterator::increments = 0;
	REQUIRE(g::assignment(matrix).cost == 40);
	REQUIRE(iterator::increments == 0);
}

TEST_CASE("assignment: outer indexing uses its iterator difference type in both shapes", "[graph]") {
	using row = std::array<int, 2>;
	using iterator = assignment_refix3::indexed_iterator<row>;
	row rows[]{{1, 8}, {9, 2}, {7, 6}};
	auto tall = std::ranges::subrange(iterator{rows}, iterator{rows + 3});
	STATIC_REQUIRE(g::cost_matrix<decltype(tall)>);
	REQUIRE(g::assignment(tall).cost == 3);
	auto wide = std::ranges::subrange(iterator{rows}, iterator{rows + 1});
	REQUIRE(g::assignment(wide).cost == 1);
}

TEST_CASE("assignment: flat construction directly emplaces cost values", "[graph]") {
	using cost = assignment_refix3::cost;
	cost matrix[2][3]{{cost(1), cost(5), cost(9)}, {cost(6), cost(2), cost(8)}};
	cost::moves = 0;
	REQUIRE(g::assignment<long long>(matrix).cost == 3);
	REQUIRE(cost::moves == 0);
}

namespace assignment_shared_cells {
	struct shared_cost {
		int x;

		shared_cost(int v = 0) : x(v) {}

		shared_cost(shared_cost const &) = default;

		shared_cost(shared_cost &&other) noexcept
			: x(std::exchange(other.x, 0)) {}

		shared_cost &operator=(shared_cost const &) = default;
		shared_cost &operator=(shared_cost &&) = default;

		operator long long() const { return x; }
	};

}

template<>
struct std::numeric_limits<assignment_shared_cells::shared_cost> : std::numeric_limits<int> {};

TEST_CASE("assignment: rvalue references to shared cells preserve the input in both shapes", "[graph]") {
	using cost = assignment_shared_cells::shared_cost;
	for (int n : {2, 3, 65}) {
		cost cells[]{1, 9};
		auto row = std::views::transform(cells, [](cost &cell) -> cost && { return std::move(cell); });
		std::vector<decltype(row)> matrix(std::size_t(n), row);
		STATIC_REQUIRE(g::cost_matrix<decltype(matrix)>);
		REQUIRE(g::assignment<long long>(matrix).cost == 10);
		REQUIRE(cells[0].x == 1);
		REQUIRE(cells[1].x == 9);
	}
}

namespace assignment_immovable_proxy {
	struct proxy;

	struct cost {
		int x;

		cost(int v = 1) : x(v) {}

		explicit cost(proxy);

		operator long long() const { return x; }
	};

	struct proxy : cost {
		proxy() = default;

		proxy(proxy &&) = delete;
	};

	cost::cost(proxy p) : x(p.x) {}

	struct iterator {
		using value_type = cost;
		using difference_type = std::ptrdiff_t;
		using iterator_concept = std::random_access_iterator_tag;
		using D = difference_type;

		D p{};

		proxy operator*() const { return proxy{}; }

		proxy operator[](D) const { return proxy{}; }

		auto operator<=>(iterator const &) const = default;

		iterator &operator+=(D d) {
			p += d;
			return *this;
		}

		iterator &operator-=(D d) {
			p -= d;
			return *this;
		}

		iterator &operator++() { return *this += 1; }

		iterator &operator--() { return *this -= 1; }

		iterator operator++(int) {
			auto a = *this;
			++*this;
			return a;
		}

		iterator operator--(int) {
			auto a = *this;
			--*this;
			return a;
		}

		friend iterator operator+(iterator a, D d) { return a += d; }

		friend iterator operator+(D d, iterator a) { return a += d; }

		friend iterator operator-(iterator a, D d) { return a -= d; }

		friend D operator-(iterator a, iterator b) { return a.p - b.p; }
	};

}

template<>
struct std::numeric_limits<assignment_immovable_proxy::cost> : std::numeric_limits<int> {};

TEST_CASE("assignment: immovable prvalue proxies use direct cost construction in both shapes", "[graph]") {
	using iterator = assignment_immovable_proxy::iterator;
	STATIC_REQUIRE(std::random_access_iterator<iterator>);
	STATIC_REQUIRE_FALSE(std::is_move_constructible_v<assignment_immovable_proxy::proxy>);
	for (int n : {1, 8, 32, 33, 128}) {
		auto row = std::ranges::subrange(iterator{0}, iterator{n});
		std::array wide{row};
		STATIC_REQUIRE(g::cost_matrix<decltype(wide)>);
		REQUIRE(g::assignment<long long>(wide).cost == 1);
		std::vector<decltype(row)> tall(std::size_t(n + 1), row);
		REQUIRE(g::assignment<long long>(tall).cost == n);
	}
}

namespace assignment_stored_conversion {
	struct rvalue_cost {
		int x{};

		operator long long() && { return x; }
	};

	struct explicit_cost {
		int x{};

		explicit operator long long() const & { return x; }
	};

	template<typename Matrix>
	concept admitted = requires(Matrix const &matrix) { g::assignment<long long>(matrix); };
}

template<>
struct std::numeric_limits<assignment_stored_conversion::rvalue_cost> : std::numeric_limits<int> {};

template<>
struct std::numeric_limits<assignment_stored_conversion::explicit_cost> : std::numeric_limits<int> {};

TEST_CASE("assignment: sum conversion checks the stored const cost", "[graph]") {
	using namespace assignment_stored_conversion;
	STATIC_REQUIRE(g::cost_matrix<rvalue_cost[1][1]>);
	STATIC_REQUIRE_FALSE(g::detail::assignment_cost<rvalue_cost, long long>);
	STATIC_REQUIRE_FALSE(admitted<rvalue_cost[1][1]>);
	STATIC_REQUIRE(g::detail::assignment_cost<explicit_cost, long long>);
	explicit_cost matrix[2][2]{{{1}, {9}}, {{9}, {2}}};
	REQUIRE(g::assignment<long long>(matrix).cost == 3);
}
