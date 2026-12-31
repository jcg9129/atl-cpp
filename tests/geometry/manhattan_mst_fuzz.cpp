#include <atl/geometry/manhattan_mst.hpp>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <iterator>
#include <limits>
#include <ranges>
#include <span>
#include <utility>
#include <vector>
#include "../geometry_fuzz_support.hpp"

namespace {
	namespace gf = atl_test::geometry_fuzz;
	namespace geo = atl::geometry;

	template<geo::coordinate Coord>
	void verify_manhattan(std::vector<geo::point<Coord>> const &points, std::vector<std::array<geo::vertex_index, 2>> const &edges) {
		auto const actual = gf::tree_keys(points, edges, true), expected = gf::kruskal_keys(points, true);
		gf::dyadic actual_total, expected_total;
		for (std::size_t index = 0; index < actual.size(); ++index) {
			actual_total = actual_total + actual[index];
			expected_total = expected_total + expected[index];
			if (index != 0) REQUIRE(gf::sign(actual[index] - actual[index - 1]) >= 0);
		}
		REQUIRE(gf::equal(actual_total, expected_total));
		// These floating cases use small integer/dyadic coordinates, so all
		// sweep keys are exactly representable and the exact oracle applies.
		gf::components zero_groups(points.size());
		for (auto const &edge : edges)
			if (points[edge[0]] == points[edge[1]]) zero_groups.join(edge[0], edge[1]);
		for (std::size_t first = 0; first < points.size(); ++first)
			for (std::size_t second = 0; second < points.size(); ++second)
				if (points[first] == points[second]) REQUIRE(zero_groups.labels[first] == zero_groups.labels[second]);
	}
}

TEMPLATE_TEST_CASE("Manhattan MST fuzz: complete-graph exact Kruskal, duplicates and ties", "[geometry][fuzz][manhattan_mst]", short, int, long long, float, double) {
	atl_test::fuzz::sequence([](auto &random, std::uint64_t step) {
		auto points = gf::cloud<TestType>(random, step, 10, false);
		if (points.empty()) points.push_back({}); // The entry requires n >= 1.
		if constexpr (std::signed_integral<TestType>) {
			if (step % 8 == 4)
				for (auto &value : points) {
					if constexpr (sizeof(TestType) == 8)
						value = {static_cast<TestType>(std::bit_cast<std::int64_t>(random())), static_cast<TestType>(std::bit_cast<std::int64_t>(random()))};
					else
						value = {gf::random_coordinate<TestType>(random, step), gf::random_coordinate<TestType>(random, step + 1)};
				}
		} else {
			// Quarter-grid values keep both sweeps and the oracle exact. The shared
			// generator perturbs some coordinates by one ulp, so round them first:
			// rounded floating keys may otherwise order near-ties either way.
			for (auto &value : points) {
				value.x = std::round(value.x) / TestType(4);
				value.y = std::round(value.y) / TestType(4);
			}
		}
		auto const edges = geo::manhattan_mst(points);
		verify_manhattan(points, edges);
	},
							 1000);
}

TEMPLATE_TEST_CASE("Manhattan MST fuzz: full coordinate limits and accepted ranges", "[geometry][fuzz][manhattan_mst]", short, int, long long, float, double) {
	using vertex = geo::point<TestType>;
	TestType low, high;
	if constexpr (std::signed_integral<TestType>) {
		low = (std::numeric_limits<TestType>::min)();
		high = (std::numeric_limits<TestType>::max)();
	} else {
		// An exactly representable large translated grid; no rounded near ties.
		low = TestType(-1024);
		high = TestType(1024);
	}
	std::array<vertex, 7> const array{{{low, low}, {high, high}, {low, high}, {high, low}, {0, 0}, {low, low}, {0, 0}}};
	std::vector<vertex> const points(array.begin(), array.end());
	std::deque<vertex> const deque(points.begin(), points.end());
	verify_manhattan(points, geo::manhattan_mst(array));
	verify_manhattan(points, geo::manhattan_mst(deque));
	verify_manhattan(points, geo::manhattan_mst(std::span(points)));
	verify_manhattan(points, geo::manhattan_mst(std::vector(points)));
	auto values = points | std::views::transform([](auto value) { return value; });
	verify_manhattan(points, geo::manhattan_mst(values));
	auto non_common = std::ranges::subrange(std::counted_iterator(points.begin(), std::ptrdiff_t(points.size())), std::default_sentinel);
	verify_manhattan(points, geo::manhattan_mst(non_common));
}

TEST_CASE("Manhattan MST fuzz: reuse large input and result storage for smaller inputs", "[geometry][fuzz][manhattan_mst]") {
	std::vector<geo::point<int>> points;
	for (int index = 0; index < 60; ++index) points.push_back({index % 10, index / 10});
	auto edges = geo::manhattan_mst(points);
	verify_manhattan(points, edges);
	for (std::size_t count : {8u, 2u, 1u}) {
		points.erase(points.begin() + std::ptrdiff_t(count), points.end());
		edges = geo::manhattan_mst(points);
		verify_manhattan(points, edges);
	}
}

TEST_CASE("Manhattan MST fuzz: allocation failures leave inputs and prior results usable", "[geometry][fuzz][manhattan_mst][allocation]") {
	std::vector<geo::point<long long>> const points{{0, 0}, {3, 4}, {0, 0}, {-2, 5}, {5, -2}, {3, 4}};
	auto const original = points;
	gf::allocation_result([&] { return geo::manhattan_mst(points); }, [&](auto const &edges) {
		REQUIRE(points == original);
		verify_manhattan(points, edges); });
	// Assign only a fully built local during injection; failed vector copy
	// assignment is deliberately not part of the promised preservation.
	atl_test::fuzz::allocation_sweep([&] { return geo::manhattan_mst(std::span(points).first(1)); },
									 [&](auto &state) { auto local = geo::manhattan_mst(points); state = std::move(local); },
									 [&](auto &state, bool failed) {
										 if (failed) REQUIRE(state.empty());
										 auto local = geo::manhattan_mst(points);
										 state = std::move(local);
										 verify_manhattan(points, state);
									 });
}
