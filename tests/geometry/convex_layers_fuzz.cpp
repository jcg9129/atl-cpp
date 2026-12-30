#include <atl/geometry/convex_layers.hpp>
#include <algorithm>
#include <cstddef>
#include <ranges>
#include <span>
#include <vector>
#include "../geometry_fuzz_support.hpp"

namespace {
	namespace gf = atl_test::geometry_fuzz;
	namespace geo = atl::geometry;

	// Peel the gift-wrapped boundary, expanding each distinct position back
	// to all its original indices in ascending order. No production hull calls.
	template<geo::coordinate Coord>
	std::vector<std::vector<geo::vertex_index>> peel(std::vector<geo::point<Coord>> const &points) {
		std::vector<bool> alive(points.size(), true);
		std::vector<std::vector<geo::vertex_index>> result;
		for (;;) {
			std::vector<geo::point<Coord>> remainder;
			for (std::size_t index = 0; index < points.size(); ++index)
				if (alive[index]) remainder.push_back(points[index]);
			if (remainder.empty()) return result;
			auto &layer = result.emplace_back();
			for (auto const vertex : gf::hull(remainder, true))
				for (std::size_t index = 0; index < points.size(); ++index)
					if (alive[index] && points[index] == vertex) {
						layer.push_back(geo::vertex_index(index));
						alive[index] = false;
					}
		}
	}

	template<geo::coordinate Coord>
	void check_layers(std::vector<geo::point<Coord>> const &points) {
		auto const expected = peel(points);
		auto const actual = geo::convex_layers(points);
		REQUIRE(actual == expected); // Walk order and duplicate runs as well as membership.
		std::vector<std::size_t> layer_of(points.size(), points.size());
		for (std::size_t level = 0; level < actual.size(); ++level)
			for (auto const index : actual[level]) {
				REQUIRE(index < points.size());
				REQUIRE(layer_of[index] == points.size());
				layer_of[index] = level;
			}
		for (std::size_t index = 0; index < points.size(); ++index) {
			REQUIRE(layer_of[index] < actual.size());
			for (std::size_t other = 0; other < index; ++other)
				if (points[index] == points[other]) REQUIRE(layer_of[index] == layer_of[other]);
		}
		REQUIRE(geo::convex_layers(std::span(points)) == expected);
		auto values = points | std::views::transform([](auto value) { return value; });
		REQUIRE(geo::convex_layers(values) == expected);
		if constexpr (std::signed_integral<Coord>) REQUIRE(geo::convex_layers(points, geo::fast{}) == expected);
	}
}

TEMPLATE_TEST_CASE("layers fuzz: exact boundary peeling, layer ids, duplicates and range types", "[geometry][fuzz][layers]", short, int, long, long long, float, double) {
	atl_test::fuzz::sequence([](auto &random, auto step) { check_layers(gf::cloud<TestType>(random, step)); });
}

TEST_CASE("layers fuzz: nested rings and allocation failures with result reuse", "[geometry][fuzz][allocation]") {
	using layer_point = geo::point<long long>;
	std::vector<layer_point> points;
	for (long long radius : {9, 6, 3}) {
		for (layer_point const value : {layer_point{-radius, -radius}, {radius, -radius}, {radius, radius}, {-radius, radius}, {0, -radius}}) {
			points.push_back(value);
			points.push_back(value);
		}
	}
	points.push_back({0, 0});
	auto const expected = peel(points);
	gf::allocation_result([&] { return geo::convex_layers(points); }, [&](auto const &actual) { REQUIRE(actual == expected); });
	auto buffer = geo::convex_layers(points);
	for (auto const &smaller : {std::vector<layer_point>{{1, 2}}, std::vector<layer_point>{{3, 3}, {1, 1}, {2, 2}, {2, 2}}, std::vector<layer_point>{}}) {
		buffer = geo::convex_layers(smaller);
		REQUIRE(buffer == peel(smaller));
	}
}
