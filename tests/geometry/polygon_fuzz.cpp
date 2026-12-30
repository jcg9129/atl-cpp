#include <atl/geometry/polygon.hpp>
#include <atl/geometry/segment_intersections.hpp>
#include <deque>
#include <span>
#include "../geometry_fuzz_support.hpp"

namespace gf = atl_test::geometry_fuzz;
namespace geo = atl::geometry;

namespace {
	template<geo::coordinate Coord>
	void check_queries(std::vector<geo::point<Coord>> const &polygon, geo::point<Coord> query, [[maybe_unused]] bool small_lattice = false) {
		auto const doubled = gf::area2(polygon);
		auto const actual_area = geo::polygon_area2(std::span(polygon));
		if constexpr (std::integral<Coord>)
			REQUIRE(gf::equal(gf::number(actual_area), doubled));
		else
			gf::close(double(actual_area), gf::rounded(doubled), std::abs(gf::rounded(doubled)), 128);
		gf::close(geo::polygon_area(polygon), std::abs(gf::rounded(doubled)) / 2, std::abs(gf::rounded(doubled)), 128);
		auto const exact_polygon = gf::rational_polygon(polygon);
		REQUIRE(int(geo::contains(polygon, query)) == gf::polygon_location(exact_polygon, gf::rational(gf::lift(query))));
		for (auto const vertex : polygon) REQUIRE(geo::contains(polygon, vertex) == geo::containment::boundary);
		if (polygon.size() < 3) return;
		REQUIRE(gf::sign(doubled) != 0);
		REQUIRE(int(geo::winding_of(polygon)) == gf::sign(doubled));
		// Shoelace first moments in absolute coordinates, independent of the
		// implementation's translated triangle fan.
		gf::dyadic moment_x, moment_y;
		for (std::size_t index = 0; index < polygon.size(); ++index) {
			auto const first = gf::lift(polygon[index]), last = gf::lift(polygon[(index + 1) % polygon.size()]);
			auto const weight = gf::determinant(first, last);
			moment_x = moment_x + (first.x + last.x) * weight;
			moment_y = moment_y + (first.y + last.y) * weight;
		}
		auto const center = geo::polygon_centroid(polygon);
		long double scale = 1;
		for (auto const value : polygon) scale = (std::max)({scale, std::abs(static_cast<long double>(value.x)), std::abs(static_cast<long double>(value.y))});
		gf::close(center.x, gf::quotient(moment_x, gf::number(3) * doubled), scale, 256);
		gf::close(center.y, gf::quotient(moment_y, gf::number(3) * doubled), scale, 256);
		auto const normalized = geo::normalized_polygon(polygon);
		REQUIRE(geo::normalized_polygon(normalized) == normalized);
		REQUIRE(gf::equal(gf::area2(normalized), gf::sign(doubled) < 0 ? -doubled : doubled));
		REQUIRE(gf::polygon_location(gf::rational_polygon(normalized), gf::rational(gf::lift(query))) == gf::polygon_location(exact_polygon, gf::rational(gf::lift(query))));
		bool convex = true, strict = true;
		for (std::size_t index = 0; index < polygon.size(); ++index) {
			int const side = gf::sign(gf::turn(polygon[index], polygon[(index + 1) % polygon.size()], polygon[(index + 2) % polygon.size()]));
			convex &= side * gf::sign(doubled) >= 0;
			strict &= side != 0;
		}
		auto const classification = geo::convexity_of(polygon);
		REQUIRE(classification.is_convex == convex);
		REQUIRE(classification.is_strict == (convex && strict));
		REQUIRE(int(classification.direction) == (convex ? gf::sign(doubled) : 0));
		if constexpr (std::signed_integral<Coord>) {
			if (small_lattice) {
				// Enumerate lattice sites instead of using gcd or Pick's theorem.
				std::int64_t boundary = 0, interior = 0;
				for (int x = -12; x <= 12; ++x)
					for (int y = -12; y <= 12; ++y) {
						int const where = gf::polygon_location(exact_polygon, gf::rational(gf::lift(geo::point<int>{x, y})));
						boundary += int(where == 0);
						interior += int(where > 0);
					}
				auto const counts = geo::lattice_count_of(polygon);
				REQUIRE(gf::equal(gf::number(counts.boundary), gf::number(boundary)));
				REQUIRE(gf::equal(gf::number(counts.interior), gf::number(interior)));
			}
		}
	}
}

TEMPLATE_TEST_CASE("polygon fuzz: simple convex and concave queries, moments and normalization", "[geometry][fuzz]", int, long long, double) {
	atl_test::fuzz::sequence([](auto &random, auto step) {
		auto polygon = gf::radial_polygon<TestType>(random);
		if (step % 3 == 0) polygon = gf::hull(polygon);
		if (step % 2 == 0) std::ranges::reverse(polygon);
		REQUIRE(gf::simple_polygon(polygon));
		check_queries(polygon, gf::grid_point<TestType>(random));
		if (step % 128 == 0) {
			polygon.insert(polygon.begin(), polygon.front());
			polygon.push_back(polygon.front());
			// Normalization and orientation accept consecutive duplicates.
			auto const clean = geo::normalized_polygon(polygon);
			REQUIRE(gf::simple_polygon(clean));
			REQUIRE(int(geo::winding_of(polygon)) == gf::sign(gf::area2(polygon)));
			check_queries(clean, gf::grid_point<TestType>(random), true);
		}
	},
							 1000);
}

TEMPLATE_TEST_CASE("polygon fuzz: arbitrary sequences against quadratic simplicity and shoelace", "[geometry][fuzz]", int, long long, double) {
	atl_test::fuzz::sequence([](auto &random, auto step) {
		auto const polygon = gf::cloud<TestType>(random, step, 7, false);
		auto const actual = geo::simplicity_of(polygon);
		REQUIRE(actual.is_simple == gf::simple_polygon(polygon));
		auto const area = geo::polygon_area2(polygon);
		if constexpr (std::integral<TestType>) REQUIRE(gf::equal(gf::number(area), gf::area2(polygon)));
		if (polygon.size() <= 2) check_queries(polygon, gf::grid_point<TestType>(random));
	},
							 1000);
}

TEST_CASE("polygon fuzz: coordinate limits, binary slivers and allocation failures", "[geometry][fuzz][allocation]") {
	long long const extent = static_cast<long long>((std::uint64_t(1) << 62) - 1);
	std::vector<geo::point<long long>> const box{{-extent, -extent}, {extent, -extent}, {extent, extent}, {-extent, extent}};
	check_queries(box, {0, 0});
	for (int const exponent : {-40, 0, 40}) {
		double const width = std::ldexp(1.0, exponent), thin = std::ldexp(1.0, exponent - 50);
		std::vector<geo::point<double>> const sliver{{0, 0}, {width, width}, {width, width + thin}};
		check_queries(sliver, {width, std::nextafter(width, 2 * width)});
	}
	std::deque<geo::point<int>> const input{{0, 0}, {2, 0}, {4, 0}, {4, 3}, {4, 3}, {0, 3}, {0, 0}};
	std::vector<geo::point<int>> const expected{{0, 0}, {4, 0}, {4, 3}, {0, 3}};
	gf::allocation_result([&] { return geo::normalized_polygon(input); }, [&](auto const &actual) { REQUIRE(actual == expected); });
	gf::allocation_result([&] { return geo::simplicity_of(expected); }, [](auto const &actual) { REQUIRE(actual.is_simple); });
	std::vector<geo::point<int>> const bowtie{{0, 0}, {4, 4}, {0, 4}, {4, 0}};
	gf::allocation_result([&] { return geo::simplicity_of(bowtie); }, [](auto const &actual) { REQUIRE_FALSE(actual.is_simple); REQUIRE(actual.conflict == geo::point<double>{2, 2}); });
	auto buffer = geo::normalized_polygon(input);
	std::array<geo::point<int>, 1> const singleton{{{7, 9}}};
	buffer = geo::normalized_polygon(singleton);
	REQUIRE(buffer == std::vector<geo::point<int>>{{7, 9}});
	buffer = geo::normalized_polygon(std::span<geo::point<int> const>{});
	REQUIRE(buffer.empty());
}
