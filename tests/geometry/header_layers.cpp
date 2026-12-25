#include <atl/geometry/circle_core.hpp>
#include <atl/geometry/convex_polygon_operations_core.hpp>
#include <atl/geometry/halfplane_intersection_core.hpp>
#include <atl/geometry/monotone_hull_core.hpp>
#include <atl/geometry/point_location_integral.hpp>
#include <atl/geometry/polygon_overlay_integral.hpp>

// Instantiate the integral policy before installing the floating extension.
static_assert(atl::geometry::orientation(atl::geometry::point{0, 0}, atl::geometry::point{2, 0}, atl::geometry::point{0, 3}) == 1);

static_assert(atl::geometry::halfplane<int>::at_most(1, 0, 3).contains({2, 0}) == atl::geometry::containment::inside);

static_assert([] {
	atl::geometry::monotone_hull<int> h;
	h.push({0, 2});
	h.push({0, 0});
	h.push({1, 1});
	return h.extreme({1, 0}) == 1 && h.contains({0, 1}) == atl::geometry::containment::boundary;
}());

namespace {
	/** @brief Instantiate the integral circumcircle before installing the floating hook. */
	auto core_circumcircle() {
		return atl::geometry::circumcircle(atl::geometry::point{0, 0}, atl::geometry::point{6, 0}, atl::geometry::point{0, 8});
	}
}

// Instantiate integral closest arithmetic before installing the floating hook.
static auto integral_closest_header_probe() {
	std::array const points{atl::geometry::point{0, 0}, atl::geometry::point{2, 0}};
	return atl::geometry::closest_points_between_convex_hulls(points, points);
}

#include <atl/geometry/circle.hpp>
#include <atl/geometry/convex_polygon_operations.hpp>
#include <atl/geometry/halfplane_intersection.hpp>
#include <atl/geometry/monotone_hull.hpp>
#include <atl/geometry/point_location.hpp>
#include <atl/geometry/polygon_overlay.hpp>
#include <atl/geometry/predicates_floating.hpp>
#include <array>
#include <catch2/catch.hpp>
#include <limits>

TEST_CASE("geometry headers: integral surfaces and later floating extension", "[geometry][predicates]") {
	namespace geo = atl::geometry;
	std::array const square{geo::point{0, 0}, geo::point{4, 0}, geo::point{4, 4}, geo::point{0, 4}};
	auto const overlay = geo::overlay_of(square, square);
	REQUIRE(geo::intersection_area(overlay) == 16);
	REQUIRE(geo::orientation(geo::point{0.0, 0.0}, geo::point{2.0, 0.0}, geo::point{0.0, 3.0}) == 1);
}

TEST_CASE("monotone hull core supports a later floating extension", "[geometry]") {
	atl::geometry::monotone_hull<double> h;
	h.push({0, 0});
	h.push({1, 1});
	REQUIRE(h.extreme({1, 0}) == 1);
}

TEST_CASE("circle core supports a later floating circumcircle extension", "[geometry]") {
	namespace geo = atl::geometry;
	auto const integral = core_circumcircle();
	REQUIRE(integral == geo::circumcircle(geo::point{0, 0}, geo::point{6, 0}, geo::point{0, 8}));
	REQUIRE(integral == geo::circumcircle(geo::point{0.0, 0.0}, geo::point{6.0, 0.0}, geo::point{0.0, 8.0}));
	REQUIRE(integral.center == geo::point<double>{3, 4});
	REQUIRE(integral.radius >= 5);
	REQUIRE(integral.radius - 5 <= 8 * std::numeric_limits<double>::epsilon() * 5);
}

TEST_CASE("closest arithmetic core supports a later floating extension", "[geometry]") {
	auto const integral = integral_closest_header_probe();
	CHECK(integral[0] == integral[1]);
	std::array const a{atl::geometry::point{1.0, 0.0}, atl::geometry::point{2.0, 0.0}};
	std::array const b{atl::geometry::point{0.0, 0.0}};
	auto const floating = atl::geometry::closest_points_between_convex_hulls(a, b);
	CHECK(floating[0] == atl::geometry::point{1.0, 0.0});
	CHECK(floating[1] == atl::geometry::point{0.0, 0.0});
}
