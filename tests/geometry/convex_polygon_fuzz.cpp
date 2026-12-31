#include <atl/geometry/calipers.hpp>
#include <atl/geometry/convex_hull.hpp>
#include <atl/geometry/convex_polygon_contact.hpp>
#include <atl/geometry/convex_polygon_contains.hpp>
#include <atl/geometry/convex_polygon_operations.hpp>
#include <atl/geometry/convex_polygon_tangents.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <ranges>
#include <span>
#include <vector>
#include "../geometry_fuzz_support.hpp"

namespace {
	namespace gf = atl_test::geometry_fuzz;
	namespace geo = atl::geometry;
	using constructed_point = geo::point<double>;

	template<geo::coordinate Coord>
	void check_query(std::vector<geo::point<Coord>> const &polygon, geo::point<Coord> query) {
		int const where = gf::location(polygon, query);
		auto const expected = gf::tangent_indices(polygon, query);
		REQUIRE(int(geo::contains_convex(polygon, query)) == where);
		if (!polygon.empty()) // convex_contains requires a nonempty hull.
			REQUIRE(int(geo::convex_contains(std::span(polygon), query)) == where);
		auto values = polygon | std::views::transform([](auto value) { return value; });
		auto const actual = geo::tangents_from(values, query);
		REQUIRE(int(actual.where) == where);
		if (where > 0) return; // Interior indices are unspecified.
		REQUIRE(actual.first == expected[0]);
		REQUIRE(actual.last == expected[1]);
		if (polygon.size() < 3 || where == 0) return;
		REQUIRE(actual.first < polygon.size());
		REQUIRE(actual.last < polygon.size());
		for (auto const vertex : polygon) {
			REQUIRE(gf::sign(gf::turn(query, polygon[actual.first], vertex)) <= 0);
			REQUIRE(gf::sign(gf::turn(query, polygon[actual.last], vertex)) >= 0);
		}
	}

	template<geo::coordinate Coord>
	long double area_of(std::vector<geo::point<Coord>> const &polygon) {
		auto sum = gf::number(0);
		for (std::size_t index = 0; index < polygon.size(); ++index) sum = sum + gf::determinant(gf::lift(polygon[index]), gf::lift(polygon[(index + 1) % polygon.size()]));
		return gf::rounded(sum) / 2;
	}

	// Distance to a constructed boundary plus a winding scan. This is used
	// only on small grids; assertions about rounded topology are made away
	// from the boundary. It also handles nonconvex union components.
	long double boundary_distance(std::vector<constructed_point> const &polygon, constructed_point query) {
		long double result = std::numeric_limits<long double>::infinity();
		for (std::size_t index = 0; index < polygon.size(); ++index) {
			auto const first = polygon[index], second = polygon[(index + 1) % polygon.size()];
			long double const dx = static_cast<long double>(second.x) - first.x, dy = static_cast<long double>(second.y) - first.y;
			long double const qx = static_cast<long double>(query.x) - first.x, qy = static_cast<long double>(query.y) - first.y;
			long double const length2 = dx * dx + dy * dy;
			long double const parameter = length2 == 0 ? 0 : std::clamp((qx * dx + qy * dy) / length2, 0.0L, 1.0L);
			result = (std::min)(result, std::hypot(qx - parameter * dx, qy - parameter * dy));
		}
		return result;
	}

	bool in_constructed(std::vector<constructed_point> const &polygon, constructed_point query) {
		if (boundary_distance(polygon, query) <= 1e-10L) return true;
		int winding_number = 0;
		for (std::size_t index = 0; index < polygon.size(); ++index) {
			auto const first = polygon[index], second = polygon[(index + 1) % polygon.size()];
			int const side = gf::sign(gf::turn(first, second, query));
			if (first.y <= query.y && second.y > query.y && side > 0) ++winding_number;
			if (first.y > query.y && second.y <= query.y && side < 0) --winding_number;
		}
		return winding_number != 0;
	}

	template<geo::coordinate Coord>
	std::vector<constructed_point> converted(std::vector<geo::point<Coord>> const &polygon) {
		std::vector<constructed_point> result;
		for (auto const value : polygon) result.push_back({double(value.x), double(value.y)});
		return result;
	}

	void check_intersection(std::vector<constructed_point> const &actual, std::vector<gf::rational_point> const &expected, long double scale = 32) {
		REQUIRE(actual.empty() == expected.empty());
		// Small-grid corners are separated by much more than cleanup's budget.
		REQUIRE(actual.size() == expected.size());
		for (auto const &value : expected) {
			long double const ex = gf::quotient(value.x, value.denominator), ey = gf::quotient(value.y, value.denominator);
			long double nearest = std::numeric_limits<long double>::infinity();
			for (auto const candidate : actual) nearest = (std::min)(nearest, std::hypot(static_cast<long double>(candidate.x) - ex, static_cast<long double>(candidate.y) - ey));
			gf::close(double(nearest), 0, scale, 256);
		}
		gf::close(double(area_of(actual)), gf::rational_area(expected), scale * scale, 256);
		if (actual.size() == 2) REQUIRE(actual[0] < actual[1]);
	}

	template<geo::coordinate Coord>
	std::size_t union_components(std::vector<geo::point<Coord>> const &first, std::vector<geo::point<Coord>> const &second, std::vector<gf::rational_point> const &intersection) {
		if (first.size() >= 3 && second.size() >= 3) return intersection.size() >= 2 ? 1u : 2u;
		bool const first_inside = std::ranges::all_of(first, [&](auto value) { return gf::location(second, value) >= 0; });
		bool const second_inside = std::ranges::all_of(second, [&](auto value) { return gf::location(first, value) >= 0; });
		if (first_inside || second_inside) return 1;
		if (first.size() == 2 && second.size() == 2 && !intersection.empty()
			&& gf::sign(gf::turn(first[0], first[1], second[0])) == 0 && gf::sign(gf::turn(first[0], first[1], second[1])) == 0) return 1;
		return 2;
	}

	template<geo::coordinate Coord>
	void check_difference(std::vector<geo::point<Coord>> const &first, std::vector<geo::point<Coord>> const &second, long double scale = 32) {
		std::vector<geo::point<Coord>> differences;
		for (auto const one : first)
			for (auto const two : second) differences.push_back({Coord(one.x - two.x), Coord(one.y - two.y)});
		auto const expected = gf::hull(differences);
		auto const result = geo::detail::difference_of(first, second, geo::exact{});
		REQUIRE(gf::hull(result.boundary) == expected); // The difference stream retains straight vertices.
		REQUIRE(result.supports.size() == result.boundary.size());
		for (std::size_t index = 0; index < result.boundary.size(); ++index) {
			auto const support = result.supports[index];
			REQUIRE(support[0] < result.a_hull.size());
			REQUIRE(support[1] < result.negated_b_hull.size());
			REQUIRE(result.boundary[index] == result.a_hull[support[0]] + result.negated_b_hull[support[1]]);
		}
		int const overlap = gf::location(expected, {});
		REQUIRE(int(geo::detail::overlap_of(result, geo::exact{})) == overlap);
		if (overlap != 0) return;
		auto const intersection = gf::intersection_vertices(gf::hull(first), gf::hull(second));
		auto const contact = geo::detail::boundary_contact(result, geo::exact{});
		REQUIRE_FALSE(intersection.empty());
		if (intersection.size() == 1) {
			REQUIRE(contact.kind == geo::intersection_kind::at_point);
			gf::close(contact.at.x, gf::quotient(intersection[0].x, intersection[0].denominator), scale);
			gf::close(contact.at.y, gf::quotient(intersection[0].y, intersection[0].denominator), scale);
		} else {
			REQUIRE(intersection.size() == 2);
			REQUIRE(contact.kind == geo::intersection_kind::along_segment);
			REQUIRE(contact.along.a < contact.along.b);
			std::array const endpoints{contact.along.a, contact.along.b};
			for (std::size_t index = 0; index < endpoints.size(); ++index) {
				REQUIRE(gf::equal(gf::number(endpoints[index].x) * intersection[index].denominator, intersection[index].x));
				REQUIRE(gf::equal(gf::number(endpoints[index].y) * intersection[index].denominator, intersection[index].y));
			}
		}
	}

	template<geo::coordinate Coord>
	void check_minkowski(std::vector<geo::point<Coord>> first, std::vector<geo::point<Coord>> second) {
		std::vector<geo::point<Coord>> sums;
		for (auto const one : first)
			for (auto const two : second) sums.push_back({Coord(one.x + two.x), Coord(one.y + two.y)});
		auto expected = gf::hull(sums);
		auto const low = std::ranges::min_element(expected, [](auto left, auto right) { return left.y != right.y ? left.y < right.y : left.x < right.x; });
		std::ranges::rotate(expected, low);
		REQUIRE(geo::minkowski_sum(std::span(first), second) == expected);
		// Normalize arbitrary winding, duplicate vertices and straight vertices.
		std::ranges::reverse(first);
		first.push_back(first.back());
		second.push_back(second.front());
		REQUIRE(geo::minkowski_sum(first, second) == expected);
	}

	template<geo::coordinate Coord>
	void check_operations(std::vector<geo::point<Coord>> const &first_cloud, std::vector<geo::point<Coord>> const &second_cloud, geo::point<Coord> query) {
		auto const first = gf::hull(first_cloud), second = gf::hull(second_cloud);
		auto const expected = gf::intersection_vertices(first, second);
		auto const intersection = geo::intersection_of_convex_polygons(first_cloud, std::span(second_cloud));
		check_intersection(intersection, expected);
		auto values = first_cloud | std::views::transform([](auto value) { return value; });
		auto const components = geo::union_of_convex_polygons(values, second_cloud);
		REQUIRE(components.size() == union_components(first, second, expected));
		long double union_area = 0;
		for (auto const &component : components) {
			REQUIRE_FALSE(component.empty());
			auto const area = area_of(component);
			REQUIRE(area >= -1e-10L);
			union_area += area;
		}
		gf::close(double(union_area), area_of(first) + area_of(second) - gf::rational_area(expected), 1024, 256);
		for (auto const sample : {query, first.front(), second.front()}) {
			auto const floating = geo::to_float64(sample);
			bool const in_first = gf::location(first, sample) >= 0, in_second = gf::location(second, sample) >= 0;
			REQUIRE(in_constructed(intersection, floating) == (in_first && in_second));
			bool const covered = std::ranges::any_of(components, [&](auto const &component) { return in_constructed(component, floating); });
			REQUIRE(covered == (in_first || in_second));
		}
		for (auto const &component : components)
			for (auto const value : component) REQUIRE((in_constructed(converted(first), value) || in_constructed(converted(second), value)));
		for (auto const &polygon : {first, second})
			for (auto const value : polygon) REQUIRE(std::ranges::any_of(components, [&](auto const &component) { return in_constructed(component, geo::to_float64(value)); }));
		auto const squared = gf::hull_distance_squared(first, second, !expected.empty());
		long double const distance = std::sqrt(gf::quotient(squared.numerator, squared.denominator));
		auto const closest = geo::closest_points_between_convex_hulls(first_cloud, second_cloud);
		REQUIRE(in_constructed(converted(first), closest[0]));
		REQUIRE(in_constructed(converted(second), closest[1]));
		gf::close(std::hypot(closest[1].x - closest[0].x, closest[1].y - closest[0].y), distance, 32, 256);
		if (!expected.empty()) REQUIRE(closest[0] == closest[1]);
		gf::close(geo::distance_between_convex_hulls(first_cloud, second_cloud), distance, 32, 256);
		check_difference(first_cloud, second_cloud);
		check_minkowski(first.size() < 3 ? first : gf::hull(first_cloud, true), second.size() < 3 ? second : gf::hull(second_cloud, true));
	}
}

TEMPLATE_TEST_CASE("convex polygon fuzz: exact containment and tangent witnesses, cyclic starts and degeneracies", "[geometry][fuzz][convex]", short, int, long, long long, float, double) {
	atl_test::fuzz::sequence([](auto &random, auto step) {
		auto polygon = gf::hull(gf::cloud<TestType>(random, step, 6));
		check_query(polygon, gf::grid_point<TestType>(random));
		if (step % 8 == 0) {
			TestType const side = TestType(2 * (1 + random() % 4));
			std::vector<geo::point<TestType>> const square{{0, 0}, {side, 0}, {side, side}, {0, side}};
			check_query(square, {TestType(side / 2), 0}); // Edge boundary, endpoint order.
			check_query(square, {TestType(side / 2), TestType(side / 2)});
			check_query(square, {TestType(2 * side), 0}); // Collinear tangent tie.
		}
		for (auto const value : polygon) check_query(polygon, value);
		if (!polygon.empty()) {
			std::ranges::rotate(polygon, polygon.begin() + std::ptrdiff_t(random() % polygon.size()));
			check_query(polygon, gf::grid_point<TestType>(random));
		}
		if constexpr (std::same_as<TestType, long long>) {
			geo::point<int> const query{int(gf::small(random)), int(gf::small(random))};
			REQUIRE(int(geo::contains_convex(polygon, query)) == gf::location(polygon, geo::point<TestType>{query.x, query.y}));
			auto const actual = geo::tangents_from(polygon, query);
			auto const expected = gf::tangent_indices(polygon, geo::point<TestType>{query.x, query.y});
			if (int(actual.where) <= 0) {
				REQUIRE(actual.first == expected[0]);
				REQUIRE(actual.last == expected[1]);
			}
		}
	});
}

TEMPLATE_TEST_CASE("convex polygon fuzz: exact rational intersections, union membership, contact and Minkowski sums", "[geometry][fuzz][convex]", int, double) {
	atl_test::fuzz::sequence([](auto &random, auto step) {
		// Binary grids have exact input sums/products in both coordinate types;
		// rounded floating topology is only compared here, away from tiny gaps.
		auto const make_cloud = [&](auto shape_step) {
			auto const integral = gf::cloud<int>(random, shape_step, 4, false);
			std::vector<geo::point<TestType>> result;
			for (auto const value : integral) result.push_back({TestType(value.x), TestType(value.y)});
			if (result.empty()) result.push_back({});
			return result;
		};
		auto const first = make_cloud(step);
		auto const second = step % 5 == 0 ? first : make_cloud(step + 3);
		check_operations(first, second, gf::grid_point<TestType>(random));
	});
}

TEMPLATE_TEST_CASE("convex polygon fuzz: exact closest-region decisions near floating degeneracy", "[geometry][fuzz][convex]", float, double) {
	atl_test::fuzz::sequence([](auto &random, auto step) {
		auto first = gf::cloud<TestType>(random, step, 4), second = gf::cloud<TestType>(random, step + 3, 4);
		if (first.empty()) first.push_back({});
		if (second.empty()) second.push_back({});
		auto const first_hull = gf::hull(first), second_hull = gf::hull(second);
		auto const intersection = gf::intersection_vertices(first_hull, second_hull);
		auto const expected = gf::hull_distance_squared(first_hull, second_hull, !intersection.empty());
		auto const closest = geo::closest_points_between_convex_hulls(first, second);
		long double magnitude = 1;
		for (auto const &polygon : {first, second})
			for (auto const value : polygon) magnitude = (std::max)({magnitude, std::abs(static_cast<long double>(value.x)), std::abs(static_cast<long double>(value.y))});
		gf::close(std::hypot(closest[1].x - closest[0].x, closest[1].y - closest[0].y), std::sqrt(gf::quotient(expected.numerator, expected.denominator)), magnitude, 32);
		if (!intersection.empty()) REQUIRE(closest[0] == closest[1]);
		for (std::size_t index = 0; index < 2; ++index) {
			auto const source = converted(index == 0 ? first_hull : second_hull);
			auto const residual = gf::hull_distance_squared(source, std::vector{closest[index]}, gf::location(source, closest[index]) >= 0);
			gf::close(double(std::sqrt(gf::quotient(residual.numerator, residual.denominator))), 0, magnitude, 32);
		}
	});
}

TEST_CASE("convex polygon fuzz: allocation sweeps and smaller result reuse", "[geometry][fuzz][allocation]") {
	using polygon_point = geo::point<long long>;
	std::vector<polygon_point> const first{{0, 0}, {8, 0}, {8, 6}, {0, 6}, {3, 3}};
	for (auto const &second : {std::vector<polygon_point>{{4, -2}, {10, 2}, {4, 8}}, std::vector<polygon_point>{{8, 0}, {12, 0}, {12, 6}, {8, 6}}, std::vector<polygon_point>{{20, 0}}, std::vector<polygon_point>{{4, -2}, {4, 8}}, first}) {
		auto const first_hull = gf::hull(first), second_hull = gf::hull(second);
		auto const expected = gf::intersection_vertices(first_hull, second_hull);
		auto const squared = gf::hull_distance_squared(first_hull, second_hull, !expected.empty());
		auto const distance = std::sqrt(gf::quotient(squared.numerator, squared.denominator));
		gf::allocation_result([&] { return geo::intersection_of_convex_polygons(first, second); }, [&](auto const &actual) { check_intersection(actual, expected); });
		gf::allocation_result([&] { return geo::union_of_convex_polygons(first, second); }, [&](auto const &parts) {
			REQUIRE(parts.size() == union_components(first_hull, second_hull, expected));
			long double area = 0;
			for (auto const &part : parts) area += area_of(part);
			gf::close(double(area), area_of(first_hull) + area_of(second_hull) - gf::rational_area(expected), 1024); });
		gf::allocation_result([&] { return geo::closest_points_between_convex_hulls(first, second); }, [&](auto const &pair) { gf::close(std::hypot(pair[0].x - pair[1].x, pair[0].y - pair[1].y), distance, 32); });
		gf::allocation_result([&] { return geo::distance_between_convex_hulls(first, second); }, [&](double actual) { gf::close(actual, distance, 32); });
		std::vector<polygon_point> sums, differences;
		for (auto const one : first)
			for (auto const two : second) {
				sums.push_back(one + two);
				differences.push_back(one - two);
			}
		auto const sum_hull = gf::hull(sums), difference_hull = gf::hull(differences);
		gf::allocation_result([&] { return geo::minkowski_sum(first_hull, second_hull); }, [&](auto const &actual) { REQUIRE(gf::hull(actual) == sum_hull); });
		gf::allocation_result([&] { return geo::detail::difference_of(first, second, geo::exact{}); }, [&](auto const &actual) { REQUIRE(gf::hull(actual.boundary) == difference_hull); });
		auto buffer = geo::intersection_of_convex_polygons(first, second);
		buffer = geo::intersection_of_convex_polygons(std::vector<polygon_point>{{0, 0}}, std::vector<polygon_point>{{0, 0}});
		REQUIRE(buffer == std::vector<constructed_point>{{0, 0}});
		buffer = geo::intersection_of_convex_polygons(std::vector<polygon_point>{{0, 0}}, std::vector<polygon_point>{{1, 0}});
		REQUIRE(buffer.empty());
	}
}

TEMPLATE_TEST_CASE("convex polygon fuzz: integral operation bounds and wide difference supports", "[geometry][fuzz][convex]", short, int, long, long long) {
	atl_test::fuzz::sequence([](auto &random, auto step) {
		int const bits = sizeof(TestType) == 2 ? 14 : sizeof(TestType) == 4 ? 30
																			: 61;
		auto const make_cloud = [&](auto shape_step) {
			auto const wide = gf::cloud<long long>(random, shape_step, 4, true, bits);
			std::vector<geo::point<TestType>> result;
			for (auto const value : wide) result.push_back({TestType(value.x), TestType(value.y)});
			if (result.empty()) result.push_back({});
			return result;
		};
		auto const first = make_cloud(step), second = make_cloud(step + 3);
		auto const first_hull = gf::hull(first), second_hull = gf::hull(second);
		auto const expected = gf::intersection_vertices(first_hull, second_hull);
		auto const actual = geo::intersection_of_convex_polygons(first, second);
		REQUIRE(actual.empty() == expected.empty());
		long double scale = 1;
		for (auto const &polygon : {first, second})
			for (auto const value : polygon) scale = (std::max)({scale, std::abs(static_cast<long double>(value.x)), std::abs(static_cast<long double>(value.y))});
		// Cleanup may coalesce translated corners. Check both boundaries
		// geometrically, without requiring strictness or a fixed vertex count.
		std::vector<constructed_point> rounded_reference;
		for (auto const &value : expected) rounded_reference.push_back({double(gf::quotient(value.x, value.denominator)), double(gf::quotient(value.y, value.denominator))});
		for (auto const value : actual) gf::close(double(boundary_distance(rounded_reference, value)), 0, scale, 512);
		for (auto const value : rounded_reference) gf::close(double(boundary_distance(actual, value)), 0, scale, 512);
		auto const squared = gf::hull_distance_squared(first_hull, second_hull, !expected.empty());
		auto const closest = geo::closest_points_between_convex_hulls(first, second);
		gf::close(std::hypot(closest[0].x - closest[1].x, closest[0].y - closest[1].y), std::sqrt(gf::quotient(squared.numerator, squared.denominator)), scale, 32);
		if (!expected.empty()) REQUIRE(closest[0] == closest[1]);
		check_difference(first, second, scale);
	});
}

TEST_CASE("convex polygon fuzz: allocating floating closest-feature expansions and exponent fallback", "[geometry][fuzz][allocation]") {
	for (int const exponent : {0, 150}) {
		double const scale = std::ldexp(1.0, exponent);
		std::vector<constructed_point> const first{{0, 0}, {4 * scale, 0}}, second{{2 * scale, 3 * scale}};
		gf::allocation_result([&] { return geo::closest_points_between_convex_hulls(first, second); }, [&](auto const &pair) {
			REQUIRE(pair[0] == constructed_point{2 * scale, 0});
			REQUIRE(pair[1] == second[0]); });
	}
}
