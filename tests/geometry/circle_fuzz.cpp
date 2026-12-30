#include <atl/geometry/circle.hpp>
#include <atl/geometry/ray.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <vector>
#include "../geometry_fuzz_support.hpp"

namespace {
	namespace gf = atl_test::geometry_fuzz;
	namespace geo = atl::geometry;

	template<geo::coordinate Coord>
	int disk_sign(geo::circle<Coord> disk, geo::point<Coord> query) {
		auto const radius = gf::number(disk.radius);
		return gf::sign(radius * radius - gf::norm(gf::lift(query) - gf::lift(disk.center)));
	}

	template<geo::coordinate Coord>
	geo::circle_relation circle_class(geo::circle<Coord> first, geo::circle<Coord> second) {
		if (first.center == second.center && first.radius == second.radius) return geo::circle_relation::coincident;
		auto const square = gf::norm(gf::lift(first.center) - gf::lift(second.center));
		auto const sum = gf::number(first.radius) + gf::number(second.radius), difference = gf::number(first.radius) - gf::number(second.radius);
		int const outer = gf::sign(square - sum * sum), inner = gf::sign(square - difference * difference);
		if (outer > 0) return geo::circle_relation::disjoint;
		if (outer == 0) return geo::circle_relation::externally_tangent;
		if (inner < 0) return geo::circle_relation::nested;
		if (inner == 0) return geo::circle_relation::internally_tangent;
		return geo::circle_relation::overlapping;
	}

	std::size_t crossings(geo::circle_relation value) {
		if (value == geo::circle_relation::overlapping) return 2;
		if (value == geo::circle_relation::externally_tangent || value == geo::circle_relation::internally_tangent) return 1;
		return 0; // coincident circles have no finite boundary-point representation
	}

	template<geo::coordinate Coord>
	std::size_t tangent_count(geo::circle<Coord> first, geo::circle<Coord> second) {
		if (first == second) return 0;
		if (first.radius == Coord(0) && second.radius == Coord(0)) return 1;
		if (first.radius == Coord(0) || second.radius == Coord(0)) {
			int const where = first.radius == Coord(0) ? disk_sign(second, first.center) : disk_sign(first, second.center);
			return where > 0 ? 0u : where == 0 ? 1u
											   : 2u;
		}
		switch (circle_class(first, second)) {
		case geo::circle_relation::disjoint:
			return 4;
		case geo::circle_relation::externally_tangent:
			return 3;
		case geo::circle_relation::overlapping:
			return 2;
		case geo::circle_relation::internally_tangent:
			return 1;
		default:
			return 0;
		}
	}

	template<geo::coordinate Coord>
	void on_boundary(geo::circle<Coord> disk, geo::point<double> query) {
		long double const dx = static_cast<long double>(query.x) - static_cast<long double>(disk.center.x);
		long double const dy = static_cast<long double>(query.y) - static_cast<long double>(disk.center.y);
		gf::close(double(std::hypot(dx, dy)), static_cast<long double>(disk.radius), 32);
	}

	template<geo::coordinate Coord>
	void check_circles(geo::circle<Coord> first, geo::circle<Coord> second, geo::point<Coord> query, bool constructions) {
		REQUIRE((first == second) == (first.center.x == second.center.x && first.center.y == second.center.y && first.radius == second.radius));
		int const where = disk_sign(first, query);
		REQUIRE(int(geo::contains(first, query)) == where);
		REQUIRE(int(geo::contains(first, query, geo::fast{})) == where);
		auto const classification = circle_class(first, second);
		REQUIRE(geo::relation(first, second) == classification);
		REQUIRE(geo::relation(second, first) == classification);
		REQUIRE(geo::relation(first, second, geo::fast{}) == classification);
		auto const hits = geo::intersection(first, second);
		REQUIRE(hits.size() == crossings(classification));
		auto const tangents = geo::tangent_points(first, query);
		REQUIRE(tangents.size() == (where > 0 ? 0u : where == 0 ? 1u
																: 2u));
		if (where == 0) REQUIRE(tangents[0] == geo::to_float64(query));
		auto const common = geo::common_tangents(first, second);
		REQUIRE(common.size() == tangent_count(first, second));
		if (!constructions) return;
		for (auto const value : hits) {
			on_boundary(first, value);
			on_boundary(second, value);
		}
		if (hits.size() == 2) {
			auto const direction = geo::to_float64(second.center) - geo::to_float64(first.center);
			auto const offset = hits[0] - geo::to_float64(first.center);
			REQUIRE(geo::cross(direction, offset) >= 0);
			REQUIRE(geo::cross(direction, hits[1] - geo::to_float64(first.center)) <= 0);
		}
		for (auto const value : tangents) {
			on_boundary(first, value);
			auto const radius = gf::lift(value) - gf::lift(geo::to_float64(first.center));
			auto const tangent = gf::lift(value) - gf::lift(geo::to_float64(query));
			gf::close(double(gf::rounded(gf::inner(radius, tangent))), 0, 512);
		}
		if (tangents.size() == 2 && first.radius != Coord(0)) {
			auto const direction = geo::to_float64(query) - geo::to_float64(first.center);
			REQUIRE(geo::cross(direction, tangents[0] - geo::to_float64(first.center)) >= 0);
			REQUIRE(geo::cross(direction, tangents[1] - geo::to_float64(first.center)) <= 0);
		}
		std::size_t tangent_index = 0;
		for (auto const &value : common) {
			REQUIRE(value.a != value.b);
			if (first.radius > Coord(0) && second.radius > Coord(0)) {
				int const first_side = int(geo::side_of(value, geo::to_float64(first.center)));
				int const second_side = int(geo::side_of(value, geo::to_float64(second.center)));
				REQUIRE(first_side == (tangent_index % 2 == 0 ? 1 : -1));
				REQUIRE(second_side == (tangent_index < 2 ? first_side : -first_side));
			}
			++tangent_index;
			gf::path<double> const object{value.a, value.b, gf::domain::line};
			gf::close(double(gf::point_distance(object, geo::to_float64(first.center))), static_cast<long double>(first.radius), 64);
			gf::close(double(gf::point_distance(object, geo::to_float64(second.center))), static_cast<long double>(second.radius), 64);
		}
	}

	// Sign(base + branch*sqrt(radicand)) using only exact squared comparisons.
	// This tests root membership directly, rather than copying the library's
	// endpoint/vertex sign casework. radicand must be nonnegative.
	int radical_sign(gf::dyadic const &base, int branch, gf::dyadic const &radicand) {
		if (gf::sign(radicand) == 0) return gf::sign(base);
		if (branch > 0) {
			if (gf::sign(base) >= 0) return 1;
			return gf::sign(radicand - base * base);
		}
		if (gf::sign(base) <= 0) return -1;
		return gf::sign(base * base - radicand);
	}

	template<geo::coordinate Coord>
	std::size_t root_count(geo::circle<Coord> disk, gf::path<Coord> const &object) {
		auto const delta = gf::lift(object.b) - gf::lift(object.a), offset = gf::lift(object.a) - gf::lift(disk.center);
		auto const quadratic = gf::norm(delta), linear = gf::number(2) * gf::inner(delta, offset);
		auto const radius = gf::number(disk.radius), constant = gf::norm(offset) - radius * radius;
		if (gf::sign(quadratic) == 0) return gf::sign(constant) == 0 ? 1u : 0u;
		auto const discriminant = linear * linear - gf::number(4) * quadratic * constant;
		if (gf::sign(discriminant) < 0) return 0;
		std::size_t result = 0;
		for (int const branch : {-1, 1}) {
			if (branch == -1 && gf::sign(discriminant) == 0) continue;
			bool const after_start = object.extent == gf::domain::line || radical_sign(-linear, branch, discriminant) >= 0;
			bool const before_end = object.extent != gf::domain::segment || radical_sign(-linear - gf::number(2) * quadratic, branch, discriminant) <= 0;
			result += std::size_t(after_start && before_end);
		}
		return result;
	}

	template<geo::coordinate Coord, typename Object>
	void check_curve(geo::circle<Coord> disk, Object object, gf::path<Coord> const &reference, bool constructions) {
		auto const hits = geo::intersection(disk, object);
		REQUIRE(hits.size() == root_count(disk, reference));
		auto const reverse = geo::intersection(object, disk);
		REQUIRE(reverse == hits);
		if (!constructions) return;
		long double last_parameter = -std::numeric_limits<long double>::infinity();
		auto const delta = gf::lift(reference.b) - gf::lift(reference.a);
		for (auto const value : hits) {
			on_boundary(disk, value);
			gf::path<double> const converted{geo::to_float64(reference.a), geo::to_float64(reference.b), reference.extent};
			gf::close(double(gf::point_distance(converted, value)), 0, 64, 128);
			long double const parameter = gf::rounded(gf::inner(gf::lift(value) - gf::lift(geo::to_float64(reference.a)), delta));
			REQUIRE(parameter >= last_parameter);
			last_parameter = parameter;
		}
	}

	template<geo::coordinate Coord>
	void check_center(std::array<geo::point<Coord>, 3> const &points) {
		auto const center = gf::circumcenter(points);
		if (gf::sign(center.denominator) == 0) return;
		auto const actual = geo::circumcircle(points[0], points[1], points[2]);
		long double const ex = gf::quotient(center.x, center.denominator), ey = gf::quotient(center.y, center.denominator);
		long double const radius = std::sqrt(gf::quotient(gf::distance_numerator(center, points[0]), center.denominator * center.denominator));
		long double magnitude = 0;
		for (auto const value : points) magnitude = (std::max)({magnitude, std::abs(static_cast<long double>(value.x)), std::abs(static_cast<long double>(value.y))});
		// The documented per-coordinate bound is 8*epsilon*(R+M).
		long double const bound = 8 * std::numeric_limits<double>::epsilon() * (radius + magnitude);
		// Compare the rounded result in the exact rational domain. This avoids
		// cancellation in a long-double approximation to a tiny center.
		auto const denominator = center.denominator;
		for (auto const &entry : {std::pair{actual.center.x, center.x}, std::pair{actual.center.y, center.y}}) {
			auto const residual = gf::number(entry.first) * denominator - entry.second;
			REQUIRE(std::abs(gf::rounded(residual)) <= bound * std::abs(gf::rounded(denominator)));
		}
		REQUIRE(std::isfinite(ex));
		REQUIRE(std::isfinite(ey));
		for (auto const value : points) REQUIRE(geo::contains(actual, geo::to_float64(value)) != geo::containment::outside);
		REQUIRE(std::isfinite(actual.radius));
	}

	template<geo::coordinate Coord>
	long double enclosing_radius(std::vector<geo::point<Coord>> const &points) {
		// Enumerate all one-, two- and three-support disks. Coverage decisions
		// and the comparison of candidate squared radii are exact rationals.
		std::optional<gf::dyadic> best_numerator;
		gf::dyadic best_denominator;
		auto const consider = [&](gf::rational_point const &center, geo::point<Coord> support) {
			if (gf::sign(center.denominator) == 0) return;
			auto const numerator = gf::distance_numerator(center, support), denominator = center.denominator * center.denominator;
			for (auto const query : points)
				if (gf::sign(gf::distance_numerator(center, query) - numerator) > 0) return;
			if (!best_numerator || gf::sign(numerator * best_denominator - *best_numerator * denominator) < 0) {
				best_numerator = numerator;
				best_denominator = denominator;
			}
		};
		for (std::size_t first = 0; first < points.size(); ++first) {
			auto const anchor = gf::lift(points[first]);
			consider({anchor.x, anchor.y, gf::number(1)}, points[first]);
			for (std::size_t second = 0; second < first; ++second) {
				auto const other = gf::lift(points[second]);
				consider({anchor.x + other.x, anchor.y + other.y, gf::number(2)}, points[first]);
				for (std::size_t third = 0; third < second; ++third)
					consider(gf::circumcenter(std::array{points[first], points[second], points[third]}), points[first]);
			}
		}
		REQUIRE(best_numerator.has_value());
		return std::sqrt(gf::quotient(*best_numerator, best_denominator));
	}
}

TEMPLATE_TEST_CASE("circle fuzz: exact containment, relation and tangent counts at coordinate limits", "[geometry][fuzz][circle]",
				   short, int, long, long long) {
	atl_test::fuzz::sequence([](auto &random, auto step) {
		using Coord = TestType;
		auto const points = gf::shape<Coord>(random, step);
		std::uint64_t const maximum_radius = sizeof(Coord) == 8 ? (std::uint64_t(1) << 62) - 1 : std::uint64_t((std::numeric_limits<Coord>::max)());
		Coord const radius = Coord(step % 3 == 0 ? maximum_radius - random() % 8 : random() % 9);
		geo::circle<Coord> const first{points[0], radius};
		geo::circle<Coord> const second = step % 5 == 0 ? first : geo::circle<Coord>{points[1], Coord(random() % 9)};
		check_circles(first, second, points[2], false);
		check_center(std::array{points[0], points[1], points[2]});
	});
}

TEMPLATE_TEST_CASE("circle fuzz: all boundary crossings and tangents against exact models on small grids", "[geometry][fuzz][circle]",
				   short, int, long, long long, float, double) {
	atl_test::fuzz::sequence([](auto &random, auto step) {
		using Coord = TestType;
		auto const anchor = gf::grid_point<Coord>(random);
		geo::circle<Coord> const disk{anchor, Coord(random() % 9)};
		geo::circle<Coord> const other = step % 8 == 0 ? disk : geo::circle<Coord>{gf::grid_point<Coord>(random), Coord(random() % 9)};
		auto const query = step % 7 == 0 ? anchor : gf::grid_point<Coord>(random);
		check_circles(disk, other, query, true);
		auto first = gf::grid_point<Coord>(random), second = gf::grid_point<Coord>(random);
		if (step % 4 == 0) {
			first = {Coord(anchor.x + disk.radius), Coord(anchor.y - 2)};
			second = {first.x, Coord(anchor.y + 2)};
		}
		if (first == second) second.x = Coord(second.x + 1);
		geo::line<Coord> const line{first, second};
		auto const line_count = root_count(disk, {first, second, gf::domain::line});
		auto const expected_relation = line_count == 0 ? geo::tangency::disjoint : line_count == 1 ? geo::tangency::tangent
																								   : geo::tangency::secant;
		REQUIRE(geo::relation(disk, line) == expected_relation);
		REQUIRE(geo::relation(line, disk) == expected_relation);
		check_curve(disk, line, {first, second, gf::domain::line}, true);
		check_curve(disk, geo::ray<Coord>{first, second}, {first, second, gf::domain::ray}, true);
		if (step % 6 == 0) second = first;
		check_curve(disk, geo::segment<Coord>{first, second}, {first, second, gf::domain::segment}, true);
		check_center(std::array{anchor, first, second});
		auto const diameter = geo::diametral_circle(first, second);
		gf::close(diameter.center.x, (static_cast<long double>(first.x) + second.x) / 2, 32);
		gf::close(diameter.center.y, (static_cast<long double>(first.y) + second.y) / 2, 32);
		for (auto const support : {first, second}) REQUIRE(geo::contains(diameter, geo::to_float64(support)) != geo::containment::outside);
		gf::close(diameter.radius, std::sqrt(gf::rounded(gf::norm(gf::lift(first) - gf::lift(second)))) / 2, 32);
	});
}

TEMPLATE_TEST_CASE("circle fuzz: discriminants and restricted root counts near each integral limit", "[geometry][fuzz][circle]",
				   short, int, long, long long) {
	atl_test::fuzz::sequence([](auto &random, auto step) {
		using Coord = TestType;
		int const bits = sizeof(Coord) == 2 ? 14 : 30;
		std::uint64_t const limit = (std::uint64_t(1) << bits) - 1;
		auto const coordinate = [&] { auto const magnitude = step % 2 == 0 ? limit - random() % 8 : random() % limit; return Coord(std::int64_t(magnitude) * (random() % 2 == 0 ? 1 : -1)); };
		geo::circle<Coord> const disk{{coordinate(), coordinate()}, Coord(step % 3 == 0 ? 0 : limit - random() % 8)};
		geo::point<Coord> first{coordinate(), coordinate()}, second{coordinate(), coordinate()};
		if (first == second) second.x = first.x == Coord(0) ? Coord(1) : Coord(0);
		check_curve(disk, geo::line<Coord>{first, second}, {first, second, gf::domain::line}, false);
		check_curve(disk, geo::ray<Coord>{first, second}, {first, second, gf::domain::ray}, false);
		if (step % 8 == 0) second = first;
		check_curve(disk, geo::segment<Coord>{first, second}, {first, second, gf::domain::segment}, false);
	});
}

TEMPLATE_TEST_CASE("circle fuzz: near-degenerate floating circumcenters against exact rationals", "[geometry][fuzz][circle]", float, double) {
	atl_test::fuzz::sequence([](auto &random, auto step) {
		auto const points = gf::shape<TestType>(random, step);
		check_center(std::array{points[0], points[1], points[2]});
	});
}

TEMPLATE_TEST_CASE("circle fuzz: enclosing disks against exact support enumeration", "[geometry][fuzz][circle]",
				   short, int, long, long long, float, double) {
	atl_test::fuzz::sequence([](auto &random, auto step) {
		std::vector<geo::point<TestType>> points;
		std::size_t const count = 1 + std::size_t(random() % 4);
		for (std::size_t index = 0; index < count; ++index) {
			auto value = gf::grid_point<TestType>(random);
			if (step % 4 == 0) value.y = value.x;
			if (step % 4 == 1 && !points.empty()) value = points.front();
			points.push_back(value);
		}
		long double const expected = enclosing_radius(points);
		auto const actual = geo::minimum_enclosing_circle(points);
		gf::close(actual.radius, expected, 32);
		for (auto const value : points) REQUIRE(geo::contains(actual, geo::to_float64(value)) != geo::containment::outside);
	});
}

TEMPLATE_TEST_CASE("circle fuzz: analytic disk polygon areas with touching and disjoint edges", "[geometry][fuzz][circle]",
				   short, int, long, long long, float, double) {
	atl_test::fuzz::sequence([](auto &random, auto step) {
		using Coord = TestType;
		Coord const radius = Coord(1 + random() % 8);
		auto const center = gf::grid_point<Coord>(random);
		geo::circle<Coord> const disk{center, radius};
		std::vector<geo::point<Coord>> polygon;
		long double expected = 0;
		auto const append = [&](int x, int y) { polygon.push_back({Coord(center.x + Coord(x) * radius), Coord(center.y + Coord(y) * radius)}); };
		switch (step % 6) {
		case 0:
			append(-1, -1);
			append(1, -1);
			append(1, 1);
			append(-1, 1);
			expected = std::numbers::pi_v<long double>;
			break;
		case 1:
			append(0, -1);
			append(1, -1);
			append(1, 1);
			append(0, 1);
			expected = std::numbers::pi_v<long double> / 2;
			break;
		case 2:
			append(0, 0);
			append(1, 0);
			append(1, 1);
			append(0, 1);
			expected = std::numbers::pi_v<long double> / 4;
			break;
		case 3:
			append(1, -1);
			append(2, -1);
			append(2, 1);
			append(1, 1);
			break; // a tangent edge, area zero
		case 4:
			append(0, 0);
			append(1, 0);
			append(0, 1);
			expected = 0.5L;
			break; // polygon entirely in disk
		default:
			append(2, 2);
			append(3, 2);
			break; // fewer than three vertices
		}
		expected *= static_cast<long double>(radius) * radius;
		REQUIRE(geo::intersection_area(geo::circle<Coord>{center, 0}, polygon) == 0.0);
		auto const actual = geo::intersection_area(disk, polygon);
		gf::close(actual, expected, static_cast<long double>(radius) * radius, 128);
		auto const reverse_arguments = geo::intersection_area(polygon, disk);
		REQUIRE(reverse_arguments == actual);
		std::ranges::reverse(polygon);
		gf::close(geo::intersection_area(disk, polygon), expected, static_cast<long double>(radius) * radius, 128);
	});
}

TEMPLATE_TEST_CASE("circle fuzz: floating classifications obey their rounded-expression error budget", "[geometry][fuzz][circle]", float, double) {
	atl_test::fuzz::sequence([](auto &random, auto step) {
		using Coord = TestType;
		// These expressions deliberately sit within an ulp of tangency. Circle
		// predicates promise rounded expressions, unlike orientation/incircle.
		Coord const radius = Coord(1 + random() % 8);
		Coord const scale = Coord(std::ldexp(1.0, int(step % 41) - 20));
		Coord const scaled_radius = Coord(radius * scale);
		Coord const direction = step % 2 == 0 ? std::numeric_limits<Coord>::infinity() : Coord(0);
		Coord const boundary = std::nextafter(scaled_radius, direction);
		geo::circle<Coord> const disk{{0, 0}, scaled_radius};
		geo::point<Coord> const query{boundary, 0};
		auto const exact_gap = gf::number(scaled_radius) * gf::number(scaled_radius) - gf::number(boundary) * gf::number(boundary);
		int const actual = int(geo::contains(disk, query));
		long double const r2 = static_cast<long double>(scaled_radius) * scaled_radius;
		long double const error = 8 * std::numeric_limits<double>::epsilon() * r2;
		if (std::abs(gf::rounded(exact_gap)) > error)
			REQUIRE(actual == gf::sign(exact_gap));
		else
			REQUIRE((actual == 0 || actual == gf::sign(exact_gap)));
		geo::circle<Coord> const point_disk{query, 0};
		auto const pair = geo::relation(disk, point_disk);
		if (gf::rounded(exact_gap) > error)
			REQUIRE(pair == geo::circle_relation::nested);
		else if (gf::rounded(exact_gap) < -error)
			REQUIRE(pair == geo::circle_relation::disjoint);
		else
			REQUIRE((pair == geo::circle_relation::externally_tangent || pair == geo::circle_relation::internally_tangent || pair == circle_class(disk, point_disk)));
	});
}
