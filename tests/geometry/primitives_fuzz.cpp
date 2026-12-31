#include <atl/geometry/box.hpp>
#include <atl/geometry/line.hpp>
#include <atl/geometry/ray.hpp>
#include <atl/geometry/segment.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <vector>
#include "../geometry_fuzz_support.hpp"

namespace {
	namespace gf = atl_test::geometry_fuzz;
	namespace geo = atl::geometry;

	template<geo::coordinate Coord>
	gf::path<Coord> model(geo::line<Coord> value) { return {value.a, value.b, gf::domain::line}; }

	template<geo::coordinate Coord>
	gf::path<Coord> model(geo::ray<Coord> value) { return {value.origin, value.through, gf::domain::ray}; }

	template<geo::coordinate Coord>
	gf::path<Coord> model(geo::segment<Coord> value) { return {value.a, value.b, gf::domain::segment}; }

	geo::intersection_kind library_kind(gf::contact_kind value) {
		switch (value) {
		case gf::contact_kind::empty:
			return geo::intersection_kind::empty;
		case gf::contact_kind::point:
			return geo::intersection_kind::at_point;
		case gf::contact_kind::segment:
			return geo::intersection_kind::along_segment;
		case gf::contact_kind::ray:
			return geo::intersection_kind::along_ray;
		default:
			FAIL("an infinite line has no mixed intersection representation");
			return geo::intersection_kind::empty;
		}
	}

	template<geo::coordinate Coord>
	long double coordinate_scale(gf::path<Coord> const &first, gf::path<Coord> const &second) {
		long double result = 1;
		for (auto const value : {first.a, first.b, second.a, second.b})
			result = (std::max)({result, std::abs(static_cast<long double>(value.x)), std::abs(static_cast<long double>(value.y))});
		return result;
	}

	template<geo::coordinate Coord>
	void check_point(geo::point<double> actual, gf::rational_point const &expected, gf::path<Coord> const &first, gf::path<Coord> const &second) {
		long double const x = gf::quotient(expected.x, expected.denominator), y = gf::quotient(expected.y, expected.denominator);
		// With small grid inputs the integer products are exact in binary64.
		// Division, parameter multiplication and final addition round. Include
		// both the anchor and displacement to allow final cancellation.
		long double const scale = coordinate_scale(first, second) + std::abs(x) + std::abs(y);
		gf::close(actual.x, x, scale);
		gf::close(actual.y, y, scale);
		for (auto const &object : {first, second}) {
			// The rounded witness lies on both objects within its construction
			// error; exact containment of a rounded crossing is not promised.
			gf::path<double> const converted{{double(object.a.x), double(object.a.y)}, {double(object.b.x), double(object.b.y)}, object.extent};
			gf::close(double(gf::point_distance(converted, actual)), 0, scale, 128);
		}
	}

	template<typename First, typename Second>
	void check_pair(First first, Second second, bool constructions) {
		auto const first_model = model(first), second_model = model(second);
		auto const expected = gf::meet(first_model, second_model);
		bool const meets = expected.kind != gf::contact_kind::empty;
		REQUIRE(geo::intersects(first, second) == meets);
		REQUIRE(geo::intersects(second, first) == meets);
		using Coord = typename First::coordinate_type;
		if (!constructions) {
			// Parallel/collinear outcomes construct only input endpoints, so
			// their complete representation can also be checked at the limits.
			if constexpr (!(std::same_as<First, geo::line<Coord>> && std::same_as<Second, geo::line<Coord>>)) {
				if (gf::sign(gf::edge_cross(first_model.a, first_model.b, second_model.a, second_model.b)) == 0) {
					auto const actual = geo::intersection(first, second);
					REQUIRE(actual.kind == library_kind(expected.kind));
					if (expected.kind == gf::contact_kind::segment) {
						REQUIRE(actual.along.a == expected.low);
						REQUIRE(actual.along.b == expected.high);
					} else if (expected.kind == gf::contact_kind::point) {
						REQUIRE(actual.at == geo::to_float64(expected.low));
					} else if constexpr (requires { actual.beam; }) {
						if (expected.kind == gf::contact_kind::ray) REQUIRE(actual.beam.origin == expected.low);
					}
				}
			}
			return;
		}
		if constexpr (std::same_as<First, geo::line<Coord>> && std::same_as<Second, geo::line<Coord>>) {
			if (gf::sign(gf::edge_cross(first.a, first.b, second.a, second.b)) != 0) {
				auto const actual = geo::intersection(first, second);
				check_point(actual, expected.at, first_model, second_model);
			}
		} else {
			auto const actual = geo::intersection(first, second);
			REQUIRE(actual.kind == library_kind(expected.kind));
			if (actual.kind == geo::intersection_kind::at_point) {
				check_point(actual.at, expected.at, first_model, second_model);
				// Endpoint touches are returned as the converted input vertex.
				for (auto const &object : {first_model, second_model}) {
					for (auto const endpoint : {object.a, object.b}) {
						bool const boundary = object.extent == gf::domain::segment || (object.extent == gf::domain::ray && endpoint == object.a);
						if (boundary && gf::on(first_model, endpoint) && gf::on(second_model, endpoint))
							REQUIRE(actual.at == geo::to_float64(endpoint));
					}
				}
			} else if (actual.kind == geo::intersection_kind::along_segment) {
				REQUIRE(actual.along.a == expected.low);
				REQUIRE(actual.along.b == expected.high);
				for (auto const endpoint : {actual.along.a, actual.along.b}) {
					REQUIRE(gf::on(first_model, endpoint));
					REQUIRE(gf::on(second_model, endpoint));
				}
			} else if constexpr (requires { actual.beam; }) {
				if (actual.kind == geo::intersection_kind::along_ray) {
					REQUIRE(actual.beam.origin == expected.low);
					REQUIRE(actual.beam.origin != actual.beam.through);
					REQUIRE(gf::on(first_model, actual.beam.through));
					REQUIRE(gf::on(second_model, actual.beam.through));
				}
			}
			auto const reverse = geo::intersection(second, first);
			REQUIRE(reverse.kind == actual.kind);
			if (actual.kind == geo::intersection_kind::along_segment) REQUIRE(reverse.along == actual.along);
		}
		// A distance between two convex paths is attained either at a crossing
		// or by projecting a finite boundary endpoint onto the other path.
		long double expected_distance = 0;
		if (!meets) {
			expected_distance = std::numeric_limits<long double>::infinity();
			auto const consider = [&](auto const &source, auto const &target) {
				if (source.extent != gf::domain::line) expected_distance = (std::min)(expected_distance, gf::point_distance(target, source.a));
				if (source.extent == gf::domain::segment) expected_distance = (std::min)(expected_distance, gf::point_distance(target, source.b));
			};
			consider(first_model, second_model);
			consider(second_model, first_model);
			if (first_model.extent == gf::domain::line && second_model.extent == gf::domain::line) expected_distance = gf::point_distance(first_model, second_model.a);
		}
		double const actual_distance = geo::distance(first, second);
		double const reverse_distance = geo::distance(second, first);
		if (meets) REQUIRE(actual_distance == 0.0);
		gf::close(actual_distance, expected_distance, coordinate_scale(first_model, second_model));
		gf::close(reverse_distance, expected_distance, coordinate_scale(first_model, second_model));
	}

	template<geo::coordinate Coord>
	void check_objects(std::array<geo::point<Coord>, 4> const &points, bool constructions) {
		auto const [first, second, third, fourth] = points;
		// Degenerate segments stay degenerate. Lines/rays require distinct
		// defining points; replacing one coordinate avoids arithmetic overflow.
		auto const distinct = [](auto anchor, auto candidate) {
			if (candidate == anchor) candidate.x = anchor.x == Coord(0) ? Coord(1) : Coord(0);
			return candidate;
		};
		geo::line<Coord> const first_line{first, distinct(first, second)}, second_line{third, distinct(third, fourth)};
		geo::ray<Coord> const first_ray{first_line.a, first_line.b}, second_ray{second_line.a, second_line.b};
		geo::segment<Coord> const first_segment{first, second}, second_segment{third, fourth};
		REQUIRE(first_line == geo::line<Coord>{first_line.a, first_line.b});
		REQUIRE(first_ray == geo::ray<Coord>{first_line.a, first_line.b});
		REQUIRE(first_segment == geo::segment<Coord>{first, second});
		for (auto const query : points) {
			REQUIRE(geo::contains(first_line, query) == gf::on(model(first_line), query));
			REQUIRE(geo::contains(first_ray, query) == gf::on(model(first_ray), query));
			REQUIRE(geo::contains(first_segment, query) == gf::on(model(first_segment), query));
			if (gf::on(model(first_line), query)) REQUIRE(geo::distance(first_line, query) == 0.0);
			if (gf::on(model(first_ray), query)) REQUIRE(geo::distance(first_ray, query) == 0.0);
			if (gf::on(model(first_segment), query)) REQUIRE(geo::distance(first_segment, query) == 0.0);
			int const side = gf::sign(gf::turn(first_line.a, first_line.b, query));
			REQUIRE(int(geo::side_of(first_line, query)) == side);
			REQUIRE(int(geo::side_of(first_ray, query)) == side);
			if (first != second) REQUIRE(int(geo::side_of(first_segment, query)) == side);
		}
		bool const parallel = gf::sign(gf::edge_cross(first_line.a, first_line.b, second_line.a, second_line.b)) == 0;
		REQUIRE(geo::parallel(first_line, second_line) == parallel);
		REQUIRE(geo::same_line(first_line, second_line) == (parallel && gf::on(model(first_line), third)));
		check_pair(first_line, second_line, constructions);
		check_pair(first_line, second_ray, constructions);
		check_pair(first_line, second_segment, constructions);
		check_pair(first_ray, second_line, constructions);
		check_pair(first_ray, second_ray, constructions);
		check_pair(first_ray, second_segment, constructions);
		check_pair(first_segment, second_line, constructions);
		check_pair(first_segment, second_ray, constructions);
		check_pair(first_segment, second_segment, constructions);
		if constexpr (std::signed_integral<Coord>) {
			auto const coefficients = geo::line_coefficients(first_line);
			auto const anchor = gf::lift(first_line.a), delta = gf::lift(first_line.b) - anchor;
			REQUIRE(gf::equal(gf::number(coefficients[0]), -delta.y));
			REQUIRE(gf::equal(gf::number(coefficients[1]), delta.x));
			REQUIRE(gf::equal(gf::number(coefficients[2]), delta.y * anchor.x - delta.x * anchor.y));
		}
		if (!constructions) return;
		auto const small_coefficients = geo::line_coefficients(first_line);
		auto const small_anchor = gf::lift(first_line.a), small_delta = gf::lift(first_line.b) - small_anchor;
		REQUIRE(gf::equal(gf::number(small_coefficients[0]), -small_delta.y));
		REQUIRE(gf::equal(gf::number(small_coefficients[1]), small_delta.x));
		REQUIRE(gf::equal(gf::number(small_coefficients[2]), small_delta.y * small_anchor.x - small_delta.x * small_anchor.y));
		auto const anchor = gf::lift(first_line.a), delta = gf::lift(first_line.b) - anchor, offset = gf::lift(third) - anchor;
		auto const denominator = gf::norm(delta), numerator = gf::inner(delta, offset);
		auto const foot = geo::projection(first_line, third);
		long double const px = gf::rounded(anchor.x) + gf::quotient(numerator * delta.x, denominator);
		long double const py = gf::rounded(anchor.y) + gf::quotient(numerator * delta.y, denominator);
		gf::close(foot.x, px, 64);
		gf::close(foot.y, py, 64);
		gf::close(geo::distance(first_line, third), gf::point_distance(model(first_line), third), 64);
		gf::close(geo::distance(first_ray, third), gf::point_distance(model(first_ray), third), 64);
		gf::close(geo::distance(first_segment, third), gf::point_distance(model(first_segment), third), 64);
		REQUIRE(geo::direction(first_line) == first_line.b - first_line.a);
		REQUIRE(geo::direction(first_ray) == first_line.b - first_line.a);
		REQUIRE(geo::direction(first_segment) == second - first);
		REQUIRE(gf::equal(gf::number(geo::squared_length(first_segment)), gf::norm(gf::lift(second) - gf::lift(first))));
		gf::close(geo::length(first_segment), std::sqrt(gf::rounded(gf::norm(gf::lift(second) - gf::lift(first)))), 32);
	}

	template<geo::coordinate Coord>
	gf::dyadic box_area(std::vector<geo::box<Coord>> const &boxes) {
		// Coordinate compression, then test each elementary cell against every
		// box. Comparing endpoints avoids midpoints and all rounding decisions.
		std::vector<Coord> xs, ys;
		for (auto const &value : boxes) {
			xs.push_back(value.lo.x);
			xs.push_back(value.hi.x);
			ys.push_back(value.lo.y);
			ys.push_back(value.hi.y);
		}
		std::ranges::sort(xs);
		std::ranges::sort(ys);
		gf::dyadic result;
		for (std::size_t row = 1; row < xs.size(); ++row)
			for (std::size_t column = 1; column < ys.size(); ++column)
				for (auto const &value : boxes)
					if (value.lo.x <= xs[row - 1] && xs[row] <= value.hi.x && value.lo.y <= ys[column - 1] && ys[column] <= value.hi.y) {
						result = result + (gf::number(xs[row]) - gf::number(xs[row - 1])) * (gf::number(ys[column]) - gf::number(ys[column - 1]));
						break;
					}
		return result;
	}
}

TEMPLATE_TEST_CASE("primitives fuzz: exact path predicates on limits, duplicates and near degeneracies", "[geometry][fuzz][primitives]",
				   short, int, long, long long, float, double) {
	atl_test::fuzz::sequence([](auto &random, auto step) { check_objects(gf::shape<TestType>(random, step), false); });
}

TEMPLATE_TEST_CASE("primitives fuzz: every intersection, distance and projection on exact small grids", "[geometry][fuzz][primitives]",
				   short, int, long, long long, float, double) {
	atl_test::fuzz::sequence([](auto &random, auto step) {
		std::array<geo::point<TestType>, 4> points;
		for (auto &value : points) value = gf::grid_point<TestType>(random);
		switch (step % 8) {
		case 0:
			for (auto &value : points) value.y = value.x;
			break;
		case 1:
			points[2] = points[1];
			break;
		case 2:
			points[1] = points[0];
			break;
		case 3:
			points[3] = points[2];
			break;
		case 4:
			points[2] = points[0];
			points[3] = points[1];
			break;
		default:
			break;
		}
		check_objects(points, true);
		auto const first = points[0], second = points[1];
		geo::point<TestType> const sum{TestType(first.x + second.x), TestType(first.y + second.y)};
		REQUIRE(first + second == sum);
		REQUIRE(first - second == geo::point<TestType>{TestType(first.x - second.x), TestType(first.y - second.y)});
		REQUIRE(-first == geo::point<TestType>{TestType(-first.x), TestType(-first.y)});
		REQUIRE(geo::perp(first) == geo::point<TestType>{TestType(-first.y), first.x});
		REQUIRE(first * TestType(2) == geo::point<TestType>{TestType(2 * first.x), TestType(2 * first.y)});
		REQUIRE(TestType(2) * first == first * TestType(2));
		auto modified = first;
		modified += second;
		REQUIRE(modified == sum);
		modified -= second;
		REQUIRE(modified == first);
		modified *= TestType(2);
		REQUIRE(modified == first * TestType(2));
		REQUIRE((first < second) == (first.x < second.x || (first.x == second.x && first.y < second.y)));
		REQUIRE((first == second) == (first.x == second.x && first.y == second.y));
		REQUIRE(gf::equal(gf::number(geo::cross(first, second)), gf::determinant(gf::lift(first), gf::lift(second))));
		REQUIRE(gf::equal(gf::number(geo::dot(first, second)), gf::inner(gf::lift(first), gf::lift(second))));
		REQUIRE(gf::equal(gf::number(geo::squared_length(first)), gf::norm(gf::lift(first))));
		gf::close(geo::length(first), std::sqrt(gf::rounded(gf::norm(gf::lift(first)))), 32);
		gf::close(geo::distance(first, second), std::sqrt(gf::rounded(gf::norm(gf::lift(first) - gf::lift(second)))), 32);
		REQUIRE(geo::to_float64(first) == geo::point<double>{double(first.x), double(first.y)});
	});
}

TEMPLATE_TEST_CASE("primitives fuzz: compressed-cell union area with zero area, nested and boundary boxes", "[geometry][fuzz][box]",
				   short, int, long, long long, float, double) {
	atl_test::fuzz::sequence([](auto &random, auto step) {
		std::vector<geo::box<TestType>> boxes;
		std::size_t const count = std::size_t(random() % 6);
		for (std::size_t index = 0; index < count; ++index) {
			auto points = gf::shape<TestType>(random, step + index);
			// Floating union_area is a construction: a dyadic small grid makes
			// every length and area sum exact, so equality is justified here.
			if constexpr (std::floating_point<TestType>)
				for (auto &value : points) value = gf::grid_point<TestType>(random) * TestType(0.5);
			auto const first = points[0], second = points[1];
			geo::box<TestType> const value{{(std::min)(first.x, second.x), (std::min)(first.y, second.y)}, {(std::max)(first.x, second.x), (std::max)(first.y, second.y)}};
			boxes.push_back(value);
			REQUIRE(value == geo::box<TestType>{value.lo, value.hi});
			if (step % 4 == 0) boxes.push_back(value);
		}
		auto const expected = box_area(boxes);
		auto const actual = geo::union_area(boxes);
		REQUIRE(gf::equal(gf::number(actual), expected));
		std::ranges::reverse(boxes);
		REQUIRE(geo::union_area(boxes) == actual);
	});
}

TEMPLATE_TEST_CASE("primitives fuzz: coefficient reconstruction accepts extended scalar types", "[geometry][fuzz][line]",
				   short, int, long long, atl::int128, float, double, long double) {
	atl_test::fuzz::sequence([](auto &random, [[maybe_unused]] auto step) {
		using Scalar = TestType;
		Scalar const first = Scalar(1 + random() % 8), second = Scalar(gf::small(random)), third = Scalar(gf::small(random));
		auto const line = geo::line_from_coefficients(std::array<Scalar, 3>{first, second, third});
		long double const af = static_cast<long double>(first), bf = static_cast<long double>(second), cf = static_cast<long double>(third);
		long double const square = af * af + bf * bf;
		gf::close(line.a.x, -af * cf / square, 8);
		gf::close(line.a.y, -bf * cf / square, 8);
		REQUIRE(line.a != line.b);
		auto const direction = line.b - line.a;
		long double const direction_norm = std::hypot(direction.x, direction.y);
		gf::close(double((af * direction.x + bf * direction.y) / direction_norm), 0, std::sqrt(square));
		REQUIRE(bf * direction.x - af * direction.y > 0);
		if constexpr (geo::coordinate<Scalar>) {
			auto const separate = geo::line_from_coefficients(first, second, third);
			REQUIRE(separate == line);
		}
		if constexpr (std::same_as<Scalar, atl::int128> || std::same_as<Scalar, long double>) {
			// These types are accepted for coefficients, but not coordinates.
			// A common exact power-of-two factor keeps the equation unchanged
			// while exercising coefficients outside the 64-bit integer range.
			Scalar factor;
			if constexpr (std::same_as<Scalar, atl::int128>)
				factor = Scalar(1) << (80 + int(step % 40));
			else
				factor = Scalar(std::ldexp(1.0, 80 + int(step % 40)));
			auto const wide = geo::line_from_coefficients(std::array<Scalar, 3>{first * factor, second * factor, third * factor});
			gf::close(wide.a.x, -af * cf / square, 8);
			gf::close(wide.a.y, -bf * cf / square, 8);
			REQUIRE(wide.a != wide.b);
			REQUIRE(geo::side_of(wide, geo::point<double>{wide.a.x + double(af), wide.a.y + double(bf)}) == geo::side::left);
		}
	});
}

TEMPLATE_TEST_CASE("primitives fuzz: short distances and projections survive translations to coordinate limits", "[geometry][fuzz][primitives]",
				   short, int, long, long long) {
	atl_test::fuzz::sequence([](auto &random, auto) {
		using Coord = TestType;
		Coord bound;
		if constexpr (sizeof(Coord) == 8)
			bound = Coord((std::uint64_t(1) << 62) - 1);
		else
			bound = (std::numeric_limits<Coord>::max)();
		geo::point<Coord> const translation{Coord(bound - 32), Coord(-bound + 32)};
		auto const first = gf::grid_point<Coord>(random);
		auto second = gf::grid_point<Coord>(random);
		if (first == second) second.x = Coord(second.x + 1);
		auto const query = gf::grid_point<Coord>(random);
		auto const anchor = first + translation, through = second + translation, probe = query + translation;
		geo::line<Coord> const line{anchor, through};
		geo::ray<Coord> const ray{anchor, through};
		geo::segment<Coord> const segment{anchor, through};
		gf::close(geo::distance(line, probe), gf::point_distance(model(line), probe), 64);
		gf::close(geo::distance(ray, probe), gf::point_distance(model(ray), probe), 64);
		gf::close(geo::distance(segment, probe), gf::point_distance(model(segment), probe), 64);
		auto const delta = gf::lift(through) - gf::lift(anchor), offset = gf::lift(probe) - gf::lift(anchor);
		auto const along = gf::inner(delta, offset), square = gf::norm(delta);
		auto const projected = geo::projection(line, probe);
		long double const scale = static_cast<long double>(bound);
		gf::close(projected.x, static_cast<long double>(anchor.x) + gf::quotient(along * delta.x, square), scale);
		gf::close(projected.y, static_cast<long double>(anchor.y) + gf::quotient(along * delta.y, square), scale);
	});
}

TEMPLATE_TEST_CASE("primitives fuzz: raw integer vector products use the entire coordinate range", "[geometry][fuzz][point]",
				   short, int, long, long long) {
	atl_test::fuzz::sequence([](auto &random, auto) {
		using Coord = TestType;
		Coord const minimum = (std::numeric_limits<Coord>::min)(), maximum = (std::numeric_limits<Coord>::max)();
		auto const coordinate = [&] { return random() % 2 == 0 ? Coord(minimum + Coord(random() % 8)) : Coord(maximum - Coord(random() % 8)); };
		geo::point<Coord> const first{coordinate(), coordinate()}, second{coordinate(), coordinate()};
		REQUIRE(gf::equal(gf::number(geo::cross(first, second)), gf::determinant(gf::lift(first), gf::lift(second))));
		if (first != geo::point<Coord>{minimum, minimum} || first != second)
			REQUIRE(gf::equal(gf::number(geo::dot(first, second)), gf::inner(gf::lift(first), gf::lift(second))));
		if (first != geo::point<Coord>{minimum, minimum})
			REQUIRE(gf::equal(gf::number(geo::squared_length(first)), gf::norm(gf::lift(first))));
	});
}
