#include <atl/geometry/angular_sort.hpp>
#include <atl/geometry/radial_sweep.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <numeric>
#include <vector>
#include "../geometry_fuzz_support.hpp"

namespace {
	namespace gf = atl_test::geometry_fuzz;
	namespace geo = atl::geometry;

	int angular_class(gf::exact_point const &value) {
		int const y_sign = gf::sign(value.y);
		if (y_sign < 0) return 0;
		if (y_sign > 0) return 2;
		return gf::sign(value.x) < 0 ? 3 : 1; // zero and +x are equivalent
	}

	template<geo::coordinate Coord>
	bool angle_before(geo::point<Coord> first, geo::point<Coord> second, geo::point<Coord> pivot = {}) {
		auto const first_delta = gf::lift(first) - gf::lift(pivot), second_delta = gf::lift(second) - gf::lift(pivot);
		int const first_class = angular_class(first_delta), second_class = angular_class(second_delta);
		if (first_class != second_class) return first_class < second_class;
		if (first_class == 1 || first_class == 3) return false;
		return gf::sign(gf::determinant(first_delta, second_delta)) > 0;
	}

	template<geo::coordinate Coord>
	std::vector<geo::vertex_index> insertion_order(std::vector<geo::point<Coord>> const &points, geo::point<Coord> pivot = {}) {
		std::vector<geo::vertex_index> order;
		for (std::size_t index = 0; index < points.size(); ++index) {
			auto position = order.begin();
			// Insert after ties, producing a stable order without a library sort.
			while (position != order.end() && !angle_before(points[index], points[*position], pivot)) ++position;
			order.insert(position, geo::vertex_index(index));
		}
		return order;
	}

	template<geo::coordinate Coord>
	void check_angles(std::vector<geo::point<Coord>> const &points) {
		auto const expected = insertion_order(points);
		auto const actual = geo::polar_angle_order(points);
		REQUIRE(actual == expected);
		auto sorted = points;
		geo::sort_by_polar_angle(sorted);
		for (std::size_t index = 0; index < points.size(); ++index) {
			REQUIRE_FALSE(angle_before(sorted[index], points[expected[index]]));
			REQUIRE_FALSE(angle_before(points[expected[index]], sorted[index]));
		}
		auto multiset = points;
		std::ranges::sort(multiset);
		std::ranges::sort(sorted);
		REQUIRE(sorted == multiset);
		for (std::size_t index = 1; index < points.size(); ++index) {
			auto const first = points[index - 1], second = points[index];
			bool const before = angle_before(first, second);
			REQUIRE(geo::polar_angle_less{}(first, second) == before);
			if constexpr (std::signed_integral<Coord>) {
				REQUIRE(geo::polar_angle_less{geo::fast{}}(first, second) == before);
				REQUIRE(geo::polar_angle_less{geo::approx{0}}(first, second) == before);
			}
		}
		if (points.size() >= 3) {
			auto const first = points[0], second = points[1], third = points[2];
			if (geo::polar_angle_less{}(first, second) && geo::polar_angle_less{}(second, third)) REQUIRE(geo::polar_angle_less{}(first, third));
		}
	}

	double reduced(double value) {
		constexpr double turn = 2 * std::numbers::pi;
		double const remainder = std::fmod(value, turn);
		return remainder < 0 ? remainder + turn : remainder;
	}

	bool in_arc(geo::arc value, double query) {
		double const start = reduced(value.from), end = reduced(value.to);
		return start <= end ? start <= query && query <= end : start <= query || query <= end;
	}

	std::uint32_t count_arcs(std::vector<geo::arc> const &arcs, double query) {
		std::uint32_t result = 0;
		for (auto const value : arcs) result += std::uint32_t(in_arc(value, query));
		return result;
	}

	// A fixed-radius optimum occurs at a point or at one of the two centers
	// whose circle goes through a pair. This cubic brute shares no arc events
	// or trigonometric sweep logic with max_points_in_circle.
	struct cover_bounds {
		std::uint32_t lower = 0, upper = 0;
	};

	template<geo::coordinate Coord>
	cover_bounds enumerate_centers(std::vector<geo::point<Coord>> const &points, long double radius) {
		cover_bounds result;
		auto const consider = [&](long double x, long double y, std::size_t support_first, std::size_t support_second) {
			std::uint32_t within = 0, maybe = 0;
			for (std::size_t index = 0; index < points.size(); ++index) {
				auto const query = points[index];
				long double const dx = static_cast<long double>(query.x) - x, dy = static_cast<long double>(query.y) - y;
				long double const square = dx * dx + dy * dy;
				// This budget only classifies the oracle's candidate arithmetic.
				// Known support pairs count exactly; only other nearly-boundary
				// points make this bracket uncertain. The sweep has no global error bound.
				long double const error = 128 * std::numeric_limits<double>::epsilon() * (1 + square + radius * radius);
				within += std::uint32_t(index == support_first || index == support_second || square < radius * radius - error);
				maybe += std::uint32_t(index == support_first || index == support_second || square <= radius * radius + error);
			}
			result.lower = (std::max)(result.lower, within);
			result.upper = (std::max)(result.upper, maybe);
		};
		for (std::size_t first = 0; first < points.size(); ++first) {
			auto const anchor = points[first];
			consider(static_cast<long double>(anchor.x), static_cast<long double>(anchor.y), points.size(), points.size());
			for (std::size_t second = 0; second < first; ++second) {
				long double const dx = static_cast<long double>(points[second].x) - anchor.x;
				long double const dy = static_cast<long double>(points[second].y) - anchor.y;
				long double const square = dx * dx + dy * dy;
				if (square == 0 || square > 4 * radius * radius) continue;
				long double const factor = std::sqrt((std::max)(0.0L, radius * radius / square - 0.25L));
				for (int const direction : {-1, 1})
					consider((static_cast<long double>(anchor.x) + points[second].x) / 2 - direction * factor * dy,
							 (static_cast<long double>(anchor.y) + points[second].y) / 2 + direction * factor * dx, first, second);
			}
		}
		return result;
	}
}

TEMPLATE_TEST_CASE("angular fuzz: exact half-plane order, stable ties and full-range vectors", "[geometry][fuzz][angular]",
				   short, int, long, long long, float, double) {
	atl_test::fuzz::sequence([](auto &random, auto step) {
		using Coord = TestType;
		std::vector<geo::point<Coord>> points;
		std::size_t const count = std::size_t(random() % 9);
		for (std::size_t index = 0; index < count; ++index) {
			auto const shape = gf::shape<Coord>(random, step + index);
			points.push_back(shape[index % shape.size()]);
		}
		if (step % 4 == 0) {
			points.insert(points.end(), {{0, 0}, {1, 0}, {0, 1}, {-1, 0}, {0, -1}, {2, 0}, {2, 2}, {1, 1}, {-1, -1}});
		}
		if constexpr (std::signed_integral<Coord>) {
			if (step % 4 == 1) {
				// Origin-based angular sorting explicitly accepts the full int64
				// range, including its minimum; no coordinate differences occur.
				Coord const minimum = (std::numeric_limits<Coord>::min)(), maximum = (std::numeric_limits<Coord>::max)();
				points.insert(points.end(), {{minimum, minimum}, {maximum, minimum}, {maximum, maximum}, {minimum, maximum}});
			}
		}
		check_angles(points);
	});
}

TEMPLATE_TEST_CASE("angular fuzz: order about a pivot through representable translated vectors", "[geometry][fuzz][angular]",
				   short, int, long, long long, float, double) {
	atl_test::fuzz::sequence([](auto &random, auto step) {
		using Coord = TestType;
		auto const pivot = gf::grid_point<Coord>(random);
		std::vector<geo::point<Coord>> points{pivot};
		for (std::size_t index = 0; index < 8; ++index) {
			auto offset = gf::grid_point<Coord>(random);
			if (step % 3 == 0) offset.y = offset.x; // same and opposite directions
			points.push_back(pivot + offset);
		}
		auto const expected = insertion_order(points, pivot);
		// The public API accepts vectors about the origin, not a pivot
		// argument. These small differences are all representable in Coord.
		std::vector<geo::point<Coord>> offsets;
		for (auto const value : points) offsets.push_back(value - pivot);
		auto const actual = geo::polar_angle_order(offsets);
		REQUIRE(actual == expected);
		check_angles(offsets);
	});
}

TEST_CASE("radial fuzz: closed arc overlap against endpoint stabbing", "[geometry][fuzz][radial]") {
	atl_test::fuzz::sequence([](auto &random, auto step) {
		std::vector<geo::arc> arcs;
		std::size_t const count = std::size_t(random() % 10);
		for (std::size_t index = 0; index < count; ++index) {
			// Binary grid radians, not multiples of rounded pi. Reduction cannot
			// collapse distinct endpoints or turn a tiny negative span into zero.
			double const from = double(gf::small(random, 32)) / 4;
			double const to = step % 4 == 0 ? from : double(gf::small(random, 32)) / 4;
			arcs.push_back({from, to});
			if (step % 4 == 1) arcs.push_back({to, to}); // closed endpoint ties
		}
		std::uint32_t expected = 0;
		for (auto const value : arcs) expected = (std::max)(expected, count_arcs(arcs, reduced(value.from)));
		auto const actual = geo::max_arc_overlap(arcs);
		REQUIRE(actual.count == expected);
		REQUIRE(actual.angle >= 0);
		REQUIRE(actual.angle < 2 * std::numbers::pi);
		REQUIRE(count_arcs(arcs, actual.angle) == expected);
		if (arcs.empty()) REQUIRE(actual.angle == 0.0);
		std::ranges::reverse(arcs);
		auto const reordered = geo::max_arc_overlap(arcs);
		REQUIRE(reordered.count == expected);
	});
}

TEMPLATE_TEST_CASE("radial fuzz: circle coverage by independent center enumeration", "[geometry][fuzz][radial]",
				   short, int, long, long long, float, double) {
	atl_test::fuzz::sequence([](auto &random, auto step) {
		using Coord = TestType;
		std::vector<geo::point<Coord>> points;
		std::size_t const count = 1 + std::size_t(random() % 7);
		for (std::size_t index = 0; index < count; ++index) {
			auto value = gf::grid_point<Coord>(random);
			if (step % 4 == 0) value.y = 0;
			if (step % 4 == 1 && !points.empty()) value = points.front();
			points.push_back(value);
		}
		double const radius = step % 5 == 0 ? 0 : double(1 + random() % 8) + 0.25;
		auto const actual = geo::max_points_in_circle(points, radius);
		if (radius == 0) {
			std::uint32_t expected = 0;
			for (auto const value : points) expected = (std::max)(expected, std::uint32_t(std::ranges::count(points, value)));
			REQUIRE(actual.count == expected);
			REQUIRE(std::uint32_t(std::ranges::count(points, geo::point<Coord>{Coord(actual.center.x), Coord(actual.center.y)})) == expected);
		} else {
			auto const expected = enumerate_centers(points, radius);
			// The sweep is explicitly best-effort at optimal boundaries. Bracket
			// its count by strict and inclusive candidate coverage rather than
			// requiring an undocumented exact answer at a rounding-sensitive tie.
			REQUIRE(actual.count >= expected.lower);
			REQUIRE(actual.count <= expected.upper);
			std::uint32_t covered = 0;
			for (auto const value : points) {
				auto const offset = gf::lift(geo::to_float64(value)) - gf::lift(actual.center);
				long double const square = gf::rounded(gf::norm(offset));
				long double const error = 128 * std::numeric_limits<double>::epsilon() * (1 + square + radius * radius);
				covered += std::uint32_t(square <= radius * radius + error);
			}
			REQUIRE(covered >= actual.count);
		}
	});
}

TEST_CASE("radial fuzz: exact separated clusters exercise large-span fallback and translations", "[geometry][fuzz][radial]") {
	atl_test::fuzz::sequence([](auto &random, auto step) {
		using Coord = std::int64_t;
		Coord const shift = step % 2 == 0 ? Coord(std::uint64_t(1) << 60) : 0;
		std::vector<geo::point<Coord>> points;
		std::uint32_t expected = 0;
		for (Coord cluster = 0; cluster < 3; ++cluster) {
			std::uint32_t const count = 1 + std::uint32_t(random() % 4);
			expected = (std::max)(expected, count);
			for (std::uint32_t index = 0; index < count; ++index)
				points.push_back({shift + cluster * Coord(std::uint64_t(1) << 40) + gf::small(random, 1), -shift + gf::small(random, 1)});
		}
		// A radius-4 disk covers one whole cluster; any two clusters are
		// separated by far more than its diameter. This count is unambiguous.
		auto const actual = geo::max_points_in_circle(points, 4);
		REQUIRE(actual.count == expected);
	});
}
