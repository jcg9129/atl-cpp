#include <atl/geometry/circle_core.hpp>

namespace {
	/** @brief Instantiate the shortest-edge regression with only the integral circle core. */
	auto core_shortest_edge_circumcircle() {
		constexpr atl::int32 n = (atl::int32(1) << 29) + 4;
		return atl::geometry::circumcircle(atl::geometry::point<atl::int32>{n, 0},
										   atl::geometry::point<atl::int32>{0, 1},
										   atl::geometry::point<atl::int32>{0, n + 1});
	}
}

#include <atl/geometry/angular_sort.hpp>
#include <atl/geometry/circle.hpp>
#include <atl/geometry/convex_hull.hpp>
#include <atl/geometry/line.hpp>
#include <atl/geometry/point.hpp>
#include <atl/geometry/polygon.hpp>
#include <atl/types/alias.hpp>
#include <atl/types/detail/int256.hpp>
#include <algorithm>
#include <array>
#include <catch2/catch.hpp>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <random>
#include <vector>
#include "../expect_abort.hpp"

using atl::float64;
using atl::geometry::circle;
using atl::geometry::circle_relation;
using atl::geometry::circumcircle;
using atl::geometry::containment;
using atl::geometry::contains;
using atl::geometry::diametral_circle;
using atl::geometry::fast;
using atl::geometry::intersection;
using atl::geometry::line;
using atl::geometry::minimum_enclosing_circle;
using atl::geometry::point;
using atl::geometry::relation;

namespace {
	using pt = point<std::int64_t>;
	using ci = circle<std::int64_t>;
	using ln = line<std::int64_t>;

	/** @brief Check coverage with explicit fused and unfused distance and gap evaluations. */
	void check_contraction_coverage(circle<double> const disk, point<double> const q) {
		REQUIRE(contains(disk, q) != containment::outside);
		double const dx = q.x - disk.center.x, dy = q.y - disk.center.y;
		// Volatile stores force each product to round before the unfused sums
		// and gaps, even when this test is compiled with -ffp-contract=fast.
		double const volatile dx2 = dx * dx, dy2 = dy * dy, radius2 = disk.radius * disk.radius;
		for (double const d2 : {dx2 + dy2, std::fma(dx, dx, dy2), std::fma(dy, dy, dx2)}) {
			REQUIRE(radius2 - d2 >= 0);
			REQUIRE(std::fma(disk.radius, disk.radius, -d2) >= 0);
		}
		double const target = atl::geometry::squared_distance(disk.center, q) * (1 + 0x1p-50);
		REQUIRE(std::fma(disk.radius, disk.radius, -target) >= 0);
	}

	/**
	 * @brief Check a rounded center against exact rational numerators on a binary grid.
	 * @param grid Integer coordinates representing input coordinates divided by 2^exponent.
	 * @param exponent Binary grid exponent; all oracle products fit signed int256.
	 */
	void check_rational_center(circle<double> const got, std::array<pt, 3> const &grid, int const exponent) {
		using W = atl::int128;
		using Wide = atl::detail::int256;
		W const ux = W(grid[1].x) - grid[0].x, uy = W(grid[1].y) - grid[0].y;
		W const vx = W(grid[2].x) - grid[0].x, vy = W(grid[2].y) - grid[0].y;
		W const u2 = ux * ux + uy * uy, v2 = vx * vx + vy * vy;
		W const den = 2 * (ux * vy - uy * vx);
		REQUIRE(den != 0);
		Wide const nx = Wide::product(grid[0].x, den) + Wide::product(vy, u2) - Wide::product(uy, v2);
		Wide const ny = Wide::product(grid[0].y, den) + Wide::product(ux, v2) - Wide::product(vx, u2);
		REQUIRE(std::isfinite(got.center.x));
		REQUIRE(std::isfinite(got.center.y));
		REQUIRE(std::isfinite(got.radius));
		double magnitude = 0;
		for (auto const q : grid)
			magnitude = (std::max)({magnitude, std::abs(std::ldexp(double(q.x), exponent)), std::abs(std::ldexp(double(q.y), exponent))});
		double const tolerance = 8 * std::numeric_limits<double>::epsilon() * (got.radius + magnitude);
		// Truncating the binary64 center to the oracle grid introduces less
		// than one grid unit. Everything after that conversion is exact:
		// |rounded_center * den - numerator| <= tolerance * |den|.
		W const units = W(std::ceil(std::ldexp(tolerance, -exponent))) + 1;
		Wide const bound = Wide::product(units, den < 0 ? -den : den);
		auto const check = [&](double const coordinate, Wide const numerator) {
			W const scaled = W(std::ldexp(coordinate, -exponent));
			Wide const residual = Wide::product(scaled, den) - numerator;
			Wide const absolute = residual.sign() < 0 ? -residual : residual;
			REQUIRE((absolute - bound).sign() <= 0);
		};
		check(got.center.x, nx);
		check(got.center.y, ny);
	}

	/** @brief Exercise every support order against an exact rational center. */
	template<atl::geometry::coordinate T>
	void check_circumcircle_permutations(std::array<point<T>, 3> const &points,
										 std::array<pt, 3> const &grid, int const exponent) {
		std::array order{0, 1, 2};
		do {
			auto const got = atl::geometry::circumcircle(points[order[0]], points[order[1]], points[order[2]]);
			check_rational_center(got, grid, exponent);
			double radius = 0;
			for (auto const q : points) {
				radius = (std::max)(radius, atl::geometry::distance(got.center, atl::geometry::to_float64(q)));
				REQUIRE(atl::geometry::contains(got, atl::geometry::to_float64(q)) != containment::outside);
			}
			REQUIRE(got.radius >= radius);
			REQUIRE(got.radius - radius <= 8 * std::numeric_limits<double>::epsilon() * got.radius);
		} while (std::next_permutation(order.begin(), order.end()));
	}

	/**
	 * @brief Independent area oracle: integrate polygon vertical slices clipped to the disk.
	 * Gauss quadrature uses x=cx+r*sin(t) to smooth the disk's endpoint square roots;
	 * splitting at polygon vertex abscissae handles concave polygons and vertical sides.
	 */
	long double integrated_disk_polygon(circle<atl::int64> const disk, std::vector<pt> const &poly) {
		long double const radius = static_cast<long double>(disk.radius);
		auto const slice = [&](long double const angle) {
			long double const x = static_cast<long double>(disk.center.x) + radius * std::sin(angle);
			long double const half = radius * std::cos(angle);
			std::vector<long double> crossings;
			for (std::size_t i = 0; i < poly.size(); ++i) {
				auto const a = poly[i], b = poly[(i + 1) % poly.size()];
				long double const ax = static_cast<long double>(a.x), ay = static_cast<long double>(a.y);
				long double const bx = static_cast<long double>(b.x), by = static_cast<long double>(b.y);
				if ((ax < x && x < bx) || (bx < x && x < ax))
					crossings.push_back(ay + (x - ax) * (by - ay) / (bx - ax));
			}
			std::ranges::sort(crossings);
			long double height = 0;
			for (std::size_t i = 0; i + 1 < crossings.size(); i += 2) {
				long double const lo = (std::max)(crossings[i], static_cast<long double>(disk.center.y) - half);
				long double const hi = (std::min)(crossings[i + 1], static_cast<long double>(disk.center.y) + half);
				height += (std::max)(0.0L, hi - lo);
			}
			return height * half;
		};
		auto const quadrature = [&](long double const lo, long double const hi) {
			constexpr std::array nodes{0.18343464249564980494L, 0.52553240991632898582L, 0.79666647741362673959L, 0.96028985649753623168L};
			constexpr std::array weights{0.36268378337836198297L, 0.31370664587788728734L, 0.22238103445337447054L, 0.10122853629037625915L};
			long double const mid = (lo + hi) / 2, half = (hi - lo) / 2;
			long double sum = 0;
			for (std::size_t i = 0; i < nodes.size(); ++i)
				sum += weights[i] * (slice(mid - half * nodes[i]) + slice(mid + half * nodes[i]));
			return sum * half;
		};
		auto const integrate = [&](auto const &self, long double const lo, long double const hi,
								   long double const whole, long double const tolerance, int const depth) -> long double {
			long double const mid = (lo + hi) / 2;
			long double const left = quadrature(lo, mid), right = quadrature(mid, hi);
			if (depth == 0 || std::abs(left + right - whole) < tolerance) return left + right;
			return self(self, lo, mid, left, tolerance / 2, depth - 1) + self(self, mid, hi, right, tolerance / 2, depth - 1);
		};
		std::vector<long double> cuts{-std::numbers::pi_v<long double> / 2, std::numbers::pi_v<long double> / 2};
		for (auto const q : poly) {
			long double const relative = (static_cast<long double>(q.x) - static_cast<long double>(disk.center.x)) / radius;
			if (-1 < relative && relative < 1) cuts.push_back(std::asin(relative));
		}
		// Independently solve the small-coordinate quadratics in long double to
		// split every change between polygon and circle slice boundaries.
		for (std::size_t i = 0; i < poly.size(); ++i) {
			auto const a = poly[i], b = poly[(i + 1) % poly.size()];
			long double const ax = static_cast<long double>(a.x - disk.center.x), ay = static_cast<long double>(a.y - disk.center.y);
			long double const dx = static_cast<long double>(b.x - a.x), dy = static_cast<long double>(b.y - a.y);
			long double const qa = dx * dx + dy * dy, qb = ax * dx + ay * dy, qc = ax * ax + ay * ay - radius * radius;
			long double const discriminant = qb * qb - qa * qc;
			if (qa == 0 || discriminant <= 0) continue;
			for (long double const t : {(-qb - std::sqrt(discriminant)) / qa, (-qb + std::sqrt(discriminant)) / qa}) {
				long double const x = (ax + t * dx) / radius;
				if (0 < t && t < 1 && -1 < x && x < 1) cuts.push_back(std::asin(x));
			}
		}

		std::ranges::sort(cuts);
		cuts.erase(std::ranges::unique(cuts).begin(), cuts.end());
		long double sum = 0;
		for (std::size_t i = 1; i < cuts.size(); ++i)
			sum += integrate(integrate, cuts[i - 1], cuts[i], quadrature(cuts[i - 1], cuts[i]), 1e-11L, 20);
		return sum;
	}

}

TEST_CASE("circle contains: exhaustive small grid, every type and policy", "[geometry]") {
	std::int64_t mismatches = 0;
	for (int cx = -3; cx <= 3; ++cx)
		for (int cy = -3; cy <= 3; ++cy)
			for (int r = 0; r <= 5; ++r)
				for (int qx = -6; qx <= 6; ++qx)
					for (int qy = -6; qy <= 6; ++qy) {
						std::int64_t const gap = std::int64_t(r) * r
											   - (std::int64_t(qx - cx) * (qx - cx)
												  + std::int64_t(qy - cy) * (qy - cy));
						auto const expected = containment(int(gap > 0) - int(gap < 0));
						auto const check = [&]<atl::geometry::coordinate T>(T /*tag*/) {
							circle<T> const c{{T(cx), T(cy)}, T(r)};
							point<T> const q{T(qx), T(qy)};
							if (contains(c, q) != expected) ++mismatches;
							if (contains(c, q, fast{}) != expected) ++mismatches;
						};
						check(std::int32_t{});
						check(std::int64_t{});
						check(double{});
					}
	REQUIRE(mismatches == 0);
}

TEST_CASE("circle relation: exhaustive small configurations, all six classes", "[geometry]") {
	std::array<std::int64_t, 6> seen{};
	std::int64_t mismatches = 0;
	for (int ax = -2; ax <= 2; ++ax)
		for (int ay = -2; ay <= 2; ++ay)
			for (int ra = 0; ra <= 4; ++ra)
				for (int bx = -2; bx <= 6; ++bx)
					for (int rb = 0; rb <= 4; ++rb) {
						ci const a{{ax, ay}, ra}, b{{bx, 0}, rb};
						// independent plain-integer brute
						std::int64_t const d2 = std::int64_t(bx - ax) * (bx - ax)
											  + std::int64_t(ay) * ay;
						std::int64_t const sum2 = std::int64_t(ra + rb) * (ra + rb);
						std::int64_t const dif2 = std::int64_t(ra - rb) * (ra - rb);
						circle_relation expected;
						if (d2 == 0 && ra == rb)
							expected = circle_relation::coincident;
						else if (d2 > sum2)
							expected = circle_relation::disjoint;
						else if (d2 == sum2)
							expected = circle_relation::externally_tangent;
						else if (d2 < dif2)
							expected = circle_relation::nested;
						else if (d2 == dif2)
							expected = circle_relation::internally_tangent;
						else
							expected = circle_relation::overlapping;
						if (relation(a, b) != expected) ++mismatches;
						if (relation(b, a) != expected) ++mismatches; // symmetric
						circle<double> const ad{{double(ax), double(ay)}, double(ra)};
						circle<double> const bd{{double(bx), 0.0}, double(rb)};
						if (relation(ad, bd) != expected) ++mismatches;
						++seen[std::size_t(expected)];
					}
	REQUIRE(mismatches == 0);
	for (auto const count : seen) REQUIRE(count > 0); // every class exercised
}

TEST_CASE("circumcircle: matches the exact rational center", "[geometry]") {
	auto seed = GENERATE(take(15, random(std::uint64_t(0), std::numeric_limits<std::uint64_t>::max())));
	std::mt19937_64 rng(seed);
	auto const coord = [&] { return std::int64_t(rng() % 2001) - 1000; };
	for (int iteration = 0; iteration < 300; ++iteration) {
		pt const a{coord(), coord()}, b{coord(), coord()}, c{coord(), coord()};
		if (atl::geometry::orientation(a, b, c) == 0) continue;
		auto const got = circumcircle(a, b, c);
		// exact rational: center = a + (num_x, num_y) / den in int128
		atl::int128 const bx = b.x - a.x, by = b.y - a.y, cx = c.x - a.x, cy = c.y - a.y;
		atl::int128 const b2 = bx * bx + by * by, c2 = cx * cx + cy * cy;
		atl::int128 const den = 2 * (bx * cy - by * cx);
		double const ex = double(a.x) + double(cy * b2 - by * c2) / double(den);
		double const ey = double(a.y) + double(bx * c2 - cx * b2) / double(den);
		REQUIRE(std::abs(got.center.x - ex) <= 1e-9 * std::max(1.0, std::abs(ex)));
		REQUIRE(std::abs(got.center.y - ey) <= 1e-9 * std::max(1.0, std::abs(ey)));
		// equidistant from all three, radius matches
		for (auto const v : {a, b, c}) {
			double const d = std::hypot(got.center.x - double(v.x), got.center.y - double(v.y));
			REQUIRE(std::abs(d - got.radius) <= 1e-9 * std::max(1.0, got.radius));
		}
	}
	auto const diameter = diametral_circle(pt{0, 0}, pt{6, 8});
	REQUIRE(atl::geometry::approx{1e-12}.equal(diameter.center, point{3.0, 4.0}));
	REQUIRE(std::abs(diameter.radius - 5.0) < 1e-12);
}

TEST_CASE("circle constructions: returned circles contain their converted supports", "[geometry]") {
	std::array const supports{point{-1, -8}, point{1, 8}, point{8, -1}};
	double const rounded = 0x1.01fe03f61bad0p+3;
	circle<double> const too_small{{0, 0}, rounded};
	for (auto const q : supports)
		REQUIRE(contains(too_small, atl::geometry::to_float64(q)) == containment::outside);
	double const covering = std::nextafter(rounded, std::numeric_limits<double>::infinity());
	for (auto const got : {diametral_circle(supports[0], supports[1]),
						   circumcircle(supports[0], supports[1], supports[2]),
						   circumcircle(atl::geometry::to_float64(supports[0]), atl::geometry::to_float64(supports[1]), atl::geometry::to_float64(supports[2])),
						   minimum_enclosing_circle(supports)}) {
		REQUIRE(got.center == point{0.0, 0.0});
		REQUIRE(got.radius >= covering);
		REQUIRE(got.radius - covering <= 8 * std::numeric_limits<double>::epsilon() * covering);
		for (auto const q : supports)
			check_contraction_coverage(got, atl::geometry::to_float64(q));
	}
	std::array const diameter{supports[0], supports[1]};
	auto const got = minimum_enclosing_circle(diameter);
	REQUIRE(got.radius >= covering);
	REQUIRE(got.radius - covering <= 8 * std::numeric_limits<double>::epsilon() * covering);
}

TEST_CASE("circumcircle: certify the rounded determinant before division", "[geometry]") {
	constexpr std::int64_t n = std::int64_t(1) << 53;
	std::array const supports{pt{0, 0}, pt{n, n}, pt{2 * n, 2 * n + 1}};
	REQUIRE(atl::geometry::orientation(supports[0], supports[1], supports[2]) != 0);
	std::array order{0, 1, 2};
	do {
		REQUIRE(std::feclearexcept(FE_ALL_EXCEPT) == 0);
		auto const got = circumcircle(supports[order[0]], supports[order[1]], supports[order[2]]);
		int const exceptions = std::fetestexcept(FE_DIVBYZERO | FE_INVALID);
		REQUIRE(exceptions == 0);
		check_rational_center(got, supports, 0);
		// Exact center: (-2N^2-N-1/2, 2N^2+2N+1/2). Form its doubled
		// coordinates as integers so the oracle does not lose the small terms.
		using W = atl::int128;
		point<double> const expected{double(-4 * W(n) * n - 2 * W(n) - 1) / 2,
									 double(4 * W(n) * n + 4 * W(n) + 1) / 2};
		REQUIRE(std::abs(got.center.x - expected.x) <= 2 * std::numeric_limits<double>::epsilon() * std::abs(expected.x));
		REQUIRE(std::abs(got.center.y - expected.y) <= 2 * std::numeric_limits<double>::epsilon() * std::abs(expected.y));
	} while (std::next_permutation(order.begin(), order.end()));
}

TEST_CASE("circle coverage: fused radius gap on an integral diameter", "[geometry]") {
	std::array const supports{point{-5, -4}, point{5, 4}, point{4, -5}};
	double const rounded = std::sqrt(41.0);
	double const volatile rounded_square = rounded * rounded;
	REQUIRE(rounded_square == 41);
	REQUIRE(std::fma(rounded, rounded, -41.0) < 0);
	std::array const diameter{supports[0], supports[1]};
	for (auto const got : {diametral_circle(supports[0], supports[1]),
						   circumcircle(supports[0], supports[1], supports[2]),
						   circumcircle(atl::geometry::to_float64(supports[0]), atl::geometry::to_float64(supports[1]), atl::geometry::to_float64(supports[2])),
						   minimum_enclosing_circle(diameter), minimum_enclosing_circle(supports)}) {
		REQUIRE(got.center == point{0.0, 0.0});
		for (auto const q : supports)
			check_contraction_coverage(got, atl::geometry::to_float64(q));
	}
}

TEST_CASE("circle coverage: fused squared distances at a floating diameter", "[geometry]") {
	constexpr double r = 0x1.f10fe50b256b2p0;
	std::array const diameter{point{-r, 0.0}, point{r, 0.0}};
	std::array const queries{point{1.6, 1.1}, point{1.1, 1.6}};
	for (auto const q : queries) {
		double const volatile x2 = q.x * q.x, y2 = q.y * q.y;
		double const unfused = x2 + y2;
		double const fused = q.x > q.y ? std::fma(q.y, q.y, x2) : std::fma(q.x, q.x, y2);
		REQUIRE(fused == std::nextafter(unfused, std::numeric_limits<double>::infinity()));
	}
	std::array const points{diameter[0], diameter[1], queries[0], queries[1]};
	for (auto const got : {diametral_circle(diameter[0], diameter[1]),
						   minimum_enclosing_circle(diameter), minimum_enclosing_circle(points)}) {
		for (auto const q : points)
			check_contraction_coverage(got, q);
	}
}

TEST_CASE("circumcircle: exact shortest edge despite equal rounded squared lengths", "[geometry]") {
	constexpr std::int32_t n = (std::int32_t(1) << 29) + 4;
	point<double> const expected{double(n) / 2 + 0.5, double(n) / 2 + 1};
	REQUIRE(core_shortest_edge_circumcircle().center == expected);
	// The floating kernel must also distinguish N^2 from N^2 + 1.
	REQUIRE(circumcircle(point{double(n), 0.0}, point{0.0, 1.0}, point{0.0, double(n) + 1}).center == expected);
}

TEST_CASE("circumcircle filters: certified decisions and exact fallback", "[geometry]") {
	auto const circumcircle_fast_offset = [](auto const a, auto const b, auto const c, point<double> &offset) {
		return atl::geometry::detail::circumcircle_rounded_triangle{a, b, c}.fast_offset(atl::geometry::to_float64(a), offset);
	};
	auto const circumcircle_shortest_filter = [](auto const a, auto const b, auto const c) {
		return atl::geometry::detail::circumcircle_rounded_triangle{a, b, c}.shortest_filter();
	};
	REQUIRE(circumcircle_shortest_filter(pt{0, 0}, pt{10, 0}, pt{10, 1}) == 1);
	REQUIRE(circumcircle_shortest_filter(point{0.0, 0.0}, point{1.0, 0.0}, point{0.0, 2.0}) == 0);
	constexpr std::int64_t n = (std::int64_t(1) << 29) + 4;
	REQUIRE(circumcircle_shortest_filter(pt{n, 0}, pt{0, 1}, pt{0, n + 1}) == -1);
	REQUIRE(circumcircle_shortest_filter(point{double(n), 0.0}, point{0.0, 1.0}, point{0.0, double(n + 1)}) == -1);
	point<double> offset;
	REQUIRE(circumcircle_fast_offset(pt{1000, 1000}, pt{1006, 1000}, pt{1000, 1008}, offset));
	REQUIRE(offset == point{3.0, 4.0});
	REQUIRE(circumcircle_fast_offset(point{1000.0, 1000.0}, point{1006.0, 1000.0}, point{1000.0, 1008.0}, offset));
	REQUIRE(offset == point{3.0, 4.0});
	// This origin is too small for the semi-static test; the residual bound accepts.
	REQUIRE(circumcircle_fast_offset(point{1.0, 1.0}, point{7.0, 1.0}, point{1.0, 9.0}, offset));
	REQUIRE(offset == point{3.0, 4.0});
	for (int const exponent : {-330, -300, -100, 100, 300}) {
		double const scale = std::ldexp(1.0, exponent);
		std::array const supports{point{1000 * scale, 1000 * scale}, point{1006 * scale, 1000 * scale}, point{1000 * scale, 1008 * scale}};
		// At -330 the residual certificate underflows and must defer, although
		// all products required by the exact expansion construction are normal.
		REQUIRE(circumcircle_fast_offset(supports[0], supports[1], supports[2], offset) == (exponent != -330));
		auto const got = circumcircle(supports[0], supports[1], supports[2]);
		REQUIRE(got.center == point{1003 * scale, 1004 * scale});
		for (auto const q : supports) REQUIRE(contains(got, q) != containment::outside);
	}
	// The exact determinant is -1 while its rounded products nearly cancel.
	std::array const thin{pt{0, 0}, pt{n, n - 1}, pt{n - 1, n - 2}};
	std::array order{0, 1, 2};
	do {
		auto a = thin[order[0]], b = thin[order[1]], c = thin[order[2]];
		if (atl::geometry::detail::circumcenter_construction<std::int64_t>::opposite_edge_shortest(a, b, c))
			std::swap(a, b);
		REQUIRE_FALSE(circumcircle_fast_offset(a, b, c, offset));
		REQUIRE_FALSE(circumcircle_fast_offset(atl::geometry::to_float64(a), atl::geometry::to_float64(b), atl::geometry::to_float64(c), offset));
		// The integral exact path retains all its stored fields, including radius padding.
		auto const exact_offset = atl::geometry::detail::circumcenter_construction<std::int64_t>::offset(a, b, c);
		circle<double> expected{{double(a.x) + exact_offset.x, double(a.y) + exact_offset.y}, std::hypot(exact_offset.x, exact_offset.y)};
		for (auto const q : {a, b, c})
			atl::geometry::detail::circle_cover_support(expected, atl::geometry::to_float64(q));
		REQUIRE(circumcircle(thin[order[0]], thin[order[1]], thin[order[2]]) == expected);
	} while (std::next_permutation(order.begin(), order.end()));
}

TEST_CASE("enclosing-circle filter: clear decisions and ulp-wide uncertain bands", "[geometry]") {
	using atl::geometry::detail::enclosing_circle_filter;
	std::array const support{point{-5.0, 0.0}, point{0.0, 5.0}, point{5.0, 0.0}};
	for (auto const disk : {diametral_circle(support[0], support[2]), circumcircle(support[0], support[1], support[2])}) {
		enclosing_circle_filter const filter{disk.center, support[0], 5};
		REQUIRE(filter.classify(point{0.0, 0.0}) == 1);
		REQUIRE(filter.classify(point{10.0, 0.0}) == -1);
		for (double const y : {std::nextafter(-5.0, -6.0), -5.0, std::nextafter(-5.0, 0.0)}) {
			point const q{0.0, y};
			REQUIRE(filter.classify(q) == 0);
			int const exact_sign = atl::geometry::detail::adaptive_incircle(support[0], support[1], support[2], q)
								 * atl::geometry::orientation(support[0], support[1], support[2]);
			REQUIRE((exact_sign >= 0) == (y >= -5));
			// An acute triple keeps three boundary supports; no pair is a diameter.
			std::array const quadruple{point{5.0, 0.0}, point{-3.0, 4.0}, point{-3.0, -4.0}, q};
			auto const got = minimum_enclosing_circle(quadruple);
			for (auto const p : quadruple) REQUIRE(contains(got, p) != containment::outside);
		}
		for (int x = -12; x <= 12; ++x)
			for (int y = -12; y <= 12; ++y) {
				point const q{double(x), double(y)};
				int const decision = filter.classify(q);
				if (decision != 0) REQUIRE((decision > 0) == (x * x + y * y < 25));
			}
	}
}

TEST_CASE("enclosing-circle filter: point disks defer identity to the exact predicate", "[geometry]") {
	point const support{1000.0, -1000.0};
	atl::geometry::detail::enclosing_circle_filter const filter{support};
	REQUIRE(filter.classify(support) == 0);
	REQUIRE(filter.classify(point{std::nextafter(support.x, 2000.0), support.y}) == -1);
	std::vector const repeated(100, support);
	REQUIRE(minimum_enclosing_circle(repeated) == circle<double>{support, 0});
}

TEST_CASE("enclosing-circle filter: decisions match exact support predicates across scales", "[geometry]") {
	std::mt19937_64 rng(0xc1cc1ef17eULL);
	for (int const exponent : {-100, 0, 40}) {
		double const scale = std::ldexp(1.0, exponent);
		for (double const origin : {0.0, 0x1p40 * scale}) {
			auto const sample = [&] {
				return point{origin + double(int(rng() % 2001) - 1000) * scale,
							 origin + double(int(rng() % 2001) - 1000) * scale};
			};
			for (int iteration = 0; iteration < 100; ++iteration) {
				auto const a = sample(), b = sample(), c = sample();
				int const direction = atl::geometry::orientation(a, b, c);
				if (direction == 0) continue;
				double const magnitude = (std::max)({std::abs(a.x), std::abs(a.y), std::abs(b.x), std::abs(b.y), std::abs(c.x), std::abs(c.y)});
				atl::geometry::detail::enclosing_circle_filter const two{diametral_circle(a, b).center, a, magnitude};
				atl::geometry::detail::enclosing_circle_filter const three{circumcircle(a, b, c).center, a, magnitude};
				for (int query = 0; query < 20; ++query) {
					auto const q = sample();
					int const two_sign = two.classify(q), three_sign = three.classify(q);
					if (two_sign != 0)
						REQUIRE((two_sign > 0) == (atl::geometry::detail::dot_sign(q, a, q, b) <= 0));
					if (three_sign != 0)
						REQUIRE((three_sign > 0) == (direction * atl::geometry::detail::adaptive_incircle(a, b, c, q) >= 0));
				}
			}
		}
	}
}

TEST_CASE("circumcircle: geometric radius survives coincident converted int64 supports", "[geometry]") {
	constexpr std::int64_t origin = std::int64_t(1) << 60;
	std::array const supports{pt{origin - 3, origin - 4}, pt{origin + 3, origin - 4}, pt{origin - 3, origin + 4}};
	point<double> const center{double(origin), double(origin)};
	for (auto const q : supports)
		REQUIRE(atl::geometry::to_float64(q) == center);
	std::array order{0, 1, 2};
	do {
		auto const got = circumcircle(supports[order[0]], supports[order[1]], supports[order[2]]);
		REQUIRE(got.center == center);
		REQUIRE(got.radius == 5);
		for (auto const q : supports)
			REQUIRE(contains(got, atl::geometry::to_float64(q)) != containment::outside);
	} while (std::next_permutation(order.begin(), order.end()));
}

TEST_CASE("circumcircle and enclosing circle: cancellation regressions in every order", "[geometry]") {
	constexpr double h = 13.0 / 8, u = 0x1p-52;
	for (double const origin : {0.0, 5.0}) {
		std::array const points{point{origin, origin}, point{h + u, h}, point{h, h + u}};
		std::array<pt, 3> grid{};
		for (std::size_t i = 0; i < points.size(); ++i)
			grid[i] = {std::int64_t(std::ldexp(points[i].x, 52)), std::int64_t(std::ldexp(points[i].y, 52))};
		check_circumcircle_permutations(points, grid, -52);
		// The exact symmetric center differs from (origin+h)/2 by less
		// than u, far below the required relative radius tolerance.
		double const expected = std::abs(origin - h) / std::sqrt(2.0);
		std::array order{0, 1, 2};
		do {
			std::array const permuted{points[order[0]], points[order[1]], points[order[2]]};
			for (auto const got : {atl::geometry::circumcircle(permuted[0], permuted[1], permuted[2]), atl::geometry::minimum_enclosing_circle(permuted)}) {
				check_rational_center(got, grid, -52);
				REQUIRE(std::abs(got.radius - expected) <= 1e-12 * expected);
			}
		} while (std::next_permutation(order.begin(), order.end()));
	}
}

TEST_CASE("circumcircle: near-collinear binary grids against exact int256 rationals", "[geometry]") {
	std::mt19937_64 rng(0xc1cc1e2026ULL);
	for (int const magnitude : {0, 20, 40}) {
		int const exponent = magnitude - 52;
		for (int iteration = 0; iteration < 300; ++iteration) {
			auto const coordinate = [&] { return (std::int64_t(rng() % 33) - 16) * (std::int64_t(1) << 48); };
			pt a{coordinate(), coordinate()}, b{coordinate(), coordinate()};
			pt c{(a.x + b.x) / 2, (a.y + b.y) / 2};
			if (iteration % 2 == 0) {
				// Opposite large endpoints and a tiny shortest edge exercise
				// subtraction tails even after choosing a nearby origin.
				a = {-2 * (std::int64_t(1) << 52) + std::abs(a.x), -2 * (std::int64_t(1) << 52) + std::abs(a.y)};
				b = {2 * (std::int64_t(1) << 52) - std::abs(b.x) - 8, 2 * (std::int64_t(1) << 52) - std::abs(b.y) - 8};
				c = b;
			}
			std::int64_t const perturbation = std::int64_t(rng() % 4) + 1;
			if ((rng() & 1) != 0)
				c.x += perturbation;
			else
				c.y -= perturbation;
			std::array const grid{a, b, c};
			// Exact determinant in int128; skip duplicate/collinear samples.
			atl::int128 const ux = atl::int128(b.x) - a.x, uy = atl::int128(b.y) - a.y;
			atl::int128 const vx = atl::int128(c.x) - a.x, vy = atl::int128(c.y) - a.y;
			if (ux * vy == uy * vx) continue;
			std::array<point<double>, 3> points{};
			for (std::size_t i = 0; i < points.size(); ++i)
				points[i] = {std::ldexp(double(grid[i].x), exponent), std::ldexp(double(grid[i].y), exponent)};
			check_circumcircle_permutations(points, grid, exponent);
		}
	}
}

TEST_CASE("circumcircle: integral near-collinear triangles through 2^30", "[geometry]") {
	std::mt19937_64 rng(0xacc012345ULL);
	for (int iteration = 0; iteration < 300; ++iteration) {
		std::int64_t const n = (std::int64_t(1) << 29) + std::int64_t(rng() % (std::uint64_t(1) << 29));
		// Determinant -1 despite products approaching 2^60.
		std::array const thin{pt{0, 0}, pt{n, n - 1}, pt{n - 1, n - 2}};
		check_circumcircle_permutations(thin, thin, 0);
		auto const coordinate = [&] { return 2 * (std::int64_t(rng() % (std::uint64_t(1) << 30)) - (std::int64_t(1) << 29)); };
		pt const a{coordinate(), coordinate()}, b{coordinate(), coordinate()};
		pt const c{(a.x + b.x) / 2 + 1, (a.y + b.y) / 2};
		if (atl::geometry::orientation(a, b, c) == 0) continue;
		std::array const grid{a, b, c};
		check_circumcircle_permutations(grid, grid, 0);
		std::array<point<std::int32_t>, 3> narrow{};
		for (std::size_t i = 0; i < narrow.size(); ++i)
			narrow[i] = {std::int32_t(grid[i].x), std::int32_t(grid[i].y)};
		check_circumcircle_permutations(narrow, grid, 0);
	}
	// Widened differences beyond 53 bits need their conversion tails too:
	// the two long components round to the same double, but det is -1.
	std::int64_t const large = std::int64_t(1) << 60;
	std::array const distant{pt{0, 0}, pt{large, large - 1}, pt{large - 1, large - 2}};
	check_circumcircle_permutations(distant, distant, 0);
}

TEST_CASE("circumcircle: exact rational centers at the integral coordinate bounds", "[geometry]") {
	std::int64_t const bound = std::int64_t(1) << 62;
	for (std::int64_t const delta : {1, 2, 127, 1025}) {
		std::int64_t const n = bound - delta;
		std::array const thin{pt{0, 0}, pt{n, n - 1}, pt{n - 1, n - 2}};
		check_circumcircle_permutations(thin, thin, 0);
		// Opposite corners exercise differences almost 2^63 and squared
		// lengths almost 2^127, with determinant still exactly -1.
		std::array const spanning{pt{-n, -n}, pt{n - 1, n - 2}, pt{n - 2, n - 3}};
		check_circumcircle_permutations(spanning, spanning, 0);
		// A nearby third support gives large, non-unit exact denominators.
		std::array const perturbed{pt{-n, -n + 11}, pt{n - 17, n - 29}, pt{n - 18, n - 29}};
		check_circumcircle_permutations(perturbed, perturbed, 0);
	}
	std::int64_t const lo = (std::numeric_limits<std::int32_t>::min)();
	std::int64_t const hi = (std::numeric_limits<std::int32_t>::max)();
	std::array const grid{pt{lo, lo}, pt{hi, hi - 1}, pt{hi - 1, hi - 2}};
	std::array<point<std::int32_t>, 3> narrow{};
	for (std::size_t i = 0; i < narrow.size(); ++i)
		narrow[i] = {std::int32_t(grid[i].x), std::int32_t(grid[i].y)};
	check_circumcircle_permutations(narrow, grid, 0);
}

TEST_CASE("circumcircle: coordinate and noncollinearity preconditions are asserted", "[geometry]") {
	std::int64_t const bound = std::int64_t(1) << 62;
	for (auto const outside : {pt{bound, 0}, pt{-bound, 0}, pt{0, bound}, pt{0, -bound}})
		REQUIRE(atl_test::aborts([&] { (void)atl::geometry::circumcircle(pt{1, 0}, pt{0, 1}, outside); }));
	REQUIRE(atl_test::aborts([] { (void)atl::geometry::circumcircle(pt{0, 0}, pt{1, 1}, pt{2, 2}); }));
}

TEST_CASE("circumcircle: int256 rounding keeps guard and sticky bits across limbs", "[geometry]") {
	using W = atl::int128;
	using Wide = atl::detail::int256;
	auto const round = [](Wide const value) { return atl::geometry::detail::circumcircle_round_int256(value); };
	REQUIRE(round(Wide{}) == 0);
	REQUIRE(round(Wide::product(-17, 1)) == -17);
	for (int exponent = 54; exponent <= 254; ++exponent) {
		Wide power{};
		power.limb[std::size_t(exponent / 64)] = std::uint64_t(1) << (exponent % 64);
		int const half_exponent = exponent - 53;
		Wide half{};
		half.limb[std::size_t(half_exponent / 64)] = std::uint64_t(1) << (half_exponent % 64);
		Wide const one = Wide::product(W(1), W(1));
		double const base = std::ldexp(1.0, exponent);
		double const ulp = std::ldexp(1.0, exponent - 52);
		for (int const sign : {-1, 1}) {
			auto const check = [&](Wide const value, double const expected) {
				REQUIRE(round(sign < 0 ? -value : value) == double(sign) * expected);
			};
			check(power + half - one, base);
			check(power + half, base);						   // even tie
			check(power + half + one, base + ulp);			   // sticky, including low limbs
			check(power + half + half + half, base + 2 * ulp); // odd tie
			check(power - one, base);						   // significand carry
		}
	}
	Wide lowest{};
	lowest.limb[3] = std::uint64_t(1) << 63;
	REQUIRE(round(lowest) == -std::ldexp(1.0, 255));
}

TEST_CASE("circle-line intersection: exact counts on small inputs, residuals", "[geometry]") {
	ci const c{{0, 0}, 5};
	auto const chord = intersection(c, ln{{3, -9}, {3, 4}});
	REQUIRE(chord.size() == 2);
	REQUIRE(atl::geometry::approx{1e-12}.equal(chord[0], point{3.0, -4.0}));
	REQUIRE(atl::geometry::approx{1e-12}.equal(chord[1], point{3.0, 4.0}));
	auto const tangent = intersection(c, ln{{5, -1}, {5, 1}});
	REQUIRE(tangent.size() == 1);
	REQUIRE(atl::geometry::approx{1e-12}.equal(tangent[0], point<double>{5.0, 0.0}));
	REQUIRE(intersection(c, ln{{6, -1}, {6, 1}}).empty());
	REQUIRE(intersection(ci{{2, 2}, 0}, ln{{0, 0}, {1, 1}}).size() == 1); // point circle on line

	auto seed = GENERATE(take(15, random(std::uint64_t(0), std::numeric_limits<std::uint64_t>::max())));
	std::mt19937_64 rng(seed);
	auto const coord = [&] { return std::int64_t(rng() % 41) - 20; };
	for (int iteration = 0; iteration < 500; ++iteration) {
		ci const cc{{coord(), coord()}, std::int64_t(rng() % 15)};
		ln const l{{coord(), coord()}, {coord(), coord()}};
		if (l.a == l.b) continue;
		// exact expected count: cross^2 vs r^2 * |direction|^2 in int128
		atl::int128 const doubled = cross(l.a, l.b, cc.center);
		atl::int128 const len2 = squared_distance(l.a, l.b);
		atl::int128 const lhs = doubled * doubled;
		atl::int128 const rhs = atl::int128(cc.radius) * cc.radius * len2;
		std::size_t const expected = lhs > rhs ? 0 : lhs == rhs ? 1
																: 2;
		auto const got = intersection(cc, l);
		REQUIRE(got.size() == expected);
		for (auto const q : got) {
			double const from_center =
				std::hypot(q.x - double(cc.center.x), q.y - double(cc.center.y));
			REQUIRE(std::abs(from_center - double(cc.radius)) <= 1e-9 * 40);
			double const off_line = cross(point<double>{double(l.a.x), double(l.a.y)},
										  point<double>{double(l.b.x), double(l.b.y)},
										  q);
			REQUIRE(std::abs(off_line) <= 1e-9 * 1e4);
		}
	}
}

TEST_CASE("circle-circle intersection: count matches relation, residuals", "[geometry]") {
	ci const a{{0, 0}, 5};
	auto const two = intersection(a, ci{{6, 0}, 5});
	REQUIRE(two.size() == 2);
	REQUIRE(atl::geometry::approx{1e-12}.equal(two[0], point{3.0, 4.0}));
	REQUIRE(atl::geometry::approx{1e-12}.equal(two[1], point{3.0, -4.0}));

	auto seed = GENERATE(take(15, random(std::uint64_t(0), std::numeric_limits<std::uint64_t>::max())));
	std::mt19937_64 rng(seed);
	auto const coord = [&] { return std::int64_t(rng() % 21) - 10; };
	for (int iteration = 0; iteration < 500; ++iteration) {
		ci const p{{coord(), coord()}, std::int64_t(rng() % 12)};
		ci const q{{coord(), coord()}, std::int64_t(rng() % 12)};
		auto const rel = relation(p, q);
		std::size_t const expected = rel == circle_relation::overlapping ? 2
								   : rel == circle_relation::externally_tangent
											 || rel == circle_relation::internally_tangent
									   ? 1
									   : 0; // disjoint, nested, coincident
		auto const got = intersection(p, q);
		REQUIRE(got.size() == expected);
		for (auto const x : got)
			for (auto const cc : {p, q}) {
				double const d =
					std::hypot(x.x - double(cc.center.x), x.y - double(cc.center.y));
				REQUIRE(std::abs(d - double(cc.radius)) <= 1e-9 * 30);
			}
	}
}

TEST_CASE("minimum_enclosing_circle: vs candidate brute, coverage, degenerates", "[geometry]") {
	auto const covered = [](circle<double> const c, std::vector<pt> const &pts, double slack) {
		return std::ranges::all_of(pts, [&](pt const q) {
			return std::hypot(double(q.x) - c.center.x, double(q.y) - c.center.y)
				<= c.radius * (1 + slack) + slack;
		});
	};
	// Rational centers and squared radii certify every support pair/triple;
	// the brute never calls the library's circle constructions or predicates.
	auto const brute_radius = [](std::vector<pt> const &pts) {
		using W = atl::int128;
		W best_n = 0, best_d = 1;
		bool has_best = false;
		auto const consider = [&](W x, W y, W den, pt const support) {
			if (den == 0) return;
			if (den < 0) {
				x = -x;
				y = -y;
				den = -den;
			}
			W const dx = W(support.x) * den - x, dy = W(support.y) * den - y;
			W const r2 = dx * dx + dy * dy;
			for (auto const q : pts) {
				W const qx = W(q.x) * den - x, qy = W(q.y) * den - y;
				if (qx * qx + qy * qy > r2) return;
			}
			W const d2 = den * den;
			if (!has_best || r2 * best_d < best_n * d2) {
				has_best = true;
				best_n = r2;
				best_d = d2;
			}
		};
		for (std::size_t i = 0; i < pts.size(); ++i) {
			consider(pts[i].x, pts[i].y, 1, pts[i]);
			for (std::size_t j = i + 1; j < pts.size(); ++j) {
				consider(W(pts[i].x) + pts[j].x, W(pts[i].y) + pts[j].y, 2, pts[i]);
				for (std::size_t k = j + 1; k < pts.size(); ++k) {
					W const ux = W(pts[j].x) - pts[i].x, uy = W(pts[j].y) - pts[i].y;
					W const vx = W(pts[k].x) - pts[i].x, vy = W(pts[k].y) - pts[i].y;
					W const u2 = ux * ux + uy * uy, v2 = vx * vx + vy * vy;
					W const den = 2 * (ux * vy - uy * vx);
					consider(W(pts[i].x) * den + vy * u2 - uy * v2, W(pts[i].y) * den + ux * v2 - vx * u2, den, pts[i]);
				}
			}
		}
		REQUIRE(has_best);
		return std::sqrt(double(best_n) / double(best_d));
	};
	REQUIRE(covered(minimum_enclosing_circle(std::vector<pt>{{4, 7}}), std::vector<pt>{{4, 7}}, 1e-12));
	REQUIRE(std::abs(minimum_enclosing_circle(std::vector<pt>{{0, 0}, {6, 8}}).radius - 5.0) < 1e-12);
	REQUIRE(minimum_enclosing_circle(std::vector<pt>{{1, 1}, {1, 1}, {1, 1}}).radius == 0.0);

	auto seed = GENERATE(take(20, random(std::uint64_t(0), std::numeric_limits<std::uint64_t>::max())));
	std::mt19937_64 rng(seed);
	std::size_t const n = 2 + std::size_t(rng() % 9);
	std::vector<pt> pts(n);
	for (auto &q : pts) q = {std::int64_t(rng() % 201) - 100, std::int64_t(rng() % 201) - 100};
	if (rng() % 4 == 0) // collinear sets
		for (std::size_t i = 0; i < n; ++i) pts[i] = {std::int64_t(i) * 3 - 10, std::int64_t(i) * 6 - 20};
	auto const got = minimum_enclosing_circle(pts);
	REQUIRE(covered(got, pts, 1e-7));
	double const expected = brute_radius(pts);
	REQUIRE(got.radius <= expected * (1 + 1e-7) + 1e-7);
	REQUIRE(got.radius >= expected * (1 - 1e-7) - 1e-7);

	// larger cloud: coverage plus at least two nearby-boundary witnesses
	std::vector<pt> big(500);
	for (auto &q : big) q = {std::int64_t(rng() % 20001) - 10000, std::int64_t(rng() % 20001) - 10000};
	auto const mec = minimum_enclosing_circle(big);
	REQUIRE(covered(mec, big, 1e-7));
	int witnesses = 0;
	for (auto const q : big)
		witnesses += std::abs(std::hypot(double(q.x) - mec.center.x, double(q.y) - mec.center.y)
							  - mec.radius)
				  <= 1e-6 * mec.radius;
	REQUIRE(witnesses >= 2);
}

TEST_CASE("circle-segment intersection: exact counts vs quadratic root brute", "[geometry]") {
	using st = atl::geometry::segment<std::int64_t>;
	// exact spot cases on the 3-4-5 circle
	ci const c{{0, 0}, 5};
	REQUIRE(intersection(c, st{{3, -9}, {3, 9}}).size() == 2); // full chord
	REQUIRE(intersection(c, st{{3, 0}, {3, 9}}).size() == 1);  // half chord
	REQUIRE(intersection(c, st{{3, -1}, {3, 1}}).size() == 0); // inside only
	REQUIRE(intersection(c, st{{5, -2}, {5, 3}}).size() == 1); // tangent through
	REQUIRE(intersection(c, st{{5, 1}, {5, 9}}).size() == 0);  // tangent line, off point
	REQUIRE(intersection(c, st{{3, 4}, {3, 4}}).size() == 1);  // point on boundary
	REQUIRE(intersection(c, st{{3, 4}, {-3, 4}}).size() == 2); // endpoints on boundary
	auto const half = intersection(c, st{{0, 0}, {9, 0}});
	REQUIRE(half.size() == 1);
	REQUIRE(atl::geometry::approx{1e-12}.equal(half[0], point<double>{5.0, 0.0}));

	auto seed = GENERATE(take(15, random(std::uint64_t(0), std::numeric_limits<std::uint64_t>::max())));
	std::mt19937_64 rng(seed);
	auto const coord = [&] { return std::int64_t(rng() % 41) - 20; };
	for (int iteration = 0; iteration < 1000; ++iteration) {
		ci const cc{{coord(), coord()}, std::int64_t(rng() % 15)};
		st const s{{coord(), coord()}, {coord(), coord()}};
		if (s.a == s.b) continue;
		// independent brute: integer quadratic A t^2 + B t + C on [0, 1]
		atl::int128 const dx = s.b.x - s.a.x, dy = s.b.y - s.a.y;
		atl::int128 const wx = s.a.x - cc.center.x, wy = s.a.y - cc.center.y;
		atl::int128 const A = dx * dx + dy * dy;
		atl::int128 const B = 2 * (dx * wx + dy * wy);
		atl::int128 const C = wx * wx + wy * wy - atl::int128(cc.radius) * cc.radius;
		atl::int128 const disc = B * B - 4 * A * C;
		std::size_t expected = 0;
		if (disc == 0) {
			expected = (0 <= -B && -B <= 2 * A) ? 1 : 0;
		} else if (disc > 0) {
			auto const f0 = C, f1 = A + B + C;
			auto const sgn = [](atl::int128 v) { return int(v > 0) - int(v < 0); };
			int const s0 = sgn(f0), s1 = sgn(f1);
			bool const vertex_in = 0 < -B && -B < 2 * A;
			if (s0 < 0 && s1 < 0)
				expected = 0;
			else if (s0 * s1 < 0)
				expected = 1;
			else if (s0 == 0 && s1 == 0)
				expected = 2;
			else if (s0 == 0)
				expected = s1 < 0 ? 1 : 1 + std::size_t(-B > 0);
			else if (s1 == 0)
				expected = s0 < 0 ? 1 : 1 + std::size_t(-B < 2 * A);
			else
				expected = vertex_in ? 2 : 0;
		}
		auto const got = intersection(cc, s);
		REQUIRE(got.size() == expected);
		// residuals: on the circle and on the segment, ordered along it
		double last_t = -1;
		for (auto const q : got) {
			double const d = std::hypot(q.x - double(cc.center.x), q.y - double(cc.center.y));
			REQUIRE(std::abs(d - double(cc.radius)) <= 1e-9 * 60);
			double const t = ((q.x - double(s.a.x)) * double(dx) + (q.y - double(s.a.y)) * double(dy))
						   / double(A);
			REQUIRE(t >= -1e-9);
			REQUIRE(t <= 1 + 1e-9);
			REQUIRE(t >= last_t - 1e-12);
			last_t = t;
		}
	}
}

TEST_CASE("tangent_points: from a point to a circle", "[geometry]") {
	using atl::geometry::tangent_points;
	circle<std::int64_t> const c{{0, 0}, 5};
	// inside: none; on the boundary: the point itself
	REQUIRE(tangent_points(c, point<std::int64_t>{1, 1}).empty());
	auto const on = tangent_points(c, point<std::int64_t>{3, 4});
	REQUIRE(on.size() == 1);
	REQUIRE(on[0] == point{3.0, 4.0});
	// outside: two, LEFT of center->q first; each on the circle and
	// perpendicular to its own radius
	auto const two = tangent_points(c, point<std::int64_t>{10, 0});
	REQUIRE(two.size() == 2);
	REQUIRE(two[0].y > 0); // left of the +x directed line
	REQUIRE(two[1].y < 0);
	for (auto const t : two) {
		REQUIRE(std::abs(t.x * t.x + t.y * t.y - 25.0) <= 1e-9);
		// radius perpendicular to tangent: (t - c) . (t - q) == 0
		REQUIRE(std::abs(t.x * (t.x - 10.0) + t.y * t.y) <= 1e-9);
	}
	REQUIRE(std::abs(two[0].x - 2.5) <= 1e-12); // r^2/d along the axis

	// random: every tangent point lies on the circle, radius perpendicular
	std::mt19937_64 rng(7);
	for (int it = 0; it < 3000; ++it) {
		std::int64_t const r = 1 + std::int64_t(rng() % 50);
		circle<std::int64_t> const cc{{std::int64_t(rng() % 200) - 100,
									   std::int64_t(rng() % 200) - 100},
									  r};
		point<std::int64_t> const q{std::int64_t(rng() % 400) - 200,
									std::int64_t(rng() % 400) - 200};
		auto const pts = tangent_points(cc, q);
		auto const at = atl::geometry::contains(cc, q);
		REQUIRE(pts.size()
				== (at == atl::geometry::containment::inside	 ? 0U
					: at == atl::geometry::containment::boundary ? 1U
																 : 2U));
		for (auto const t : pts) {
			float64 const ox = t.x - float64(cc.center.x), oy = t.y - float64(cc.center.y);
			REQUIRE(std::abs(ox * ox + oy * oy - float64(r) * float64(r))
					<= 1e-7 * float64(r) * float64(r));
			REQUIRE(std::abs(ox * (t.x - float64(q.x)) + oy * (t.y - float64(q.y)))
					<= 1e-6 * float64(r) * std::sqrt(float64(atl::geometry::squared_distance(cc.center, q))));
		}
	}
}

TEST_CASE("common_tangents: counts by relation, every line distance-true",
		  "[geometry]") {
	using atl::geometry::common_tangents;
	using cir = circle<std::int64_t>;
	auto const line_gap = [](atl::geometry::line<float64> const l,
							 point<std::int64_t> const p) {
		float64 const ax = l.b.x - l.a.x, ay = l.b.y - l.a.y;
		float64 const cx = float64(p.x) - l.a.x, cy = float64(p.y) - l.a.y;
		return std::abs(ax * cy - ay * cx) / std::sqrt(ax * ax + ay * ay);
	};
	auto const check = [&](cir const a, cir const b, std::size_t const want) {
		auto const ts = common_tangents(a, b);
		REQUIRE(ts.size() == want);
		for (auto const &l : ts) {
			REQUIRE(std::abs(line_gap(l, a.center) - float64(a.radius)) <= 1e-7);
			REQUIRE(std::abs(line_gap(l, b.center) - float64(b.radius)) <= 1e-7);
		}
	};
	check({{0, 0}, 5}, {{20, 0}, 5}, 4);							  // disjoint, equal radii (parallel outers)
	check({{0, 0}, 5}, {{20, 0}, 3}, 4);							  // disjoint, distinct radii
	check({{0, 0}, 5}, {{10, 0}, 5}, 3);							  // externally tangent
	check({{0, 0}, 5}, {{8, 0}, 5}, 2);								  // overlapping
	check({{0, 0}, 5}, {{2, 0}, 3}, 1);								  // internally tangent
	check({{0, 0}, 5}, {{1, 0}, 3}, 0);								  // nested
	check({{0, 0}, 5}, {{0, 0}, 3}, 0);								  // concentric nested
	REQUIRE(common_tangents(cir{{2, 3}, 4}, cir{{2, 3}, 4}).empty()); // coincident
	// point circles: through-the-point degeneracies
	check({{0, 0}, 0}, {{10, 0}, 0}, 1); // two points: the joining line
	check({{0, 0}, 5}, {{10, 0}, 0}, 2); // external point: two tangents
	check({{0, 0}, 5}, {{3, 4}, 0}, 1);	 // point ON the circle: the tangent
	check({{0, 0}, 5}, {{1, 1}, 0}, 0);	 // point inside

	// random differential: count table by relation + distance truth
	std::mt19937_64 rng(11);
	for (int it = 0; it < 4000; ++it) {
		cir const a{{std::int64_t(rng() % 100) - 50, std::int64_t(rng() % 100) - 50},
					std::int64_t(rng() % 30) + 1};
		cir const b{{std::int64_t(rng() % 100) - 50, std::int64_t(rng() % 100) - 50},
					std::int64_t(rng() % 30) + 1};
		if (a == b) continue;
		std::size_t want = 0;
		switch (atl::geometry::relation(a, b)) {
		case atl::geometry::circle_relation::disjoint:
			want = 4;
			break;
		case atl::geometry::circle_relation::externally_tangent:
			want = 3;
			break;
		case atl::geometry::circle_relation::overlapping:
			want = 2;
			break;
		case atl::geometry::circle_relation::internally_tangent:
			want = 1;
			break;
		default:
			want = 0;
			break;
		}
		check(a, b, want);
	}
}

namespace {
	bool is_simple(std::vector<point<std::int64_t>> const &poly) {
		for (std::size_t i = 0; i < poly.size(); ++i) {
			if (poly[i] == poly[(i + 1) % poly.size()]) return false;
			for (std::size_t j = i + 1; j < poly.size(); ++j) {
				auto const a = atl::geometry::segment{poly[i], poly[(i + 1) % poly.size()]};
				auto const b = atl::geometry::segment{poly[j], poly[(j + 1) % poly.size()]};
				if (j == i + 1 || (i == 0 && j + 1 == poly.size())) {
					if (atl::geometry::intersection(a, b).kind != atl::geometry::intersection_kind::at_point) return false;
				} else if (atl::geometry::intersects(a, b))
					return false;
			}
		}
		return true;
	}
}

TEST_CASE("intersection_area: circle vs polygon", "[geometry]") {
	using atl::geometry::intersection_area;
	using lp = point<std::int64_t>;
	std::vector<lp> const square{{-4, -4}, {4, -4}, {4, 4}, {-4, 4}};
	float64 const pi = std::numbers::pi_v<float64>;

	// disk strictly inside the polygon: the full disk
	REQUIRE(std::abs(intersection_area(circle<std::int64_t>{{0, 0}, 2}, square)
					 - 4 * pi)
			<= 1e-9);
	// polygon strictly inside the disk: the polygon's area
	REQUIRE(std::abs(intersection_area(circle<std::int64_t>{{0, 0}, 20}, square)
					 - 64.0)
			<= 1e-9);
	// disjoint
	REQUIRE(std::abs(intersection_area(circle<std::int64_t>{{100, 100}, 3}, square)) < 1e-12);
	// center ON an edge: half the disk; ON a corner: a quarter
	REQUIRE(std::abs(intersection_area(circle<std::int64_t>{{4, 0}, 2}, square)
					 - 2 * pi)
			<= 1e-9);
	REQUIRE(std::abs(intersection_area(circle<std::int64_t>{{4, 4}, 2}, square)
					 - pi)
			<= 1e-9);
	// winding independence + argument order
	std::vector<lp> const cw(square.rbegin(), square.rend());
	REQUIRE(std::abs(intersection_area(circle<std::int64_t>{{4, 0}, 2}, cw) - 2 * pi)
			<= 1e-9);
	REQUIRE(std::abs(intersection_area(cw, circle<std::int64_t>{{4, 0}, 2}) - 2 * pi)
			<= 1e-9);
	// degenerate inputs
	REQUIRE(intersection_area(circle<std::int64_t>{{0, 0}, 0}, square) == 0.0);
	REQUIRE(intersection_area(circle<std::int64_t>{{0, 0}, 5},
							  std::vector<lp>{{0, 0}, {1, 1}})
			== 0.0);

	// random stars and circles vs a fine-grid integration: sample the disk's
	// bounding box; each cell centre is classified with the DOUBLE polygon
	// (generic offsets — boundary hits are measure-zero, absorbed by the
	// perimeter-scaled tolerance)
	std::mt19937_64 rng(5);
	int checked = 0;
	while (checked < 10) {
		std::vector<lp> poly;
		std::vector<lp> raw;
		for (int k = 0; k < 12; ++k)
			raw.push_back({std::int64_t(rng() % 21) - 10, std::int64_t(rng() % 21) - 10});
		std::erase_if(raw, [](lp const p) { return p.x == 0 && p.y == 0; });
		std::ranges::sort(raw, atl::geometry::polar_angle_less{});
		for (auto const p : raw)
			if (poly.empty() || !(poly.back() == p)) poly.push_back(p);
		if (poly.size() < 3 || atl::geometry::polygon_area2(poly) == 0
			|| !is_simple(poly))
			continue;
		++checked;
		circle<std::int64_t> const c{{std::int64_t(rng() % 11) - 5,
									  std::int64_t(rng() % 11) - 5},
									 std::int64_t(rng() % 8) + 2};
		float64 const got = intersection_area(c, poly);
		std::vector<point<float64>> dpoly;
		for (auto const p : poly) dpoly.push_back({float64(p.x), float64(p.y)});
		int const grid = 600;
		float64 const r = float64(c.radius);
		float64 const pitch = 2 * r / grid;
		float64 covered = 0;
		for (int gx = 0; gx < grid; ++gx)
			for (int gy = 0; gy < grid; ++gy) {
				float64 const x = float64(c.center.x) - r + (gx + 0.5) * pitch;
				float64 const y = float64(c.center.y) - r + (gy + 0.5) * pitch;
				float64 const ox = x - float64(c.center.x), oy = y - float64(c.center.y);
				if (ox * ox + oy * oy > r * r) continue;
				if (atl::geometry::contains(dpoly, point<float64>{x, y})
					== atl::geometry::containment::inside)
					covered += pitch * pitch;
			}
		float64 const boundary_slack =
			3 * pitch * (2 * pi * r + 8 * 30); // circumference + perimeter bound
		REQUIRE(std::abs(got - covered) <= boundary_slack);
	}
}

TEST_CASE("intersection_area: large thin rectangles and exact translations", "[geometry]") {
	double const expected = 2 * std::sqrt(3.0) + 8 * std::asin(0.5);
	auto const check = [&]<typename T>() {
		for (T const extent : {T(100000000), T(1000000000), T(1073741824)}) {
			for (point<T> const offset : {point<T>{0, 0}, point<T>{T(-1073741824), T(1073741824)}}) {
				std::array<point<T>, 4> poly{{{T(offset.x - extent), T(offset.y - 1)}, {T(offset.x + extent), T(offset.y - 1)}, {T(offset.x + extent), T(offset.y + 1)}, {T(offset.x - extent), T(offset.y + 1)}}};
				// At extent=2^30 the negative int32 endpoint is exactly INT32_MIN.
				double const got = atl::geometry::intersection_area(circle<T>{offset, T(2)}, poly);
				REQUIRE(std::abs(got - expected) < 2e-14);
				std::ranges::reverse(poly);
				REQUIRE(std::abs(atl::geometry::intersection_area(poly, circle<T>{offset, T(2)}) - expected) < 2e-14);
			}
		}
	};
	check.operator()<atl::int32>();
	check.operator()<atl::int64>();
	check.operator()<double>();
	for (double const offset : {-0x1p40, 0x1p40}) {
		std::array<point<double>, 4> const poly{{{offset - 0x1p30, offset - 1}, {offset + 0x1p30, offset - 1}, {offset + 0x1p30, offset + 1}, {offset - 0x1p30, offset + 1}}};
		REQUIRE(std::abs(atl::geometry::intersection_area(circle<double>{{offset, offset}, 2}, poly) - expected) < 2e-14);
	}
}

TEST_CASE("intersection_area: oblique long strips construct both coordinates locally", "[geometry]") {
	double const expected = 25 * (2 * std::sqrt(3.0) + 8 * std::asin(0.5));
	auto const check = [&]<typename T>() {
		T const extent = T(1 << 28);
		for (T const offset : {T(0), T(1 << 29)}) {
			std::array<point<T>, 4> const poly{{{T(offset - 3 * extent + 4), T(offset - 4 * extent - 3)},
												{T(offset + 3 * extent + 4), T(offset + 4 * extent - 3)},
												{T(offset + 3 * extent - 4), T(offset + 4 * extent + 3)},
												{T(offset - 3 * extent - 4), T(offset - 4 * extent + 3)}}};
			REQUIRE(std::abs(atl::geometry::intersection_area(circle<T>{{offset, offset}, T(10)}, poly) - expected) < 5e-13);
		}
	};
	check.operator()<atl::int32>();
	check.operator()<atl::int64>();
	check.operator()<double>();
}

TEST_CASE("intersection_area: exact clipping at tangencies and endpoints", "[geometry]") {
	auto const check = []<typename T>() {
		T const shift = T(1073741824);
		for (T const offset : {T(0), shift}) {
			circle<T> const disk{{offset, offset}, T(5)};
			auto const area = [&](std::vector<point<T>> poly) {
				for (auto &q : poly) {
					q.x += offset;
					q.y += offset;
				}
				return atl::geometry::intersection_area(disk, poly);
			};
			REQUIRE(area({{0, 0}, {3, 4}, {-3, 4}}) == Catch::Approx(12).margin(1e-13));
			REQUIRE(area({{-5, 0}, {5, 0}, {5, 8}, {-5, 8}}) == Catch::Approx(12.5 * std::numbers::pi).margin(2e-13));
			REQUIRE(area({{-8, 5}, {8, 5}, {8, 9}, {-8, 9}}) == Catch::Approx(0).margin(1e-13));
			REQUIRE(area({{-5, -5}, {5, -5}, {5, 5}, {-5, 5}}) == Catch::Approx(25 * std::numbers::pi).margin(2e-13));
			REQUIRE(area({{-1, -1}, {1, -1}, {1, 1}, {-1, 1}}) == 4);
			// Duplicate vertices and boundary endpoints must not introduce tiny false pieces.
			REQUIRE(area({{-3, 4}, {-3, 4}, {3, 4}, {0, 0}}) == Catch::Approx(12).margin(1e-13));
			std::array<point<T>, 3> const triangle{{{offset, offset}, {T(offset + 1), offset}, {offset, T(offset + 1)}}};
			REQUIRE(atl::geometry::intersection_area(circle<T>{{offset, offset}, T(0)}, triangle) == 0);
		}
	};
	check.operator()<atl::int32>();
	check.operator()<atl::int64>();
	check.operator()<double>();
}

TEST_CASE("intersection_area: widened arithmetic at the integral coordinate bounds", "[geometry]") {
	using atl::geometry::intersection_area;
	constexpr atl::int64 bound = atl::int64(1) << 62;
	constexpr atl::int64 offset = -bound + 10;
	std::array<pt, 4> const strip{{{-bound + 1, offset - 1}, {bound - 1, offset - 1}, {bound - 1, offset + 1}, {-bound + 1, offset + 1}}};
	double const expected = 2 * std::sqrt(3.0) + 8 * std::asin(0.5);
	REQUIRE(intersection_area(ci{{offset, offset}, 2}, strip) == Catch::Approx(expected).margin(2e-14));
	std::array<point<atl::int32>, 4> const full_int32{{{(std::numeric_limits<atl::int32>::min)(), -1},
													   {(std::numeric_limits<atl::int32>::max)(), -1},
													   {(std::numeric_limits<atl::int32>::max)(), 1},
													   {(std::numeric_limits<atl::int32>::min)(), 1}}};
	REQUIRE(intersection_area(circle<atl::int32>{{0, 0}, 2}, full_int32) == Catch::Approx(expected).margin(2e-14));

	// Homogeneous scaling keeps the geometry unchanged while exercising near-limit quartics.
	constexpr atl::int64 scale = atl::int64(1) << 56;
	std::vector<pt> const small_poly{{-20, -18}, {24, -18}, {24, 21}, {3, 5}, {-20, 21}};
	ci const small_disk{{1, -2}, 12};
	double const small_area = intersection_area(small_disk, small_poly);
	std::vector<pt> large_poly;
	for (auto const q : small_poly) large_poly.push_back({q.x * scale, q.y * scale});
	REQUIRE(intersection_area(ci{{scale, -2 * scale}, 12 * scale}, large_poly)
			== Catch::Approx(std::ldexp(small_area, 112)).epsilon(2e-15));
	std::array<pt, 4> const square{{{-bound + 1, -bound + 1}, {bound - 1, -bound + 1}, {bound - 1, bound - 1}, {-bound + 1, bound - 1}}};
	REQUIRE(intersection_area(ci{{0, 0}, bound - 1}, square)
			== Catch::Approx(std::numbers::pi * double(bound - 1) * double(bound - 1)).epsilon(2e-15));
	REQUIRE(atl_test::aborts([&] { (void)intersection_area(ci{{bound, 0}, 2}, strip); }));
	REQUIRE(atl_test::aborts([&] { (void)intersection_area(ci{{0, 0}, bound}, strip); }));
	REQUIRE(atl_test::aborts([&] {
		auto invalid = strip;
		invalid[0].x = -bound;
		(void)intersection_area(ci{{0, 0}, 2}, invalid);
	}));
}

TEST_CASE("intersection_area: exact floating clipping retains subtraction tails", "[geometry]") {
	using kernel = atl::geometry::detail::disk_edge_construction<double>;
	circle<double> const disk{{0, 0}, 2};
	for (double const height : {std::nextafter(2.0, 0.0), 2.0, std::nextafter(2.0, 3.0)}) {
		auto const edge = kernel::make(disk, {-0x1p30, height}, {0x1p30, height});
		REQUIRE(edge.clipped == (height < 2));
		if (height < 2) {
			double const half_chord = std::sqrt((2 - height) * (2 + height));
			REQUIRE(edge.enter.x == Catch::Approx(-half_chord).epsilon(2e-15));
			REQUIRE(edge.leave.x == Catch::Approx(half_chord).epsilon(2e-15));
			REQUIRE(edge.enter.y == height);
		}
	}
	// Subtracting this tiny center from the right endpoint needs a nonzero tail.
	// The exact local chord y=x+center.x has its foot near the origin despite huge endpoints.
	double const tiny = 0x1p-30;
	auto const edge = kernel::make(circle<double>{{tiny, 0}, 2}, {-0x1p30, -0x1p30}, {0x1p30, 0x1p30});
	REQUIRE(edge.clipped);
	REQUIRE(edge.enter.y - edge.enter.x == Catch::Approx(tiny).margin(3e-16));
	REQUIRE(edge.leave.y - edge.leave.x == Catch::Approx(tiny).margin(3e-16));
	REQUIRE(edge.determinant == -2);
	// Endpoint classification must retain an x^2 contribution invisible in y^2+x^2.
	auto const boundary = kernel::make(disk, {0, 2}, {tiny, 2});
	REQUIRE(boundary.inside_a);
	REQUIRE_FALSE(boundary.inside_b);
	REQUIRE_FALSE(boundary.clipped);
}

TEST_CASE("intersection_area: random convex and concave polygons against independent integration", "[geometry]") {
	std::mt19937_64 rng(0x5d15c);
	int convex_count = 0, concave_count = 0;
	for (int trial = 0; trial < 80; ++trial) {
		std::vector<pt> raw;
		for (int i = 0; i < 14; ++i) raw.push_back({atl::int64(rng() % 41) - 20, atl::int64(rng() % 41) - 20});
		std::vector<pt> poly;
		if (trial % 2 == 0) {
			poly = atl::geometry::convex_hull(raw);
			++convex_count;
		} else {
			std::erase_if(raw, [](pt const p) { return p.x == 0 && p.y == 0; });
			std::ranges::sort(raw, atl::geometry::polar_angle_less{});
			for (auto const q : raw)
				if (poly.empty() || q != poly.back()) poly.push_back(q);
			if (poly.size() < 3 || !::is_simple(poly) || atl::geometry::convexity_of(poly).is_convex) continue;
			++concave_count;
		}
		ci const disk{{atl::int64(rng() % 17) - 8, atl::int64(rng() % 17) - 8}, atl::int64(rng() % 10) + 2};
		long double const expected = integrated_disk_polygon(disk, poly);
		auto const check = [&]<typename T>(T const offset, T const scale = T(1)) {
			std::vector<point<T>> translated;
			for (auto const q : poly) translated.push_back({T(T(q.x) * scale + offset), T(T(q.y) * scale - offset)});
			circle<T> const c{{T(T(disk.center.x) * scale + offset), T(T(disk.center.y) * scale - offset)}, T(T(disk.radius) * scale)};
			double const got = atl::geometry::intersection_area(c, translated);
			CAPTURE(trial, offset, scale, expected, got);
			long double const scaled_expected = expected * static_cast<long double>(scale) * static_cast<long double>(scale);
			REQUIRE(std::abs(static_cast<long double>(got) - scaled_expected) < 2e-8L);
			std::ranges::reverse(translated);
			REQUIRE(std::abs(atl::geometry::intersection_area(c, translated) - got) < 2e-12);
			return got;
		};
		double const base = check(atl::int32(0));
		REQUIRE(check(atl::int32(1) << 30) == base);
		REQUIRE(check(atl::int64(1) << 30) == base);
		REQUIRE(check(0.0) == Catch::Approx(base).margin(2e-12));
		REQUIRE(check(0x1p40) == check(0.0));
		REQUIRE(check(-0x1p40, 0.125) == check(0.0, 0.125));
		REQUIRE(check(0x1p40, 0.375) == check(0.0, 0.375));
	}
	REQUIRE(convex_count == 40);
	REQUIRE(concave_count >= 30);
}

TEST_CASE("circle constructions keep their accuracy distant from the origin", "[geometry]") {
	// Differences must be widened before conversion: nearby centers at 2^60
	// otherwise collapse to the same double, causing division by zero.
	using atl::int64;
	using atl::geometry::circle;
	using atl::geometry::circumcircle;
	using atl::geometry::intersection;
	using atl::geometry::point;
	using atl::geometry::tangent_points;
	int64 const distant = int64(1) << 60;
	auto const crossings = intersection(circle<int64>{{distant, 0}, 2}, circle<int64>{{distant + 3, 0}, 2});
	REQUIRE(crossings.size() == std::size_t(2));
	for (auto const q : crossings) {
		REQUIRE(std::isfinite(q.x));
		REQUIRE(std::abs(q.x - double(distant)) <= 1024); // x = distant + 1.5, at this magnitude's resolution
		REQUIRE(std::abs(std::abs(q.y) - std::sqrt(1.75)) < 1e-12);
	}
	REQUIRE(std::abs(crossings[0].y + crossings[1].y) < 1e-12);

	// The exact center offset is (3,4), but all converted supports and
	// the rounded center coincide at this magnitude. The geometric radius
	// from that offset must survive conversion of the absolute coordinates.
	auto const around = circumcircle(point<int64>{distant, distant}, point<int64>{distant + 6, distant}, point<int64>{distant, distant + 8});
	REQUIRE(around.center == point<double>{double(distant), double(distant)});
	REQUIRE(around.radius == 5.0);

	// tangents from a point 5 away from a radius-3 circle: the chord sits
	// 9/5 along the center line and reaches 12/5 to either side of it
	auto const touch = tangent_points(circle<int64>{{distant, 0}, 3}, point<int64>{distant + 5, 0});
	REQUIRE(touch.size() == std::size_t(2));
	for (auto const q : touch) {
		REQUIRE(std::abs(q.x - double(distant)) <= 1024);
		REQUIRE(std::abs(std::abs(q.y) - 2.4) < 1e-12);
	}
}

TEST_CASE("common_tangents: a point circle on the other's boundary gives one line", "[geometry]") {
	// A zero radius has only one meaningful side sign; deduplication must
	// still suppress the global sign flip at a collapsed tangent.
	using atl::geometry::circle;
	using atl::geometry::common_tangents;
	circle<std::int64_t> const dot{{3, 4}, 0}, disk{{0, 0}, 5};
	REQUIRE(common_tangents(dot, disk).size() == std::size_t(1));
	REQUIRE(common_tangents(disk, dot).size() == std::size_t(1));

	auto seed = GENERATE(take(20, random(std::uint64_t(0), std::numeric_limits<std::uint64_t>::max())));
	std::mt19937_64 rng(seed);
	for (int round = 0; round < 300; ++round) {
		// small grids hit tangencies and zero radii often
		auto const pick = [&] {
			return circle<std::int64_t>{{std::int64_t(rng() % 9) - 4, std::int64_t(rng() % 9) - 4},
										std::int64_t(rng() % 4)};
		};
		auto const a = pick(), b = pick();
		REQUIRE(common_tangents(a, b).size() == common_tangents(b, a).size());
	}
}

TEST_CASE("circle-line relation: the per-width bound is asserted below 64 bits too", "[geometry]") {
	using atl::geometry::line;
	using atl::geometry::point;
	using atl::geometry::relation;
	// int32 at +-2e9 would overflow the int128 discriminant
	circle<std::int32_t> const c{{0, 0}, 5};
	CHECK(atl_test::aborts([&] { (void)relation(c, line<std::int32_t>{{2'000'000'000, 0}, {2'000'000'000, 1}}); }));
	CHECK(atl_test::aborts([&] { (void)relation(circle<std::int32_t>{{0, 0}, 1 << 30}, line<std::int32_t>{{0, 0}, {1, 1}}); }));
	REQUIRE(relation(circle<std::int32_t>{{0, 0}, (1 << 30) - 1}, line<std::int32_t>{{0, 0}, {1, 1}})
			== atl::geometry::tangency::secant);
	// int16: degree-four products require coordinates below 2^14
	CHECK(atl_test::aborts([&] { (void)relation(circle<std::int16_t>{{0, 0}, 1}, line<std::int16_t>{{16384, 0}, {16384, 1}}); }));
	REQUIRE(relation(circle<std::int16_t>{{0, 0}, 1}, line<std::int16_t>{{16383, 0}, {16383, 1}})
			== atl::geometry::tangency::disjoint);
}

TEST_CASE("common_tangents: outer pair first, then inner", "[geometry]") {
	using atl::geometry::common_tangents;
	using atl::geometry::side_of;
	using cir = circle<std::int64_t>;
	auto const same_side = [](line<float64> const l, cir const a, cir const b) {
		return side_of(l, atl::geometry::to_float64(a.center)) == side_of(l, atl::geometry::to_float64(b.center));
	};
	for (auto const [a, b] : {std::array<cir, 2>{cir{{0, 0}, 2}, cir{{10, 0}, 3}},
							  std::array<cir, 2>{cir{{-3, 7}, 4}, cir{{9, -2}, 1}},
							  std::array<cir, 2>{cir{{0, 0}, 1}, cir{{0, 9}, 6}}}) {
		auto const ts = common_tangents(a, b);
		REQUIRE(ts.size() == std::size_t(4));
		REQUIRE(same_side(ts[0], a, b));
		REQUIRE(same_side(ts[1], a, b));
		REQUIRE(!same_side(ts[2], a, b));
		REQUIRE(!same_side(ts[3], a, b));
	}
	// externally tangent: the collapsed inner tangent comes last
	cir const a{{0, 0}, 2}, b{{5, 0}, 3};
	auto const ts = common_tangents(a, b);
	REQUIRE(ts.size() == std::size_t(3));
	REQUIRE(same_side(ts[0], a, b));
	REQUIRE(same_side(ts[1], a, b));
	REQUIRE(!same_side(ts[2], a, b));
}

TEST_CASE("circle precision tiers at their magnitude bounds", "[geometry]") {
	std::int64_t const quadratic_limit = (std::int64_t(1) << 62) - 1;
	ci const a{{-quadratic_limit, 0}, quadratic_limit}, b{{quadratic_limit, 0}, quadratic_limit};
	REQUIRE(relation(a, b) == circle_relation::externally_tangent);
	REQUIRE(contains(a, pt{0, 0}) == containment::boundary);
	REQUIRE(intersection(a, b).size() == 1);
	REQUIRE(atl::geometry::common_tangents(a, b).size() == 3);
	std::int64_t const quartic_limit = (std::int64_t(1) << 30) - 1;
	ci const c{{0, 0}, quartic_limit};
	ln const tangent{{-quartic_limit, quartic_limit}, {quartic_limit, quartic_limit}};
	REQUIRE(relation(c, tangent) == atl::geometry::tangency::tangent);
	auto const hit = intersection(c, tangent);
	REQUIRE(hit.size() == 1);
	REQUIRE(atl::geometry::approx{1e-6}.equal(hit[0], point{0.0, double(quartic_limit)}));
	circle<std::int32_t> const c32{{0, 0}, std::int32_t(quartic_limit)};
	line<std::int32_t> const l32{{-std::int32_t(quartic_limit), std::int32_t(quartic_limit)}, {std::int32_t(quartic_limit), std::int32_t(quartic_limit)}};
	REQUIRE(relation(c32, l32) == atl::geometry::tangency::tangent);
	for (double const scale : {0x1p-200, 0x1p200}) {
		circle<double> const disk{{0, 0}, scale};
		line<double> const support{{-scale, scale}, {scale, scale}};
		REQUIRE(relation(disk, support) == atl::geometry::tangency::tangent);
		REQUIRE(contains(disk, point{scale, 0.0}) == containment::boundary);
		REQUIRE(contains(disk, point{scale, 0.0}, atl::geometry::approx{0.0}) == containment::boundary);
	}
	CHECK(atl_test::aborts([&] { (void)contains(ci{{0, 0}, std::int64_t(1) << 62}, pt{0, 0}); }));
	ci const invalid{{std::int64_t(1) << 62, 0}, 0};
	CHECK(atl_test::aborts([&] { (void)relation(invalid, invalid); }));
	CHECK(atl_test::aborts([&] { (void)atl::geometry::common_tangents(invalid, invalid); }));
}

TEST_CASE("enclosing-circle absolute slack at tiny floating scales", "[geometry]") {
	std::array const points{point{0.0, 0.0}, point{0x1p-200, 0.0}, point{0.0, 0x1p-200}};
	auto const result = minimum_enclosing_circle(points);
	REQUIRE(result.radius > 0);
	for (auto const q : points)
		REQUIRE(atl::geometry::distance(result.center, q) <= result.radius);
}

TEST_CASE("disk polygon area: tangent edges contribute sectors", "[geometry]") {
	circle<int> const disk{{0, 0}, 1};
	std::array const square{point{-1, -1}, point{1, -1}, point{1, 1}, point{-1, 1}};
	REQUIRE(std::abs(atl::geometry::intersection_area(disk, square) - std::numbers::pi) < 1e-12);
	auto reversed = square;
	std::ranges::reverse(reversed);
	REQUIRE(std::abs(atl::geometry::intersection_area(disk, reversed) - std::numbers::pi) < 1e-12);
}

TEST_CASE("minimum_enclosing_circle: rounded centers cover supports without repeated rebuilds", "[geometry]") {
	auto const check = [](auto const &points) {
		auto const result = atl::geometry::minimum_enclosing_circle(points);
		for (auto const q : points) {
			REQUIRE(contains(result, atl::geometry::to_float64(q)) != containment::outside);
		}
	};
	// The cubic regression cannot complete this case within the binary's
	// generous external timeout, independent of fine timing measurements.
	std::vector<point<double>> floating;
	std::vector<pt> integral;
	constexpr std::int64_t large = std::int64_t(1) << 52;
	for (int i = 0; i < 20'000; ++i) {
		floating.push_back({i % 2 == 0 ? 1000.0 : std::nextafter(1000.0, 2000.0), 0});
		integral.push_back({large + i % 2, 0});
	}
	check(floating);
	check(integral);
	for (auto const &points : {std::vector<point<double>>{{1000, 1000}, {std::nextafter(1000.0, 2000.0), 1000}, {1000, std::nextafter(1000.0, 2000.0)}},
							   std::vector<point<double>>{{0, 0}, {6, 0}, {0, 8}}}) {
		auto const c = atl::geometry::minimum_enclosing_circle(points);
		for (auto const q : points) REQUIRE(atl::geometry::distance(c.center, q) <= c.radius);
		check(points);
	}
}

TEST_CASE("minimum_enclosing_circle: floating clouds match small independent candidate oracle", "[geometry]") {
	std::mt19937_64 rng(592634);
	for (int iteration = 0; iteration < 300; ++iteration) {
		std::vector<point<double>> points;
		std::size_t const n = 1 + std::size_t(rng() % 9);
		for (std::size_t i = 0; i < n; ++i) {
			double x = double(int(rng() % 41) - 20) / 8;
			double y = double(int(rng() % 41) - 20) / 8;
			if (iteration % 4 == 0) y = 2 * x;
			if (iteration % 4 == 1) {
				x = 1000 + x * 0x1p-42;
				y = 1000 + y * 0x1p-42;
			}
			if (iteration % 4 == 2) {
				constexpr std::array<point<double>, 8> ring{{{5, 0}, {3, 4}, {0, 5}, {-3, 4}, {-5, 0}, {-3, -4}, {0, -5}, {3, -4}}};
				auto const q = ring[std::size_t(rng() % ring.size())];
				x = q.x;
				y = q.y;
			}
			points.push_back({x, y});
		}
		long double best = (std::numeric_limits<long double>::max)();
		auto const consider = [&](long double const cx, long double const cy) {
			long double radius = 0;
			for (auto const q : points)
				radius = (std::max)(radius, std::hypot(static_cast<long double>(q.x) - cx, static_cast<long double>(q.y) - cy));
			best = (std::min)(best, radius);
		};
		for (std::size_t i = 0; i < n; ++i) {
			consider(points[i].x, points[i].y);
			for (std::size_t j = 0; j < i; ++j) {
				long double const ax = points[i].x, ay = points[i].y;
				long double const bx = static_cast<long double>(points[j].x) - ax;
				long double const by = static_cast<long double>(points[j].y) - ay;
				consider(ax + bx / 2, ay + by / 2);
				for (std::size_t k = 0; k < j; ++k) {
					long double const cx = static_cast<long double>(points[k].x) - ax;
					long double const cy = static_cast<long double>(points[k].y) - ay;
					long double const den = 2 * (bx * cy - by * cx);
					if (den == 0) continue;
					long double const b2 = bx * bx + by * by, c2 = cx * cx + cy * cy;
					consider(ax + (cy * b2 - by * c2) / den, ay + (bx * c2 - cx * b2) / den);
				}
			}
		}
		auto const got = atl::geometry::minimum_enclosing_circle(points);
		for (auto const q : points) {
			REQUIRE(contains(got, q) != containment::outside);
		}
		// Near-duplicate absolute centers can round by one input ulp.
		double const tolerance = iteration % 4 == 1 ? 2e-13 : 1e-10;
		REQUIRE(std::abs(got.radius - double(best)) <= tolerance);
	}
}

TEST_CASE("minimum_enclosing_circle: final scan covers rounded rings across scales", "[geometry]") {
	for (int const exponent : {-200, 0, 200}) {
		double const scale = std::ldexp(1.0, exponent);
		for (double const offset : {0.0, 1000.0, 0x1p40}) {
			for (int const count : {3, 7, 16, 31}) {
				std::vector<point<double>> points;
				for (int i = 0; i < count; ++i) {
					double const angle = 2 * std::numbers::pi * i / count;
					points.push_back({scale * (offset + std::cos(angle)), scale * (offset + std::sin(angle))});
				}
				auto const got = minimum_enclosing_circle(points);
				for (auto const q : points) {
					REQUIRE(contains(got, q) != containment::outside);
					// Check the stronger fused residual as well: caching radius^2
					// must not overlook an outward rounding of that product.
					REQUIRE(std::fma(got.radius, got.radius, -atl::geometry::squared_distance(got.center, q)) >= 0);
				}
			}
		}
	}
}
