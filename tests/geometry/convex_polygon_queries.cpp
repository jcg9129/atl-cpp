#include <atl/geometry/convex_hull.hpp>
#include <atl/geometry/convex_polygon_contains.hpp>
#include <atl/geometry/convex_polygon_tangents.hpp>
#include <atl/geometry/point.hpp>
#include <atl/geometry/polygon.hpp>
#include <atl/geometry/predicates.hpp>
#include <atl/geometry/segment.hpp>
#include <atl/types/alias.hpp>
#include <algorithm>
#include <array>
#include <catch2/catch.hpp>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <random>
#include <ranges>
#include <vector>
#include "../expect_abort.hpp"

namespace {
	using namespace atl::geometry;

	template<coordinate T>
	convex_tangents by_linear_scan(std::vector<point<T>> const &poly, point<T> const q) {
		auto const where = contains(poly, q);
		std::size_t const n = poly.size();
		CAPTURE(n, q.x, q.y, int(where));
		if (n == 0 || where == containment::inside) return {where, 0, 0};
		for (std::size_t i = 0; i < n; ++i)
			if (poly[i] == q) return {where, i, i};
		if (n == 1) return {where, 0, 0};
		if (where == containment::boundary) {
			for (std::size_t i = 0; i < n; ++i)
				if (contains(segment<T>{poly[i], poly[(i + 1) % n]}, q)) return {where, i, (i + 1) % n};
		}
		if (n == 2) {
			if (orientation(poly[0], poly[1], q) != 0) return {where, 0, 1};
			// Distances are safe here: all fixtures stay within the predicate bounds.
			auto const d0 = squared_distance(poly[0], q), d1 = squared_distance(poly[1], q);
			std::size_t const i = d0 < d1 ? 0 : 1;
			return {where, i, i};
		}
		convex_tangents result{where, n, n};
		for (std::size_t i = 0; i < n; ++i) {
			bool const is_visible = orientation(poly[i], poly[(i + 1) % n], q) < 0;
			bool const was_visible = orientation(poly[(i + n - 1) % n], poly[i], q) < 0;
			if (is_visible && !was_visible) result.first = i;
			if (!is_visible && was_visible) result.last = i;
		}
		REQUIRE(result.first < n);
		REQUIRE(result.last < n);
		return result;
	}

	template<coordinate T>
	void check_query(std::vector<point<T>> const &poly, point<T> const q) {
		auto const expected = by_linear_scan(poly, q);
		auto const actual = tangents_from(poly, q);
		CAPTURE(poly.size(), q.x, q.y, actual.first, actual.last, expected.first, expected.last);
		REQUIRE(contains_convex(poly, q) == expected.where);
		REQUIRE(actual.where == expected.where);
		REQUIRE(actual.first == expected.first);
		REQUIRE(actual.last == expected.last);
	}

	template<typename R, typename Q>
	concept can_query = requires(R &&r, Q q) {
		contains_convex(r, q);
		tangents_from(r, q);
	};
	static_assert(can_query<std::vector<point<atl::int64>>, point<int>>);
	static_assert(!can_query<std::vector<point<int>>, point<atl::int64>>);
	static_assert(!can_query<std::vector<point<int>>, point<double>>);
	static_assert(!can_query<std::vector<point<double>>, point<int>>);
}

TEST_CASE("convex polygon queries: exhaustive grid, cyclic starts and grazes", "[geometry]") {
	using namespace atl::geometry;
	for (auto poly : {std::vector<point<int>>{{0, 0}, {6, 0}, {6, 6}, {0, 6}},
					  std::vector<point<int>>{{0, 0}, {8, 0}, {0, 8}},
					  std::vector<point<int>>{{0, -4}, {4, 0}, {2, 4}, {-2, 4}, {-4, 0}}}) {
		for (std::size_t start = 0; start < poly.size(); ++start) {
			for (int x = -12; x <= 12; ++x)
				for (int y = -12; y <= 12; ++y) check_query(poly, point{x, y});
			std::ranges::rotate(poly, poly.begin() + 1);
		}
	}
	std::vector<point<int>> const square{{0, 0}, {6, 0}, {6, 6}, {0, 6}};
	// A graze at each end; the triangle query grazes both tangent edges.
	auto const right = tangents_from(square, {12, 0}), left = tangents_from(square, {-6, 0});
	CHECK(right.first == 1);
	CHECK(right.last == 2);
	CHECK(left.first == 3);
	CHECK(left.last == 0);
	std::vector<point<int>> const triangle{{0, 0}, {6, 0}, {0, 6}};
	auto const both = tangents_from(triangle, {6, 6});
	CHECK(both.first == 1);
	CHECK(both.last == 2);
	CHECK(both.where == containment::outside);
}

TEST_CASE("convex polygon queries: empty, points and directed segments", "[geometry]") {
	using namespace atl::geometry;
	for (auto const &poly : {std::vector<point<int>>{}, std::vector<point<int>>{{2, 2}},
							 std::vector<point<int>>{{0, 0}, {4, 4}}, std::vector<point<int>>{{4, 4}, {0, 0}},
							 std::vector<point<int>>{{0, 4}, {0, 0}}, std::vector<point<int>>{{4, 0}, {0, 0}}})
		for (int x = -3; x <= 7; ++x)
			for (int y = -3; y <= 7; ++y) check_query(poly, point{x, y});
	std::vector<point<atl::int64>> const poly{{0, 0}, {8, 0}, {0, 8}};
	CHECK(contains_convex(poly, {1, 2}) == containment::inside);
	CHECK(contains_convex(poly, point{1, 2}) == containment::inside);
	CHECK(tangents_from(poly, point{8, 8}).first == 1);
	CHECK(tangents_from(poly, {8, 8}).last == 2);
	CHECK(contains_convex(poly, {1, 2}, fast{}) == containment::inside);
	CHECK(tangents_from(poly, {8, 8}, approx{0.0}).last == 2);
	std::vector<point<atl::int16>> const narrow{{0, 0}, {8, 0}, {0, 8}};
	check_query(narrow, point<atl::int16>{1, 1});
	check_query(narrow, point<atl::int16>{8, 8});
	// A mutable transform supplies indexed prvalues rather than point references.
	auto values = poly | std::views::transform([](point<atl::int64> v) mutable { return v; });
	CHECK(contains_convex(values, {1, 2}) == containment::inside);
	CHECK(tangents_from(values, {8, 8}).last == 2);
}

TEST_CASE("convex polygon queries: random hulls, edge extensions and large coordinates", "[geometry]") {
	using namespace atl::geometry;
	std::mt19937_64 rng(0x5a91);
	for (atl::int64 const scale : {atl::int64(1), atl::int64(1'000'000'000), (atl::int64(1) << 60) / 100}) {
		for (int trial = 0; trial < 100; ++trial) {
			std::vector<point<atl::int64>> cloud;
			for (int i = 0; i < 100; ++i)
				cloud.push_back({(atl::int64(rng() % 101) - 50) * scale * 2, (atl::int64(rng() % 101) - 50) * scale * 2});
			auto poly = convex_hull(cloud);
			std::ranges::rotate(poly, poly.begin() + std::ptrdiff_t(rng() % poly.size()));
			for (int i = 0; i < 100; ++i)
				check_query(poly, point{(atl::int64(rng() % 601) - 300) * scale, (atl::int64(rng() % 601) - 300) * scale});
			for (std::size_t i = 0; i < poly.size(); ++i) {
				auto const a = poly[i], b = poly[(i + 1) % poly.size()];
				check_query(poly, a);
				check_query(poly, point{a.x / 2 + b.x / 2, a.y / 2 + b.y / 2});
				check_query(poly, point{2 * a.x - b.x, 2 * a.y - b.y});
				check_query(poly, point{2 * b.x - a.x, 2 * b.y - a.y});
			}
		}
	}
	// Near both documented int64 limits and the unrestricted int32 endpoints.
	atl::int64 const k = (atl::int64(1) << 62) - 1;
	std::vector<point<atl::int64>> const box{{-k, -k}, {k, -k}, {k, k}, {-k, k}};
	for (point<atl::int64> const q : {point<atl::int64>{0, 0}, {-k, 0}, {k, k}}) check_query(box, q);
	std::vector<point<atl::int64>> const sliver{{-k, -k}, {k - 1, k - 2}, {k, k}};
	for (point<atl::int64> const q : {point<atl::int64>{k, -k}, {-k, k}, {k - 2, k - 1}, {k - 1, k - 2}}) check_query(sliver, q);
	int const lo = std::numeric_limits<int>::min(), hi = std::numeric_limits<int>::max();
	std::vector<point<int>> const wide{{lo, lo}, {hi, lo}, {lo, hi}};
	for (point<int> const q : {point{hi, hi}, {0, 0}, {lo, lo}, {lo, hi}}) check_query(wide, q);
}

TEST_CASE("convex polygon queries: exact floating policy and cancellation", "[geometry]") {
	using namespace atl::geometry;
	std::mt19937 rng(91);
	for (int trial = 0; trial < 100; ++trial) {
		std::vector<point<double>> cloud;
		for (int i = 0; i < 100; ++i) cloud.push_back({double(int(rng() % 101) - 50) / 8, double(int(rng() % 101) - 50) / 8});
		auto const poly = convex_hull(cloud);
		for (int i = 0; i < 100; ++i) check_query(poly, point{double(int(rng() % 401) - 200) / 8, double(int(rng() % 401) - 200) / 8});
		for (std::size_t i = 0; i < poly.size(); ++i) {
			auto const a = poly[i], b = poly[(i + 1) % poly.size()];
			check_query(poly, a);
			check_query(poly, (a + b) * 0.5);
			check_query(poly, a * 2.0 - b);
			check_query(poly, b * 2.0 - a);
		}
	}
	double const k = 0x1p52;
	std::vector<point<double>> const thin{{0, 0}, {k, k - 1}, {k + 1, k}};
	for (point<double> const q : {point{1.0, 1.0}, {k, k}, {k, k - 1}, {k - 1, k - 2}}) check_query(thin, q);
	std::vector<point<float>> const floats{{0, 0}, {6, 0}, {0, 6}};
	for (point<float> const q : {point<float>{1, 1}, {6, 6}, {3, 3}, {0, 0}}) check_query(floats, q);
}

namespace {
	struct counting_policy : atl::geometry::exact {
		std::size_t *calls;
		atl::geometry::point<atl::int64> query;

		int orientation(atl::geometry::point<atl::int64> const a, atl::geometry::point<atl::int64> const b, atl::geometry::point<atl::int64> const c) const {
			// Validation's third arguments are vertices, never these queries.
			if (c == query) ++*calls;
			return atl::geometry::exact::orientation(a, b, c);
		}
	};
}

TEST_CASE("convex polygon queries: logarithmic query predicate count", "[geometry]") {
	using namespace atl::geometry;
	std::vector<point<atl::int64>> poly;
	for (atl::int64 i = -4096; i <= 4096; ++i) poly.push_back({i, i * i});
	for (point<atl::int64> const q : {point<atl::int64>{0, -1}, {0, 1}, {8192, 0}, {-8192, 0}, {0, 20'000'000}}) {
		std::size_t calls = 0;
		counting_policy const policy{{}, &calls, q};
		CHECK(contains_convex(poly, q, policy) == contains(poly, q));
		CHECK(calls <= 20);
		calls = 0;
		auto const result = tangents_from(poly, q, policy), expected = by_linear_scan(poly, q);
		CHECK(result.first == expected.first);
		CHECK(result.last == expected.last);
		CHECK(calls <= 50);
	}
}

TEST_CASE("convex polygon queries: asserted structural preconditions", "[geometry]") {
	using namespace atl::geometry;
	for (auto const &poly : {std::vector<point<int>>{{0, 0}, {0, 4}, {4, 0}},
							 std::vector<point<int>>{{0, 0}, {2, 0}, {4, 0}, {0, 4}},
							 std::vector<point<int>>{{0, 0}, {4, 0}, {4, 0}, {0, 4}},
							 std::vector<point<int>>{{0, 0}, {4, 0}, {1, 1}, {0, 4}}}) {
		REQUIRE(atl_test::aborts([&] { (void)contains_convex(poly, {1, 1}); }));
		REQUIRE(atl_test::aborts([&] { (void)tangents_from(poly, {6, 6}); }));
	}
}
