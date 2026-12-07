/** @file
 * @brief Convex query throughput: fan containment versus general linear contains,
 * and two binary visibility transitions versus a linear edge scan. Each row
 * processes the same mixed inside/outside queries on strict integer circle hulls
 * of 1e3, 1e4, 1e5 and 1e6 vertices. No measurements recorded; build-only coverage.
 */
#include <atl/geometry/convex_hull.hpp>
#include <atl/geometry/convex_polygon_contains.hpp>
#include <atl/geometry/convex_polygon_tangents.hpp>
#include <atl/geometry/point.hpp>
#include <atl/geometry/polygon.hpp>
#include <atl/geometry/predicates.hpp>
#include <atl/types/alias.hpp>
#include <array>
#include <catch2/catch.hpp>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <functional>
#include <string>
#include <vector>

namespace {
	using namespace atl::geometry;
	using polygon = std::vector<point<atl::int64>>;

	/** @brief Finds tangent endpoints by visiting every edge after linear containment. */
	convex_tangents tangents_from_by_linear_scan(polygon const &poly, point<atl::int64> const q) {
		auto const where = contains(poly, q);
		convex_tangents result{where, 0, 0};
		if (where != containment::outside) return result;
		bool was_visible = orientation(poly.back(), poly.front(), q) < 0;
		for (std::size_t i = 0; i < poly.size(); ++i) {
			bool const is_visible = orientation(poly[i], poly[(i + 1) % poly.size()], q) < 0;
			if (is_visible && !was_visible) result.first = i;
			if (!is_visible && was_visible) result.last = i;
			was_visible = is_visible;
		}
		return result;
	}

	template<typename Call>
		requires std::invocable<Call &, point<atl::int64>>
	void measure(std::string const &name, std::array<point<atl::int64>, 16> const &queries, Call call) {
		BENCHMARK(std::string(name)) {
			std::size_t checksum = 0;
			for (auto const q : queries) checksum += std::invoke(call, q);
			return checksum;
		};
	}
}

TEST_CASE("convex polygon query benchmarks", "[geometry]") {
	using namespace atl::geometry;
	constexpr double radius = 1e15;
	std::array<point<atl::int64>, 16> queries{};
	for (std::size_t i = 0; i < queries.size(); ++i) {
		double const angle = double(i) * 6.283185307179586 / double(queries.size());
		double const distance = i % 2 == 0 ? radius * 0.5 : radius * 1.5;
		queries[i] = {atl::int64(std::llround(distance * std::cos(angle))), atl::int64(std::llround(distance * std::sin(angle)))};
	}
	for (std::size_t const n : {std::size_t(1'000), std::size_t(10'000), std::size_t(100'000), std::size_t(1'000'000)}) {
		polygon cloud(n);
		for (std::size_t i = 0; i < n; ++i) {
			double const angle = double(i) * 6.283185307179586 / double(n);
			cloud[i] = {atl::int64(std::llround(radius * std::cos(angle))), atl::int64(std::llround(radius * std::sin(angle)))};
		}
		auto const poly = convex_hull(cloud);
		REQUIRE(poly.size() == n);
		for (auto const q : queries) {
			REQUIRE(contains_convex(poly, q) == contains(poly, q));
			auto const result = tangents_from(poly, q), reference = tangents_from_by_linear_scan(poly, q);
			REQUIRE(result.where == reference.where);
			REQUIRE(result.first == reference.first);
			REQUIRE(result.last == reference.last);
		}
		auto const suffix = ", n=" + std::to_string(n) + ", 16 mixed queries";
		measure("contains_convex" + suffix, queries, [&](auto const q) { return std::size_t(int(contains_convex(poly, q)) + 1); });
		measure("contains_convex by linear contains" + suffix, queries, [&](auto const q) { return std::size_t(int(contains(poly, q)) + 1); });
		measure("tangents_from" + suffix, queries, [&](auto const q) {
			auto const r = tangents_from(poly, q);
			return r.first + r.last + std::size_t(int(r.where) + 1);
		});
		measure("tangents_from by linear scan" + suffix, queries, [&](auto const q) {
			auto const r = tangents_from_by_linear_scan(poly, q);
			return r.first + r.last + std::size_t(int(r.where) + 1);
		});
	}
}
