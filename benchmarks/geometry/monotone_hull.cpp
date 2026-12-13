/** @file
 * @brief Sorted hull insertion versus batch convex_hull; support search versus
 * a polygon scan and atl's Li Chao upper envelope of dual lines; tangent wrapper
 * versus tangents_from on the same non-owning view. Two million-point shapes
 * (uniform columns and a convex parabola) exercise small and large hulls.
 * Separate throughput rows build each hull, query a finished hull, and perform
 * one support query after each push. Rebuilding at every push is infeasible.
 * Every row is checked before timing; local measurements belong in the task
 * report, with CPU, compiler, flags and date, rather than the public guide.
 */
#include <atl/ds/li_chao_tree.hpp>
#include <atl/geometry/convex_hull.hpp>
#include <atl/geometry/convex_polygon_tangents.hpp>
#include <atl/geometry/monotone_hull.hpp>
#include <atl/geometry/point.hpp>
#include <atl/geometry/predicates.hpp>
#include <atl/types/alias.hpp>
#include <algorithm>
#include <catch2/catch.hpp>
#include <concepts>
#include <cstddef>
#include <functional>
#include <initializer_list>
#include <random>
#include <ranges>
#include <string>
#include <vector>

namespace {
	using namespace atl::geometry;
	using value = atl::int64;
	using cloud = std::vector<point<value>>;
	using envelope = atl::li_chao_tree<value, std::greater<>>;

	template<typename Call>
		requires std::invocable<Call &>
	void measure(std::string const &name, Call call) {
		BENCHMARK(std::string(name)) { return std::invoke(call); };
	}

	/** @brief Support by visiting all vertices; raw dot products fit int64 on these shapes. */
	value extreme_by_linear_scan(monotone_hull<value> const &h, value const t) {
		value best = value(dot(h.polygon()[0], point<value>{t, -1}));
		for (auto const p : h.polygon()) best = (std::max)(best, value(dot(p, point<value>{t, -1})));
		return best;
	}

	/** @brief Build a hull without querying between insertions. */
	monotone_hull<value> hull_by_push(cloud const &points) {
		monotone_hull<value> h;
		for (auto const p : points) h.push(p);
		return h;
	}

	/** @brief Stream dual lines and one query per insert; return a modular checksum. */
	atl::uint64 support_by_li_chao(cloud const &points, std::vector<value> const &queries) {
		envelope tree(queries);
		atl::uint64 checksum = 0;
		for (std::size_t i = 0; i < points.size(); ++i) {
			tree.insert(points[i].x, -points[i].y);
			checksum += atl::uint64(tree.query(queries[i % queries.size()]).value());
		}
		return checksum;
	}

	/** @brief Stream points and one support search per insert; return the same checksum. */
	atl::uint64 support_by_monotone_hull(cloud const &points, std::vector<value> const &queries) {
		monotone_hull<value> h;
		atl::uint64 checksum = 0;
		for (std::size_t i = 0; i < points.size(); ++i) {
			h.push(points[i]);
			point<value> const d{queries[i % queries.size()], -1};
			checksum += atl::uint64(dot(h.polygon()[h.extreme(d)], d));
		}
		return checksum;
	}
}

TEST_CASE("monotone hull benchmarks", "[geometry]") {
	constexpr std::size_t n = 1'000'000;
	std::mt19937_64 rng(71);
	std::vector<value> queries;
	for (value i = 0; i < 64; ++i) queries.push_back(-1'000'000 + i * 31'250);
	for (bool const is_parabola : {false, true}) {
		cloud points;
		points.reserve(n);
		for (std::size_t i = 0; i < n; ++i) {
			value const x = value(i / (is_parabola ? 1 : 4)) - 500'000;
			value const y = is_parabola ? x * x : value(rng() % 2'000'001) - 1'000'000;
			points.push_back({x, y});
		}
		auto const h = hull_by_push(points);
		auto const expected = convex_hull(points);
		REQUIRE(std::ranges::equal(h.polygon(), expected));
		REQUIRE(h.points_pushed() == n);
		std::string const shape = is_parabola ? ", parabola 1e6" : ", uniform equal-x columns 1e6";
		measure("push" + shape, [&] { return hull_by_push(points); });
		measure("build by convex_hull" + shape, [&] { return convex_hull(points); });

		envelope tree(queries);
		for (auto const p : points) tree.insert(p.x, -p.y);
		for (value const t : queries) {
			value const best = value(dot(h.polygon()[h.extreme({t, -1})], point<value>{t, -1}));
			REQUIRE(best == extreme_by_linear_scan(h, t));
			REQUIRE(best == tree.query(t).value());
		}
		auto const query_all = [&]<typename Call>(Call call)
			requires std::invocable<Call &, value>
		{
			atl::uint64 checksum = 0;
			for (value const t : queries) checksum += atl::uint64(std::invoke(call, t));
			return checksum;
		};
		measure("extreme, 64 queries" + shape, [&] {
			return query_all([&](value t) { return value(dot(h.polygon()[h.extreme({t, -1})], point<value>{t, -1})); });
		});
		measure("extreme by linear scan, 64 queries" + shape, [&] {
			return query_all([&](value t) { return extreme_by_linear_scan(h, t); });
		});
		measure("extreme by Li Chao, 64 queries" + shape, [&] {
			return query_all([&](value t) { return tree.query(t).value(); });
		});

		// Validate every prefix independently against the dual envelope, before
		// timing either streaming row; both evaluate x*t-y without overflow.
		monotone_hull<value> prefix;
		envelope prefix_tree(queries);
		for (std::size_t i = 0; i < points.size(); ++i) {
			auto const p = points[i];
			prefix.push(p);
			prefix_tree.insert(p.x, -p.y);
			point<value> const d{queries[i % queries.size()], -1};
			REQUIRE(value(dot(prefix.polygon()[prefix.extreme(d)], d)) == prefix_tree.query(d.x).value());
		}
		REQUIRE(support_by_monotone_hull(points, queries) == support_by_li_chao(points, queries));
		measure("push and extreme after each push" + shape, [&] { return support_by_monotone_hull(points, queries); });
		measure("push and extreme by Li Chao after each push" + shape, [&] { return support_by_li_chao(points, queries); });

		cloud query_points;
		for (value const t : queries) query_points.push_back({t, -1'000'000});
		for (auto const q : query_points) {
			auto const direct = tangents_from(h.polygon(), q), wrapped = h.tangents(q), reference = tangents_from(expected, q);
			REQUIRE(wrapped.where == reference.where);
			REQUIRE(wrapped.first == reference.first);
			REQUIRE(wrapped.last == reference.last);
			REQUIRE(direct.where == reference.where);
			REQUIRE(direct.first == reference.first);
			REQUIRE(direct.last == reference.last);
		}
		auto const tangents_all = [&]<typename Call>(Call call)
			requires std::invocable<Call &, point<value>>
		{
			std::size_t checksum = 0;
			for (auto const q : query_points) {
				auto const r = std::invoke(call, q);
				checksum += r.first + r.last + std::size_t(int(r.where) + 1);
			}
			return checksum;
		};
		measure("tangents, 64 queries" + shape, [&] { return tangents_all([&](auto q) { return h.tangents(q); }); });
		measure("tangents by tangents_from on view, 64 queries" + shape, [&] { return tangents_all([&](auto q) { return tangents_from(h.polygon(), q); }); });
	}
}
