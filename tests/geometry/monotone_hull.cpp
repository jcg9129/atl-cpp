#include <atl/geometry/calipers.hpp>
#include <atl/geometry/convex_hull.hpp>
#include <atl/geometry/convex_polygon_contains.hpp>
#include <atl/geometry/convex_polygon_tangents.hpp>
#include <atl/geometry/monotone_hull.hpp>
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
#include <initializer_list>
#include <limits>
#include <random>
#include <ranges>
#include <stdexcept>
#include <utility>
#include <vector>
#include "../expect_abort.hpp"

namespace {
	using namespace atl::geometry;

	template<coordinate T>
	void check_extreme(monotone_hull<T> const &h, std::vector<point<T>> const &prefix, point<T> const d) {
		point<T> best = prefix.front();
		for (auto const p : prefix) {
			int const order = exact{}.cross_sign(point<T>{d.y, 0}, point<T>{0, d.x}, best, p);
			if (order < 0 || (order == 0 && p < best)) best = p;
		}
		CAPTURE(d.x, d.y, h.size(), prefix.size());
		REQUIRE(h.polygon()[h.extreme(d)] == best);
	}

	template<coordinate T>
	void check_query(monotone_hull<T> const &h, std::vector<point<T>> const &poly, point<T> const q) {
		auto const actual = h.tangents(q), on_view = tangents_from(h.polygon(), q), on_vector = tangents_from(poly, q);
		auto const where = atl::geometry::contains(poly, q);
		REQUIRE(h.contains(q) == where);
		REQUIRE(contains_convex(h.polygon(), q) == where);
		REQUIRE(actual.where == where);
		REQUIRE(actual.first == on_view.first);
		REQUIRE(actual.last == on_view.last);
		REQUIRE(actual.first == on_vector.first);
		REQUIRE(actual.last == on_vector.last);
		if (poly.empty() || where == containment::inside) return;
		std::size_t const n = poly.size();
		for (std::size_t i = 0; i < n; ++i) {
			if (poly[i] == q) {
				REQUIRE(actual.first == i);
				REQUIRE(actual.last == i);
				return;
			}
		}
		if (n == 1) {
			REQUIRE(actual.first == 0);
			REQUIRE(actual.last == 0);
			return;
		}
		if (where == containment::boundary) {
			for (std::size_t i = 0; i < n; ++i)
				if (atl::geometry::contains(segment<T>{poly[i], poly[(i + 1) % n]}, q)) {
					REQUIRE(actual.first == i);
					REQUIRE(actual.last == (i + 1) % n);
					return;
				}
		}
		if (n == 2) {
			if (orientation(poly[0], poly[1], q) != 0) {
				REQUIRE(actual.first == 0);
				REQUIRE(actual.last == 1);
			} else {
				std::size_t const nearest = q < poly[0] ? 0 : 1;
				REQUIRE(actual.first == nearest);
				REQUIRE(actual.last == nearest);
			}
			return;
		}
		for (std::size_t i = 0; i < n; ++i) {
			bool const visible = orientation(poly[i], poly[(i + 1) % n], q) < 0;
			bool const previous = orientation(poly[(i + n - 1) % n], poly[i], q) < 0;
			if (visible && !previous) REQUIRE(actual.first == i);
			if (!visible && previous) REQUIRE(actual.last == i);
		}
	}

	template<coordinate T>
	void check_prefixes(std::vector<point<T>> const &input, bool const check_edge_directions = true) {
		monotone_hull<T> h;
		std::vector<point<T>> prefix;
		check_query(h, prefix, {0, 0});
		for (auto const q : input) {
			h.push(q);
			prefix.push_back(q);
			auto const poly = convex_hull(prefix);
			CAPTURE(prefix.size(), q.x, q.y);
			REQUIRE(std::ranges::equal(h.polygon(), poly));
			REQUIRE(std::ranges::equal(h.polygon_ids(), convex_hull_indices(prefix)));
			REQUIRE(h.points_pushed() == prefix.size());
			REQUIRE(h.size() == poly.size());
			REQUIRE(h.empty() == poly.empty());
			for (std::size_t i = 0; i < h.upper().size(); ++i) REQUIRE(h.upper()[i] == prefix[h.upper_ids()[i]]);
			for (std::size_t i = 0; i < h.lower().size(); ++i) REQUIRE(h.lower()[i] == prefix[h.lower_ids()[i]]);
			// Compare the chains with the two lexicographic runs of Andrew's output.
			auto const top = std::size_t(std::ranges::max_element(poly) - poly.begin());
			REQUIRE(h.lower().size() == top + 1);
			for (std::size_t i = 0; i <= top; ++i) REQUIRE(h.lower()[i] == poly[i]);
			REQUIRE(h.upper().front() == poly[0]);
			for (std::size_t i = 1; i < h.upper().size(); ++i) REQUIRE(h.upper()[i] == poly[poly.size() - i]);
			for (point<T> const d : {point<T>{1, 0}, {0, 1}, {-1, 0}, {0, -1}, {1, 1}, {1, -1}, {-1, 1}, {-1, -1}, {2, 1}, {-2, 1}, {1, 2}, {1, -2}}) check_extreme(h, prefix, d);
			if (check_edge_directions && poly.size() > 1)
				for (std::size_t i = 0; i < poly.size(); ++i) {
					auto const edge = poly[(i + 1) % poly.size()] - poly[i];
					check_extreme(h, prefix, point<T>{edge.y, T(-edge.x)});
					check_extreme(h, prefix, point<T>{T(-edge.y), edge.x});
				}
			for (point<T> const query : {q, point<T>{0, 0}, {3, 2}, {-15, 4}, {15, -4}}) check_query(h, poly, query);
			if (prefix.size() % 11 == 0) {
				std::vector<antipodal_event> from_view, from_vector;
				for (auto const e : antipodal_view(h.polygon())) from_view.push_back(e);
				for (auto const e : antipodal_view(poly)) from_vector.push_back(e);
				REQUIRE(from_view == from_vector);
			}
		}
		monotone_hull<T> const bulk(input);
		REQUIRE(std::ranges::equal(bulk.polygon(), h.polygon()));
		REQUIRE(std::ranges::equal(bulk.polygon_ids(), h.polygon_ids()));
	}

	struct throwing_policy : exact {
		bool const *should_throw;

		constexpr explicit throwing_policy(bool const &flag) : should_throw(&flag) {}

		template<coordinate T>
		constexpr int orientation(point<T> a, point<T> b, point<T> c) const {
			if (*should_throw) throw std::runtime_error("predicate");
			return exact::orientation(a, b, c);
		}
	};
}

TEST_CASE("monotone hull: first and last columns, duplicates and collinear inputs", "[geometry]") {
	check_prefixes<int>({});
	for (auto const &input : {std::vector<point<int>>{{0, 2}, {0, 0}, {1, 1}},
							  std::vector<point<int>>{{0, 2}, {0, 0}, {0, 1}, {0, 3}, {0, -1}, {0, -1}, {0, 3}, {1, 1}, {1, 5}, {1, -5}, {1, 0}, {1, -5}, {2, 2}},
							  std::vector<point<int>>{{0, 0}, {0, 0}, {1, 1}, {1, 1}, {2, 2}, {3, 3}},
							  std::vector<point<int>>{{0, 0}, {0, 0}, {0, 0}},
							  std::vector<point<int>>{{0, 0}, {0, 6}, {1, 0}, {1, 6}, {2, 6}, {2, 0}, {2, 3}}}) check_prefixes(input);
	std::array ys{-2, -1, 0, 1, 2};
	do {
		std::vector<point<int>> input;
		for (int const y : ys) input.push_back({0, y});
		for (int const y : ys) input.push_back({1, y});
		for (int const y : ys) input.push_back({2, -y});
		check_prefixes(input);
	} while (std::ranges::next_permutation(ys).found);
}

TEST_CASE("monotone hull: random int64 and double prefixes in x order", "[geometry]") {
	std::mt19937_64 rng(0x7e41);
	for (int trial = 0; trial < 60; ++trial) {
		std::vector<point<atl::int64>> input;
		for (int i = 0; i < 90; ++i) input.push_back({atl::int64(rng() % 15) - 7, atl::int64(rng() % 21) - 10});
		std::ranges::stable_sort(input, {}, &point<atl::int64>::x);
		check_prefixes(input);
		std::vector<point<double>> floating;
		for (auto const p : input) floating.push_back({double(p.x) / 4, double(p.y) / 4});
		check_prefixes(floating);
		for (auto &p : floating)
			if (p.y != 0) p.y = std::nextafter(p.y, trial % 2 == 0 ? 100.0 : -100.0);
		check_prefixes(floating);
	}
}

TEST_CASE("monotone hull: all edge support ties and exact floating differences", "[geometry]") {
	std::vector<point<int>> cloud{{-6, -2}, {-6, 2}, {-4, -5}, {-4, 5}, {0, -6}, {0, 6}, {4, -5}, {4, 5}, {6, 2}, {6, -2}};
	check_prefixes(cloud);
	// Subtracting b-a in double loses the low bit, creating a false support tie.
	monotone_hull<double> h;
	h.push({-1, 0});
	h.push({0x1p53, 1});
	REQUIRE(h.extreme({1, -0x1p53}) == 1);
	check_extreme(h, {{-1, 0}, {0x1p53, 1}}, {1, -0x1p53});
	monotone_hull<int> narrow;
	narrow.push({std::numeric_limits<int>::min(), 0});
	narrow.push({std::numeric_limits<int>::max(), 1});
	REQUIRE(narrow.extreme({std::numeric_limits<int>::min(), 1}) == 0);
	REQUIRE(narrow.extreme({0, std::numeric_limits<int>::min()}) == 0);
	atl::int64 const k = (atl::int64(1) << 62) - 1;
	std::vector<point<atl::int64>> const wide{{-k, k}, {-k, -k}, {-k, 0}, {0, 0}, {k, k}, {k, -k}, {k, 0}, {k, k}};
	check_prefixes(wide, false);
	monotone_hull<atl::int64> const bound(wide);
	for (point<atl::int64> const d : {point<atl::int64>{k, k}, {k, -k}, {-k, k}, {-k, -k}}) check_extreme(bound, wide, d);
}

TEST_CASE("monotone hull: copies, moves, reserve and throwing predicates", "[geometry]") {
	monotone_hull<int> h;
	h.reserve(20);
	h.push({0, 0});
	h.push({1, 1});
	auto const saved = h.polygon();
	auto copy = h;
	copy.push({2, 0});
	REQUIRE(saved.size() == 2);
	h = copy;
	REQUIRE(std::ranges::equal(h.polygon(), copy.polygon()));
	auto const &self = std::as_const(h);
	h = self;
	REQUIRE(h.size() == 3);
	auto moved = std::move(copy);
	REQUIRE(copy.empty());
	REQUIRE(copy.points_pushed() == 0);
	copy.push({-2, 0});
	REQUIRE(copy.size() == 1);
	h = std::move(moved);
	REQUIRE(moved.empty());
	REQUIRE(h.points_pushed() == 3);
	bool should_throw = false;
	monotone_hull<int, throwing_policy> guarded{throwing_policy{should_throw}};
	guarded.push({0, 0});
	guarded.push({1, 1});
	should_throw = true;
	REQUIRE_THROWS_AS(guarded.push({2, 0}), std::runtime_error);
	REQUIRE(guarded.points_pushed() == 2);
	REQUIRE(guarded.upper().size() == guarded.upper_ids().size());
	REQUIRE(guarded.lower().size() == guarded.lower_ids().size());
	REQUIRE(guarded.polygon()[1] == point{1, 1});
	should_throw = false;
	guarded.push({2, 0});
	REQUIRE(guarded.size() == 3);
}

TEST_CASE("monotone hull: precondition and generation assertions", "[geometry][assert]") {
	using atl_test::aborts;
	REQUIRE(aborts([] { monotone_hull<int> h; h.push({1, 1}); h.push({0, 2}); }));
	REQUIRE(aborts([] { monotone_hull<int> h; (void)h.extreme({1, 0}); }));
	REQUIRE(aborts([] { monotone_hull<int> h; h.push({0, 0}); (void)h.extreme({0, 0}); }));
	REQUIRE(aborts([] { monotone_hull<int> h; h.push({0, 0}); auto v = h.polygon(); h.push({0, 0}); (void)v[0]; }));
	REQUIRE(aborts([] { monotone_hull<int> h; h.push({0, 0}); auto v = h.polygon_ids(); h.reserve(0); (void)v.size(); }));
	REQUIRE(aborts([] { monotone_hull<int> h; h.push({0, 0}); auto it = h.polygon().begin(); h.push({1, 0}); (void)*it; }));
	REQUIRE(aborts([] { monotone_hull<int> h; h.push({0, 0}); auto v = h.polygon(); h = monotone_hull<int>{}; (void)v.begin(); }));
	REQUIRE(aborts([] { monotone_hull<int> h; h.push({0, 0}); auto v = h.polygon(); auto copy = h; h = copy; (void)v.end(); }));
	REQUIRE(aborts([] { monotone_hull<int> h; h.push({0, 0}); auto v = h.polygon(); auto moved = std::move(h); (void)v[0]; (void)moved; }));
	REQUIRE(aborts([] { monotone_hull<atl::int64> h; h.push({atl::int64(1) << 62, 0}); }));
	REQUIRE(aborts([] { monotone_hull<atl::int64> h; h.push({0, 0}); (void)h.extreme({atl::int64(1) << 62, 0}); }));
}

namespace {
	struct predicate_counts : atl::geometry::exact {
		std::size_t *turns;
		std::size_t *comparisons;

		int orientation(point<atl::int64> const a, point<atl::int64> const b, point<atl::int64> const c) const {
			++*turns;
			return exact::orientation(a, b, c);
		}

		int cross_sign(point<atl::int64> const a, point<atl::int64> const b, point<atl::int64> const c, point<atl::int64> const d) const {
			++*comparisons;
			return exact::cross_sign(a, b, c, d);
		}
	};
}

TEST_CASE("monotone hull: linear total turns and logarithmic support predicates", "[geometry]") {
	using namespace atl::geometry;
	std::size_t turns = 0, comparisons = 0;
	monotone_hull<atl::int64, predicate_counts> h(predicate_counts{{}, &turns, &comparisons});
	for (atl::int64 x = -4096; x <= 4096; ++x) h.push({x, x * x});
	REQUIRE(h.size() == 8193);
	REQUIRE(turns < 4 * h.points_pushed());
	for (atl::int64 t = -8192; t <= 8192; t += 17) {
		comparisons = 0;
		auto const q = h.polygon()[h.extreme({t, -1})];
		// The nearest integer to t/2 minimizes x*x-t*x; odd t ties choose smaller x.
		atl::int64 const x = t >= 0 ? t / 2 : (t - 1) / 2;
		REQUIRE(q == point<atl::int64>{x, x * x});
		REQUIRE(comparisons <= 14);
	}
	for (point<atl::int64> const d : {point<atl::int64>{1, 0}, {-1, 0}}) {
		comparisons = 0;
		(void)h.extreme(d);
		REQUIRE(comparisons == 0);
	}
	// Replacing an unsorted active column also has a linear total turn count.
	turns = 0;
	monotone_hull<atl::int64, predicate_counts> columns(predicate_counts{{}, &turns, &comparisons});
	for (atl::int64 x = 0; x < 200; ++x)
		for (atl::int64 y = 1; y <= 30; ++y) {
			columns.push({x, y});
			columns.push({x, -y});
		}
	REQUIRE(turns < 8 * columns.points_pushed());
}
