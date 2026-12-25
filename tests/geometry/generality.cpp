#include <atl/geometry/calipers.hpp>
#include <atl/geometry/circle.hpp>
#include <atl/geometry/closest_pair.hpp>
#include <atl/geometry/convex_hull.hpp>
#include <atl/geometry/convex_polygon_operations.hpp>
#include <atl/geometry/line.hpp>
#include <atl/geometry/manhattan_mst.hpp>
#include <atl/geometry/point.hpp>
#include <atl/geometry/polygon.hpp>
#include <atl/geometry/predicates.hpp>
#include <atl/geometry/segment.hpp>
#include <atl/geometry/triangulation.hpp>
#include <atl/types/alias.hpp>
#include <algorithm>
#include <catch2/catch.hpp>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <iterator>
#include <ranges>
#include <vector>

// The generality rules of the geometry library: internal calls are qualified
// (a user's overloads found through ADL never replace them), ranges are
// consumed through std::ranges and converted to their point type once, and a
// few type-level contracts (coordinate, approx, sign) hold.

namespace {
	using atl::geometry::point;
	using pt = point<int>;
}

namespace user {
	// A totally ordered value that cannot be copied.
	struct fixed {
		int value;

		constexpr explicit fixed(int const v) : value(v) {}

		fixed(fixed const &) = delete;
		friend constexpr auto operator<=>(fixed const &, fixed const &) = default;
	};

	// A policy whose namespace declares exact-match overloads of library names:
	// found by an unqualified internal call they would give wrong answers.
	struct policy : atl::geometry::exact {};

	inline bool intersects(atl::geometry::segment<int> const &, atl::geometry::segment<int> const &, policy) { return false; }

	inline atl::geometry::side side_of(atl::geometry::line<int> const &, pt const &, policy) { return atl::geometry::side::on; }

	inline atl::geometry::containment contains(atl::geometry::segment<int> const &, pt const &, policy) {
		return atl::geometry::containment::outside;
	}

	// A range type whose namespace declares same-named non-template functions.
	struct cloud : std::vector<pt> {
		using std::vector<pt>::vector;
	};

	inline atl::int64 polygon_area2(cloud &) { return 999; }

	inline std::vector<atl::geometry::vertex_index> convex_hull_indices(cloud &, atl::geometry::exact) { return {}; }

	// Elements read through a proxy reference that shadows the point members.
	struct shadow : pt {
		int x = 777, y = 777;

		shadow(pt const p) : pt(p) {}
	};

	inline std::size_t reads = 0;

	struct iterator {
		using value_type = pt;
		using difference_type = std::ptrdiff_t;
		pt const *p = nullptr;

		shadow operator*() const {
			++reads;
			return shadow(*p);
		}

		shadow operator[](difference_type const n) const {
			++reads;
			return shadow(p[n]);
		}

		iterator &operator++() { return ++p, *this; }

		iterator operator++(int) { return iterator{p++}; }

		iterator &operator--() { return --p, *this; }

		iterator operator--(int) { return iterator{p--}; }

		iterator &operator+=(difference_type const n) { return p += n, *this; }

		iterator &operator-=(difference_type const n) { return p -= n, *this; }

		friend iterator operator+(iterator const a, difference_type const n) { return iterator{a.p + n}; }

		friend iterator operator+(difference_type const n, iterator const a) { return iterator{a.p + n}; }

		friend iterator operator-(iterator const a, difference_type const n) { return iterator{a.p - n}; }

		friend difference_type operator-(iterator const a, iterator const b) { return a.p - b.p; }

		friend bool operator==(iterator const a, iterator const b) { return a.p == b.p; }

		friend auto operator<=>(iterator const a, iterator const b) { return a.p <=> b.p; }
	};

	struct proxy_points {
		std::vector<pt> data;

		iterator begin() const { return iterator{data.data()}; }

		iterator end() const { return iterator{data.data() + data.size()}; }

		std::size_t size() const { return data.size(); }
	};
}

TEST_CASE("generality: coordinate rejects cv-qualified types", "[geometry]") {
	STATIC_REQUIRE(atl::geometry::coordinate<int>);
	STATIC_REQUIRE(!atl::geometry::coordinate<int const>);
	STATIC_REQUIRE(!atl::geometry::coordinate<double const>);
	STATIC_REQUIRE(!atl::geometry::coordinate<atl::int64 volatile>);
}

TEST_CASE("generality: approx has no default tolerance", "[geometry]") {
	STATIC_REQUIRE(!std::default_initializable<atl::geometry::approx>);
	STATIC_REQUIRE(std::constructible_from<atl::geometry::approx, double>);
	CHECK(atl::geometry::approx{0.5}.sign(0.25) == 0);
}

TEST_CASE("generality: sign policies take a non-copyable value", "[geometry]") {
	STATIC_REQUIRE(atl::geometry::exact{}.sign(user::fixed(-4)) == -1);
	STATIC_REQUIRE(atl::geometry::fast{}.sign(user::fixed(0)) == 0);
}

TEST_CASE("generality: a user policy cannot hijack the internal calls", "[geometry]") {
	using atl::geometry::line;
	using atl::geometry::segment;
	// proper crossing: (0,0)-(4,4) and (0,4)-(4,0)
	auto const crossing = atl::geometry::intersection(segment<int>{{0, 0}, {4, 4}}, segment<int>{{0, 4}, {4, 0}}, user::policy{});
	CHECK(crossing.kind == atl::geometry::intersection_kind::at_point);
	CHECK(crossing.at.x == 2.0);
	CHECK(atl::geometry::intersects(line<int>{{0, 0}, {1, 0}}, segment<int>{{0, 1}, {0, -1}}, user::policy{}));
	std::vector<pt> const square{{0, 0}, {4, 0}, {4, 4}, {0, 4}};
	CHECK(atl::geometry::contains(square, pt{2, 2}, user::policy{}) == atl::geometry::containment::inside);
	CHECK(atl::geometry::contains(square, pt{4, 2}, user::policy{}) == atl::geometry::containment::boundary);
}

TEST_CASE("generality: a user range type cannot hijack the internal calls", "[geometry]") {
	user::cloud triangle{{0, 0}, {4, 0}, {0, 4}};
	CHECK(atl::geometry::polygon_area(triangle) == 8.0);
	user::cloud points{{0, 0}, {5, 0}, {5, 5}, {0, 5}, {2, 2}};
	auto const far = atl::geometry::farthest_pair(points);
	auto const d = atl::geometry::squared_distance(far[0], far[1]);
	CHECK(d == 50);
}

TEST_CASE("generality: proxy-reference ranges are converted to the point type", "[geometry]") {
	std::vector<pt> const square{{0, 0}, {4, 0}, {4, 4}, {0, 4}, {2, 2}, {1, 3}};
	user::proxy_points const range{square};
	STATIC_REQUIRE(atl::geometry::vertex_range<user::proxy_points>);
	auto const hull = atl::geometry::convex_hull(range);
	CHECK(hull == atl::geometry::convex_hull(square));
	CHECK(atl::geometry::closest_pair(range) == atl::geometry::closest_pair(square));
	CHECK(atl::geometry::manhattan_mst(range) == atl::geometry::manhattan_mst(square));
	CHECK(atl::geometry::polygon_area2(user::proxy_points{{{0, 0}, {4, 0}, {4, 4}, {0, 4}}}) == 32);
	auto const circle = atl::geometry::minimum_enclosing_circle(range);
	CHECK(circle.radius == Catch::Approx(std::sqrt(8.0)).margin(1e-9));
}

#ifndef ATL_ASSERT
TEST_CASE("generality: assertion-only validation reads nothing", "[geometry]") {
	user::proxy_points const two{{{0, 0}, {1, 1}}};
	user::reads = 0;
	CHECK(atl::geometry::triangulation_of(two).triangles.empty());
	CHECK(atl::geometry::triangulation_of_by_ear_clipping(two).triangles.empty());
	CHECK(user::reads == 0);
}
#endif

TEST_CASE("generality: far point circles keep a valid common tangent", "[geometry]") {
	using atl::geometry::circle;
	constexpr atl::int64 far = atl::int64(1) << 60;
	auto const lines = atl::geometry::common_tangents(circle<atl::int64>{{far, 0}, 0}, circle<atl::int64>{{far + 1, 0}, 0});
	REQUIRE(lines.size() == 1);
	CHECK(lines[0].a != lines[0].b);
}

TEST_CASE("generality: a point circle on a line intersects at its center", "[geometry]") {
	using atl::geometry::circle;
	using atl::geometry::line;
	auto const hits = atl::geometry::intersection(circle<int>{{0, 0}, 0}, line<int>{{-1, 0}, {48, 0}});
	REQUIRE(hits.size() == 1);
	CHECK(hits[0].x == 0.0);
	CHECK(hits[0].y == 0.0);
}

TEST_CASE("generality: approx segment overlap stays inside both segments", "[geometry]") {
	using atl::geometry::segment;
	constexpr double h = 0x1p-7;
	atl::geometry::approx const policy{2 * h * h};
	segment<double> const s{{-h, 0}, {h, 0}}, t{{0, 0}, {0, h}};
	auto const r = atl::geometry::intersection(s, t, policy);
	REQUIRE(r.kind == atl::geometry::intersection_kind::at_point);
	CHECK(atl::geometry::contains(s, point<double>{r.at.x, r.at.y}, policy));
	CHECK(atl::geometry::contains(t, point<double>{r.at.x, r.at.y}, policy));
}

TEST_CASE("generality: rectangle area survives tiny coordinates", "[geometry]") {
	constexpr double s = 0x1p-254, t = 0x1p-286;
	std::vector<point<double>> const poly{{0, 0}, {s - t, 0}, {s, t}, {s, s}, {0, s}};
	auto const corners = atl::geometry::min_area_enclosing_rectangle(poly);
	double lo_x = corners[0].x, hi_x = corners[0].x, lo_y = corners[0].y, hi_y = corners[0].y;
	for (auto const c : corners) {
		lo_x = std::min(lo_x, c.x);
		hi_x = std::max(hi_x, c.x);
		lo_y = std::min(lo_y, c.y);
		hi_y = std::max(hi_y, c.y);
	}
	CHECK((hi_x - lo_x) * (hi_y - lo_y) == Catch::Approx(s * s).epsilon(1e-6));
}

TEST_CASE("generality: contact segment endpoints stay in lexicographic order above 2^53", "[geometry]") {
	constexpr atl::int64 far = atl::int64(1) << 60;
	std::vector<point<atl::int64>> const segment{{far, 1}, {far + 1, 0}};
	auto const out = atl::geometry::intersection_of_convex_polygons(segment, segment);
	REQUIRE(out.size() == 2);
	CHECK(out[0] < out[1]);
}
