#include <atl/geometry/box.hpp>
#include <atl/geometry/calipers.hpp>
#include <atl/geometry/circle.hpp>
#include <atl/geometry/closest_pair.hpp>
#include <atl/geometry/convex_hull.hpp>
#include <atl/geometry/convex_polygon_operations.hpp>
#include <atl/geometry/delaunay.hpp>
#include <atl/geometry/line.hpp>
#include <atl/geometry/manhattan_mst.hpp>
#include <atl/geometry/monotone_hull.hpp>
#include <atl/geometry/point.hpp>
#include <atl/geometry/polygon.hpp>
#include <atl/geometry/polygon_overlay.hpp>
#include <atl/geometry/predicates.hpp>
#include <atl/geometry/radial_sweep.hpp>
#include <atl/geometry/segment.hpp>
#include <atl/geometry/segment_intersections.hpp>
#include <atl/geometry/triangulation.hpp>
#include <atl/types/alias.hpp>
#include <algorithm>
#include <catch2/catch.hpp>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <deque>
#include <functional>
#include <iterator>
#include <ranges>
#include <type_traits>
#include <utility>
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

	inline int validation_calls = 0;

	inline void check_delaunay_input(cloud &) { ++validation_calls; }

	inline void check_operation_bounds(cloud &) { ++validation_calls; }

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

namespace user {
	template<typename Value>
	struct explicit_proxy {
		Value value;

		explicit_proxy(Value const v) : value(v) {}

		explicit operator Value() const { return value; }
	};

	template<typename Value>
	struct rvalue_proxy {
		Value value;

		rvalue_proxy(Value const v) : value(v) {}

		explicit operator Value() && { return value; }
	};

	template<typename Value, template<typename> typename Proxy = explicit_proxy>
	struct conversion_iterator {
		using value_type = Value;
		using difference_type = std::ptrdiff_t;
		using iterator_concept = std::random_access_iterator_tag;

		Value const *p{};

		Proxy<Value> operator*() const { return *p; }

		Proxy<Value> operator[](difference_type const n) const { return p[n]; }

		conversion_iterator &operator++() { return ++p, *this; }

		conversion_iterator &operator--() { return --p, *this; }

		conversion_iterator operator++(int) {
			auto copy = *this;
			++*this;
			return copy;
		}

		conversion_iterator operator--(int) {
			auto copy = *this;
			--*this;
			return copy;
		}

		conversion_iterator &operator+=(difference_type const n) { return p += n, *this; }

		conversion_iterator &operator-=(difference_type const n) { return p -= n, *this; }

		friend conversion_iterator operator+(conversion_iterator i, difference_type const n) { return i += n; }

		friend conversion_iterator operator+(difference_type const n, conversion_iterator i) { return i += n; }

		friend conversion_iterator operator-(conversion_iterator i, difference_type const n) { return i -= n; }

		friend difference_type operator-(conversion_iterator const a, conversion_iterator const b) { return a.p - b.p; }

		auto operator<=>(conversion_iterator const &) const = default;
	};

	struct polygon_reference {
		std::vector<pt> const *p;

		operator std::vector<pt> const &() const { return *p; }
	};

	struct polygon_value {
		operator std::vector<pt>() const { return {}; }
	};

	struct non_const_polygon {
		std::vector<pt> vertices;

		auto begin() { return vertices.begin(); }

		auto end() { return vertices.end(); }

		std::size_t size() const { return vertices.size(); }
	};

	struct changing_value_polygon {
		pt vertices[3]{};
		point<short> const_vertices[3]{};

		auto begin() { return vertices; }

		auto end() { return vertices + 3; }

		auto begin() const { return const_vertices; }

		auto end() const { return const_vertices + 3; }

		std::size_t size() const { return 3; }
	};

	// The value type itself is a proxy, rather than point<T>.
	struct point_value_proxy {
		using coordinate_type = int;
		pt value;

		explicit operator pt() const {
			++reads;
			return value;
		}
	};

	struct untyped_point_proxy {
		pt value;

		explicit operator pt() const { return value; }
	};

	template<typename R>
	struct endpoint_range {
		R data;
		mutable unsigned end_calls = 0;

		auto begin() const { return std::ranges::begin(data); }

		auto end() const {
			++end_calls;
			return std::ranges::end(data);
		}

		auto size() const { return std::ranges::size(data); }
	};

	struct counted_polygon {
		pt vertices[4]{{0, 0}, {2, 0}, {2, 2}, {0, 2}};
		static inline int begins = 0;

		auto begin() const {
			++begins;
			return vertices;
		}

		auto end() const { return vertices + 4; }

		std::size_t size() const { return 4; }
	};
}

TEST_CASE("generality: coordinate rejects cv-qualified types", "[geometry]") {
	STATIC_REQUIRE(atl::geometry::coordinate<int>);
	STATIC_REQUIRE(!atl::geometry::coordinate<int const>);
	STATIC_REQUIRE(!atl::geometry::coordinate<double const>);
	STATIC_REQUIRE(!atl::geometry::coordinate<atl::int64 volatile>);
}

TEST_CASE("generality: approx preserves aggregate initialization", "[geometry]") {
	using atl::geometry::approx;
	STATIC_REQUIRE(std::is_aggregate_v<approx>);
	STATIC_REQUIRE(std::default_initializable<approx>);
	approx const copy_list = {1e-8};
	approx const designated{.epsilon = 1e-8};
	CHECK(copy_list.epsilon == designated.epsilon);
	CHECK(approx{}.epsilon == 0.0);
	CHECK(approx{0.5}.sign(0.25) == 0);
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
	CHECK(r == atl::geometry::intersection(t, s, policy));
	REQUIRE(r.kind == atl::geometry::intersection_kind::at_point);
	CHECK(atl::geometry::contains(s, point<double>{r.at.x, r.at.y}, policy));
	CHECK(atl::geometry::contains(t, point<double>{r.at.x, r.at.y}, policy));
}

TEST_CASE("generality: contact segment endpoints stay in lexicographic order above 2^53", "[geometry]") {
	constexpr atl::int64 far = atl::int64(1) << 60;
	std::vector<point<atl::int64>> const segment{{far, 1}, {far + 1, 0}};
	auto const out = atl::geometry::intersection_of_convex_polygons(segment, segment);
	REQUIRE(out.size() == 2);
	CHECK(out[0] < out[1]);
}

TEST_CASE("generality: calipers accept safe reference-like sources and owned ranges", "[geometry]") {
	using namespace atl::geometry;
	using polygon = std::vector<pt>;
	using view = antipodal_view<polygon const &, exact>;
	using dual = dual_support_view<polygon const &, polygon const &, exact>;
	using reference = std::reference_wrapper<polygon const>;
	STATIC_REQUIRE(std::constructible_from<std::ranges::ref_view<polygon const>, reference>);
	STATIC_REQUIRE(std::constructible_from<view, reference>);
	STATIC_REQUIRE(std::constructible_from<view, reference &>);
	STATIC_REQUIRE(std::constructible_from<view, polygon &>);
	STATIC_REQUIRE(std::constructible_from<view, polygon const &>);
	STATIC_REQUIRE(std::constructible_from<view, user::polygon_reference>);
	STATIC_REQUIRE(!std::constructible_from<view, user::polygon_value>);
	STATIC_REQUIRE(!std::constructible_from<view, user::polygon_value &>);
	STATIC_REQUIRE(!std::constructible_from<view, polygon>);
	STATIC_REQUIRE(!std::constructible_from<view, polygon const>);
	STATIC_REQUIRE(std::constructible_from<antipodal_view<polygon>, polygon>);
	STATIC_REQUIRE(std::constructible_from<dual, reference, reference>);
	STATIC_REQUIRE(std::constructible_from<dual, reference &, reference &>);
	STATIC_REQUIRE(std::constructible_from<dual, reference, reference, anti_parallel_t, exact>);
	STATIC_REQUIRE(!std::constructible_from<dual, polygon, polygon &>);
	STATIC_REQUIRE(!std::constructible_from<dual, polygon &, polygon>);
	STATIC_REQUIRE(!std::constructible_from<dual, polygon, polygon, anti_parallel_t, exact>);
	STATIC_REQUIRE(std::constructible_from<dual_support_view<polygon, polygon>, polygon, polygon>);

	polygon const p{{0, 0}, {2, 0}, {0, 2}};
	auto ref = std::cref(p);
	view const named(ref), temporary(std::cref(p));
	CHECK(*named.begin() == *temporary.begin());
	antipodal_view const owned{polygon(p)};
	CHECK(*owned.begin() == *named.begin());
	dual const paired(ref, std::cref(p), anti_parallel, exact{});
	CHECK(paired.begin() != paired.end());
}

TEST_CASE("generality: explicit point proxies remain usable ranges", "[geometry]") {
	using iterator = user::conversion_iterator<pt>;
	STATIC_REQUIRE(std::random_access_iterator<iterator>);
	STATIC_REQUIRE(std::constructible_from<pt, user::explicit_proxy<pt>>);
	STATIC_REQUIRE(!std::convertible_to<user::explicit_proxy<pt>, pt>);
	pt const a[]{{0, 0}}, b[]{{3, 4}};
	auto range = std::ranges::subrange(iterator{b}, iterator{b + 1});
	STATIC_REQUIRE(atl::geometry::vertex_range<decltype(range)>);
	CHECK(atl::geometry::distance_between_convex_hulls(a, range) == 5.0);
	CHECK(atl::geometry::distance_between_convex_hulls(range, a) == 5.0);
	CHECK(atl::geometry::minimum_enclosing_circle(range).center == atl::geometry::to_float64(b[0]));
}

TEST_CASE("generality: rvalue-only proxies preserve their expression category", "[geometry]") {
	using iterator = user::conversion_iterator<pt, user::rvalue_proxy>;
	STATIC_REQUIRE(std::random_access_iterator<iterator>);
	STATIC_REQUIRE(std::constructible_from<pt, std::iter_reference_t<iterator>>);
	STATIC_REQUIRE(!std::constructible_from<pt, std::iter_reference_t<iterator> const &>);
	pt const a[]{{0, 0}}, b[]{{3, 4}, {5, 4}, {3, 6}};
	auto range = std::ranges::subrange(iterator{b}, iterator{b + 3});
	CHECK(atl::geometry::distance_between_convex_hulls(a, range) == 5.0);
	CHECK(atl::geometry::polygon_area2(range) == 4);
	CHECK(atl::geometry::minimum_enclosing_circle(range).radius == Catch::Approx(std::sqrt(2.0)));
	CHECK(atl::geometry::delaunay(range).triangles.size() == 1);
}

TEST_CASE("generality: rvalue-only proxies support wide validation and hull construction", "[geometry]") {
	using wide_point = point<atl::int64>;
	using iterator = user::conversion_iterator<wide_point, user::rvalue_proxy>;
	wide_point const a[]{{0, 0}}, b[]{{3, 4}, {3, 6}, {5, 4}};
	auto range = std::ranges::subrange(iterator{b}, iterator{b + 3});
	CHECK(atl::geometry::distance_between_convex_hulls(a, range) == 5.0);
	CHECK(atl::geometry::distance_between_convex_hulls(range, a) == 5.0);
	CHECK(atl::geometry::delaunay(range).triangles.size() == 1);
	static_cast<void>(atl::geometry::closest_points_between_convex_hulls(a, range));
	atl::geometry::monotone_hull<atl::int64> const hull(range);
	CHECK(atl::geometry::polygon_area2(hull.polygon()) == 4);
}

TEST_CASE("generality: explicit box segment and arc proxies remain usable ranges", "[geometry]") {
	using namespace atl::geometry;
	box<int> const boxes[]{{{0, 0}, {2, 3}}};
	using box_iterator = user::conversion_iterator<box<int>>;
	auto box_range = std::ranges::subrange(box_iterator{boxes}, box_iterator{boxes + 1});
	STATIC_REQUIRE(atl::geometry::box_range<decltype(box_range)>);
	CHECK(union_area(box_range) == 6);
	segment<int> const segments[]{{{0, 0}, {2, 2}}, {{0, 2}, {2, 0}}};
	using segment_iterator = user::conversion_iterator<segment<int>>;
	auto segment_range = std::ranges::subrange(segment_iterator{segments}, segment_iterator{segments + 2});
	STATIC_REQUIRE(atl::geometry::segment_range<decltype(segment_range)>);
	CHECK(segment_intersections(segment_range).size() == 1);
	arc const arcs[]{{0.0, 1.0}};
	using arc_iterator = user::conversion_iterator<arc>;
	auto arc_range = std::ranges::subrange(arc_iterator{arcs}, arc_iterator{arcs + 1});
	STATIC_REQUIRE(atl::geometry::arc_range<decltype(arc_range)>);
	CHECK(max_arc_overlap(arc_range).count == 1);
}

TEST_CASE("generality: value_at accepts extended integer-like indices", "[geometry]") {
	pt const triangle[]{{0, 0}, {1, 0}, {0, 1}};
	CHECK(atl::geometry::detail::value_at(std::ranges::begin(triangle), atl::int128(1)) == triangle[1]);
	CHECK(atl::geometry::detail::value_at(std::ranges::begin(triangle), atl::uint128(2)) == triangle[2]);
	CHECK(atl::geometry::detail::value_at(std::ranges::begin(triangle), std::ptrdiff_t(0)) == triangle[0]);
	auto vertices = std::views::iota(0LL, 3LL) | std::views::transform([](long long const i) {
						return pt{int(i == 1), int(i == 2)};
					});
	auto range = std::ranges::subrange(vertices.begin(), vertices.end());
	STATIC_REQUIRE(atl::geometry::vertex_range<decltype(range)>);
	auto const first = std::ranges::begin(range);
	auto const n = std::ranges::size(range);
	CHECK(atl::geometry::detail::value_at(first, n - 1) == triangle[2]);
	CHECK(atl::geometry::lattice_count_of(range) == atl::geometry::lattice_count_of(triangle));
}

TEST_CASE("generality: validation helpers cannot be hijacked by ADL", "[geometry]") {
	user::cloud a{{0, 0}, {2, 0}, {0, 2}};
	std::vector<pt> const b{{10, 0}, {12, 0}, {10, 2}};
	user::validation_calls = 0;
	auto const d = atl::geometry::delaunay(static_cast<std::vector<pt> &>(a));
	CHECK(atl::geometry::voronoi_from_delaunay(a, d).vertices.size() == 1);
	static_cast<void>(atl::geometry::closest_points_between_convex_hulls(a, b));
	CHECK(user::validation_calls == 0);
}

TEST_CASE("generality: approximate segment intersection chooses a symmetric witness", "[geometry]") {
	using namespace atl::geometry;
	constexpr double x = 1.0 / 128.0;
	segment<double> const a{{0, 0.25}, {x, 0.75}}, b{{0, 0.50}, {x, 0.00}};
	approx const policy{0.01};
	auto const ab = intersection(a, b, policy);
	CHECK(ab == intersection(b, a, policy));
	CHECK(ab == intersection(segment<double>{a.b, a.a}, b, policy));
	CHECK(ab == intersection(a, segment<double>{b.b, b.a}, policy));
	REQUIRE(ab.kind == intersection_kind::at_point);
	CHECK(ab.at == point<double>{0, 0.25});
	CHECK(contains(a, ab.at, policy));
	CHECK(contains(b, ab.at, policy));
}

TEST_CASE("generality: dual caliper initialization acquires each iterator once", "[geometry]") {
	user::counted_polygon const a, b;
	int validation_begins = 0;
#ifdef ATL_ASSERT
	user::counted_polygon::begins = 0;
	static_cast<void>(atl::geometry::convexity_of(a));
	static_cast<void>(atl::geometry::convexity_of(b));
	validation_begins = user::counted_polygon::begins;
#endif
	user::counted_polygon::begins = 0;
	atl::geometry::dual_support_view const view(a, b, atl::geometry::anti_parallel, atl::geometry::exact{});
	CHECK(user::counted_polygon::begins == validation_begins + 2);
	CHECK(view.begin() != view.end());
}

TEST_CASE("generality: owning calipers require const-iterable point ranges", "[geometry]") {
	using namespace atl::geometry;
	using polygon = user::non_const_polygon;
	using ordinary = std::vector<pt>;
	STATIC_REQUIRE(vertex_range<polygon>);
	STATIC_REQUIRE(!std::ranges::random_access_range<polygon const>);
	STATIC_REQUIRE(!std::constructible_from<antipodal_view<polygon>, polygon>);
	STATIC_REQUIRE(!std::constructible_from<antipodal_view<polygon>, polygon &>);
	STATIC_REQUIRE(std::constructible_from<antipodal_view<polygon &>, polygon &>);
	STATIC_REQUIRE(std::constructible_from<dual_support_view<polygon &, polygon &>, polygon &, polygon &>);
	STATIC_REQUIRE(!std::constructible_from<dual_support_view<polygon, ordinary>, polygon, ordinary>);
	STATIC_REQUIRE(!std::constructible_from<dual_support_view<ordinary, polygon>, ordinary, polygon>);
	STATIC_REQUIRE(!std::constructible_from<dual_support_view<polygon, polygon>, polygon, polygon, anti_parallel_t>);
	STATIC_REQUIRE(std::ranges::random_access_range<user::changing_value_polygon const>);
	STATIC_REQUIRE(!std::constructible_from<antipodal_view<user::changing_value_polygon>, user::changing_value_polygon>);
	STATIC_REQUIRE(std::constructible_from<antipodal_view<ordinary>, ordinary>);
	STATIC_REQUIRE(std::constructible_from<antipodal_view<ordinary const>, ordinary const>);
	STATIC_REQUIRE(std::constructible_from<dual_support_view<ordinary, ordinary>, ordinary, ordinary, anti_parallel_t>);

	polygon p{{{0, 0}, {2, 0}, {0, 2}}};
	antipodal_view const referenced(p);
	CHECK(referenced.begin() != referenced.end());
	dual_support_view const parallel(p, p);
	CHECK(parallel.begin() != parallel.end());
	dual_support_view const opposed(p, p, anti_parallel);
	CHECK(opposed.begin() != opposed.end());
}

TEST_CASE("generality: overlays convert proxy values once before validation", "[geometry]") {
	using namespace atl::geometry;
	std::vector<user::point_value_proxy> const a{{{0, 0}}, {{4, 0}}, {{4, 4}}, {{0, 4}}};
	std::vector<user::point_value_proxy> const b{{{2, 2}}, {{6, 2}}, {{6, 6}}, {{2, 6}}};
	STATIC_REQUIRE(!vertex_range<decltype(a)>);
	STATIC_REQUIRE(std::constructible_from<pt, std::ranges::range_reference_t<decltype(a)>>);
	user::reads = 0;
	auto const overlay = overlay_of(a, b);
	CHECK(user::reads == a.size() + b.size());
	CHECK(intersection_area(overlay) == 4.0);
	CHECK(union_area(overlay) == 28.0);
	CHECK(difference_area(overlay) == 12.0);
	CHECK(symmetric_difference_area(overlay) == 24.0);
	std::vector<pt> const direct_a{{0, 0}, {4, 0}, {4, 4}, {0, 4}};
	std::vector<pt> const direct_b{{2, 2}, {6, 2}, {6, 6}, {2, 6}};
	user::reads = 0;
	auto const direct = overlay_of(direct_a, direct_b);
	CHECK(user::reads == 0);
	CHECK(direct.segments == overlay.segments);
	CHECK(intersection_area(direct) == intersection_area(overlay));
	CHECK(union_area(direct) == union_area(overlay));
	CHECK(difference_area(direct) == difference_area(overlay));
	CHECK(symmetric_difference_area(direct) == symmetric_difference_area(overlay));
	user::reads = 0;
	CHECK(intersection_area(a, b) == 4.0);
	CHECK(user::reads == a.size() + b.size());
	user::reads = 0;
	CHECK(union_area(a, b) == 28.0);
	CHECK(user::reads == a.size() + b.size());
	user::reads = 0;
	CHECK(difference_area(a, b) == 12.0);
	CHECK(user::reads == a.size() + b.size());
	user::reads = 0;
	CHECK(symmetric_difference_area(a, b) == 24.0);
	CHECK(user::reads == a.size() + b.size());

	user::proxy_points const shadowed{{{0, 0}, {4, 0}, {0, 4}}};
	user::reads = 0;
	CHECK(intersection_area(shadowed, shadowed) == 8.0);
	CHECK(user::reads == 2 * shadowed.size());

	pt const triangle[]{{0, 0}, {4, 0}, {0, 4}};
	using iterator = user::conversion_iterator<pt, user::rvalue_proxy>;
	auto range = std::ranges::subrange(iterator{triangle}, iterator{triangle + 3});
	CHECK(intersection_area(range, triangle) == 8.0);
}

TEST_CASE("generality: circle coverage converts proxy points once", "[geometry]") {
	user::proxy_points const points{{{0, 0}, {1, 0}, {0, 1}, {20, 20}}};
	for (double const radius : {0.0, 1.0}) {
		user::reads = 0;
		auto const converted = atl::geometry::max_points_in_circle(points, radius);
		CHECK(user::reads == points.size());
		auto const direct = atl::geometry::max_points_in_circle(points.data, radius);
		CHECK(converted.count == direct.count);
		CHECK(converted.center == direct.center);
	}
}

TEST_CASE("generality: overlay requires a declared coordinate type", "[geometry]") {
	using vertices = std::vector<user::untyped_point_proxy>;
	STATIC_REQUIRE(std::ranges::random_access_range<vertices>);
	STATIC_REQUIRE(std::ranges::sized_range<vertices>);
	STATIC_REQUIRE(std::constructible_from<pt, std::ranges::range_reference_t<vertices>>);
	STATIC_REQUIRE(!atl::geometry::detail::overlay_vertex_range<vertices>);
}

TEST_CASE("generality: overlay and circle coverage acquire endpoints once", "[geometry]") {
	pt const triangle[]{{0, 0}, {4, 0}, {0, 4}};
	user::endpoint_range ring{std::deque<pt>(triangle, triangle + 3)};
	STATIC_REQUIRE(!std::ranges::contiguous_range<decltype(ring)>);
	CHECK(atl::geometry::intersection_area(ring, triangle) == 8.0);
	CHECK(ring.end_calls <= 1);
	for (double const radius : {0.0, 4.0}) {
		ring.end_calls = 0;
		CHECK(atl::geometry::max_points_in_circle(ring, radius).count == (radius == 0 ? 1u : 3u));
		CHECK(ring.end_calls <= 1);
	}

	// A proxy fallback with a different sentinel type must also cache end().
	using iterator = user::conversion_iterator<pt, user::rvalue_proxy>;
	auto const first = std::counted_iterator(iterator{triangle}, 3);
	user::endpoint_range proxies{std::ranges::subrange(first, std::default_sentinel)};
	STATIC_REQUIRE(std::ranges::random_access_range<decltype(proxies)>);
	STATIC_REQUIRE(!std::ranges::common_range<decltype(proxies)>);
	CHECK(atl::geometry::intersection_area(proxies, triangle) == 8.0);
	CHECK(proxies.end_calls == 1);
	for (double const radius : {0.0, 4.0}) {
		proxies.end_calls = 0;
		CHECK(atl::geometry::max_points_in_circle(proxies, radius).count == (radius == 0 ? 1u : 3u));
		CHECK(proxies.end_calls == 1);
	}
}
