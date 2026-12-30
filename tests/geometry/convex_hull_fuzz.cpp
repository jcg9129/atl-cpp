#include <atl/geometry/convex_hull.hpp>
#include <atl/geometry/convex_polygon_contains.hpp>
#include <atl/geometry/convex_polygon_tangents.hpp>
#include <atl/geometry/monotone_hull.hpp>
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <ranges>
#include <span>
#include <sstream>
#include <vector>
#include "../geometry_fuzz_support.hpp"

namespace {
	namespace gf = atl_test::geometry_fuzz;
	namespace geo = atl::geometry;

	template<geo::coordinate Coord>
	void check_hull(std::vector<geo::point<Coord>> const &points) {
		auto const strict = gf::hull(points), boundary = gf::hull(points, true);
		auto const strict_ids = gf::hull_ids(points), boundary_ids = gf::hull_ids(points, true);
		REQUIRE(geo::convex_hull(points) == strict);
		REQUIRE(geo::convex_hull_indices(points) == strict_ids);
		REQUIRE(geo::convex_hull(points, geo::keep_collinear) == boundary);
		REQUIRE(geo::convex_hull_indices(points, geo::keep_collinear) == boundary_ids);
		std::span const span(points);
		auto values = span | std::views::transform([](auto value) { return value; });
		auto non_common = std::ranges::subrange(std::counted_iterator(points.begin(), std::ptrdiff_t(points.size())), std::default_sentinel);
		REQUIRE(geo::convex_hull(span) == strict);
		REQUIRE(geo::convex_hull_indices(values, geo::keep_collinear) == boundary_ids);
		REQUIRE(geo::convex_hull(non_common, geo::keep_collinear) == boundary);
		if constexpr (std::signed_integral<Coord>) {
			REQUIRE(geo::convex_hull_indices(points, geo::fast{}) == strict_ids);
			REQUIRE(geo::convex_hull(points, geo::keep_collinear, geo::fast{}) == boundary);
		}
		auto const query = points.empty() ? geo::point<Coord>{} : points.back();
		if (!strict.empty()) // convex_contains requires a nonempty hull.
			REQUIRE(int(geo::convex_contains(strict, query)) == gf::location(strict, query));
		// Merge accepts strict lexicographic hulls, including empty inputs.
		std::size_t const middle = points.size() / 2;
		std::vector<geo::point<Coord>> first(points.begin(), points.begin() + std::ptrdiff_t(middle));
		std::vector<geo::point<Coord>> second(points.begin() + std::ptrdiff_t(middle), points.end());
		auto const first_hull = gf::hull(first), second_hull = gf::hull(second);
		REQUIRE(geo::merge_convex_hulls(first_hull, second_hull) == strict);
	}

	template<geo::coordinate Coord>
	void check_online(geo::monotone_hull<Coord> const &owner, std::vector<geo::point<Coord>> const &prefix, geo::point<Coord> query) {
		auto const polygon = gf::hull(prefix);
		auto const ids = gf::hull_ids(prefix);
		auto const view = owner.polygon();
		REQUIRE(std::ranges::equal(view, polygon));
		REQUIRE(std::ranges::equal(owner.polygon_ids(), ids));
		REQUIRE(owner.points_pushed() == prefix.size());
		REQUIRE(owner.size() == polygon.size());
		REQUIRE(owner.empty() == prefix.empty());
		REQUIRE(view.end() - view.begin() == std::ptrdiff_t(polygon.size()));
		REQUIRE(owner.upper().size() == owner.upper_ids().size());
		REQUIRE(owner.lower().size() == owner.lower_ids().size());
		for (std::size_t index = 0; index < owner.upper().size(); ++index) {
			REQUIRE(owner.upper_ids()[index] < prefix.size());
			REQUIRE(owner.upper()[index] == prefix[owner.upper_ids()[index]]);
			REQUIRE(owner.upper_ids()[index] == std::size_t(std::ranges::find(prefix, owner.upper()[index]) - prefix.begin()));
		}
		for (std::size_t index = 0; index < owner.lower().size(); ++index) {
			REQUIRE(owner.lower_ids()[index] < prefix.size());
			REQUIRE(owner.lower()[index] == prefix[owner.lower_ids()[index]]);
			REQUIRE(owner.lower_ids()[index] == std::size_t(std::ranges::find(prefix, owner.lower()[index]) - prefix.begin()));
		}
		REQUIRE(int(owner.contains(query)) == gf::location(polygon, query));
		auto const tangents = owner.tangents(query);
		auto const expected = gf::tangent_indices(polygon, query);
		REQUIRE(int(tangents.where) == gf::location(polygon, query));
		if (int(tangents.where) <= 0) {
			REQUIRE(tangents.first == expected[0]);
			REQUIRE(tangents.last == expected[1]);
		}
		if (prefix.empty()) return;
		auto const top = std::size_t(std::ranges::max_element(polygon) - polygon.begin());
		REQUIRE(owner.lower().size() == top + 1);
		REQUIRE(std::ranges::equal(owner.lower(), std::span(polygon).first(top + 1)));
		REQUIRE(owner.upper().front() == polygon.front());
		REQUIRE(owner.upper().back() == polygon[top]);
		for (std::size_t index = 1; index < owner.upper().size(); ++index) REQUIRE(owner.upper()[index] == polygon[polygon.size() - index]);
		for (geo::point<Coord> const direction : {geo::point<Coord>{1, 0}, {-1, 0}, {0, 1}, {0, -1}, {1, 1}, {-2, 1}}) {
			auto best = polygon.front();
			for (auto const value : polygon) {
				int const order = gf::sign(gf::inner(gf::lift(value) - gf::lift(best), gf::lift(direction)));
				if (order > 0 || (order == 0 && value < best)) best = value;
			}
			auto const position = owner.extreme(direction);
			REQUIRE(position < polygon.size());
			REQUIRE(view[position] == best);
		}
	}
}

TEMPLATE_TEST_CASE("hull fuzz: exact wrapping, both collinear rules, indices and range types", "[geometry][fuzz][hull]", short, int, long, long long, float, double) {
	atl_test::fuzz::sequence([](auto &random, auto step) { check_hull(gf::cloud<TestType>(random, step)); });
}

TEMPLATE_TEST_CASE("hull fuzz: every x-ordered prefix and every semi-online query", "[geometry][fuzz][monotone]", int, long long, double) {
	atl_test::fuzz::sequence([](auto &random, auto step) {
		auto input = gf::cloud<TestType>(random, step, 6);
		// Only x is sorted: retain arbitrary y/insertion order in each column.
		std::stable_sort(input.begin(), input.end(), [](auto left, auto right) { return left.x < right.x; });
		geo::monotone_hull<TestType> owner;
		std::vector<geo::point<TestType>> prefix;
		check_online(owner, prefix, {});
		for (auto const value : input) {
			owner.push(value);
			prefix.push_back(value);
			check_online(owner, prefix, value);
		}
		check_online(owner, prefix, gf::grid_point<TestType>(random));
		geo::monotone_hull<TestType> const bulk{std::span(input) | std::views::transform([](auto value) { return value; })};
		check_online(bulk, input, {});
		// Replace a large retained hull with a smaller one, then an empty one.
		std::vector<geo::point<TestType>> const single{{2, 3}};
		owner = geo::monotone_hull<TestType>(single);
		check_online(owner, single, {2, 3});
		owner = geo::monotone_hull<TestType>{};
		check_online(owner, {}, {});
	});
}

TEST_CASE("hull fuzz: allocation failures preserve reusable semi-online owners", "[geometry][fuzz][allocation]") {
	using coord = long long;
	using owner_type = geo::monotone_hull<coord>;
	std::vector<geo::point<coord>> const initial{{0, 2}, {0, 0}, {1, 1}};
	std::vector<geo::point<coord>> const larger{{0, 2}, {0, 0}, {1, 1}, {2, 4}, {3, -1}, {4, 2}, {5, 0}};
	for (int operation = 0; operation < 4; ++operation) {
		auto const perform = [&](auto &owner) {
			if (operation == 0) owner.push({2, 4});
			if (operation == 1) owner.reserve(64);
			if (operation == 2) {
				owner_type const source(larger);
				owner = source;
			}
			if (operation == 3) {
				auto copy = owner;
				owner = std::move(copy);
			}
		};
		atl_test::fuzz::allocation_sweep([&] { return owner_type(initial); }, perform,
										 [&](auto &owner, bool failed) {
											 auto expected = initial;
											 if (!failed && operation == 0) expected.push_back({2, 4});
											 if (!failed && operation == 2) expected = larger;
											 check_online(owner, expected, {});
											 if (failed) {
												 perform(owner);
												 if (operation == 0) expected.push_back({2, 4});
												 if (operation == 2) expected = larger;
												 check_online(owner, expected, {});
											 }
											 owner.reserve(64);
											 owner.push({6, 3});
											 expected.push_back({6, 3});
											 check_online(owner, expected, {});
										 });
	}
	gf::allocation_result([&] { return owner_type(larger); }, [&](auto const &owner) { check_online(owner, larger, {}); });
	for (bool const keep : {false, true}) {
		auto const expected = gf::hull(larger, keep);
		auto const ids = gf::hull_ids(larger, keep);
		gf::allocation_result([&] { return keep ? geo::convex_hull(larger, geo::keep_collinear) : geo::convex_hull(larger); }, [&](auto const &actual) { REQUIRE(actual == expected); });
		gf::allocation_result([&] { return keep ? geo::convex_hull_indices(larger, geo::keep_collinear) : geo::convex_hull_indices(larger); }, [&](auto const &actual) { REQUIRE(actual == ids); });
	}
	auto const first = gf::hull(initial), second = gf::hull(larger);
	gf::allocation_result([&] { return geo::merge_convex_hulls(first, second); }, [&](auto const &actual) { REQUIRE(actual == second); });
}

TEST_CASE("hull fuzz: input-only ranges are outside the vertex range contract", "[geometry][fuzz][hull]") {
	std::istringstream input("1 2 3");
	auto points = std::views::istream<int>(input) | std::views::transform([](int value) { return geo::point{value, value}; });
	STATIC_REQUIRE(std::ranges::input_range<decltype(points)>);
	STATIC_REQUIRE_FALSE(geo::vertex_range<decltype(points)>);
}
