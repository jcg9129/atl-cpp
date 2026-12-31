#include <atl/geometry/calipers.hpp>
#include <atl/geometry/closest_pair.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <ranges>
#include <span>
#include <vector>
#include "../geometry_fuzz_support.hpp"

namespace {
	namespace gf = atl_test::geometry_fuzz;
	namespace geo = atl::geometry;

	template<geo::coordinate Coord>
	gf::dyadic square(geo::point<Coord> first, geo::point<Coord> second) { return gf::norm(gf::lift(first) - gf::lift(second)); }

	template<geo::coordinate Coord>
	void check_pairs(std::vector<geo::point<Coord>> const &points) {
		REQUIRE_FALSE(points.empty());
		auto largest = gf::number(0);
		std::optional<gf::dyadic> smallest;
		for (std::size_t first = 0; first < points.size(); ++first)
			for (std::size_t second = first + 1; second < points.size(); ++second) {
				auto const value = square(points[first], points[second]);
				if (gf::sign(value - largest) > 0) largest = value;
				if (!smallest || gf::sign(value - *smallest) < 0) smallest = value;
			}
		auto const far = geo::farthest_pair_indices(std::span(points));
		REQUIRE(far[0] < points.size());
		REQUIRE(far[1] < points.size());
		REQUIRE((far[0] == far[1]) == (points.size() == 1));
		auto const far_points = geo::farthest_pair(points);
		auto const verify_distance = [&](auto const &pair, gf::dyadic const &expected) {
			auto const actual = square(pair[0], pair[1]);
			if constexpr (std::signed_integral<Coord>)
				REQUIRE(gf::equal(actual, expected));
			else
				REQUIRE(std::abs(gf::rounded(actual - expected)) <= 16 * std::numeric_limits<double>::epsilon() * gf::rounded(expected));
		};
		verify_distance(std::array{points[far[0]], points[far[1]]}, largest);
		verify_distance(far_points, largest);
		if (points.size() < 2) return;
		auto values = points | std::views::transform([](auto value) { return value; });
		auto const near = geo::closest_pair_indices(values);
		REQUIRE(near[0] < points.size());
		REQUIRE(near[1] < points.size());
		REQUIRE(near[0] != near[1]);
		verify_distance(std::array{points[near[0]], points[near[1]]}, *smallest);
		auto const near_points = geo::closest_pair(std::span(points));
		for (auto const value : near_points) REQUIRE(std::ranges::find(points, value) != points.end());
		verify_distance(near_points, *smallest);
		if (gf::sign(*smallest) == 0) REQUIRE(near_points[0] == near_points[1]);
	}

	template<geo::coordinate Coord>
	void check_antipodal(std::vector<geo::point<Coord>> const &polygon) {
		std::vector<std::array<std::size_t, 2>> expected, actual;
		if (polygon.size() >= 3)
			for (std::size_t edge = 0; edge < polygon.size(); ++edge) {
				auto best = gf::number(0);
				for (auto const value : polygon) {
					auto const area = gf::turn(polygon[edge], polygon[(edge + 1) % polygon.size()], value);
					if (gf::sign(area - best) > 0) best = area;
				}
				for (std::size_t support = 0; support < polygon.size(); ++support)
					if (gf::equal(gf::turn(polygon[edge], polygon[(edge + 1) % polygon.size()], polygon[support]), best)) expected.push_back({edge, support});
			}
		auto const view = geo::antipodal_view(std::span(polygon));
		std::size_t previous = 0;
		for (auto const event : view) {
			REQUIRE(event.edge_start < polygon.size());
			REQUIRE(event.edge_end == (event.edge_start + 1) % polygon.size());
			REQUIRE(event.opposite < polygon.size());
			REQUIRE(event.edge_start >= previous);
			previous = event.edge_start;
			actual.push_back({event.edge_start, event.opposite});
			REQUIRE(event.antipodal_pairs() == std::array{std::array{event.edge_start, event.opposite}, std::array{event.edge_end, event.opposite}});
		}
		std::ranges::sort(actual);
		REQUIRE(actual == expected); // Every support tie, hence every certified antipodal pair.
		REQUIRE(std::ranges::equal(view, geo::antipodal_view(std::vector(polygon))));
	}

	template<geo::coordinate Coord>
	void check_dual(std::vector<geo::point<Coord>> const &first, std::vector<geo::point<Coord>> const &second) {
		for (bool const opposed : {false, true}) {
			auto const verify = [&](auto const &view) {
				std::vector<std::array<std::size_t, 2>> edges;
				for (auto const event : view) {
					REQUIRE(event.p_support < first.size());
					REQUIRE(event.q_support < second.size());
					auto const &host = event.is_on_second ? second : first;
					auto const &other = event.is_on_second ? first : second;
					auto const support = event.is_on_second ? event.p_support : event.q_support;
					REQUIRE(event.edge_start < host.size());
					REQUIRE(event.edge_end == (event.edge_start + 1) % host.size());
					edges.push_back({std::size_t(event.is_on_second), event.edge_start});
					for (auto const value : other) {
						auto const order = gf::sign(gf::edge_cross(host[event.edge_start], host[event.edge_end], other[support], value));
						if (opposed)
							REQUIRE(order <= 0);
						else
							REQUIRE(order >= 0);
					}
					auto const pairs = event.support_pairs();
					for (std::size_t index = 0; index < 2; ++index) {
						REQUIRE(pairs[index][0] == (event.is_on_second ? event.p_support : index == 0 ? event.edge_start
																									  : event.edge_end));
						REQUIRE(pairs[index][1] == (event.is_on_second ? (index == 0 ? event.edge_start : event.edge_end) : event.q_support));
					}
				}
				std::vector<std::array<std::size_t, 2>> expected;
				if (!first.empty() && !second.empty()) {
					if (first.size() >= 2)
						for (std::size_t index = 0; index < first.size(); ++index) expected.push_back({0, index});
					if (second.size() >= 2)
						for (std::size_t index = 0; index < second.size(); ++index) expected.push_back({1, index});
				}
				std::ranges::sort(edges);
				REQUIRE(edges == expected);
			};
			if (opposed)
				verify(geo::dual_support_view(first, second, geo::anti_parallel));
			else
				verify(geo::dual_support_view(first, second));
		}
		if (first.empty() || second.empty()) return;
		auto largest = square(first.front(), second.front());
		for (auto const one : first)
			for (auto const two : second) {
				auto const value = square(one, two);
				if (gf::sign(value - largest) > 0) largest = value;
			}
		auto const ids = geo::farthest_pair_between_indices(first, std::span(second));
		REQUIRE(ids[0] < first.size());
		REQUIRE(ids[1] < second.size());
		auto const pair = geo::farthest_pair_between(std::span(first), second);
		for (auto const &candidate : {std::array{first[ids[0]], second[ids[1]]}, pair}) {
			auto const value = square(candidate[0], candidate[1]);
			if constexpr (std::signed_integral<Coord>)
				REQUIRE(gf::equal(value, largest));
			else
				REQUIRE(std::abs(gf::rounded(value - largest)) <= 16 * std::numeric_limits<double>::epsilon() * gf::rounded(largest));
		}
	}

	template<geo::coordinate Coord>
	void check_rectangles(std::vector<geo::point<Coord>> const &points) {
		auto const polygon = gf::hull(points);
		long double min_width = 0, min_area = 0, min_perimeter = 0;
		if (polygon.size() >= 2) {
			min_width = min_area = min_perimeter = std::numeric_limits<long double>::infinity();
			for (std::size_t edge = 0; edge < polygon.size(); ++edge) {
				auto const delta = gf::lift(polygon[(edge + 1) % polygon.size()]) - gf::lift(polygon[edge]);
				auto low = gf::number(0), high = low, height = low;
				for (auto const vertex : polygon) {
					auto const offset = gf::lift(vertex) - gf::lift(polygon[edge]);
					auto const along = gf::inner(delta, offset), above = gf::determinant(delta, offset);
					if (gf::sign(along - low) < 0) low = along;
					if (gf::sign(along - high) > 0) high = along;
					if (gf::sign(above - height) > 0) height = above;
				}
				auto const length = std::sqrt(gf::rounded(gf::norm(delta)));
				long double const width = gf::rounded(height) / length, along = gf::rounded(high - low) / length;
				min_width = (std::min)(min_width, width);
				min_area = (std::min)(min_area, along * width);
				min_perimeter = (std::min)(min_perimeter, 2 * (along + width));
			}
		}
		auto const strip = geo::narrowest_strip(points);
		for (auto const endpoint : {strip.edge_start, strip.edge_end, strip.opposite}) REQUIRE(std::ranges::find(points, endpoint) != points.end());
		auto const strip_length = std::sqrt(gf::rounded(square(strip.edge_start, strip.edge_end)));
		auto const area = gf::turn(strip.edge_start, strip.edge_end, strip.opposite);
		gf::close(double(strip_length == 0 ? 0 : gf::rounded(area) / strip_length), min_width, 32);
		for (auto const value : points) {
			auto const above = gf::turn(strip.edge_start, strip.edge_end, value);
			REQUIRE(gf::sign(above) >= 0);
			REQUIRE(gf::sign(above - area) <= 0);
		}
		for (bool const perimeter : {false, true}) {
			auto const corners = perimeter ? geo::min_perimeter_enclosing_rectangle(std::span(points)) : geo::min_area_enclosing_rectangle(points);
			auto const side = gf::lift(corners[1]) - gf::lift(corners[0]), up = gf::lift(corners[3]) - gf::lift(corners[0]);
			auto const objective = perimeter ? 2 * (std::sqrt(gf::rounded(gf::norm(side))) + std::sqrt(gf::rounded(gf::norm(up)))) : gf::rounded(gf::determinant(side, up));
			gf::close(double(objective), perimeter ? min_perimeter : min_area, perimeter ? 128 : 512, 256);
			gf::close(double(gf::rounded(gf::inner(side, up))), 0, 512, 256);
			gf::close(corners[2].x, static_cast<long double>(corners[1].x) + corners[3].x - corners[0].x, 32, 256);
			gf::close(corners[2].y, static_cast<long double>(corners[1].y) + corners[3].y - corners[0].y, 32, 256);
			for (auto const value : points) {
				auto const offset = gf::lift(value) - gf::lift(corners[0]);
				for (auto const &axis : {side, up}) {
					auto const projection = gf::rounded(gf::inner(offset, axis));
					auto const length2 = gf::rounded(gf::norm(axis));
					REQUIRE(projection >= -1e-10L);
					REQUIRE(projection <= length2 + 1e-10L);
				}
				if (gf::sign(gf::norm(up)) == 0) gf::close(double(gf::rounded(gf::determinant(side, offset))), 0, 512, 256);
				if (polygon.size() == 1) REQUIRE(corners[0] == geo::to_float64(value));
			}
		}
	}
}

TEMPLATE_TEST_CASE("calipers fuzz: exact all-pairs diameter and closest pair at coordinate limits", "[geometry][fuzz][calipers]", short, int, long, long long, float, double) {
	atl_test::fuzz::sequence([](auto &random, auto step) {
		auto points = gf::cloud<TestType>(random, step);
		if (points.empty()) points.push_back({});
		check_pairs(points);
	});
}

TEMPLATE_TEST_CASE("calipers fuzz: every antipodal support and both dual streams", "[geometry][fuzz][calipers]", int, long long, double) {
	atl_test::fuzz::sequence([](auto &random, auto step) {
		auto const first = gf::hull(gf::cloud<TestType>(random, step, 6));
		auto const second = step % 4 == 0 ? first : gf::hull(gf::cloud<TestType>(random, step + 3, 5));
		check_antipodal(first);
		check_dual(first, second);
	});
}

TEMPLATE_TEST_CASE("calipers fuzz: width and both rectangle objectives against all flush edges", "[geometry][fuzz][calipers]", int, double) {
	atl_test::fuzz::sequence([](auto &random, auto step) {
		auto points = gf::cloud<TestType>(random, step, 7, false);
		if (points.empty()) points.push_back({});
		check_rectangles(points);
	});
}

TEST_CASE("calipers fuzz: allocation sweeps for every allocating point-set query", "[geometry][fuzz][allocation]") {
	using caliper_point = geo::point<long long>;
	std::vector<caliper_point> const points{{0, 0}, {8, 0}, {8, 5}, {0, 5}, {2, 1}, {2, 1}};
	std::vector<caliper_point> const other{{12, 0}, {15, 0}, {14, 3}};
	auto const verify_far = [&](auto const &pair) { REQUIRE(gf::equal(square(pair[0], pair[1]), gf::number(89))); };
	gf::allocation_result([&] { return geo::farthest_pair_indices(points); }, [&](auto const &ids) { REQUIRE(ids[0] < points.size()); REQUIRE(ids[1] < points.size()); REQUIRE(ids[0] != ids[1]); verify_far(std::array{points[ids[0]], points[ids[1]]}); });
	gf::allocation_result([&] { return geo::farthest_pair(points); }, verify_far);
	gf::allocation_result([&] { return geo::closest_pair_indices(points); }, [&](auto const &ids) { REQUIRE(ids[0] < points.size()); REQUIRE(ids[1] < points.size()); REQUIRE(ids[0] != ids[1]); REQUIRE(points[ids[0]] == points[ids[1]]); });
	gf::allocation_result([&] { return geo::closest_pair(points); }, [&](auto const &pair) { REQUIRE(pair[0] == pair[1]); });
	auto const verify_between = [&](auto const &pair) { REQUIRE(gf::equal(square(pair[0], pair[1]), gf::number(250))); };
	gf::allocation_result([&] { return geo::farthest_pair_between_indices(points, other); }, [&](auto const &ids) { REQUIRE(ids[0] < points.size()); REQUIRE(ids[1] < other.size()); verify_between(std::array{points[ids[0]], other[ids[1]]}); });
	gf::allocation_result([&] { return geo::farthest_pair_between(points, other); }, verify_between);
	gf::allocation_result([&] { return geo::narrowest_strip(points); }, [&](auto const &strip) { auto const height = gf::rounded(gf::turn(strip.edge_start, strip.edge_end, strip.opposite)); gf::close(double(height / std::sqrt(gf::rounded(square(strip.edge_start, strip.edge_end)))), 5, 32); });
	for (bool const perimeter : {false, true}) {
		gf::allocation_result([&] { return perimeter ? geo::min_perimeter_enclosing_rectangle(points) : geo::min_area_enclosing_rectangle(points); }, [&](auto const &corners) {
			auto const side = gf::lift(corners[1]) - gf::lift(corners[0]), up = gf::lift(corners[3]) - gf::lift(corners[0]);
			gf::close(double(perimeter ? 2 * (std::sqrt(gf::rounded(gf::norm(side))) + std::sqrt(gf::rounded(gf::norm(up)))) : gf::rounded(gf::determinant(side, up))), perimeter ? 26 : 40, 128); });
	}
	gf::allocation_result([&] { return geo::antipodal_view(std::initializer_list<caliper_point>{{0, 0}, {4, 0}, {4, 4}, {0, 4}}); }, [&](auto const &view) { REQUIRE(std::ranges::distance(view) == 8); });
	gf::allocation_result([&] { return geo::dual_support_view(std::initializer_list<caliper_point>{{0, 0}, {4, 0}, {0, 4}}, std::initializer_list<caliper_point>{{8, 0}, {12, 0}, {8, 4}}); }, [&](auto const &view) { REQUIRE(std::ranges::distance(view) == 6); });
}

TEST_CASE("calipers fuzz: opposed owning view allocation and smaller result reuse", "[geometry][fuzz][allocation]") {
	using buffer_point = geo::point<long long>;
	gf::allocation_result([] { return geo::dual_support_view(std::initializer_list<buffer_point>{{0, 0}, {4, 0}, {0, 4}}, std::initializer_list<buffer_point>{{8, 0}, {12, 0}, {8, 4}}, geo::anti_parallel); }, [](auto const &view) { REQUIRE(std::ranges::distance(view) == 6); });
	std::vector<buffer_point> const large{{-9, -9}, {9, -9}, {9, 9}, {-9, 9}, {0, 0}};
	auto diameter = geo::farthest_pair(large);
	auto rectangle = geo::min_area_enclosing_rectangle(large);
	std::vector<buffer_point> const single{{2, 3}}, duplicates{{2, 3}, {2, 3}};
	diameter = geo::farthest_pair(single);
	REQUIRE(diameter == std::array{single[0], single[0]});
	rectangle = geo::min_area_enclosing_rectangle(single);
	for (auto const corner : rectangle) REQUIRE(corner == geo::to_float64(single[0]));
	auto nearest = geo::closest_pair(large);
	nearest = geo::closest_pair(duplicates);
	REQUIRE(nearest == std::array{duplicates[0], duplicates[1]});
}
