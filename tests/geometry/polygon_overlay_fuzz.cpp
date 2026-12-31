#include <atl/geometry/polygon_overlay.hpp>
#include <deque>
#include <span>
#include "../geometry_fuzz_support.hpp"

namespace gf = atl_test::geometry_fuzz;
namespace geo = atl::geometry;

namespace {
	template<geo::coordinate Coord>
	void membership(geo::polygon_overlay<Coord> const &overlay, std::vector<gf::rational_point> const &vertices,
					std::vector<gf::rational_point> const &first, std::vector<gf::rational_point> const &second, gf::rational_point const &query) {
		std::vector<atl::uint32> incident;
		for (std::size_t vertex = 0; vertex < vertices.size(); ++vertex) {
			if (!gf::rational_equal(vertices[vertex], query)) continue;
			for (std::size_t half = 0; half < overlay.arr.origin.size(); ++half)
				if (overlay.arr.origin[half] == vertex) incident.push_back(overlay.arr.face[half]);
			break;
		}
		if (incident.empty()) {
			for (std::size_t edge = 0; edge < overlay.arr.supporting.size(); ++edge) {
				if (!gf::rational_on(vertices[overlay.arr.origin[2 * edge]], vertices[overlay.arr.origin[2 * edge + 1]], query)) continue;
				incident = {overlay.arr.face[2 * edge], overlay.arr.face[2 * edge + 1]};
				break;
			}
		}
		if (incident.empty()) incident.push_back(gf::containing_face(overlay.arr, vertices, query));
		auto const check = [&](auto const &polygon, auto const &flags) {
			int const where = gf::polygon_location(polygon, query);
			bool any_inside = false, any_outside = false;
			for (auto const face : incident) {
				REQUIRE(face < flags.size());
				any_inside |= flags[face] != 0;
				any_outside |= flags[face] == 0;
			}
			// Flags describe OPEN face interiors. A boundary sample sees
			// both input sides, avoiding an invented closed-difference rule.
			REQUIRE(any_inside == (where >= 0));
			REQUIRE(any_outside == (where <= 0));
		};
		check(first, overlay.in_first);
		check(second, overlay.in_second);
	}

	template<geo::coordinate Coord>
	void verify(geo::polygon_overlay<Coord> const &overlay, std::vector<geo::point<Coord>> const &first, std::vector<geo::point<Coord>> const &second,
				std::vector<gf::rational_point> const &samples, std::optional<long double> intersection = {}) {
		auto const first_exact = gf::rational_polygon(first), second_exact = gf::rational_polygon(second);
		auto const vertices = gf::segment_vertices(overlay.segments);
		REQUIRE(overlay.arr.vertices.size() == vertices.size());
		REQUIRE(overlay.first_edge_count == first.size());
		REQUIRE(overlay.segments.size() == first.size() + second.size());
		REQUIRE(overlay.in_first.size() == overlay.arr.faces.size());
		REQUIRE(overlay.in_second.size() == overlay.arr.faces.size());
		REQUIRE(overlay.in_first[0] == 0);
		REQUIRE(overlay.in_second[0] == 0);
		long double const first_area = std::abs(gf::rounded(gf::area2(first))) / 2, second_area = std::abs(gf::rounded(gf::area2(second))) / 2;
		double const both = geo::intersection_area(overlay), either = geo::union_area(overlay), difference = geo::difference_area(overlay), symmetric = geo::symmetric_difference_area(overlay);
		long double const scale = (std::max)(1.0L, first_area + second_area);
		gf::close(either, first_area + second_area - both, scale, 512);
		gf::close(difference, first_area - both, scale, 512);
		gf::close(symmetric, first_area + second_area - 2 * both, scale, 512);
		REQUIRE(both >= -1e-10);
		REQUIRE(both <= (std::min)(first_area, second_area) + 1e-10L);
		if (intersection) gf::close(both, *intersection, scale, 512);
		for (auto const &query : samples) membership(overlay, vertices, first_exact, second_exact, query);
		for (auto const &polygon : {first_exact, second_exact})
			for (std::size_t index = 0; index < polygon.size(); ++index) {
				membership(overlay, vertices, first_exact, second_exact, polygon[index]);
				auto const &next = polygon[(index + 1) % polygon.size()];
				gf::rational_point const midpoint{polygon[index].x + next.x, polygon[index].y + next.y, gf::number(2)};
				membership(overlay, vertices, first_exact, second_exact, midpoint);
			}
	}

	// Rectilinear polygons have constant membership in every Cartesian cell
	// between input x/y coordinates. Exact midpoint winding and integer cell
	// areas give an independent area oracle, including concave L boundaries.
	template<geo::coordinate Coord>
	long double cell_intersection(std::vector<geo::point<Coord>> const &first, std::vector<geo::point<Coord>> const &second) {
		std::vector<std::int64_t> xs, ys;
		for (auto const &polygon : {first, second})
			for (auto const value : polygon) {
				xs.push_back(std::int64_t(value.x));
				ys.push_back(std::int64_t(value.y));
			}
		std::ranges::sort(xs);
		xs.erase(std::unique(xs.begin(), xs.end()), xs.end());
		std::ranges::sort(ys);
		ys.erase(std::unique(ys.begin(), ys.end()), ys.end());
		auto const first_exact = gf::rational_polygon(first), second_exact = gf::rational_polygon(second);
		std::int64_t total = 0;
		for (std::size_t column = 1; column < xs.size(); ++column)
			for (std::size_t row = 1; row < ys.size(); ++row) {
				gf::rational_point const query{gf::number(xs[column - 1] + xs[column]), gf::number(ys[row - 1] + ys[row]), gf::number(2)};
				if (gf::polygon_location(first_exact, query) > 0 && gf::polygon_location(second_exact, query) > 0) total += (xs[column] - xs[column - 1]) * (ys[row] - ys[row - 1]);
			}
		return static_cast<long double>(total);
	}
}

TEMPLATE_TEST_CASE("polygon overlay fuzz: area identities and exact input membership on all boundary kinds", "[geometry][fuzz]", long long, double) {
	atl_test::fuzz::sequence([](auto &random, auto step) {
		auto first = gf::radial_polygon<TestType>(random), second = gf::radial_polygon<TestType>(random);
		std::optional<long double> intersection;
		if (step % 4 == 0) {
			TestType const offset = TestType(gf::small(random, 4));
			first = {{0, 0}, {6, 0}, {6, 2}, {2, 2}, {2, 6}, {0, 6}};
			second = {{offset, 0}, {TestType(offset + 4), 0}, {TestType(offset + 4), 4}, {offset, 4}};
			intersection = cell_intersection(first, second);
		} else if (step % 4 == 1) {
			first = gf::hull(first);
			second = gf::hull(second);
			intersection = gf::rational_area(gf::intersection_vertices(first, second));
		} else if (step % 4 == 2) {
			second = first;
			intersection = std::abs(gf::rounded(gf::area2(first))) / 2;
		}
		if (step % 3 == 0) std::ranges::reverse(first);
		std::vector<gf::rational_point> samples;
		for (int index = 0; index < 3; ++index) samples.push_back({gf::number(gf::small(random, 32)), gf::number(gf::small(random, 32)), gf::number(4)});
		auto const overlay = geo::overlay_of(std::span(first), second);
		verify(overlay, first, second, samples, intersection);
	},
							 1000);
}

TEMPLATE_TEST_CASE("polygon overlay fuzz: holes, wrapper allocations and smaller results", "[geometry][fuzz][allocation]", long long, double) {
	using input_point = geo::point<TestType>;
	std::vector<input_point> const first{{0, 0}, {8, 0}, {8, 8}, {0, 8}}, second{{2, 2}, {6, 2}, {6, 6}, {2, 6}};
	std::deque<input_point> const range(second.begin(), second.end());
	gf::allocation_result([&] { return geo::overlay_of(first, range); }, [&](auto const &actual) { verify(actual, first, second, {}, 16); });
	gf::allocation_result([&] { return geo::intersection_area(first, range); }, [](double actual) { REQUIRE(actual == 16); });
	gf::allocation_result([&] { return geo::union_area(first, range); }, [](double actual) { REQUIRE(actual == 64); });
	gf::allocation_result([&] { return geo::difference_area(first, range); }, [](double actual) { REQUIRE(actual == 48); });
	gf::allocation_result([&] { return geo::symmetric_difference_area(first, range); }, [](double actual) { REQUIRE(actual == 48); });
	auto buffer = geo::overlay_of(first, range);
	bool hole = false;
	for (std::size_t face_index = 0; face_index < buffer.arr.faces.size(); ++face_index)
		if (buffer.in_first[face_index] && !buffer.in_second[face_index]) hole |= !buffer.arr.faces[face_index].holes.empty();
	REQUIRE(hole);
	std::array<input_point, 3> const triangle{{{20, 0}, {22, 0}, {20, 2}}};
	buffer = geo::overlay_of(triangle, triangle);
	std::vector<input_point> const smaller(triangle.begin(), triangle.end());
	verify(buffer, smaller, smaller, {}, 2);
	// Shared edge and single shared vertex have zero intersection area.
	for (auto const &touching : {std::vector<input_point>{{8, 0}, {10, 0}, {10, 8}, {8, 8}}, std::vector<input_point>{{8, 8}, {10, 8}, {10, 10}, {8, 10}}}) {
		auto const overlay = geo::overlay_of(first, touching);
		verify(overlay, first, touching, {}, 0);
	}
}
