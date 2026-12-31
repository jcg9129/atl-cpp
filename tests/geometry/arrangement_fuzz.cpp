#include <atl/geometry/arrangement.hpp>
#include <deque>
#include <span>
#include "../geometry_fuzz_support.hpp"

namespace gf = atl_test::geometry_fuzz;
namespace geo = atl::geometry;

namespace {
	void verify(geo::arrangement const &actual, gf::subdivision const &expected, long double scale = 16) {
		REQUIRE(actual.vertices.size() == expected.vertices.size());
		REQUIRE(actual.edge_count() == expected.pieces.size());
		// V - E + F = 1 + C, including disconnected isolated vertices.
		REQUIRE(actual.faces.size() + expected.vertices.size() == 1 + expected.components + expected.pieces.size());
		REQUIRE(actual.origin.size() == 2 * expected.pieces.size());
		REQUIRE(actual.next.size() == actual.origin.size());
		REQUIRE(actual.face.size() == actual.origin.size());
		for (std::size_t index = 0; index < expected.vertices.size(); ++index) {
			auto const &value = expected.vertices[index];
			gf::close(actual.vertices[index].x, gf::quotient(value.x, value.denominator), scale);
			gf::close(actual.vertices[index].y, gf::quotient(value.y, value.denominator), scale);
		}
		std::vector<bool> matched(expected.pieces.size(), false);
		for (std::size_t edge = 0; edge < actual.supporting.size(); ++edge) {
			auto const first = actual.origin[2 * edge], last = actual.origin[2 * edge + 1];
			REQUIRE(first < last);
			auto const found = std::ranges::find_if(expected.pieces, [&](auto const &piece) { return piece.first == first && piece.last == last; });
			REQUIRE(found != expected.pieces.end());
			auto const slot = std::size_t(found - expected.pieces.begin());
			REQUIRE_FALSE(matched[slot]);
			matched[slot] = true;
			auto supports = actual.supporting[edge];
			std::ranges::sort(supports);
			REQUIRE(supports == found->supports);
		}
		std::vector<unsigned> predecessors(actual.next.size(), 0);
		for (std::size_t half = 0; half < actual.next.size(); ++half) {
			REQUIRE(actual.next[half] < actual.next.size());
			REQUIRE(actual.face[half] < actual.faces.size());
			REQUIRE(actual.origin[actual.next[half]] == actual.to(atl::uint32(half)));
			REQUIRE(actual.face[actual.next[half]] == actual.face[half]);
			++predecessors[actual.next[half]];
		}
		for (auto const count : predecessors) REQUIRE(count == 1u);
		REQUIRE(actual.faces[0].outer == geo::arrangement::none);
		std::vector<bool> walked(actual.next.size(), false), isolated(actual.vertices.size(), false);
		for (std::size_t face_index = 0; face_index < actual.faces.size(); ++face_index) {
			auto const &face = actual.faces[face_index];
			long double area = 0;
			auto const walk = [&](atl::uint32 start, bool outer) {
				auto const polygon = gf::cycle_points(actual, expected.vertices, start);
				auto const signed_area = gf::rational_area(polygon);
				if (outer)
					REQUIRE(signed_area > 0);
				else
					REQUIRE(signed_area <= 1e-10L);
				auto half = start;
				do {
					REQUIRE_FALSE(walked[half]);
					walked[half] = true;
					REQUIRE(actual.face[half] == face_index);
					half = actual.next[half];
				} while (half != start);
				return signed_area;
			};
			if (face_index != 0) area += walk(face.outer, true);
			for (auto const start : face.holes) area += walk(start, false);
			gf::close(face.area, area, scale * scale, 512);
			for (auto const vertex : face.isolated) {
				REQUIRE(vertex < actual.vertices.size());
				REQUIRE_FALSE(isolated[vertex]);
				isolated[vertex] = true;
				REQUIRE(std::ranges::find(actual.origin, vertex) == actual.origin.end());
				REQUIRE(gf::containing_face(actual, expected.vertices, expected.vertices[vertex]) == face_index);
			}
		}
		for (bool const seen : walked) REQUIRE(seen);
		for (std::size_t vertex = 0; vertex < actual.vertices.size(); ++vertex)
			REQUIRE(isolated[vertex] == (std::ranges::find(actual.origin, vertex) == actual.origin.end()));
	}
}

TEMPLATE_TEST_CASE("arrangement fuzz: brute rational vertices, split pieces, supports and Euler", "[geometry][fuzz]", int, long long, double) {
	atl_test::fuzz::sequence([](auto &random, auto step) {
		auto input = gf::segments<TestType>(random, step);
		if (step % 7 == 0) {
			// Nested boundaries create holes; point and slit components nest too.
			input.insert(input.end(), {{{-6, -6}, {6, -6}}, {{6, -6}, {6, 6}}, {{6, 6}, {-6, 6}}, {{-6, 6}, {-6, -6}}});
		}
		auto const expected = gf::subdivide(input);
		auto const actual = geo::arrangement_of(std::span(input));
		verify(actual, expected);
	},
							 1000);
}

TEMPLATE_TEST_CASE("arrangement fuzz: nested holes, bounds, allocation failures and smaller ownership", "[geometry][fuzz][allocation]", long long, double) {
	using input_segment = geo::segment<TestType>;
	std::vector<input_segment> input;
	for (TestType const side : {TestType(6), TestType(3)}) {
		input.insert(input.end(), {{{-side, -side}, {side, -side}}, {{side, -side}, {side, side}}, {{side, side}, {-side, side}}, {{-side, side}, {-side, -side}}});
	}
	input.insert(input.end(), {{{-1, 0}, {1, 0}}, {{0, 1}, {0, 1}}, {{10, 10}, {10, 10}}});
	auto const expected = gf::subdivide(input);
	gf::allocation_result([&] { return geo::arrangement_of(input); }, [&](auto const &actual) { verify(actual, expected); });
	std::deque<input_segment> const smaller{{{0, 0}, {0, 0}}};
	auto buffer = geo::arrangement_of(input);
	buffer = geo::arrangement_of(smaller);
	verify(buffer, gf::subdivide(std::vector(smaller.begin(), smaller.end())));
	buffer = geo::arrangement_of(std::span<input_segment const>{});
	verify(buffer, gf::subdivide(std::vector<input_segment>{}));
	TestType const extent = TestType(static_cast<long long>((std::uint64_t(1) << 32) - 1));
	std::vector<input_segment> const limits{{{-extent, -extent}, {extent, extent}}, {{-extent, extent}, {extent, -extent}}, {{0, -extent}, {0, extent}}};
	auto const at_limits = geo::arrangement_of(limits);
	verify(at_limits, gf::subdivide(limits), static_cast<long double>(extent));
}
