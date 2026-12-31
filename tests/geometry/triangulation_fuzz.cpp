// Include the reduced entry first: integral instantiations need no floating extension.
#include <atl/geometry/triangulation_core.hpp>
#include <atl/geometry/triangulation_integral.hpp>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <random>
#include <ranges>
#include <set>
#include <span>
#include <utility>
#include <vector>
#include "../geometry_fuzz_support.hpp"

namespace triangulation_fuzz_reduced {
	inline auto integral_call(std::vector<atl::geometry::point<int>> const &polygon) {
		return atl::geometry::triangulation_of(polygon);
	}
}

#include <atl/geometry/triangulation.hpp>

namespace {
	namespace gf = atl_test::geometry_fuzz;
	namespace geo = atl::geometry;

	template<geo::coordinate Coord>
	void verify_polygon(std::vector<geo::point<Coord>> const &polygon, geo::triangulation const &result, bool detailed = true) {
		auto const area = gf::area2(polygon);
		if (polygon.size() < 3 || gf::sign(area) == 0) {
			REQUIRE(result.triangles.empty());
			REQUIRE(result.dual_edges.empty());
			return;
		}
		REQUIRE(result.triangles.size() == polygon.size() - 2);
		REQUIRE(result.dual_edges.size() == polygon.size() - 3);
		auto const incidence = gf::mesh(polygon, result.triangles, area);
		std::set<gf::mesh_edge> boundary;
		for (std::size_t index = 0; index < polygon.size(); ++index) {
			auto first = geo::vertex_index(index), second = geo::vertex_index((index + 1) % polygon.size());
			boundary.insert(gf::undirected(first, second));
			if (gf::sign(area) < 0) std::swap(first, second);
			auto const found = incidence.find(gf::undirected(first, second));
			REQUIRE(found != incidence.end());
			REQUIRE(found->second.size() == 1);
			auto const owner = found->second[0];
			REQUIRE(result.triangles[owner[0]][owner[1]] == first);
			REQUIRE(result.triangles[owner[0]][(owner[1] + 1) % 3] == second);
		}
		std::set<std::pair<std::size_t, std::size_t>> dual;
		for (auto const &[edge, owners] : incidence) {
			REQUIRE(owners.size() == (boundary.contains(edge) ? 1u : 2u));
			if (owners.size() == 2) dual.emplace((std::min)(owners[0][0], owners[1][0]), (std::max)(owners[0][0], owners[1][0]));
		}
		gf::components groups(result.triangles.size());
		for (auto const &edge : result.dual_edges) {
			REQUIRE(edge[0] < result.triangles.size());
			REQUIRE(edge[1] < result.triangles.size());
			REQUIRE(dual.erase({(std::min)(edge[0], edge[1]), (std::max)(edge[0], edge[1])}) == 1);
			bool const joined = groups.join(edge[0], edge[1]);
			REQUIRE(joined);
		}
		REQUIRE(dual.empty());
		// Every boundary edge appears, hence every original vertex participates.
		// Positive faces, balanced interior edges and this boundary also give
		// a linear-size tiling certificate during the larger allocation sweep.
		if (!detailed) return;
		auto const exact_polygon = gf::rational_polygon(polygon);
		for (std::size_t index = 0; index < result.triangles.size(); ++index) {
			auto const &triangle = result.triangles[index];
			gf::exact_point sum{};
			for (auto vertex : triangle) {
				auto const value = gf::lift(polygon[vertex]);
				sum.x = sum.x + value.x;
				sum.y = sum.y + value.y;
			}
			REQUIRE(gf::polygon_location(exact_polygon, {sum.x, sum.y, gf::number(3)}) == 1);
			for (std::size_t slot = 0; slot < 3; ++slot) {
				auto const first = gf::lift(polygon[triangle[slot]]), second = gf::lift(polygon[triangle[(slot + 1) % 3]]);
				REQUIRE(gf::polygon_location(exact_polygon, {first.x + second.x, first.y + second.y, gf::number(2)}) >= 0);
				// No diagonal may strand a retained collinear boundary vertex.
				for (std::size_t vertex = 0; vertex < polygon.size(); ++vertex) {
					if (vertex == triangle[slot] || vertex == triangle[(slot + 1) % 3]) continue;
					REQUIRE_FALSE(gf::on(gf::path<Coord>{polygon[triangle[slot]], polygon[triangle[(slot + 1) % 3]], gf::domain::segment}, polygon[vertex]));
				}
			}
			for (std::size_t other = 0; other < index; ++other)
				REQUIRE(gf::separated(polygon, triangle, result.triangles[other]));
		}
	}
}

TEMPLATE_TEST_CASE("polygon triangulation fuzz: exact tiling, containment, disjoint interiors and dual tree", "[geometry][fuzz][triangulation]", short, int, long long, float, double) {
	atl_test::fuzz::sequence([](auto &random, std::uint64_t step) {
		auto polygon = gf::radial_polygon<TestType>(random);
		switch (step % 4) {
		case 0:
			polygon = gf::hull(polygon);
			break;
		case 1:
			polygon = gf::comb_polygon<TestType>(random, 1 + std::size_t(random() % 2));
			break;
		case 2: { // An exact midpoint inserts a straight boundary vertex.
			for (auto &vertex : polygon) {
				vertex.x *= TestType(2);
				vertex.y *= TestType(2);
			}
			auto const first = polygon[0], second = polygon[1];
			polygon.insert(polygon.begin() + 1, {TestType((first.x + second.x) / TestType(2)), TestType((first.y + second.y) / TestType(2))});
			break;
		}
		default:
			break;
		}
		if (step % 2 == 0) std::ranges::reverse(polygon);
		std::rotate(polygon.begin(), polygon.begin() + std::ptrdiff_t(random() % polygon.size()), polygon.end());
		REQUIRE(gf::simple_polygon(polygon));
		verify_polygon(polygon, geo::triangulation_of(polygon));
		// The oriented manifold/boundary certificate also proves a tiling.
		// Avoid repeating the quadratic containment/overlap scans for ears.
		verify_polygon(polygon, geo::triangulation_of_by_ear_clipping(std::span(polygon)), false);
	},
							 1000);
}

TEST_CASE("polygon triangulation fuzz: public sweep dispatch with reflex teeth and collinear runs", "[geometry][fuzz][triangulation]") {
	std::mt19937_64 random(0x41544c);
	for (bool straight : {false, true}) {
		auto polygon = gf::comb_polygon<int>(random, straight ? 20u : 33u, straight);
		std::size_t non_convex = 0;
		for (std::size_t index = 0; index < polygon.size(); ++index)
			non_convex += gf::sign(gf::turn(polygon[index], polygon[(index + 1) % polygon.size()], polygon[(index + 2) % polygon.size()])) <= 0;
		REQUIRE(non_convex > 8u * std::bit_width(polygon.size()));
		for (int winding = 0; winding < 2; ++winding) {
			REQUIRE(gf::simple_polygon(polygon));
			verify_polygon(polygon, triangulation_fuzz_reduced::integral_call(polygon));
			std::vector<geo::point<double>> floating;
			for (auto vertex : polygon) floating.push_back({static_cast<double>(vertex.x), static_cast<double>(vertex.y)});
			verify_polygon(floating, geo::triangulation_of(floating), winding == 0);
			std::ranges::reverse(polygon);
		}
	}
}

TEMPLATE_TEST_CASE("polygon triangulation fuzz: coordinate limits, degeneracies and range forms", "[geometry][fuzz][triangulation]", short, int, long long, float, double) {
	using vertex = geo::point<TestType>;
	TestType high, low;
	if constexpr (std::signed_integral<TestType>) {
		if constexpr (sizeof(TestType) == 8) {
			high = TestType((std::uint64_t(1) << 62) - 1);
			low = TestType(-high);
		} else {
			high = (std::numeric_limits<TestType>::max)();
			low = (std::numeric_limits<TestType>::min)();
		}
	} else {
		high = TestType(1024);
		low = TestType(-1024);
	}
	std::array<vertex, 5> const array{{{low, low}, {high, low}, {high, high}, {0, high}, {low, high}}};
	std::vector<vertex> const polygon(array.begin(), array.end());
	verify_polygon(polygon, geo::triangulation_of(array));
	verify_polygon(polygon, geo::triangulation_of(std::vector(polygon)));
	verify_polygon(polygon, geo::triangulation_of(std::span(polygon)));
	auto values = polygon | std::views::transform([](auto value) { return value; });
	verify_polygon(polygon, geo::triangulation_of(values));
	auto non_common = std::ranges::subrange(std::counted_iterator(polygon.begin(), std::ptrdiff_t(polygon.size())), std::default_sentinel);
	verify_polygon(polygon, geo::triangulation_of_by_ear_clipping(non_common));
	for (std::vector<vertex> const &degenerate : {std::vector<vertex>{}, {{0, 0}}, {{0, 0}, {1, 1}}, {{0, 0}, {1, 1}, {2, 2}, {3, 3}}}) {
		verify_polygon(degenerate, geo::triangulation_of(degenerate));
		verify_polygon(degenerate, geo::triangulation_of_by_ear_clipping(degenerate));
	}
}

TEMPLATE_TEST_CASE("polygon triangulation fuzz: floating expansion envelope and ulp perturbations", "[geometry][fuzz][triangulation]", float, double) {
	for (int exponent : {-100, 98}) {
		TestType const scale = std::ldexp(TestType(1), exponent);
		std::vector<geo::point<TestType>> polygon{{0, 0}, {4 * scale, 0}, {4 * scale, 4 * scale}, {2 * scale, 4 * scale}, {0, 4 * scale}};
		polygon[3].y = std::nextafter(polygon[3].y, TestType(0));
		verify_polygon(polygon, geo::triangulation_of(polygon));
		std::ranges::reverse(polygon);
		verify_polygon(polygon, geo::triangulation_of_by_ear_clipping(polygon));
	}
}

TEST_CASE("polygon triangulation fuzz: shrinking caller storage and replacing owned results", "[geometry][fuzz][triangulation]") {
	std::mt19937_64 random(42);
	auto polygon = gf::comb_polygon<int>(random, 34, true);
	auto result = geo::triangulation_of(polygon);
	verify_polygon(polygon, result, false);
	polygon = {{0, 0}, {4, 0}, {0, 4}};
	result = geo::triangulation_of(polygon);
	verify_polygon(polygon, result);
	polygon.clear();
	result = geo::triangulation_of(polygon);
	verify_polygon(polygon, result);
}

TEST_CASE("polygon triangulation fuzz: allocation sweeps for ear clipping and public sweep", "[geometry][fuzz][triangulation][allocation]") {
	std::mt19937_64 random(42);
	auto const small = gf::radial_polygon<int>(random), large = gf::comb_polygon<int>(random, 20, true);
	for (auto const *polygon : {&small, &large}) {
		auto const original = *polygon;
		gf::allocation_result([&] { return geo::triangulation_of(*polygon); }, [&](auto const &result) {
			REQUIRE(*polygon == original);
			verify_polygon(*polygon, result, false); });
	}
	gf::allocation_result([&] { return geo::triangulation_of_by_ear_clipping(small); }, [&](auto const &result) { verify_polygon(small, result); });
	std::vector<geo::point<int>> const triangle{{0, 0}, {4, 0}, {0, 4}};
	atl_test::fuzz::allocation_sweep([&] { return geo::triangulation_of(triangle); },
									 [&](auto &state) { auto local = geo::triangulation_of(small); state = std::move(local); },
									 [&](auto &state, bool failed) {
										 verify_polygon(failed ? triangle : small, state);
										 auto local = geo::triangulation_of(small);
										 state = std::move(local);
										 verify_polygon(small, state);
									 });
}
