#include <atl/geometry/point_location.hpp>
#include <deque>
#include <span>
#include "../geometry_fuzz_support.hpp"

namespace gf = atl_test::geometry_fuzz;
namespace geo = atl::geometry;

namespace {
	geo::location brute(geo::arrangement const &arr, std::vector<gf::rational_point> const &vertices, gf::rational_point const &query) {
		REQUIRE(arr.vertices.size() == vertices.size());
		for (std::size_t vertex = 0; vertex < vertices.size(); ++vertex)
			if (gf::rational_equal(vertices[vertex], query)) return {geo::location_kind::vertex, atl::uint32(vertex)};
		for (std::size_t edge = 0; edge < arr.supporting.size(); ++edge)
			if (gf::rational_on(vertices[arr.origin[2 * edge]], vertices[arr.origin[2 * edge + 1]], query)) return {geo::location_kind::edge, atl::uint32(edge)};
		return {geo::location_kind::face, gf::containing_face(arr, vertices, query)};
	}

	template<geo::coordinate Coord>
	void compare_point_locations(std::vector<geo::segment<Coord>> const &input, std::vector<geo::point<Coord>> const &queries) {
		auto const arr = geo::arrangement_of(input);
		auto const vertices = gf::segment_vertices(input);
		auto values = input | std::views::transform([](auto value) { return value; });
		geo::point_location<Coord> const online(arr, values);
		auto const batch = geo::locations_of(arr, input, std::span(queries));
		REQUIRE(batch.size() == queries.size());
		for (std::size_t index = 0; index < queries.size(); ++index) {
			auto const expected = brute(arr, vertices, gf::rational(gf::lift(queries[index])));
			REQUIRE(online.location_of(queries[index]) == expected);
			REQUIRE(batch[index] == expected);
		}
		// Query batches are independent of previous larger batches.
		auto const empty = geo::locations_of(arr, input, std::span<geo::point<Coord> const>{});
		REQUIRE(empty.empty());
	}
}

TEMPLATE_TEST_CASE("point location fuzz: brute face winding, edge and vertex priority", "[geometry][fuzz]", long long, double) {
	atl_test::fuzz::sequence([](auto &random, auto step) {
		auto input = gf::segments<TestType>(random, step, 4);
		// A box ensures off-boundary points exercise bounded faces too.
		if (step % 2 == 0) input.insert(input.end(), {{{-5, -5}, {5, -5}}, {{5, -5}, {5, 5}}, {{5, 5}, {-5, 5}}, {{-5, 5}, {-5, -5}}});
		std::vector<geo::point<TestType>> queries;
		for (auto const &value : input) {
			queries.push_back(value.a);
			if constexpr (std::floating_point<TestType>) queries.push_back({(value.a.x + value.b.x) / 2, (value.a.y + value.b.y) / 2});
		}
		for (int index = 0; index < 3; ++index) {
			auto query = gf::grid_point<TestType>(random);
			if constexpr (std::floating_point<TestType>) {
				query.x /= 4;
				query.y /= 4;
			}
			queries.push_back(query);
		}
		compare_point_locations(input, queries);
	},
							 1000);
}

TEMPLATE_TEST_CASE("point location fuzz: allocation sweeps retain an existing index and smaller batches", "[geometry][fuzz][allocation]", int, double) {
	using input_segment = geo::segment<TestType>;
	using query_point = geo::point<TestType>;
	std::vector<input_segment> const input{{{0, 0}, {8, 0}}, {{8, 0}, {8, 8}}, {{8, 8}, {0, 8}}, {{0, 8}, {0, 0}}, {{2, 2}, {6, 2}}, {{6, 2}, {6, 6}}, {{6, 6}, {2, 6}}, {{2, 6}, {2, 2}}, {{3, 3}, {3, 3}}};
	auto const arr = geo::arrangement_of(input);
	auto const vertices = gf::segment_vertices(input);
	std::deque<query_point> const queries{{0, 0}, {4, 0}, {1, 1}, {4, 4}, {3, 3}, {9, 9}};
	auto const verify = [&](auto const &index) {
		for (auto const query : queries) REQUIRE(index.location_of(query) == brute(arr, vertices, gf::rational(gf::lift(query))));
	};
	geo::point_location<TestType> const retained(arr, input);
	gf::allocation_result([&] { return geo::point_location<TestType>(arr, input); }, [&](auto const &actual) { verify(actual); verify(retained); });
	gf::allocation_result([&] { return geo::locations_of(arr, input, queries); }, [&](auto const &actual) {
		REQUIRE(actual.size() == queries.size());
		for (std::size_t index = 0; index < queries.size(); ++index) REQUIRE(actual[index] == brute(arr, vertices, gf::rational(gf::lift(queries[index]))));
		verify(retained); });
	auto buffer = geo::locations_of(arr, input, queries);
	std::array<query_point, 1> const smaller{{{9, 9}}};
	buffer = geo::locations_of(arr, input, smaller);
	REQUIRE(buffer == std::vector<geo::location>{{geo::location_kind::face, geo::arrangement::unbounded_face}});
	buffer = geo::locations_of(arr, input, std::span<query_point const>{});
	REQUIRE(buffer.empty());
}

TEST_CASE("point location fuzz: coordinate bounds and exact floating sliver queries", "[geometry][fuzz]") {
	long long const extent = static_cast<long long>((std::uint64_t(1) << 32) - 1);
	compare_point_locations(std::vector<geo::segment<long long>>{{{-extent, -extent}, {extent, extent}}, {{-extent, extent}, {extent, -extent}}},
							std::vector<geo::point<long long>>{{0, 0}, {-extent, -extent}, {extent, extent}, {0, extent}, {1, 1}});
	for (int const exponent : {-40, 0, 40}) {
		double const scale = std::ldexp(1.0, exponent), thin = scale * 0x1p-50;
		std::vector<geo::segment<double>> const input{{{0, 0}, {scale, scale}}, {{0, thin}, {scale, scale}}, {{0, 0}, {0, thin}}};
		compare_point_locations(input, std::vector<geo::point<double>>{{0, 0}, {0, thin}, {scale, scale}, {scale / 2, scale / 2}, {scale / 2, scale / 2 + thin / 4}, {scale / 2, scale / 2 + thin}, {scale, 0}});
	}
}
