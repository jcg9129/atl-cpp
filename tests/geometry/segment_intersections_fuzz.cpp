#include <atl/geometry/segment_intersections.hpp>
#include <algorithm>
#include <deque>
#include <span>
#include "../geometry_fuzz_support.hpp"

namespace gf = atl_test::geometry_fuzz;
namespace geo = atl::geometry;

namespace {
	template<typename Event>
	void check_event(Event const &actual, gf::model_event const &expected, long double scale) {
		gf::close(actual.at.x, gf::quotient(expected.at.x, expected.at.denominator), scale);
		gf::close(actual.at.y, gf::quotient(expected.at.y, expected.at.denominator), scale);
		auto const sorted = [](auto const &values) {
			std::vector<std::uint32_t> result(values.begin(), values.end());
			std::ranges::sort(result);
			return result;
		};
		REQUIRE(sorted(actual.starting) == expected.starting);
		REQUIRE(sorted(actual.ending) == expected.ending);
		REQUIRE(sorted(actual.passing) == expected.passing);
	}

	template<typename Events>
	void check_events(Events const &actual, std::vector<gf::model_event> const &expected, long double scale = 16) {
		REQUIRE(actual.size() == expected.size());
		for (std::size_t index = 0; index < expected.size(); ++index) check_event(actual[index], expected[index], scale);
	}

	template<geo::coordinate Coord>
	void compare_segment_events(std::vector<geo::segment<Coord>> const &input, long double scale = 16) {
		auto const expected = gf::segment_events(input);
		auto const actual = geo::segment_intersections(std::span(input));
		check_events(actual, expected, scale);
		auto values = input | std::views::transform([](auto value) { return value; });
		geo::segment_intersections_view view(values);
		std::size_t index = 0;
		for (auto const event : view) {
			REQUIRE(index < expected.size());
			check_event(event, expected[index], scale);
			++index;
		}
		REQUIRE(index == expected.size());
	}
}

TEMPLATE_TEST_CASE("segment intersections fuzz: exact all-pairs events and overlap partitions", "[geometry][fuzz]", int, long long, double) {
	atl_test::fuzz::sequence([](auto &random, auto step) { compare_segment_events(gf::segments<TestType>(random, step)); }, 1000);
}

TEST_CASE("segment intersections fuzz: limits and near-coincident floating events", "[geometry][fuzz]") {
	atl_test::fuzz::sequence([](auto &random, auto step) {
		if (step % 2 == 0) {
			long long const extent = static_cast<long long>((std::uint64_t(1) << 32) - 1);
			std::vector<geo::segment<long long>> input;
			for (int index = 0; index < 3; ++index)
				input.push_back({{gf::small(random) < 0 ? -extent : extent, gf::small(random)}, {gf::small(random), gf::small(random) < 0 ? -extent : extent}});
			compare_segment_events(input, static_cast<long double>(extent));
		} else {
			double const perturbation = std::ldexp(1.0, -48 - int(random() % 5));
			std::vector<geo::segment<double>> const input{{{0, 0}, {1, 1}}, {{0, perturbation}, {1, 1}}, {{0, 1}, {1, 0}}, {{0.5, -1}, {0.5, 2}}};
			compare_segment_events(input);
		}
	},
							 1000);
}

TEMPLATE_TEST_CASE("segment intersections fuzz: allocation sweeps, lazy traversal and smaller results", "[geometry][fuzz][allocation]", int, double) {
	using input_segment = geo::segment<TestType>;
	std::deque<input_segment> const input{{{0, 0}, {8, 8}}, {{0, 8}, {8, 0}}, {{4, -2}, {4, 10}}, {{2, 2}, {6, 6}}, {{0, 0}, {8, 8}}, {{4, 4}, {4, 4}}};
	auto const expected = gf::segment_events(std::vector(input.begin(), input.end()));
	gf::allocation_result([&] { return geo::segment_intersections(input); }, [&](auto const &actual) { check_events(actual, expected); });
	gf::allocation_result([&] {
		std::vector<geo::materialized_intersection> result;
		geo::segment_intersections_view view(input);
		for (auto const event : view) result.push_back({event.at, {event.starting.begin(), event.starting.end()}, {event.ending.begin(), event.ending.end()}, {event.passing.begin(), event.passing.end()}, event.below});
		return result; }, [&](auto const &actual) { check_events(actual, expected); });
	auto buffer = geo::segment_intersections(input);
	std::array<input_segment, 2> const smaller{{{{0, 0}, {2, 2}}, {{0, 2}, {2, 0}}}};
	buffer = geo::segment_intersections(smaller);
	check_events(buffer, gf::segment_events(std::vector(smaller.begin(), smaller.end())));
	buffer = geo::segment_intersections(std::span<input_segment const>{});
	REQUIRE(buffer.empty());
}
