#include <atl/dp/convex_piecewise_linear.hpp>
#include <cstdint>
#include <limits>
#include <tuple>
#include "slope_fuzz_support.hpp"

namespace {
	namespace sf = atl_test::slope_fuzz;
	namespace fz = atl_test::fuzz;
	using slope_positions = std::tuple<std::int32_t, std::int64_t>;

	template<typename Position>
	void check_values(atl::convex_piecewise_linear<Position> const &function, sf::table_function const &model) {
		sf::check_queries(function, model);
		REQUIRE(function.minimum() == model.minimum());
		bool equal = true;
		for (int point = -sf::table_function::radius; point <= sf::table_function::radius; ++point)
			equal &= function(Position(point)) == model.at(point);
		REQUIRE(equal);
		auto copy = function;
		auto const constant = function.constant_term();
		auto const left = function.leftmost_slope();
		auto const breakpoints = copy.take_breakpoints();
		sf::check_breakpoints(breakpoints, model);
		bool reconstructed = true;
		for (int point = -12; point <= 12; ++point) {
			auto value = constant + left * point;
			for (auto const &entry : breakpoints)
				value += std::int64_t(entry.weight) * std::max<std::int64_t>(0, point - entry.position);
			reconstructed &= value == model.at(point);
		}
		REQUIRE(reconstructed);
		REQUIRE(copy.minimum() == 0);
		REQUIRE(copy.leftmost_slope() == 0);
		REQUIRE(copy.rightmost_slope() == 0);
	}
}

TEMPLATE_LIST_TEST_CASE("slope fuzz: all unit operations against pointwise values", "[dp][fuzz][slope]", slope_positions) {
	atl::convex_piecewise_linear<TestType> reused;
	fz::sequence([&](auto &random, auto step) {
		reused = {};
		sf::table_function model;
		check_values(reused, model);
		unsigned const count = step % 5 == 0 ? 1u : 12u;
		for (unsigned index = 0; index < count; ++index) {
			auto const kind = unsigned((step + index + random()) % 10);
			INFO("operation=" << index << " kind=" << kind);
			sf::operation<TestType>(reused, model, kind, int(random() % 9) - 4, 1, random);
			check_values(reused, model);
		}
		// Aliased arguments observe the value before the operation starts.
		auto const adjustment = 3 - reused.minimum();
		reused.add_constant(adjustment);
		auto const unshifted = model;
		model.rebuild([&](int arg) { return unshifted.at(arg) + adjustment; });
		check_values(reused, model);
		auto const point = reused.minimum();
		auto const before = model;
		reused.add_absolute(reused.minimum());
		model.rebuild([&](int arg) { return before.at(arg) + std::abs(std::int64_t(arg) - point); });
		check_values(reused, model);
		sf::check_breakpoints(reused.take_breakpoints(), model);
		check_values(reused, {});
	},
				 1000);
}

TEST_CASE("slope fuzz: allocation failures permit reset and rebuild", "[dp][fuzz][slope][allocation]") {
	using function_type = atl::convex_piecewise_linear<std::int64_t>;
	auto make = [] {
		function_type result;
		for (int point = -8; point <= 8; ++point) result.add_absolute(point);
		return result;
	};
	for (unsigned kind = 0; kind < 9; ++kind) {
		auto run = [&](function_type &function) {
			if (kind == 0) function.reserve(100);
			if (kind == 1) function.add_rising_hinge(-20);
			if (kind == 2) function.add_falling_hinge(20);
			if (kind == 3) function.add_absolute(20);
			if (kind == 4) (void)function.insert_segment(3, 4);
			if (kind == 5) (void)function.insert_segment(-3, 4);
			if (kind == 6) (void)function.take_breakpoints();
			if (kind == 7) function = make();
			if (kind == 8) {
				auto copy = function;
				function = copy;
			}
		};
		auto expected = make();
		run(expected);
		fz::allocation_sweep(make, run, [&](auto &function, bool failed) {
			if (failed) {
				// No unchanged-state guarantee for compound mutations. Reset via
				// move assignment, then repeat against the successful baseline.
				function = make();
				run(function);
			}
			bool equal = function.minimum() == expected.minimum();
			for (int point = -25; point <= 25; ++point) equal &= function(point) == expected(point);
			REQUIRE(equal);
			function = {};
			function.add_absolute(2);
			REQUIRE(function(-1) == 3);
		});
	}
}

TEMPLATE_LIST_TEST_CASE("slope fuzz: wide differences near position limits", "[dp][fuzz][slope]", slope_positions) {
	using position_type = TestType;
	auto const low = (std::numeric_limits<position_type>::min)();
	auto const high = (std::numeric_limits<position_type>::max)();
	atl::convex_piecewise_linear<position_type> function;
	function.add_absolute(low);
	function.add_constant(low);
	// |high-low|+low == high: the distance alone does not fit Position.
	REQUIRE(function(high) == high);
	REQUIRE(function.minimum() == low);
	REQUIRE(function.minimizers().lower == low);
	REQUIRE(function.minimizers().upper == low);
}
