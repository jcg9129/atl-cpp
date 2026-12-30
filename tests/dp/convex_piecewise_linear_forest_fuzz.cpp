#include <atl/dp/convex_piecewise_linear_forest.hpp>
#include <array>
#include <cstdint>
#include <limits>
#include <tuple>
#include <utility>
#include "slope_fuzz_support.hpp"

namespace {
	namespace sf = atl_test::slope_fuzz;
	namespace fz = atl_test::fuzz;
	using forest_positions = std::tuple<std::int32_t, std::int64_t>;

	template<typename Forest>
	void check_forest(Forest &forest, std::array<sf::table_function, 3> const &models) {
		REQUIRE(forest.function_count() == models.size());
		for (std::size_t index = 0; index < models.size(); ++index) {
			auto function = forest[forest.id(index)];
			REQUIRE(function.id().index() == index);
			sf::check_queries(function, models[index]);
			auto const observed = std::as_const(forest)[forest.id(index)];
			REQUIRE(observed.id() == function.id());
			REQUIRE(observed.leftmost_slope() == function.leftmost_slope());
			REQUIRE(observed.rightmost_slope() == function.rightmost_slope());
		}
		auto copy = forest;
		for (std::size_t index = 0; index < models.size(); ++index) {
			auto function = copy[copy.id(index)];
			sf::check_breakpoints(function.take_breakpoints(), models[index]);
			sf::check_queries(function, {});
		}
	}
}

TEMPLATE_LIST_TEST_CASE("forest fuzz: weighted operations and destructive merges", "[dp][fuzz][slope_forest]", forest_positions) {
	atl::convex_piecewise_linear_forest<TestType> forest;
	fz::sequence([&](auto &random, auto step) {
		forest = atl::convex_piecewise_linear_forest<TestType>(2);
		auto const added = forest.add_function(); // before id(2): the operands of == are unsequenced
		REQUIRE(added == forest.id(2));
		std::array<sf::table_function, 3> models{};
		check_forest(forest, models);
		unsigned const count = step % 5 == 0 ? 1u : 12u;
		for (unsigned index = 0; index < count; ++index) {
			std::size_t const target = std::size_t(random() % 3);
			unsigned const kind = unsigned((step + index + random()) % 11);
			INFO("operation=" << index << " function=" << target << " kind=" << kind);
			if (kind == 10) {
				std::size_t const source = (target + 1 + std::size_t(random() % 2)) % 3;
				forest.merge(forest.id(target), forest.id(source));
				auto const before = models[target];
				models[target].rebuild([&](int arg) { return before.at(arg) + models[source].at(arg); });
				models[source] = {};
			} else {
				auto function = forest[forest.id(target)];
				sf::operation<TestType>(function, models[target], kind, int(random() % 9) - 4, int(random() % 5), random);
			}
			check_forest(forest, models);
		}
	},
				 1000);
}

TEST_CASE("forest fuzz: allocating operations retry after resetting a forest", "[dp][fuzz][slope_forest][allocation]") {
	using forest_type = atl::convex_piecewise_linear_forest<std::int64_t>;
	auto make = [] {
		forest_type forest(2);
		for (int point = -5; point <= 5; ++point) forest[forest.id(0)].add_absolute(point, 3);
		forest[forest.id(1)].add_absolute(3, 2);
		return forest;
	};
	for (unsigned kind = 0; kind < 12; ++kind) {
		auto run = [&](forest_type &forest) {
			auto function = forest[forest.id(0)];
			if (kind == 0) forest.reserve(100);
			if (kind == 1) (void)forest.add_function();
			if (kind == 2) function.add_rising_hinge(-10, 4);
			if (kind == 3) function.add_falling_hinge(10, 4);
			if (kind == 4) function.add_absolute(10, 4);
			if (kind == 5) (void)function.insert_segment(3, 4);
			if (kind == 6) (void)function.take_window_minimum(-1, 3);
			if (kind == 7) (void)function.minimizers();
			if (kind == 8) (void)function.take_breakpoints();
			if (kind == 9) forest = make();
			if (kind == 10) {
				auto copy = forest;
				forest = std::move(copy);
			}
			if (kind == 11) forest.merge(forest.id(0), forest.id(1));
		};
		auto expected = make();
		run(expected);
		fz::allocation_sweep(make, run, [&](auto &forest, bool failed) {
			if (failed) {
				forest = make();
				run(forest);
			}
			REQUIRE(forest.function_count() == expected.function_count());
			auto expected_copy = expected;
			for (std::size_t index = 0; index < forest.function_count(); ++index) {
				auto function = forest[forest.id(index)];
				auto reference = expected_copy[expected_copy.id(index)];
				REQUIRE(function.leftmost_slope() == reference.leftmost_slope());
				REQUIRE(function.rightmost_slope() == reference.rightmost_slope());
				auto const actual = function.take_breakpoints(), wanted = reference.take_breakpoints();
				REQUIRE(actual.size() == wanted.size());
				bool equal = true;
				for (std::size_t entry = 0; entry < actual.size(); ++entry)
					equal &= actual[entry].position == wanted[entry].position && actual[entry].weight == wanted[entry].weight;
				REQUIRE(equal);
				function.add_absolute(1);
				REQUIRE(function.minimizers().lower == 1);
			}
		});
	}
}

TEMPLATE_LIST_TEST_CASE("forest fuzz: large weights and positions need no per-unit storage", "[dp][fuzz][slope_forest]", forest_positions) {
	atl::convex_piecewise_linear_forest<TestType, std::int32_t> forest(2);
	auto const low = (std::numeric_limits<TestType>::min)();
	auto const high = (std::numeric_limits<TestType>::max)();
	auto const weight = (std::numeric_limits<std::int32_t>::max)() / 4;
	forest[forest.id(0)].add_absolute(low, weight);
	forest[forest.id(1)].add_absolute(high, weight);
	forest.merge(forest.id(0), forest.id(1));
	auto function = forest[forest.id(0)];
	REQUIRE(function.minimizers().lower == low);
	REQUIRE(function.minimizers().upper == high);
	REQUIRE(function.take_breakpoints().size() == 2);
}

TEST_CASE("forest fuzz: clipping and inserting on functions without a minimum", "[dp][fuzz][slope_forest]") {
	fz::sequence([](auto &random, auto) {
		atl::convex_piecewise_linear_forest<std::int64_t> forest(2);
		std::array<sf::table_function, 2> models{};
		for (std::size_t index = 0; index < models.size(); ++index) {
			auto function = forest[forest.id(index)];
			int const point = int(random() % 9) - 4;
			std::int64_t const weight = 1 + std::int64_t(random() % 4);
			function.add_absolute(point, weight);
			models[index].rebuild([&](int arg) { return weight * std::abs(arg - point); });
			std::int64_t const low = -weight + std::int64_t(random() % std::uint64_t(2 * weight + 1));
			std::int64_t const high = low + std::int64_t(random() % 5);
			auto const before = models[index];
			auto const clipped = function.clip_slopes(low, high);
			models[index].rebuild([&](int arg) {
				auto best = before.at(arg);
				for (int other = -sf::table_function::radius; other <= sf::table_function::radius; ++other)
					best = std::min(best, before.at(other) + (arg >= other ? high : low) * (arg - other));
				return best;
			});
			bool witnesses = true;
			for (int arg = -12; arg <= 12; ++arg) {
				int const chosen = int(clipped.clamp(arg));
				witnesses &= before.at(chosen) + (arg >= chosen ? high : low) * (arg - chosen) == models[index].at(arg);
			}
			REQUIRE(witnesses);
			auto const clipped_model = models[index];
			std::int64_t const slope = function.rightmost_slope() - std::int64_t(random() % 5);
			int const length = int(random() % 4);
			auto const crossing = function.insert_segment(slope, length);
			models[index].rebuild([&](int arg) {
				auto best = clipped_model.at(arg);
				for (int shift = 1; shift <= length; ++shift) best = std::min(best, clipped_model.at(arg - shift) + slope * shift);
				return best;
			});
			bool insert_witnesses = true;
			for (int arg = -12; arg <= 12; ++arg) {
				int const chosen = crossing ? std::clamp(int(*crossing), arg - length, arg) : arg - length;
				insert_witnesses &= clipped_model.at(chosen) + slope * (arg - chosen) == models[index].at(arg);
			}
			REQUIRE(insert_witnesses);
		}
		forest.merge(forest.id(0), forest.id(1));
		auto const before_merge = models[0];
		models[0].rebuild([&](int arg) { return before_merge.at(arg) + models[1].at(arg); });
		auto function = forest[forest.id(0)];
		REQUIRE(function.leftmost_slope() == models[0].slope(-sf::table_function::radius));
		REQUIRE(function.rightmost_slope() == models[0].slope(sf::table_function::radius - 1));
		sf::check_breakpoints(function.take_breakpoints(), models[0]);
		sf::check_queries(function, {});
		sf::check_queries(forest[forest.id(1)], {});
	},
				 1000);
}
