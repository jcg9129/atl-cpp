#pragma once

#include <atl/dp/convex_piecewise_linear.hpp>
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <vector>
#include "../fuzz_support.hpp"

namespace atl_test::slope_fuzz {
	// Twelve operations move breakpoints by at most 5 each, starting in [-4, 4].
	// Thus all breakpoints stay strictly inside this table, even after merges.
	struct table_function {
		static constexpr int radius = 72;
		std::array<std::int64_t, 2 * radius + 1> values{};

		std::int64_t at(int point) const {
			if (point < -radius) return values.front() + (values.front() - values[1]) * (-radius - point);
			if (point > radius) return values.back() + (values.back() - values[values.size() - 2]) * (point - radius);
			return values[std::size_t(point + radius)];
		}

		std::int64_t slope(int point) const { return at(point + 1) - at(point); }

		template<typename Evaluate>
		void rebuild(Evaluate evaluate) {
			auto next = values;
			for (int point = -radius; point <= radius; ++point) next[std::size_t(point + radius)] = evaluate(point);
			values = next;
		}

		std::int64_t minimum() const { return *std::ranges::min_element(values); }

		auto minimizers() const {
			atl::minimizer_interval<std::int64_t> result;
			auto const best = minimum();
			if (slope(-radius) < 0)
				for (int point = -radius; point <= radius; ++point)
					if (at(point) == best) {
						result.lower = point;
						break;
					}
			if (slope(radius - 1) > 0)
				for (int point = radius; point >= -radius; --point)
					if (at(point) == best) {
						result.upper = point;
						break;
					}
			return result;
		}

		auto breakpoints() const {
			std::vector<atl::weighted_breakpoint<std::int64_t, std::int64_t>> result;
			for (int point = -radius + 1; point < radius; ++point) {
				auto const weight = slope(point) - slope(point - 1);
				if (weight != 0) result.push_back({point, weight});
			}
			return result;
		}
	};

	template<typename Interval>
	void check_interval(Interval const &actual, atl::minimizer_interval<std::int64_t> const &expected) {
		REQUIRE(actual.lower.has_value() == expected.lower.has_value());
		REQUIRE(actual.upper.has_value() == expected.upper.has_value());
		if (expected.lower) REQUIRE(*actual.lower == *expected.lower);
		if (expected.upper) REQUIRE(*actual.upper == *expected.upper);
	}

	template<typename Function>
	void check_queries(Function function, table_function const &model) {
		REQUIRE(function.leftmost_slope() == model.slope(-table_function::radius));
		REQUIRE(function.rightmost_slope() == model.slope(table_function::radius - 1));
		check_interval(function.minimizers(), model.minimizers());
	}

	template<typename Breakpoints>
	void check_breakpoints(Breakpoints const &actual, table_function const &model) {
		auto const expected = model.breakpoints();
		REQUIRE(actual.size() == expected.size());
		bool equal = true;
		for (std::size_t index = 0; index < actual.size(); ++index)
			equal &= actual[index].position == expected[index].position && actual[index].weight == expected[index].weight;
		REQUIRE(equal);
	}

	// All convolutions use direct scans of values, independently of breakpoints.
	// Scan the table's slopes for the documented crossing, respecting the
	// different plateau choices of unit functions and weighted forests.
	template<typename Position, typename Function>
	void operation(Function &function, table_function &model, unsigned kind, int point, int weight, std::mt19937_64 &random) {
		table_function const before = model;
		auto const old_range = before.minimizers();
		auto const location = Position(point);
		if (kind <= 2) {
			if constexpr (requires { function.add_absolute(location, weight); }) {
				if (kind == 0) function.add_rising_hinge(location, weight);
				if (kind == 1) function.add_falling_hinge(location, weight);
				if (kind == 2) function.add_absolute(location, weight);
			} else {
				weight = 1;
				if (kind == 0) function.add_rising_hinge(location);
				if (kind == 1) function.add_falling_hinge(location);
				if (kind == 2) function.add_absolute(location);
			}
			model.rebuild([&](int arg) {
				auto const hinge = kind == 0 ? std::max(0, arg - point) : kind == 1 ? std::max(0, point - arg)
																					: std::abs(arg - point);
				return before.at(arg) + std::int64_t(weight) * hinge;
			});
		} else if (kind == 3 || kind == 4) {
			auto const range = kind == 3 ? function.take_prefix_minimum() : function.take_suffix_minimum();
			check_interval(range, kind == 3 ? atl::minimizer_interval<std::int64_t>{{}, old_range.upper} : atl::minimizer_interval<std::int64_t>{old_range.lower, {}});
			model.rebuild([&](int arg) {
				auto best = before.at(arg);
				for (int other = -table_function::radius; other <= table_function::radius; ++other)
					if (kind == 3 ? other <= arg : other >= arg) best = std::min(best, before.at(other));
				return best;
			});
		} else if (kind == 5) {
			function.translate(Position(point % 3));
			model.rebuild([&](int arg) { return before.at(arg - point % 3); });
		} else if (kind == 6 || kind == 7) {
			int const length = int(random() % 4);
			int const low = kind == 6 ? point % 3 : 0;
			auto const slope = kind == 6 ? std::int64_t(0) : std::int64_t(random() % std::uint64_t(function.rightmost_slope() - function.leftmost_slope() + 3)) + function.leftmost_slope() - 2;
			// insert_segment permits slopes below the left ray, but not above the right ray.
			auto const limited = std::min(slope, std::int64_t(function.rightmost_slope()));
			auto const crossing = kind == 6 ? function.take_window_minimum(Position(low), Position(low + length)) : function.insert_segment(limited, Position(length));
			std::optional<std::int64_t> expected_crossing;
			auto const old_left = before.slope(-table_function::radius), old_right = before.slope(table_function::radius - 1);
			if (limited > old_left) {
				bool strict = limited < 0;
				if constexpr (requires { function.add_absolute(location, weight); })
					strict = limited != old_right && old_right - limited <= limited - old_left;
				for (int arg = -table_function::radius + 1; arg < table_function::radius; ++arg)
					if (strict ? before.slope(arg) > limited : before.slope(arg) >= limited) {
						expected_crossing = arg;
						break;
					}
				REQUIRE(expected_crossing.has_value());
			}
			REQUIRE(crossing.has_value() == expected_crossing.has_value());
			if (expected_crossing) REQUIRE(*crossing == *expected_crossing);
			model.rebuild([&](int arg) {
				auto best = before.at(arg - low);
				for (int shift = 0; shift <= length; ++shift) best = std::min(best, before.at(arg - low - shift) + limited * shift);
				return best;
			});
			if (kind == 6 && !requires { function.add_absolute(location, weight); }) {
				REQUIRE(crossing.has_value() == old_range.lower.has_value());
				if (crossing) REQUIRE(*crossing == *old_range.lower);
			}
			bool witness = true;
			for (int arg = -12; arg <= 12; ++arg) {
				int const chosen = crossing ? std::clamp(int(*crossing), arg - low - length, arg - low) : arg - low - length;
				witness &= before.at(chosen) + limited * (arg - low - chosen) == model.at(arg);
			}
			REQUIRE(witness);
		} else if (kind == 8) {
			std::int64_t const low = -std::int64_t(random() % 4), high = std::int64_t(random() % 4);
			auto const range = function.clip_slopes(low, high);
			REQUIRE(range.lower.has_value() == (before.slope(-table_function::radius) < low));
			REQUIRE(range.upper.has_value() == (before.slope(table_function::radius - 1) > high));
			model.rebuild([&](int arg) {
				auto best = before.at(arg);
				for (int other = -table_function::radius; other <= table_function::radius; ++other)
					best = std::min(best, before.at(other) + (arg >= other ? high : low) * (arg - other));
				return best;
			});
			bool witness = true;
			for (int arg = -12; arg <= 12; ++arg) {
				int const chosen = int(range.clamp(Position(arg)));
				witness &= before.at(chosen) + (arg >= chosen ? high : low) * (arg - chosen) == model.at(arg);
			}
			REQUIRE(witness);
		} else {
			if constexpr (requires { function.add_constant(location); }) {
				function.add_constant(location);
				model.rebuild([&](int arg) { return before.at(arg) + point; });
			} else {
				check_breakpoints(function.take_breakpoints(), model);
				model = {};
			}
		}
	}
}
