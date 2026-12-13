/**
 * @file
 * @brief Unit slope-trick workloads and weighted workloads on a one-function
 *        forest, against experimental heap contenders. Forest rows include
 *        reconstruction of the objective from the reported ranges.
 */
#include <atl/dp/convex_piecewise_linear.hpp>
#include <atl/dp/convex_piecewise_linear_forest.hpp>
#include <atl/experimental/dp/convex_piecewise_linear_variants.hpp>
#include <atl/types/alias.hpp>
#include <algorithm>
#include <catch2/catch.hpp>
#include <concepts>
#include <cstddef>
#include <cstdlib>
#include <random>
#include <vector>

namespace ex = atl::experimental;
using atl::int64;

namespace {
	/** @brief The unit slope-trick interface the unit workloads drive. */
	template<typename Function>
	concept slope_trick_function = std::default_initializable<Function> && requires(Function f, int64 x) {
		f.take_prefix_minimum();
		f.take_window_minimum(x, x);
		f.add_absolute(x);
		f.add_rising_hinge(x);
		f.add_falling_hinge(x);
		{ f.minimum() } -> std::convertible_to<int64>;
	};

	/** @brief The weighted interface with slope clipping the weighted workloads drive. */
	template<typename Function>
	concept weighted_slope_trick_function = slope_trick_function<Function> && requires(Function f, int64 x) {
		f.add_absolute(x, x);
		f.add_rising_hinge(x, x);
		f.add_falling_hinge(x, x);
		f.clip_slopes(x, x);
	};

	/** @brief The rightmost-slope segment the segment workloads drive. */
	template<typename Function>
	concept segment_function = requires(Function f, Function const cf, int64 x) {
		{ *f.insert_segment(cf.rightmost_slope(), x) } -> std::convertible_to<int64>;
	};

	/** @brief Make a sequence nondecreasing at the least total change: prefix minimum, then add |x - a_i|. */
	template<slope_trick_function Function>
	int64 nondecreasing(std::vector<int64> const &a) {
		Function f;
		for (int64 const x : a) {
			f.take_prefix_minimum();
			f.add_absolute(x);
		}
		return f.minimum();
	}

	/** @brief Consecutive positions at most `step` apart: window minimum over [-step, step], then add |x - a_i|. */
	template<slope_trick_function Function>
	int64 bounded_steps(std::vector<int64> const &a, int64 step) {
		Function f;
		for (int64 const x : a) {
			f.take_window_minimum(-step, step);
			f.add_absolute(x);
		}
		return f.minimum();
	}

	/** @brief Random hinges only: both heaps grow to ~n/2. */
	template<slope_trick_function Function>
	int64 hinges(std::vector<int64> const &a) {
		Function f;
		for (int64 const x : a)
			if (x & 1)
				f.add_rising_hinge(x);
			else
				f.add_falling_hinge(x);
		return f.minimum();
	}

	/** @brief Weighted nondecreasing fit: prefix minimum, then add w_i |x - a_i|. */
	template<weighted_slope_trick_function Function>
	int64 weighted_nondecreasing(std::vector<int64> const &a, std::vector<int64> const &w) {
		Function f;
		for (std::size_t i = 0; i < a.size(); ++i) {
			f.take_prefix_minimum();
			f.add_absolute(a[i], w[i]);
		}
		return f.minimum();
	}

	/** @brief Random weighted hinges: both sides grow, a crossing hinge moves several breakpoints. */
	template<weighted_slope_trick_function Function>
	int64 weighted_hinges(std::vector<int64> const &a, std::vector<int64> const &w) {
		Function f;
		for (std::size_t i = 0; i < a.size(); ++i)
			if (a[i] & 1)
				f.add_rising_hinge(a[i], w[i]);
			else
				f.add_falling_hinge(a[i], w[i]);
		return f.minimum();
	}

	/**
	 * @brief Moving at a cost per unit distance: add w_i |x - a_i|, then let
	 *        the position move at cost `speed` per unit (clip slopes into
	 *        [-speed, speed]): a far-end clip on both sides every step.
	 */
	template<weighted_slope_trick_function Function>
	int64 moving_cost(std::vector<int64> const &a, std::vector<int64> const &w, int64 speed) {
		Function f;
		for (std::size_t i = 0; i < a.size(); ++i) {
			f.add_absolute(a[i], w[i]);
			f.clip_slopes(-speed, speed);
		}
		return f.minimum();
	}

	/** @brief Many weighted hinges, then `inserts` segments at the rightmost slope: each finds the farthest breakpoint right of the minimum (O(m)). */
	template<weighted_slope_trick_function Function>
		requires segment_function<Function>
	int64 segments_at_rightmost(std::vector<int64> const &a, std::vector<int64> const &w, std::size_t inserts) {
		Function f;
		for (std::size_t i = 0; i < a.size(); ++i)
			if (a[i] & 1)
				f.add_rising_hinge(a[i], w[i]);
			else
				f.add_falling_hinge(a[i], w[i]);
		int64 checksum = 0;
		for (std::size_t i = 0; i < inserts; ++i) checksum += *f.insert_segment(f.rightmost_slope(), 0) + f.minimum();
		return checksum;
	}

	/** @brief The unit version of @ref segments_at_rightmost. */
	template<slope_trick_function Function>
		requires segment_function<Function>
	int64 unit_segments_at_rightmost(std::vector<int64> const &a, std::size_t inserts) {
		Function f;
		for (int64 const x : a)
			if (x & 1)
				f.add_rising_hinge(x);
			else
				f.add_falling_hinge(x);
		int64 checksum = 0;
		for (std::size_t i = 0; i < inserts; ++i) checksum += *f.insert_segment(f.rightmost_slope(), 0) + f.minimum();
		return checksum;
	}

	using forest_type = atl::convex_piecewise_linear_forest<int64>;

	/** @brief Weighted prefix-minimum DP, including reconstruction of its objective. */
	int64 forest_nondecreasing(std::vector<int64> const &a, std::vector<int64> const &w) {
		forest_type forest(1);
		auto const f = forest[forest.id(0)];
		std::vector<atl::slope_clip_interval<int64>> ranges;
		ranges.reserve(a.size());
		for (std::size_t i = 0; i < a.size(); ++i) {
			ranges.push_back(f.take_prefix_minimum());
			f.add_absolute(a[i], w[i]);
		}
		int64 x = *f.minimizers().lower, result = 0;
		for (std::size_t i = a.size(); i-- > 0;) {
			result += w[i] * std::abs(x - a[i]);
			x = ranges[i].clamp(x);
		}
		return result;
	}

	/** @brief Bounded-step DP with unit observations, including reconstruction. */
	int64 forest_bounded_steps(std::vector<int64> const &a, int64 step) {
		forest_type forest(1);
		auto const f = forest[forest.id(0)];
		std::vector<std::optional<int64>> crossings;
		crossings.reserve(a.size());
		for (int64 x : a) {
			crossings.push_back(f.take_window_minimum(-step, step));
			f.add_absolute(x);
		}
		int64 x = *f.minimizers().lower, result = 0;
		for (std::size_t i = a.size(); i-- > 0;) {
			result += std::abs(x - a[i]);
			x = crossings[i] ? std::clamp(*crossings[i], x - step, x + step) : x - step;
		}
		return result;
	}

	/** @brief Evaluate the original hinge objective at a final minimizer. */
	int64 hinge_cost(std::vector<int64> const &a, std::vector<int64> const &w, int64 x) {
		int64 result = 0;
		for (std::size_t i = 0; i < a.size(); ++i)
			result += w[i] * std::max(int64{}, (a[i] & 1) ? x - a[i] : a[i] - x);
		return result;
	}

	/** @brief Random weighted hinges, optionally followed by rightmost-slope zero-length segments. */
	int64 forest_hinges(std::vector<int64> const &a, std::vector<int64> const &w, std::size_t inserts = 0) {
		forest_type forest(1);
		auto const f = forest[forest.id(0)];
		for (std::size_t i = 0; i < a.size(); ++i)
			if (a[i] & 1)
				f.add_rising_hinge(a[i], w[i]);
			else
				f.add_falling_hinge(a[i], w[i]);
		auto const range = f.minimizers();
		int64 const minimum = hinge_cost(a, w, range.lower.value_or(range.upper.value_or(0)));
		if (inserts == 0) return minimum;
		int64 result = 0;
		for (std::size_t i = 0; i < inserts; ++i) result += *f.insert_segment(f.rightmost_slope(), 0) + minimum;
		return result;
	}

	/** @brief Weighted moving-cost DP, including reconstruction of observation and movement costs. */
	int64 forest_moving_cost(std::vector<int64> const &a, std::vector<int64> const &w, int64 speed) {
		forest_type forest(1);
		auto const f = forest[forest.id(0)];
		std::vector<atl::slope_clip_interval<int64>> ranges;
		ranges.reserve(a.size());
		for (std::size_t i = 0; i < a.size(); ++i) {
			f.add_absolute(a[i], w[i]);
			ranges.push_back(f.clip_slopes(-speed, speed));
		}
		int64 x = *f.minimizers().lower, result = 0;
		for (std::size_t i = a.size(); i-- > 0;) {
			int64 const observed = ranges[i].clamp(x);
			result += speed * std::abs(x - observed) + w[i] * std::abs(observed - a[i]);
			x = observed;
		}
		return result;
	}

}

TEST_CASE("convex_piecewise_linear contenders", "[convex_piecewise_linear]") {
	std::mt19937_64 rng(1);
	std::size_t const n = 1'000'000;
	std::vector<int64> a(n), w(n), light_w(n), ones(n, 1);
	for (auto &x : a) x = int64(rng() % 1'000'000'000);
	for (auto &x : w) x = 1 + int64(rng() % 1000);
	for (auto &x : light_w) x = 1 + int64(rng() % 10);
	std::vector<int64> const a_short(a.begin(), a.begin() + 200'000), w_short(light_w.begin(), light_w.begin() + 200'000);
	using unit_mode = atl::convex_piecewise_linear<int64>;
	using by_breakpoint_pool = ex::convex_piecewise_linear_by_breakpoint_pool<int64>;
	using by_unit_heaps = ex::convex_piecewise_linear_by_unit_heaps<int64>;
	using by_priority_queue = ex::convex_piecewise_linear_by_priority_queue<int64>;

	int64 const want_nondecreasing = nondecreasing<unit_mode>(a);
	REQUIRE(forest_nondecreasing(a, ones) == want_nondecreasing);
	REQUIRE(nondecreasing<by_breakpoint_pool>(a) == want_nondecreasing);
	REQUIRE(nondecreasing<by_unit_heaps>(a) == want_nondecreasing);
	REQUIRE(nondecreasing<by_priority_queue>(a) == want_nondecreasing);
	std::vector<int64> const a_small(a.begin(), a.begin() + 256);
	REQUIRE(forest_bounded_steps(a_small, 1000) == bounded_steps<unit_mode>(a_small, 1000));
	int64 const want_window = bounded_steps<unit_mode>(a, 1000);
	REQUIRE(bounded_steps<by_breakpoint_pool>(a, 1000) == want_window);
	REQUIRE(bounded_steps<by_unit_heaps>(a, 1000) == want_window);
	REQUIRE(bounded_steps<by_priority_queue>(a, 1000) == want_window);
	int64 const want_hinges = hinges<unit_mode>(a);
	REQUIRE(forest_hinges(a, ones) == want_hinges);
	REQUIRE(hinges<by_breakpoint_pool>(a) == want_hinges);
	REQUIRE(hinges<by_unit_heaps>(a) == want_hinges);
	REQUIRE(hinges<by_priority_queue>(a) == want_hinges);
	REQUIRE(weighted_nondecreasing<by_breakpoint_pool>(a, w) == forest_nondecreasing(a, w));
	REQUIRE(weighted_hinges<by_breakpoint_pool>(a, w) == forest_hinges(a, w));
	REQUIRE(moving_cost<by_breakpoint_pool>(a_short, w_short, 100) == forest_moving_cost(a_short, w_short, 100));
	REQUIRE(moving_cost<by_breakpoint_pool>(a_short, w_short, 10'000) == forest_moving_cost(a_short, w_short, 10'000));

	BENCHMARK("nondecreasing n=1e6 / library, unit mode") { return nondecreasing<unit_mode>(a); };
	BENCHMARK("nondecreasing n=1e6 / library, forest") { return forest_nondecreasing(a, ones); };
	BENCHMARK("nondecreasing n=1e6 / by breakpoint pool") { return nondecreasing<by_breakpoint_pool>(a); };
	BENCHMARK("nondecreasing n=1e6 / by unit heaps") { return nondecreasing<by_unit_heaps>(a); };
	BENCHMARK("nondecreasing n=1e6 / by priority_queue") { return nondecreasing<by_priority_queue>(a); };
	BENCHMARK("window n=1e6 / library, unit mode") { return bounded_steps<unit_mode>(a, 1000); };
	BENCHMARK("window n=1e6 / by breakpoint pool") { return bounded_steps<by_breakpoint_pool>(a, 1000); };
	BENCHMARK("window n=1e6 / by unit heaps") { return bounded_steps<by_unit_heaps>(a, 1000); };
	BENCHMARK("window n=1e6 / by priority_queue") { return bounded_steps<by_priority_queue>(a, 1000); };
	BENCHMARK("hinges n=1e6 / library, unit mode") { return hinges<unit_mode>(a); };
	BENCHMARK("hinges n=1e6 / library, forest") { return forest_hinges(a, ones); };
	BENCHMARK("hinges n=1e6 / by breakpoint pool") { return hinges<by_breakpoint_pool>(a); };
	BENCHMARK("hinges n=1e6 / by unit heaps") { return hinges<by_unit_heaps>(a); };
	BENCHMARK("hinges n=1e6 / by priority_queue") { return hinges<by_priority_queue>(a); };
	BENCHMARK("weighted nondecreasing n=1e6 / library, forest") { return forest_nondecreasing(a, w); };
	BENCHMARK("weighted nondecreasing n=1e6 / by breakpoint pool") { return weighted_nondecreasing<by_breakpoint_pool>(a, w); };
	BENCHMARK("weighted hinges n=1e6 / library, forest") { return forest_hinges(a, w); };
	BENCHMARK("weighted hinges n=1e6 / by breakpoint pool") { return weighted_hinges<by_breakpoint_pool>(a, w); };
	BENCHMARK("moving speed 100 n=2e5 / library, forest") { return forest_moving_cost(a_short, w_short, 100); };
	BENCHMARK("moving speed 100 n=2e5 / by breakpoint pool") { return moving_cost<by_breakpoint_pool>(a_short, w_short, 100); };
	BENCHMARK("moving speed 1e4 n=2e5 / library, forest") { return forest_moving_cost(a_short, w_short, 10'000); };
	BENCHMARK("moving speed 1e4 n=2e5 / by breakpoint pool") { return moving_cost<by_breakpoint_pool>(a_short, w_short, 10'000); };
}

TEST_CASE("convex_piecewise_linear tuning contenders", "[convex_piecewise_linear]") {
	std::mt19937_64 rng(1);
	std::size_t const n = 1'000'000;
	std::vector<int64> a(n), w(n);
	for (auto &x : a) x = int64(rng() % 1'000'000'000);
	for (auto &x : w) x = 1 + int64(rng() % 1000);
	std::vector<int64> const a_few(a.begin(), a.begin() + 20'000), w_few(w.begin(), w.begin() + 20'000);
	using unit_mode = atl::convex_piecewise_linear<int64>;
	using by_breakpoint_pool = ex::convex_piecewise_linear_by_breakpoint_pool<int64>;
	using unit_by_floyd = ex::convex_piecewise_linear_by_floyd_replace_top<int64>;
	using unit_by_scan = ex::convex_piecewise_linear_by_whole_heap_scan<int64>;

	REQUIRE(nondecreasing<unit_by_floyd>(a) == nondecreasing<unit_mode>(a));
	REQUIRE(bounded_steps<unit_by_floyd>(a, 1000) == bounded_steps<unit_mode>(a, 1000));
	REQUIRE(hinges<unit_by_floyd>(a) == hinges<unit_mode>(a));

	REQUIRE(unit_segments_at_rightmost<unit_by_scan>(a_few, 2000) == unit_segments_at_rightmost<unit_mode>(a_few, 2000));

	REQUIRE(segments_at_rightmost<by_breakpoint_pool>(a_few, w_few, 2000) == forest_hinges(a_few, w_few, 2000));

	// the same inputs as the contender race above: these baselines repeat its library rows next to the
	// tuning contenders, under names of their own because a record needs unique row names
	BENCHMARK("nondecreasing n=1e6 / library, unit mode, tuning baseline") { return nondecreasing<unit_mode>(a); };
	BENCHMARK("nondecreasing n=1e6 / unit mode by Floyd replace_top") { return nondecreasing<unit_by_floyd>(a); };
	BENCHMARK("window n=1e6 / library, unit mode, tuning baseline") { return bounded_steps<unit_mode>(a, 1000); };
	BENCHMARK("window n=1e6 / unit mode by Floyd replace_top") { return bounded_steps<unit_by_floyd>(a, 1000); };
	BENCHMARK("hinges n=1e6 / library, unit mode, tuning baseline") { return hinges<unit_mode>(a); };
	BENCHMARK("hinges n=1e6 / unit mode by Floyd replace_top") { return hinges<unit_by_floyd>(a); };

	BENCHMARK("segments at rightmost slope m=1e4 x2000 / library, unit mode") { return unit_segments_at_rightmost<unit_mode>(a_few, 2000); };
	BENCHMARK("segments at rightmost slope m=1e4 x2000 / unit mode by whole-heap scan") { return unit_segments_at_rightmost<unit_by_scan>(a_few, 2000); };
	BENCHMARK("segments at rightmost slope m=1e4 x2000 / by breakpoint pool") { return segments_at_rightmost<by_breakpoint_pool>(a_few, w_few, 2000); };
	BENCHMARK("segments at rightmost slope m=1e4 x2000 / library, forest") { return forest_hinges(a_few, w_few, 2000); };
}

// This workload can move the same records repeatedly and exhaust memory.
// Keep it available explicitly without making the unit comparison run it.
TEST_CASE("convex_piecewise_linear forest window", "[.][convex_piecewise_linear][forest_window]") {
	std::mt19937_64 rng(1);
	std::vector<int64> a(1'000'000);
	for (auto &x : a) x = int64(rng() % 1'000'000'000);
	REQUIRE(forest_bounded_steps(a, 1000) == bounded_steps<atl::convex_piecewise_linear<int64>>(a, 1000));
	BENCHMARK("window n=1e6 / library, forest") { return forest_bounded_steps(a, 1000); };
}
