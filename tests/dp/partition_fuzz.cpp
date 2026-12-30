#include <atl/dp/interval_merge.hpp>
#include <atl/dp/optimal_partition.hpp>
#include <atl/dp/segmentation.hpp>
#include <algorithm>
#include <cstdint>
#include <functional>
#include <optional>
#include <tuple>
#include <type_traits>
#include <vector>
#include "../fuzz_support.hpp"
#include "monge_costs.hpp"

namespace {
	namespace fz = atl_test::fuzz;
	using partition_values = std::tuple<std::int32_t, std::int64_t, double>;

	template<typename Cost, typename Compare>
	void check_partitions(std::size_t length, std::size_t segments, Cost cost, Compare compare) {
		using observed_type = std::remove_cvref_t<std::invoke_result_t<Cost &, atl::uint32, atl::uint32>>;
		// Plain layered DP: absence represents infeasibility, without infinity.
		std::vector<std::vector<std::optional<std::int64_t>>> values(segments + 1, std::vector<std::optional<std::int64_t>>(length + 1));
		std::vector<std::vector<atl::uint32>> decisions(segments + 1, std::vector<atl::uint32>(length + 1));
		values[0][0] = 0;
		for (std::size_t count = 1; count <= segments; ++count)
			for (std::size_t end = count; end <= length; ++end)
				for (std::size_t begin = count - 1; begin < end; ++begin)
					if (values[count - 1][begin]) {
						auto const candidate = *values[count - 1][begin] + std::int64_t(cost(atl::uint32(begin), atl::uint32(end)));
						if (!values[count][end] || compare(candidate, *values[count][end])) {
							values[count][end] = candidate;
							decisions[count][end] = atl::uint32(begin);
						}
					}
		auto const curve = atl::optimal_partition(length, segments, cost, compare);
		REQUIRE(curve.size() == segments);
		for (std::size_t count = 1; count <= segments; ++count) REQUIRE(curve[count - 1] == observed_type(*values[count][length]));
		if (segments != 0) {
			auto const actual = atl::optimal_partition_cuts(length, segments, cost, compare);
			std::vector<atl::uint32> expected(segments + 1);
			expected.back() = atl::uint32(length);
			for (std::size_t count = segments; count > 0; --count) expected[count - 1] = decisions[count][expected[count]];
			REQUIRE(actual.boundaries == expected);
			REQUIRE(actual.value == observed_type(*values[segments][length]));
			std::int64_t sum = 0;
			for (std::size_t index = 1; index < actual.boundaries.size(); ++index) {
				REQUIRE(actual.boundaries[index - 1] < actual.boundaries[index]);
				sum += std::int64_t(cost(actual.boundaries[index - 1], actual.boundaries[index]));
			}
			REQUIRE(observed_type(sum) == actual.value);
		}

		std::vector<std::int64_t> best(length + 1);
		std::vector<atl::uint32> previous(length + 1);
		for (std::size_t end = 1; end <= length; ++end) {
			best[end] = std::int64_t(cost(0, atl::uint32(end)));
			for (std::size_t begin = 1; begin < end; ++begin) {
				auto const candidate = best[begin] + std::int64_t(cost(atl::uint32(begin), atl::uint32(end)));
				if (compare(candidate, best[end])) {
					best[end] = candidate;
					previous[end] = atl::uint32(begin);
				}
			}
		}
		auto const segmented = atl::optimal_segmentation(length, cost, compare);
		REQUIRE(segmented.decision == previous);
		REQUIRE(segmented.value.size() == best.size());
		for (std::size_t index = 0; index <= length; ++index) REQUIRE(segmented.value[index] == observed_type(best[index]));
		auto const cuts = segmented.boundaries();
		REQUIRE(cuts.front() == 0u);
		REQUIRE(cuts.back() == length);
		std::int64_t total = 0;
		for (std::size_t index = 1; index < cuts.size(); ++index) {
			REQUIRE(cuts[index - 1] < cuts[index]);
			total += std::int64_t(cost(cuts[index - 1], cuts[index]));
		}
		REQUIRE(total == best.back());
	}

	template<typename Cost, typename Compare>
	void check_merges(std::size_t length, Cost cost, Compare compare) {
		using observed_type = std::remove_cvref_t<std::invoke_result_t<Cost &, atl::uint32, atl::uint32>>;
		std::vector<std::vector<std::int64_t>> best(length + 1, std::vector<std::int64_t>(length + 1));
		std::vector<std::vector<std::size_t>> split(length + 1, std::vector<std::size_t>(length + 1));
		for (std::size_t width = 2; width <= length; ++width)
			for (std::size_t begin = 0; begin + width <= length; ++begin) {
				std::size_t const end = begin + width;
				split[begin][end] = begin + 1;
				best[begin][end] = best[begin][begin + 1] + best[begin + 1][end];
				for (std::size_t middle = begin + 2; middle < end; ++middle) {
					auto const candidate = best[begin][middle] + best[middle][end];
					if (compare(candidate, best[begin][end])) {
						best[begin][end] = candidate;
						split[begin][end] = middle;
					}
				}
				best[begin][end] += std::int64_t(cost(atl::uint32(begin), atl::uint32(end)));
			}
		auto const actual = atl::optimal_interval_merge(length, cost, compare);
		REQUIRE(actual.items == length);
		REQUIRE(actual.table.size() == length * (length + 1) / 2);
		std::size_t entries = 0;
		for (std::size_t begin = 0; begin < length; ++begin)
			for (std::size_t end = begin + 1; end <= length; ++end) {
				REQUIRE(actual.index(begin, end) == entries++);
				REQUIRE(actual.value(begin, end) == observed_type(best[begin][end]));
			}
		auto const order = atl::optimal_merge_order(actual);
		REQUIRE(order.size() == (length == 0 ? 0u : length - 1));
		std::vector<std::vector<bool>> available(length + 1, std::vector<bool>(length + 1));
		for (std::size_t begin = 0; begin < length; ++begin) available[begin][begin + 1] = true;
		std::int64_t total = 0;
		for (auto const &step : order) {
			REQUIRE(step.left < step.split);
			REQUIRE(step.split < step.right);
			REQUIRE(step.right <= length);
			REQUIRE(step.split == split[step.left][step.right]);
			REQUIRE(available[step.left][step.split]);
			REQUIRE(available[step.split][step.right]);
			REQUIRE_FALSE(available[step.left][step.right]);
			available[step.left][step.split] = false;
			available[step.split][step.right] = false;
			available[step.left][step.right] = true;
			total += std::int64_t(cost(step.left, step.right));
		}
		if (length != 0) REQUIRE(available[0][length]);
		REQUIRE(total == best[0][length]);
	}
}

TEMPLATE_LIST_TEST_CASE("partition fuzz: plain recurrences and leftmost reconstructions", "[dp][fuzz][partition]", partition_values) {
	fz::sequence([](auto &random, auto step) {
		std::size_t const length = std::size_t(random() % 9), segments = std::size_t(random() % (length + 1));
		auto matrix = atl_test::random_monge(length + 1, length + 1, random, step % 4 == 0 ? 0 : 3, 10);
		if (step % 4 == 0)
			for (auto &row : matrix) std::ranges::fill(row, step % 8 == 0 ? -2 : 0);
		auto cost = fz::reentrant_callback([&] { return matrix[0][0]; }, [&](atl::uint32 begin, atl::uint32 end) { return TestType(matrix[begin][end]); });
		check_partitions(length, segments, cost, std::less<>{});
		for (auto &row : matrix)
			for (auto &value : row) value = -value;
		check_partitions(length, segments, cost, std::greater<>{});

		auto merge_matrix = atl_test::random_interval_cost(length, random, step % 3 == 0 ? 0 : 3);
		auto merge_cost = fz::reentrant_callback([&] { return merge_matrix.size(); }, [&](atl::uint32 begin, atl::uint32 end) { return TestType(merge_matrix[begin][end]); });
		check_merges(length, merge_cost, std::less<>{});
		for (auto &row : merge_matrix)
			for (auto &value : row) value = -value;
		check_merges(length, merge_cost, std::greater<>{});
	},
				 1000);
}

TEST_CASE("partition fuzz: allocating solvers and reconstruction can be retried", "[dp][fuzz][partition][allocation]") {
	auto const cost = [](atl::uint32 begin, atl::uint32 end) { auto const distance = std::int64_t(end - begin); return distance * distance; };
	for (unsigned kind = 0; kind < 6; ++kind) {
		auto run = [&](std::vector<atl::uint32> &output) {
			// Build into a local and move: a failed std::vector copy may already have freed the target (libc++, MSVC).
			std::vector<atl::uint32> next;
			if (kind == 0) {
				auto const result = atl::optimal_partition(8, 3, cost);
				next = {atl::uint32(result.back())};
			}
			if (kind == 1) next = atl::optimal_partition_cuts(8, 3, cost).boundaries;
			if (kind == 2) {
				auto const result = atl::optimal_segmentation(8, cost);
				next = result.decision;
			}
			if (kind == 3) next = atl::optimal_segmentation(8, cost).boundaries();
			if (kind == 4) {
				auto const result = atl::optimal_interval_merge(8, cost);
				next = {atl::uint32(result.value(0, 8))};
			}
			if (kind == 5) {
				auto const order = atl::optimal_merge_order(atl::optimal_interval_merge(8, cost));
				next = {atl::uint32(order.size())};
			}
			output = std::move(next);
		};
		std::vector<atl::uint32> expected;
		run(expected);
		fz::allocation_sweep([] { return std::vector<atl::uint32>{99}; }, run, [&](auto &output, bool failed) {
			if (failed) { REQUIRE(output == std::vector<atl::uint32>{99}); run(output); }
			REQUIRE(output == expected);
			output = atl::optimal_segmentation(0, cost).boundaries();
			REQUIRE(output == std::vector<atl::uint32>{0}); });
	}
	// Isolate allocation in reconstruction from allocation in the solver.
	auto const segmentation = atl::optimal_segmentation(8, cost);
	auto const merged = atl::optimal_interval_merge(8, cost);
	fz::allocation_sweep([] { return std::vector<atl::uint32>{99}; }, [&](auto &output) { output = segmentation.boundaries(); }, [&](auto &output, bool failed) {
		if (failed) { REQUIRE(output == std::vector<atl::uint32>{99}); output = segmentation.boundaries(); }
		REQUIRE(output == std::vector<atl::uint32>{0, 1, 2, 3, 4, 5, 6, 7, 8}); });
	fz::allocation_sweep([] { return std::vector<atl::merge_step>{}; }, [&](auto &output) { output = atl::optimal_merge_order(merged); }, [&](auto &output, bool failed) {
		if (failed) { REQUIRE(output.empty()); output = atl::optimal_merge_order(merged); }
		REQUIRE(output.size() == 7);
		REQUIRE(output.back().left == 0u);
		REQUIRE(output.back().right == 8u); });
}

TEST_CASE("partition fuzz: losing candidates use arithmetic wider than int32", "[dp][fuzz][partition]") {
	auto cost = [](atl::uint32 begin, atl::uint32 end) -> std::int32_t { return end - begin == 1 ? 1500000000 : 0; };
	auto const result = atl::optimal_segmentation(2, cost);
	REQUIRE(result.value == std::vector<std::int32_t>{0, 1500000000, 0});
	REQUIRE(result.boundaries() == std::vector<atl::uint32>{0, 2});
	std::int64_t const large = 6000000000000000000;
	auto wide_cost = [=](atl::uint32 begin, atl::uint32 end) { return end - begin == 1 ? large : std::int64_t(0); };
	auto const wide_result = atl::optimal_segmentation(2, wide_cost);
	REQUIRE(wide_result.value == std::vector<std::int64_t>{0, large, 0});
	REQUIRE(wide_result.boundaries() == std::vector<atl::uint32>{0, 2});
	// Each interval optimum fits int64, while the balanced tree's two
	// child optima sum to -12e18 before the final common merge cost.
	auto merge_cost = [=](atl::uint32 begin, atl::uint32 end) {
		auto const width = end - begin;
		return width <= 2 ? -large : width == 3 ? std::int64_t(0)
												: large;
	};
	auto const merged = atl::optimal_interval_merge(4, merge_cost);
	REQUIRE(merged.value(0, 4) == -large);
	auto const order = atl::optimal_merge_order(merged);
	REQUIRE(order.size() == 3);
	REQUIRE(order.back().split == 2u);
}

TEST_CASE("partition fuzz: adaptive layers on larger and smaller prefixes", "[dp][fuzz][partition]") {
	for (std::size_t const length : {33u, 16u, 1u, 0u}) {
		auto cost = [](atl::uint32 begin, atl::uint32 end) {
			auto const distance = std::int64_t(end - begin);
			return distance * distance - 7;
		};
		check_partitions(length, length / 2, cost, std::less<>{});
	}
}
