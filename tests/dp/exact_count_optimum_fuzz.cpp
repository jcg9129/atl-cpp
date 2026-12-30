#include <atl/dp/exact_count_optimum.hpp>
#include <atl/dp/segmentation.hpp>
#include <algorithm>
#include <bit>
#include <compare>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>
#include "../fuzz_support.hpp"

namespace {
	namespace fz = atl_test::fuzz;
	using penalty_types = std::tuple<std::int32_t, std::int64_t>;

	struct segment_score {
		std::int64_t amount{};
		std::uint32_t pieces{};
		friend auto operator<=>(segment_score const &, segment_score const &) = default;

		friend segment_score operator+(segment_score const &left, segment_score const &right) {
			return {left.amount + right.amount, left.pieces + right.pieces};
		}
	};

	// Enumerate item subsets, retaining the best cost at each exact count.
	// Independent item selection gives a convex minimum curve and a concave
	// maximum curve, including collinear stretches when item costs repeat.
	template<typename Compare>
	std::vector<std::int64_t> subset_curve(std::vector<std::int32_t> const &items, Compare compare) {
		std::vector<std::optional<std::int64_t>> best(items.size() + 1);
		for (unsigned mask = 0; mask < (1u << items.size()); ++mask) {
			std::int64_t sum = 0;
			for (std::size_t index = 0; index < items.size(); ++index)
				if ((mask & (1u << index)) != 0) sum += items[index];
			auto &slot = best[std::size_t(std::popcount(mask))];
			if (!slot || compare(sum, *slot)) slot = sum;
		}
		std::vector<std::int64_t> result;
		for (auto const &slot : best) result.push_back(*slot);
		return result;
	}

	template<typename Price, typename Compare>
	void check_exact(std::vector<std::int32_t> const &items, Compare compare) {
		auto const curve = subset_curve(items, compare);
		bool const maximizing = compare(1, 0);
		auto solve_plain = [&](Price price) {
			std::pair<std::int64_t, std::uint32_t> best{curve[0], 0};
			for (std::size_t count = 1; count < curve.size(); ++count) {
				auto const value = curve[count] + (maximizing ? -std::int64_t(price) : std::int64_t(price)) * std::int64_t(count);
				if (compare(value, best.first)) best = {value, std::uint32_t(count)};
			}
			return best;
		};
		auto solve = fz::reentrant_callback([&] { return curve.front(); }, solve_plain);
		for (std::uint32_t wanted = 0; wanted < curve.size(); ++wanted) {
			auto const result = atl::exact_count_optimum(wanted, Price(-9), Price(9), solve, compare);
			REQUIRE(result.value == curve[wanted]);
			auto const reached = solve_plain(result.price);
			REQUIRE(result.count == reached.second);
			REQUIRE(result.count <= wanted);
			// Linear scan independently checks the *smallest* adequate price.
			Price first = -9;
			while (solve_plain(first).second > wanted) ++first;
			REQUIRE(result.price == first);
			auto const penalized = curve[wanted] + (maximizing ? -std::int64_t(result.price) : std::int64_t(result.price)) * wanted;
			REQUIRE(penalized == reached.first);
		}
	}
}

TEMPLATE_LIST_TEST_CASE("exact count fuzz: every subset count and fewest-items ties", "[dp][fuzz][exact_count]", penalty_types) {
	atl_test::fuzz::sequence([](auto &random, auto step) {
		std::vector<std::int32_t> items(std::size_t(random() % 8));
		for (auto &item : items) item = step % 4 == 0 ? 0 : step % 4 == 1 ? -3
																		  : std::int32_t(random() % 15) - 7;
		check_exact<TestType>(items, std::less<>{});
		check_exact<TestType>(items, std::greater<>{});
	},
							 1000);
}

TEST_CASE("exact count fuzz: throwing solvers can be called again", "[dp][fuzz][exact_count][allocation]") {
	std::vector<std::int32_t> const items{-4, -4, 0, 3, 3};
	auto const curve = subset_curve(items, std::less<>{});
	auto solve = [&](std::int32_t price) {
		// A plain allocating relaxation, with immutable input that the
		// observer and callback can read throughout a library call.
		std::vector<std::pair<std::int64_t, std::uint32_t>> candidates;
		for (std::uint32_t count = 0; count < curve.size(); ++count)
			candidates.emplace_back(curve[count] + std::int64_t(price) * count, count);
		return *std::ranges::min_element(candidates);
	};
	auto run = [&](atl::exact_count_result<std::int64_t, std::int32_t, std::uint32_t> &result) {
		result = atl::exact_count_optimum(3u, -9, 9, solve);
	};
	fz::allocation_sweep([] { return atl::exact_count_result<std::int64_t, std::int32_t, std::uint32_t>{77, 7, 7}; }, run,
						 [&](auto &result, bool failed) {
							 if (failed) {
								 REQUIRE(result.value == 77);
								 REQUIRE(result.price == 7);
								 REQUIRE(result.count == 7u);
								 run(result);
							 }
							 REQUIRE(result.value == curve[3]);
							 REQUIRE(result.price == -3);
							 REQUIRE(result.count == 3u);
						 });
}

TEST_CASE("exact count fuzz: full signed price ranges and widened correction", "[dp][fuzz][exact_count]") {
	for (std::int64_t const value : {(std::numeric_limits<std::int64_t>::min)(), std::int64_t(0), (std::numeric_limits<std::int64_t>::max)()}) {
		// One feasible count; penalized == price, so every intermediate fits.
		auto solve = [](std::int64_t price) { return std::pair{price, std::uint64_t(1)}; };
		auto const result = atl::exact_count_optimum(std::uint64_t(1), value, (std::numeric_limits<std::int64_t>::max)(), solve);
		REQUIRE(result.value == 0);
		REQUIRE(result.price == value);
		REQUIRE(result.count == 1u);
	}
	std::uint64_t const count = std::uint64_t(1) << 63;
	auto solve = [=](std::int64_t) { return std::pair{(std::numeric_limits<std::int64_t>::min)(), count}; };
	auto const result = atl::exact_count_optimum(count, std::int64_t(-1), std::int64_t(-1), solve);
	REQUIRE(result.value == 0);
	REQUIRE(result.count == count);
}

TEST_CASE("exact count fuzz: penalized segmentation against every cut set", "[dp][fuzz][exact_count]") {
	fz::sequence([](auto &random, auto step) {
		std::size_t const length = 1 + std::size_t(random() % 7);
		std::vector<std::int64_t> prefix(length + 1);
		for (std::size_t index = 1; index <= length; ++index) prefix[index] = prefix[index - 1] + std::int64_t(random() % 4);
		std::int64_t const bias = step % 3 == 0 ? 0 : std::int64_t(random() % 11) - 5;
		auto base_cost = [&](std::size_t begin, std::size_t end) {
			auto const distance = prefix[end] - prefix[begin];
			return distance * distance + bias;
		};
		std::vector<std::optional<std::int64_t>> best(length + 1);
		for (unsigned mask = 0; mask < (1u << (length - 1)); ++mask) {
			std::int64_t total = 0;
			std::size_t begin = 0, count = 0;
			for (std::size_t end = 1; end <= length; ++end)
				if (end == length || (mask & (1u << (end - 1))) != 0) {
					total += base_cost(begin, end);
					begin = end;
					++count;
				}
			if (!best[count] || total < *best[count]) best[count] = total;
		}
		auto solve = fz::reentrant_callback([&] { return prefix.back(); }, [&](std::int64_t price) {
			auto cost = [&](atl::uint32 begin, atl::uint32 end) { return segment_score{base_cost(begin, end) + price, 1}; };
			auto const result = atl::optimal_segmentation(length, cost);
			return std::pair{result.value.back().amount, result.value.back().pieces}; });
		for (std::uint32_t count = 1; count <= length; ++count) {
			auto const result = atl::exact_count_optimum(count, std::int64_t(-1000), std::int64_t(1000), solve);
			REQUIRE(result.value == *best[count]);
			REQUIRE(result.count <= count);
			auto const penalized = solve(result.price);
			REQUIRE(penalized.first == *best[count] + result.price * count);
			REQUIRE(penalized.second == result.count);
		}
	},
				 1000);
}

TEST_CASE("exact count fuzz: unsigned price and count boundaries", "[dp][fuzz][exact_count]") {
	auto solve = [](std::uint64_t price) { return std::pair{price, std::uint32_t(1)}; };
	for (std::uint64_t const first : {std::uint64_t(0), (std::numeric_limits<std::uint64_t>::max)()}) {
		auto const result = atl::exact_count_optimum(1u, first, (std::numeric_limits<std::uint64_t>::max)(), solve);
		REQUIRE(result.value == 0u);
		REQUIRE(result.price == first);
		REQUIRE(result.count == 1u);
	}
}
