/**
 * @file
 * @brief B-tree throughput with equivalent external common-operation streams.
 * Includes construction, final checksum and destruction in measured replays.
 * Includes ordered range sums for the fold tier.
 */
#include <atl/ds/btree_map.hpp>
#include <catch2/catch.hpp>
#include <functional>
#include <map>
#include <random>
#include <vector>
#include "external/compare.hpp"

TEST_CASE("btree_map benchmarks", "[btree_map]") {
	constexpr int count = 400'000;
	std::mt19937 rng(1);
	std::vector<int> keys(count), kinds(count);
	std::vector<long long> values(count);
	for (int i = 0; i < count; ++i) {
		keys[i] = int(rng() % 1'000'000);
		values[i] = rng() % 1000;
		kinds[i] = int(rng() % 3);
	}
	auto run = [&]<typename Tree>(bool membership) {
		Tree tree;
		std::size_t checksum = 0;
		for (int i = 0; i < count; ++i) {
			if (kinds[i] == 0)
				tree.insert_or_assign(keys[i], values[i]);
			else if (kinds[i] == 1)
				checksum += tree.erase(keys[i]);
			else if constexpr (requires { tree.rank(keys[i]); })
				checksum += membership ? std::size_t(tree.contains(keys[i])) : tree.rank(keys[i]);
			else
				checksum += tree.count(keys[i]);
		}
		return checksum;
	};
	using tree = atl::btree_map<int, long long>;
	REQUIRE(run.template operator()<tree>(true) == run.template operator()<std::map<int, long long>>(true));
	atl_bench::measure("library -- 4e5 insert/erase/rank", [&] { return run.template operator()<tree>(false); });
	atl_bench::measure("by std map -- 4e5 insert/erase/membership (rank unsupported)", [&] { return run.template operator()<std::map<int, long long>>(true); });
	atl::btree_set<int> big;
	std::vector<int> incoming(10'000);
	for (int i = 0; i < 1'000'000; ++i) big.insert(int(rng() % 10'000'000));
	for (auto &key : incoming) key = int(rng() % 10'000'000);
	atl_bench::measure("by element insertion -- 1e4-key union into a copy of 1e6", [&] { auto copy = big; for (int key : incoming) copy.insert(key); return copy.size(); });
}

TEST_CASE("btree_map external common operations", "[btree_map][external]") {
	ds_bench::map_rows<atl::btree_map<int, long long>, atl::btree_map<int, long long, std::ranges::less, std::plus<>>>();
}

namespace {
	struct binary_order {
		bool operator()(int a, int b) const { return a < b; }
	};
}

TEST_CASE("btree_map integer search strategies", "[btree_map][search]") {
	auto const operations = ds_bench::make_operations(400'000, 71);
	auto run = [&]<typename Tree>() {
		ds_bench::atl_map tree(Tree{});
		return ds_bench::replay_map<ds_bench::map_workload::basic>(tree, operations);
	};
	using linear_small = atl::btree_map<int, int>;
	using binary_small = atl::btree_map<int, int, binary_order>;
	using linear_wide = atl::btree_map<int, long long>;
	using binary_wide = atl::btree_map<int, long long, binary_order>;
	REQUIRE(run.template operator()<linear_small>() == run.template operator()<binary_small>());
	REQUIRE(run.template operator()<linear_wide>() == run.template operator()<binary_wide>());
	atl_bench::measure("linear search -- int/int", [&] { return run.template operator()<linear_small>(); });
	atl_bench::measure("binary search -- int/int", [&] { return run.template operator()<binary_small>(); });
	atl_bench::measure("linear search -- int/long long", [&] { return run.template operator()<linear_wide>(); });
	atl_bench::measure("binary search -- int/long long", [&] { return run.template operator()<binary_wide>(); });
}
