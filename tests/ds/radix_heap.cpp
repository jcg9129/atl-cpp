#include <atl/ds/radix_heap.hpp>
#include <algorithm>
#include <catch2/catch.hpp>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <queue>
#include <random>
#include <utility>
#include <vector>
#include "../expect_abort.hpp"

TEST_CASE("Radix heap monotone random differential", "[ds][radix_heap]") {
	atl::radix_heap<std::int64_t, std::size_t> heap;
	std::priority_queue<std::int64_t, std::vector<std::int64_t>, std::greater<>> reference;
	std::vector<std::int64_t> keys;
	std::vector<bool> is_present;
	std::mt19937_64 rng(17121);
	std::int64_t last = -10000;
	for (int step = 0; step < 30000; ++step) {
		if (reference.empty() || rng() % 3 != 0) {
			auto key = last + std::int64_t(rng() % 100000);
			heap.push(key, keys.size());
			reference.push(key);
			keys.push_back(key);
			is_present.push_back(true);
		} else {
			REQUIRE(heap.top().first == reference.top());
			auto [key, id] = heap.pop();
			REQUIRE(key == reference.top());
			REQUIRE(is_present[id]);
			REQUIRE(keys[id] == key);
			is_present[id] = false;
			last = key;
			reference.pop();
		}
		REQUIRE(heap.size() == reference.size());
	}
	while (!reference.empty()) {
		REQUIRE(heap.pop().first == reference.top());
		reference.pop();
	}
	REQUIRE(heap.empty());
	heap.clear();
	heap.push(-20000, 0);
	REQUIRE(heap.pop().first == -20000);
	heap.reset(4);
	heap.push(-30000, 1);
	REQUIRE(heap.pop().first == -30000);
}

TEST_CASE("Radix heap full signed and unsigned domains", "[ds][radix_heap]") {
	auto check = []<typename Key>() {
		atl::radix_heap<Key, std::unique_ptr<int>> heap;
		std::vector<Key> keys{(std::numeric_limits<Key>::max)(), 0, (std::numeric_limits<Key>::lowest)(), 1, 0};
		for (auto key : keys) heap.push(key, std::make_unique<int>(7));
		std::ranges::sort(keys);
		for (auto key : keys) {
			REQUIRE(heap.top().first == key);
			auto entry = heap.pop();
			REQUIRE(entry.first == key);
			REQUIRE(*entry.second == 7);
		}
	};
	check.template operator()<std::int8_t>();
	check.template operator()<std::uint8_t>();
	check.template operator()<std::int64_t>();
	check.template operator()<std::uint64_t>();
}

TEST_CASE("Radix heap top does not advance the insertion bound", "[ds][radix_heap]") {
	atl::radix_heap<int, int> heap;
	heap.push(20, 1);
	REQUIRE(heap.top().first == 20);
	heap.push(-5, 2);
	REQUIRE(heap.pop() == std::pair{-5, 2});
	heap.push(-5, 3);
	REQUIRE(heap.pop() == std::pair{-5, 3});
	REQUIRE(heap.pop() == std::pair{20, 1});
}

TEST_CASE("Radix heap asserts its preconditions", "[ds][radix_heap][assert]") {
	REQUIRE(atl_test::aborts([] {
		atl::radix_heap<int, int> heap;
		heap.push(9, 0);
		heap.pop();
		heap.push(8, 1);
	}));
	REQUIRE(atl_test::aborts([] {
		atl::radix_heap<int, int> heap;
		heap.pop();
	}));
	REQUIRE(atl_test::aborts([] {
		atl::radix_heap<int, int> heap;
		(void)heap.top();
	}));
}
