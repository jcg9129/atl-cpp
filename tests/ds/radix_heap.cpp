#include <atl/ds/radix_heap.hpp>
#include <algorithm>
#include <bit>
#include <catch2/catch.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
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
	REQUIRE(atl_test::aborts([] { atl::radix_heap<double,int> heap; heap.push(std::numeric_limits<double>::quiet_NaN(),0); }));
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

TEST_CASE("Radix heap orders IEEE floating keys including signed zeros and infinities", "[ds][radix_heap]") {
	auto check = []<typename Key>() {
		atl::radix_heap<Key, std::unique_ptr<int>> heap;
		std::vector<Key> keys{0, -Key(0), Key(0.125), Key(-0.125), Key(7), Key(-9),
							  (std::numeric_limits<Key>::denorm_min)(), -(std::numeric_limits<Key>::denorm_min)(),
							  (std::numeric_limits<Key>::lowest)(), (std::numeric_limits<Key>::max)(),
							  -std::numeric_limits<Key>::infinity(), std::numeric_limits<Key>::infinity()};
		for (auto k : keys) heap.push(k, std::make_unique<int>(3));
		std::ranges::sort(keys);
		for (auto k : keys) {
			REQUIRE(heap.top().first == k);
			auto result = heap.pop();
			REQUIRE(result.first == k);
			REQUIRE(*result.second == 3);
		}
		heap.reset(0);
		heap.push(Key(0), std::make_unique<int>(1));
		REQUIRE(heap.pop().first == 0);
		heap.push(-Key(0), std::make_unique<int>(2));
		REQUIRE(heap.pop().first == 0);
	};
	check.template operator()<float>();
	check.template operator()<double>();
}

TEST_CASE("Radix heap filtered extraction discards obsolete movable payloads", "[ds][radix_heap]") {
	atl::radix_heap<int, std::unique_ptr<int>> heap;
	for (int k : {63, 7, 0, 64, 7, 128, 1, 127}) heap.push(k, std::make_unique<int>(k));
	auto accepts = [](auto const &e) { return *e.second % 2 == 0; };
	for (int k : {0, 64, 128}) {
		auto result = heap.pop_valid(accepts);
		REQUIRE(result.has_value());
		REQUIRE(result->first == k);
		REQUIRE(*result->second == k);
	}
	REQUIRE_FALSE(heap.pop_valid(accepts));
	REQUIRE(heap.empty());
	heap.clear();
	heap.push(-100, std::make_unique<int>(1));
	heap.push(-1, std::make_unique<int>(2));
	REQUIRE_FALSE(heap.pop_valid([](auto const &) { return false; }));
	REQUIRE(heap.empty());
	heap.clear();
	heap.push(-200, std::make_unique<int>(4));
	REQUIRE(heap.pop_valid(accepts)->first == -200);
}

TEST_CASE("Radix heap floating bit patterns agree with numerical ordering", "[ds][radix_heap]") {
	auto check = []<typename Key, typename Bits>() {
		std::mt19937_64 rng(95139);
		atl::radix_heap<Key, std::size_t> heap;
		std::vector<Key> expected;
		for (std::size_t id = 0; id < 10000; ++id) {
			auto key = std::bit_cast<Key>(Bits(rng()));
			if (std::isnan(key)) continue;
			expected.push_back(key);
			heap.push(key, id);
		}
		std::ranges::sort(expected);
		for (auto key : expected) REQUIRE(heap.pop().first == key);
		REQUIRE(heap.empty());
	};
	check.template operator()<float, std::uint32_t>();
	check.template operator()<double, std::uint64_t>();
}

TEST_CASE("Radix heap filtered extraction agrees with a per-id minimum map", "[ds][radix_heap]") {
	auto check = []<typename Key>() {
		std::mt19937_64 rng(95140);
		atl::radix_heap<Key, std::size_t> heap;
		std::vector<std::optional<Key>> reference(129);
		for (int batch = 0; batch < 30; ++batch) {
			heap.clear();
			for (int step = 0; step < 500; ++step) {
				auto id = std::size_t(rng() % reference.size());
				auto key = Key(int(rng() % 20000) - 10000);
				if constexpr (std::floating_point<Key>) key /= Key(8);
				if (!reference[id] || key < *reference[id]) {
					reference[id] = key;
					heap.push(key, id);
				}
			}
			for (;;) {
				std::optional<Key> best;
				for (auto const &key : reference)
					if (key && (!best || *key < *best)) best = key;
				auto entry = heap.pop_valid([&](auto const &e) { return reference[e.second] == e.first; });
				if (!best) {
					REQUIRE_FALSE(entry);
					break;
				}
				REQUIRE(entry.has_value());
				REQUIRE(entry->first == *best);
				REQUIRE(reference[entry->second] == entry->first);
				reference[entry->second].reset();
			}
			REQUIRE(heap.empty());
		}
	};
	check.template operator()<int>();
	check.template operator()<double>();
}
