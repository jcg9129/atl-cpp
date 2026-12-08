#include <atl/ds/indexed_d_ary_heap.hpp>
#include <catch2/catch.hpp>
#include <compare>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>
#include "../expect_abort.hpp"

namespace {
	template<typename Key, std::size_t Arity, typename Compare = std::less<>>
	void differential(Compare compare = Compare()) {
		constexpr std::size_t n = 129;
		atl::indexed_d_ary_heap<Key, Arity, Compare> heap(n, compare);
		std::vector<std::optional<Key>> reference(n);
		std::mt19937_64 rng(98123);
		std::size_t count = 0;
		for (int step = 0; step < 15000; ++step) {
			if (count == 0 || rng() % 3 != 0) {
				auto id = atl::uint32(rng() % n);
				auto key = Key(int(rng() % 20000) - 10000);
				if constexpr (std::floating_point<Key>) key /= Key(4);
				heap.push(key, id);
				if (!reference[id]) {
					reference[id] = key;
					++count;
				} else if (compare(key, *reference[id]))
					reference[id] = key;
				REQUIRE(heap.contains(id));
				REQUIRE(heap.key(id) == *reference[id]);
			} else {
				std::optional<std::pair<Key, atl::uint32>> best;
				for (atl::uint32 id = 0; id < n; ++id) {
					if (!reference[id]) continue;
					std::pair candidate{*reference[id], id};
					if (!best || compare(candidate.first, best->first)) best = candidate;
				}
				// Keys that tie under Compare (e.g. equally near a pivot) may surface in either order.
				auto const equivalent = [&](Key const &a, Key const &b) { return !compare(a, b) && !compare(b, a); };
				REQUIRE(equivalent(heap.top().first, best->first));
				auto entry = heap.pop();
				REQUIRE(equivalent(entry.first, best->first));
				REQUIRE(reference[entry.second] == entry.first);
				reference[entry.second].reset();
				--count;
				REQUIRE_FALSE(heap.contains(entry.second));
			}
			REQUIRE(heap.size() == count);
		}
		heap.clear();
		REQUIRE(heap.empty());
		for (atl::uint32 id = 0; id < n; ++id) REQUIRE_FALSE(heap.contains(id));
		heap.push(Key(9), 128);
		heap.reset(2);
		REQUIRE(heap.empty());
		heap.push(Key(-5), 1);
		REQUIRE(heap.pop() == std::pair{Key(-5), atl::uint32(1)});
		heap.reset(300);
		heap.push(Key(7), 299);
		REQUIRE(heap.pop().second == 299);
		heap.reset(0);
		REQUIRE(heap.empty());
	}
}

TEST_CASE("Indexed heaps random insert, decrease, ignored increase and reinsertion", "[ds][indexed_d_ary_heap]") {
	differential<int, 2>();
	differential<int, 4>();
	differential<double, 4>();
	differential<std::int16_t, 8>();
	differential<int, (std::numeric_limits<std::size_t>::max)()>();
}

TEST_CASE("Indexed heap asserts id and presence preconditions", "[ds][indexed_d_ary_heap][assert]") {
	REQUIRE(atl_test::aborts([] { atl::indexed_d_ary_heap<int>(2).push(1, 2); }));
	REQUIRE(atl_test::aborts([] { (void)atl::indexed_d_ary_heap<int>(2).contains(2); }));
	REQUIRE(atl_test::aborts([] { (void)atl::indexed_d_ary_heap<int>(2).key(1); }));
	REQUIRE(atl_test::aborts([] { (void)atl::indexed_d_ary_heap<int>().top(); }));
	REQUIRE(atl_test::aborts([] { atl::indexed_d_ary_heap<int>().pop(); }));
}

TEST_CASE("Indexed heap accepts nonnumeric and nondefault move-only keys", "[ds][indexed_d_ary_heap]") {
	atl::indexed_d_ary_heap<std::string> words(3);
	words.push("z", 0);
	words.push("beta", 1);
	words.push("alpha", 0);
	REQUIRE(words.pop() == std::pair{std::string("alpha"), atl::uint32(0)});
	REQUIRE(words.key(1) == "beta");

	struct priority {
		int value;

		explicit priority(int v) : value(v) {}

		priority(priority &&) = default;
		priority &operator=(priority &&) = default;
		auto operator<=>(priority const &) const = default;
	};

	atl::indexed_d_ary_heap<priority> heap(3);
	heap.push(priority(7), 0);
	heap.push(priority(3), 1);
	heap.push(priority(1), 0);
	REQUIRE(heap.top().first.value == 1);
	REQUIRE(heap.pop().second == 0);
	REQUIRE(heap.pop().first.value == 3);
}

namespace {
	/** @brief A stateful order: by distance from a pivot, so the top is the key nearest to it. */
	struct nearest_to {
		int pivot = 0;

		constexpr bool operator()(int a, int b) const {
			auto const da = a < pivot ? pivot - a : a - pivot, db = b < pivot ? pivot - b : b - pivot;
			return da < db;
		}
	};
}

TEST_CASE("Indexed heap comparators: max-heap and stateful orders", "[ds][indexed_d_ary_heap]") {
	differential<int, 4, std::greater<>>();
	differential<double, 2, std::greater<>>();
	differential<int, 3, nearest_to>(nearest_to{500});

	atl::indexed_d_ary_heap<int, 4, std::greater<>> max_heap(4);
	static_assert(std::same_as<decltype(max_heap)::key_compare, std::greater<>>);
	max_heap.push(3, 0);
	max_heap.push(9, 1);
	max_heap.push(5, 2);
	max_heap.push(1, 1); // does not compare before 9: ignored
	REQUIRE(max_heap.key(1) == 9);
	max_heap.push(12, 2); // compares before 5: moves toward the top
	REQUIRE(max_heap.pop() == std::pair{12, atl::uint32(2)});
	REQUIRE(max_heap.pop() == std::pair{9, atl::uint32(1)});
	REQUIRE(max_heap.pop() == std::pair{3, atl::uint32(0)});

	atl::indexed_d_ary_heap<int, 4, nearest_to> nearest(3, nearest_to{10});
	REQUIRE(nearest.key_comp().pivot == 10);
	nearest.push(4, 0);
	nearest.push(13, 1);
	nearest.push(30, 2);
	REQUIRE(nearest.pop().first == 13);
	REQUIRE(nearest.pop().first == 4);
}
