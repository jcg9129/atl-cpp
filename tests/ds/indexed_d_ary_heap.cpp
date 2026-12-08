#include <atl/ds/indexed_d_ary_heap.hpp>
#include <catch2/catch.hpp>
#include <compare>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>
#include "../expect_abort.hpp"

namespace {
	template<typename Key, std::size_t Arity>
	void differential() {
		constexpr std::size_t n = 129;
		atl::indexed_d_ary_heap<Key, Arity> heap(n);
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
				} else if (key < *reference[id])
					reference[id] = key;
				REQUIRE(heap.contains(id));
				REQUIRE(heap.key(id) == *reference[id]);
			} else {
				std::optional<std::pair<Key, atl::uint32>> best;
				for (atl::uint32 id = 0; id < n; ++id) {
					if (!reference[id]) continue;
					std::pair candidate{*reference[id], id};
					if (!best || candidate < *best) best = candidate;
				}
				REQUIRE(heap.top().first == best->first);
				auto entry = heap.pop();
				REQUIRE(entry.first == best->first);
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
