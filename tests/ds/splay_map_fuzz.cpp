#include <atl/ds/splay_map.hpp>
#include <catch2/catch.hpp>
#include <functional>
#include <map>
#include <ranges>
#include <stdexcept>
#include <string>
#include "../ordered_map_fuzz_support.hpp"

// The documented semiregular mapped-type constraint excludes move-only payloads.
TEST_CASE("splay map int differential fuzz", "[splay_map_fuzz][fuzz]") {
	atl_test::ordered_fuzz::run<atl::splay_map<int, int, std::less<>>, int, int>();
}

TEST_CASE("splay map string differential fuzz", "[splay_map_fuzz][fuzz]") {
	atl_test::ordered_fuzz::run<atl::splay_map<std::string, std::string, std::less<>>, std::string, std::string>();
}

TEST_CASE("splay map ordered folds differential fuzz", "[splay_map_fuzz][fuzz]") {
	SECTION("integer sum") { atl_test::ordered_fuzz::run<atl::splay_map<int, int, std::less<>, std::plus<>>, int, int>(); }
	SECTION("descending string concatenation") { atl_test::ordered_fuzz::run<atl::splay_map<std::string, std::string, std::greater<>, std::plus<>>, std::string, std::string, std::greater<>>(); }
}

TEST_CASE("splay map interleaved layout differential fuzz", "[splay_map_fuzz][fuzz]") {
	atl_test::ordered_fuzz::run<atl::splay_map<int, int, std::less<>, void, atl::splay_layout_interleaved>, int, int>();
}

TEST_CASE("splay map self move empties source", "[splay_map_fuzz][move]") {
	atl_test::ordered_fuzz::self_move<atl::splay_map<int, int>>();
}

TEST_CASE("splay map allocation failure sweeps", "[splay_map_fuzz][allocations]") {
	SECTION("integer pools") { atl_test::ordered_fuzz::allocations<atl::splay_map<int, int>, int>(); }
	SECTION("allocating strings") { atl_test::ordered_fuzz::allocations<atl::splay_map<std::string, std::string>>(); }
}

TEST_CASE("splay map allocating fold failure sweeps", "[splay_map_fuzz][allocations]") {
	atl_test::ordered_fuzz::fold_allocations<atl::splay_map<std::string, std::string, std::ranges::less, std::plus<>>>();
}

namespace {
	template<typename Map>
	void splay_update_reads() {
		for (int target : {0, 2, 4}) {
			Map values;
			values.insert(1, 10);
			values.insert(3, 30);
			unsigned calls = 0;
			REQUIRE(values.update(target, [&](int old) {
				++calls;
				REQUIRE(old == 0);
				return values.at(1);
			}) == 10);
			REQUIRE(calls == 1);
			atl_test::ordered_fuzz::check_order(values, std::map<int, int>{{1, 10}, {3, 30}, {target, 10}});
		}
		Map values;
		values.insert(1, 10);
		values.insert(2, 20);
		REQUIRE(values.update(3, [&](int) { return values.at(1); }) == 10);
		atl_test::ordered_fuzz::check_order(values, std::map<int, int>{{1, 10}, {2, 20}, {3, 10}});
		REQUIRE_THROWS_AS(values.update(4, [&](int) -> int {
			REQUIRE(values.at(1) == 10);
			throw std::runtime_error("update callback");
		}),
						  std::runtime_error);
		atl_test::ordered_fuzz::check_order(values, std::map<int, int>{{1, 10}, {2, 20}, {3, 10}});
	}
}

TEST_CASE("splay map update callback may read another key", "[splay_map_fuzz][callbacks]") {
	SECTION("split layout") { splay_update_reads<atl::splay_map<int, int>>(); }
	SECTION("interleaved layout") { splay_update_reads<atl::splay_map<int, int, std::ranges::less, void, atl::splay_layout_interleaved>>(); }
}

TEST_CASE("splay map update callback preserves folded ancestors after reads", "[splay_map_fuzz][callbacks]") {
	atl::splay_map<int, int, std::ranges::less, std::plus<>> values(0, std::plus<>{});
	for (int key = 1; key <= 5; ++key) values.insert(key, key * 10);
	REQUIRE(values.update(1, [&](int old) { return old + values.at(5); }) == 60);
	REQUIRE(values.fold() == 200);
	REQUIRE(values.fold(2, 6) == 140);
	REQUIRE(values.update(6, [&](int) { return values.at(1); }) == 60);
	REQUIRE(values.fold() == 260);
	atl_test::ordered_fuzz::check_order(values, std::map<int, int>{{1, 60}, {2, 20}, {3, 30}, {4, 40}, {5, 50}, {6, 60}});
}
