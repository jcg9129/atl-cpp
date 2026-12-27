#include <atl/ds/treap_map.hpp>
#include <catch2/catch.hpp>
#include <functional>
#include <map>
#include <ranges>
#include <string>
#include <type_traits>
#include <vector>
#include "../ordered_map_fuzz_support.hpp"

// The documented semiregular mapped-type constraint excludes move-only payloads.
TEST_CASE("treap map int differential fuzz", "[treap_map_fuzz][fuzz]") {
	atl_test::ordered_fuzz::run<atl::treap_map<int, int, std::less<>>, int, int>();
}

TEST_CASE("treap map string differential fuzz", "[treap_map_fuzz][fuzz]") {
	atl_test::ordered_fuzz::run<atl::treap_map<std::string, std::string, std::less<>>, std::string, std::string>();
}

TEST_CASE("treap map ordered folds differential fuzz", "[treap_map_fuzz][fuzz]") {
	SECTION("integer sum") { atl_test::ordered_fuzz::run<atl::treap_map<int, int, std::less<>, std::plus<>>, int, int>(); }
	SECTION("descending string concatenation") { atl_test::ordered_fuzz::run<atl::treap_map<std::string, std::string, std::greater<>, std::plus<>>, std::string, std::string, std::greater<>>(); }
}

TEST_CASE("treap map self move empties source", "[treap_map_fuzz][move]") {
	atl_test::ordered_fuzz::self_move<atl::treap_map<int, int>>();
}

TEST_CASE("treap map allocation failure sweeps", "[treap_map_fuzz][allocations]") {
	SECTION("integer pools") { atl_test::ordered_fuzz::allocations<atl::treap_map<int, int>, int>(); }
	SECTION("allocating strings") { atl_test::ordered_fuzz::allocations<atl::treap_map<std::string, std::string>>(); }
}

TEST_CASE("treap map union allocation failure sweep", "[treap_map_fuzz][allocations]") {
	atl_test::ordered_fuzz::union_allocations<atl::treap_map<std::string, std::string>>();
}

TEST_CASE("treap map allocating fold failure sweeps", "[treap_map_fuzz][allocations]") {
	atl_test::ordered_fuzz::fold_allocations<atl::treap_map<std::string, std::string, std::ranges::less, std::plus<>>>();
}

TEST_CASE("treap map update survives sibling pool relocation", "[treap_map_fuzz][callbacks]") {
	for (bool inserted : {false, true}) {
		atl::treap_map<int, int> values;
		values.insert(1, 10);
		auto sibling = values.sibling();
		auto const key = inserted ? 2 : 1;
		unsigned calls = 0;
		REQUIRE(values.update(key, [&](int old) {
			++calls;
			REQUIRE(old == (inserted ? 0 : 10));
			REQUIRE(values.at(1) == 10);
			sibling.reserve(100000);
			return old + 1;
		}) == (inserted ? 1 : 11));
		REQUIRE(calls == 1);
		std::map<int, int> expected{{1, 10}};
		expected.insert_or_assign(key, inserted ? 1 : 11);
		atl_test::ordered_fuzz::check_order(values, expected);
		REQUIRE(sibling.empty());
	}
}

TEST_CASE("treap map folded update reacquires fresh nodes after callbacks", "[treap_map_fuzz][callbacks]") {
	for (int target : {1, 4}) {
		atl::treap_map<int, int, std::ranges::less, std::plus<>> values(0, std::plus<>{});
		for (int key = 1; key <= 3; ++key) values.insert(key, key * 10);
		auto sibling = values.sibling();
		REQUIRE(values.update(target, [&](int old) {
			sibling.reserve(100000);
			return old + 1;
		}) == (target == 1 ? 11 : 1));
		REQUIRE(values.fold() == 61);
		std::map<int, int> expected{{1, 10}, {2, 20}, {3, 30}};
		expected.insert_or_assign(target, target == 1 ? 11 : 1);
		atl_test::ordered_fuzz::check_order(values, expected);
	}
}

TEST_CASE("treap map traversals survive sibling pool relocation", "[treap_map_fuzz][callbacks]") {
	for (bool range : {false, true}) {
		atl::treap_map<int, int> values;
		std::map<int, int> model;
		for (int key = 0; key < 16; ++key) {
			values.insert(key, key * 10);
			model.emplace(key, key * 10);
		}
		auto sibling = values.sibling();
		std::vector<std::pair<int, int>> visited;
		auto visit = [&](auto &stored_key, auto &stored_payload) {
			static_assert(std::is_const_v<std::remove_reference_t<decltype(stored_key)>>);
			static_assert(std::is_const_v<std::remove_reference_t<decltype(stored_payload)>>);
			int const key = stored_key, payload = stored_payload;
			visited.emplace_back(key, payload);
			REQUIRE(values.at(key) == payload);
			if (visited.size() == 1) sibling.reserve(100000);
		};
		if (range)
			values.for_each(2, 14, visit);
		else
			values.for_each(visit);
		std::vector<std::pair<int, int>> const expected(range ? model.lower_bound(2) : model.begin(), range ? model.lower_bound(14) : model.end());
		REQUIRE(visited == expected);
		atl_test::ordered_fuzz::check_order(values, model);
	}
}

TEST_CASE("treap set traversal reacquires nodes after sibling reservation", "[treap_map_fuzz][callbacks]") {
	for (bool range : {false, true}) {
		atl::treap_set<int> values;
		for (int key = 0; key < 8; ++key) values.insert(key);
		auto sibling = values.sibling();
		std::vector<int> visited;
		auto visit = [&](auto &stored_key) {
			static_assert(std::is_const_v<std::remove_reference_t<decltype(stored_key)>>);
			int const key = stored_key;
			visited.push_back(key);
			if (visited.size() == 1) sibling.reserve(100000);
		};
		if (range)
			values.for_each(2, 6, visit);
		else
			values.for_each(visit);
		REQUIRE(visited == (range ? std::vector<int>{2, 3, 4, 5} : std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7}));
	}
}
