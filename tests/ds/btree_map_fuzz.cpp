#include <atl/ds/btree_map.hpp>
#include <catch2/catch.hpp>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>
#include "../ordered_map_fuzz_support.hpp"

TEST_CASE("btree map int differential fuzz", "[btree_map_fuzz][fuzz]") {
	atl_test::ordered_fuzz::run<atl::btree_map<int, int, std::less<>>, int, int>();
}

TEST_CASE("btree map string differential fuzz", "[btree_map_fuzz][fuzz]") {
	atl_test::ordered_fuzz::run<atl::btree_map<std::string, std::string, std::less<>>, std::string, std::string>();
}

TEST_CASE("btree map move-only differential fuzz", "[btree_map_fuzz][fuzz]") {
	atl_test::ordered_fuzz::run<atl::btree_map<int, std::unique_ptr<int>, std::less<>>, int, std::unique_ptr<int>>();
}

TEST_CASE("btree map ordered folds differential fuzz", "[btree_map_fuzz][fuzz]") {
	SECTION("integer sum") { atl_test::ordered_fuzz::run<atl::btree_map<int, int, std::less<>, std::plus<>>, int, int>(); }
	SECTION("descending string concatenation") { atl_test::ordered_fuzz::run<atl::btree_map<std::string, std::string, std::greater<>, std::plus<>>, std::string, std::string, std::greater<>>(); }
}

TEST_CASE("btree map self move empties source", "[btree_map_fuzz][move]") {
	atl_test::ordered_fuzz::self_move<atl::btree_map<int, int>>();
}

TEST_CASE("btree map allocation failure sweeps", "[btree_map_fuzz][allocations]") {
	SECTION("integer pools") { atl_test::ordered_fuzz::allocations<atl::btree_map<int, int>, int>(); }
	SECTION("allocating strings") { atl_test::ordered_fuzz::allocations<atl::btree_map<std::string, std::string>>(); }
}

TEST_CASE("btree map allocating fold failure sweeps", "[btree_map_fuzz][allocations]") {
	atl_test::ordered_fuzz::fold_allocations<atl::btree_map<std::string, std::string, std::ranges::less, std::plus<>>>();
}

TEST_CASE("btree map move-only allocation failure sweeps", "[btree_map_fuzz][allocations]") {
	atl_test::ordered_fuzz::move_only_allocations<atl::btree_map<int, std::unique_ptr<int>>>();
}

TEST_CASE("btree map allocation sweeps at structural boundaries", "[btree_map_fuzz][allocations]") {
	SECTION("integer payload") { atl_test::ordered_fuzz::btree_boundary_allocations<atl::btree_map<int, int>>(); }
	SECTION("move-only payload") { atl_test::ordered_fuzz::btree_boundary_allocations<atl::btree_map<int, std::unique_ptr<int>>>(); }
	SECTION("string payload") { atl_test::ordered_fuzz::btree_boundary_allocations<atl::btree_map<int, std::string>>(); }
}

TEST_CASE("btree map small nested traversal snapshot audit", "[btree_map_fuzz][callbacks]") {
	atl::btree_map<int, int> values;
	for (int key = 0; key < 8; ++key) values.insert(key, key * 10);
	auto const before = atl_test::ordered_fuzz::snapshot<int, int>(values);
	std::vector<std::pair<int, int>> visited;
	// Keep the intentionally quadratic per-callback snapshot check confined to eight entries.
	auto visit = atl_test::fuzz::reentrant_callback([&] { return atl_test::ordered_fuzz::snapshot<int, int>(values); }, [&](int key, int payload) {
		REQUIRE(values.at(key) == payload);
		visited.emplace_back(key, payload); });
	values.for_each(visit);
	REQUIRE(visited == before);
}
