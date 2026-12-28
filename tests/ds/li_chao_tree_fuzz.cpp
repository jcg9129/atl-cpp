#include "../li_chao_fuzz_support.hpp"

using namespace atl_test::li_chao_fuzz;

TEST_CASE("li_chao_tree: replayable differential fuzz", "[li_chao_tree][fuzz]") { domains<false>(); }

TEST_CASE("li_chao_tree: construction and copy allocation sweeps", "[li_chao_tree][allocations]") {
	copies<false>(direction{false}, direction{true});
	copies<false>(allocating_direction{{1}}, allocating_direction{{-1}});
	copies<false, direction, allocating_line>(direction{false}, direction{true});
}

TEST_CASE("li_chao_tree: integer limit domains", "[li_chao_tree][fuzz]") {
	using C = std::int64_t;
	C const low = (std::numeric_limits<C>::lowest)(), high = (std::numeric_limits<C>::max)();
	for (bool maximum : {false, true}) {
		run<false>(domain<C>{low, low + 4, {low, low + 1, low + 2, low + 3}, false}, direction{maximum}, direction{!maximum}, true);
		run<false>(domain<C>{high - 4, high, {high - 4, high - 3, high - 2, high - 1}, false}, direction{maximum}, direction{!maximum}, true);
		run<false>(domain<C>{low, high, {low, low + 1, -1, 0, 1, high - 1, high}, true}, direction{maximum}, direction{!maximum}, true);
		using U = std::uint64_t;
		U const top = (std::numeric_limits<U>::max)();
		run<false>(domain<U>{0, top, {0, 1, top / 2, top - 2, top - 1}, true}, direction{maximum}, direction{!maximum}, true);
	}
}

TEST_CASE("li_chao_tree: failed copy preserves domain and comparator", "[li_chao_tree][regression]") {
	copy_failure_regression<false>();
}

TEST_CASE("li_chao_tree: failed copy preserves listed coordinates", "[li_chao_tree][regression]") {
	atl::li_chao_tree<int> source(std::vector<int>{0, 2});
	atl::li_chao_tree<int> target(std::vector<int>{1});
	target.insert(0, 9);
	REQUIRE(audit_allocations::fails_after(1, [&] { target = source; }));
	REQUIRE(target.size() == 1);
	REQUIRE(target.query(1) == 9);
}

TEST_CASE("li_chao_tree: read-only function and comparator reentrancy", "[li_chao_tree][callbacks]") { callbacks<false>(); }

TEST_CASE("li_chao_tree: configured moves and swap allocate no storage", "[li_chao_tree][allocations]") { move_allocations<false>(); }
