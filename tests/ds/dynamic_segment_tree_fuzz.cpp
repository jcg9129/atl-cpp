#include "../segment_fuzz_support.hpp"

using namespace atl_test::segment_fuzz;

TEST_CASE("dynamic_segment_tree: replayable public API differential fuzz", "[dynamic_segment_tree][fuzz]") {
	SECTION("strings") { run<family::dynamic, strings>(); }
	SECTION("assigned_minimum") { run<family::dynamic, assigned_minimum>(); }
	SECTION("affine_statistics") { run<family::dynamic, affine_statistics>(); }
	SECTION("add_statistics") { run<family::dynamic, add_statistics>(); }
}

TEST_CASE("dynamic_segment_tree: allocation failure sweeps", "[dynamic_segment_tree][allocations]") {
	SECTION("strings") { allocations<family::dynamic, strings>(); }
	SECTION("affine_statistics") { allocations<family::dynamic, affine_statistics>(); }
	SECTION("growing paths") { dynamic_growth_allocations<family::dynamic>(); }
}

TEST_CASE("dynamic_segment_tree: full size_t domain sparse model", "[dynamic_segment_tree][fuzz]") {
	SECTION("ordered allocating strings") { sparse_run<strings>(); }
	SECTION("minimum") { sparse_run<assigned_minimum>(); }
}

TEST_CASE("dynamic_segment_tree: read-only algebra callback reentrancy", "[dynamic_segment_tree][callbacks]") {
	callbacks<family::dynamic>();
}

TEST_CASE("dynamic_segment_tree: configuration follows copies moves and swaps", "[dynamic_segment_tree][configuration]") {
	configurations<family::dynamic>();
}

TEST_CASE("dynamic_segment_tree: identity slots accept updates", "[dynamic_segment_tree][regression]") {
	identity_slots<family::dynamic>();
}

TEST_CASE("dynamic_segment_tree: accumulator sensitive sum searches", "[dynamic_segment_tree][regression]") {
	sum_searches<family::dynamic>();
}

TEST_CASE("dynamic_segment_tree: copy assignment with copy only policy", "[dynamic_segment_tree][regression]") {
	copy_only_configuration<family::dynamic>();
}
