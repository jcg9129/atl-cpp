#include "../segment_fuzz_support.hpp"

using namespace atl_test::segment_fuzz;

TEST_CASE("lazy_segment_tree: replayable public API differential fuzz", "[lazy_segment_tree][fuzz]") {
	SECTION("strings") { run<family::lazy, strings>(); }
	SECTION("assigned_minimum") { run<family::lazy, assigned_minimum>(); }
	SECTION("affine_statistics") { run<family::lazy, affine_statistics>(); }
	SECTION("add_statistics") { run<family::lazy, add_statistics>(); }
}

TEST_CASE("lazy_segment_tree: allocation failure sweeps", "[lazy_segment_tree][allocations]") {
	SECTION("strings") { allocations<family::lazy, strings>(); }
	SECTION("affine_statistics") { allocations<family::lazy, affine_statistics>(); }
}

TEST_CASE("lazy_segment_tree: pending tags and own-value arguments", "[lazy_segment_tree][fuzz]") {
	SECTION("allocating strings") { pending_aliases<family::lazy, strings>(); }
	SECTION("minimum assignments") { pending_aliases<family::lazy, assigned_minimum>(); }
}

TEST_CASE("lazy_segment_tree: read-only algebra callback reentrancy", "[lazy_segment_tree][callbacks]") {
	callbacks<family::lazy>();
}

TEST_CASE("lazy_segment_tree: root compositions and changing aliased tags", "[lazy_segment_tree][fuzz]") {
	SECTION("affine order") { root_compositions<family::lazy, affine_statistics>(); }
	SECTION("strings") { root_compositions<family::lazy, strings>(); }
	SECTION("xor composition") { root_compositions<family::lazy, xor_words>(); }
	SECTION("xor aliases") { pending_aliases<family::lazy, xor_words>(); }
}

TEST_CASE("lazy_segment_tree: pending allocating tags under allocation failure", "[lazy_segment_tree][allocations]") {
	pending_string_allocations<family::lazy>();
}

TEST_CASE("lazy_segment_tree: configuration follows copies moves and swaps", "[lazy_segment_tree][configuration]") {
	configurations<family::lazy>();
}

TEST_CASE("lazy_segment_tree: identity slots accept updates", "[lazy_segment_tree][regression]") {
	identity_slots<family::lazy>();
}

TEST_CASE("lazy_segment_tree: accumulator sensitive sum searches", "[lazy_segment_tree][regression]") {
	sum_searches<family::lazy>();
}
