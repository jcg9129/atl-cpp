#include "../segment_fuzz_support.hpp"

using namespace atl_test::segment_fuzz;

TEST_CASE("dual_segment_tree: replayable public API differential fuzz", "[dual_segment_tree][fuzz]") {
	SECTION("strings") { run<family::dual, strings>(); }
	SECTION("assigned_minimum") { run<family::dual, assigned_minimum>(); }
	SECTION("affine_statistics") { run<family::dual, affine_statistics>(); }
	SECTION("add_statistics") { run<family::dual, add_statistics>(); }
}

TEST_CASE("dual_segment_tree: allocation failure sweeps", "[dual_segment_tree][allocations]") {
	SECTION("strings") { allocations<family::dual, strings>(); }
	SECTION("affine_statistics") { allocations<family::dual, affine_statistics>(); }
}

TEST_CASE("dual_segment_tree: commutative tags", "[dual_segment_tree][fuzz]") {
	run<family::commutative_dual, add_statistics>();
}

TEST_CASE("dual_segment_tree: pending tags and own-value arguments", "[dual_segment_tree][fuzz]") {
	SECTION("allocating strings") { pending_aliases<family::dual, strings>(); }
	SECTION("minimum assignments") { pending_aliases<family::dual, assigned_minimum>(); }
}

TEST_CASE("dual_segment_tree: read-only algebra callback reentrancy", "[dual_segment_tree][callbacks]") {
	callbacks<family::dual>();
}

TEST_CASE("dual_segment_tree: root compositions and changing aliased tags", "[dual_segment_tree][fuzz]") {
	SECTION("affine order") { root_compositions<family::dual, affine_statistics>(); }
	SECTION("strings") { root_compositions<family::dual, strings>(); }
	SECTION("xor composition") { root_compositions<family::dual, xor_words>(); }
	SECTION("xor aliases") { pending_aliases<family::dual, xor_words>(); }
}

TEST_CASE("dual_segment_tree: pending allocating tags under allocation failure", "[dual_segment_tree][allocations]") {
	pending_string_allocations<family::dual>();
}

TEST_CASE("dual_segment_tree: configuration follows copies moves and swaps", "[dual_segment_tree][configuration]") {
	configurations<family::dual>();
}

TEST_CASE("dual_segment_tree: identity slots accept updates", "[dual_segment_tree][regression]") {
	identity_slots<family::dual>();
}
