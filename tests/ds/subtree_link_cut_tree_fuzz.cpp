#include <atl/ds/subtree_link_cut_tree.hpp>
#include "../link_cut_fuzz_support.hpp"

using namespace atl_test::link_cut_fuzz;
using additive_tree = atl::subtree_link_cut_tree<additive::value_type, additive::operation, additive::inversion>;
using modular_tree = atl::subtree_link_cut_tree<int, modular_add, modular_inverse>;

TEST_CASE("subtree_link_cut_tree: replayable differential groups and transfers", "[subtree_link_cut_tree][fuzz]") {
	SECTION("int64 addition") { run<additive_tree, additive>(); }
	SECTION("modular addition") { run<modular_tree, modular>(); }
}

TEST_CASE("subtree_link_cut_tree: failed storage or policy copy preserves destination", "[subtree_link_cut_tree][allocations][regression]") {
	SECTION("int64 addition") { allocations<additive_tree, additive>(); }
	SECTION("modular addition") { allocations<modular_tree, modular>(); }
}

TEST_CASE("subtree_link_cut_tree: update callback queries and algebra observations", "[subtree_link_cut_tree][callbacks]") {
	std::function<void()> observe;
	modular_tree s(5, 0, modular_add{{97}, &observe}, modular_inverse{});
	observe = [&] { REQUIRE(s.size() == 5); REQUIRE_FALSE(s.empty()); REQUIRE(s.at(4) == 0); };
	s.assign_parents(std::vector<id>{none, 0, 1, 1, none});
	s.set(0, 2);
	s.set(1, 3);
	s.set(2, 5);
	s.set(3, 7);
	s.update(1, [&](int old) {
		REQUIRE(s.component_size(2) == 4);
		REQUIRE(s.subtree_fold(1) == 15);
		REQUIRE(s.fold(2, 3) == 15);
		REQUIRE_FALSE(s.connected(0, 4));
		return old + 11;
	});
	REQUIRE(s.subtree_fold(0) == 28);
	REQUIRE(s.subtree_fold(1, 2) == 23);
}
