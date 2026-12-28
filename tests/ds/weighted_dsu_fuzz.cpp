#include <atl/ds/weighted_dsu.hpp>
#include "../dsu_fuzz_support.hpp"

using namespace atl_test::dsu_fuzz;

TEST_CASE("weighted_dsu: replayable differential groups and transfers", "[weighted_dsu][fuzz]") {
	SECTION("int64 addition") { run<atl::weighted_dsu<>>(); }
	SECTION("compact noncommutative group") {
		using G = permutation_group<3>;
		run<atl::weighted_dsu<G::value_type, G::operation, G::inversion>>(G{});
	}
	SECTION("split noncommutative group") {
		using G = permutation_group<5>;
		run<atl::weighted_dsu<G::value_type, G::operation, G::inversion>>(G{});
	}
	SECTION("allocating modular policies") {
		run<atl::weighted_dsu<int, modular_add, modular_inverse>>(modular_group{17, 3}, modular_group{5, 1});
	}
}

TEST_CASE("weighted_dsu: failed split storage or policy copy preserves the destination", "[weighted_dsu][allocations][regression]") {
	SECTION("split storage") { allocations<atl::weighted_dsu<>>(); }
	SECTION("policy storage") { allocations<atl::weighted_dsu<int, modular_add, modular_inverse>>(modular_group{17, 3}, modular_group{5, 1}); }
}

TEST_CASE("weighted_dsu: noncommutative deep paths both union directions and repeated reads", "[weighted_dsu][fuzz]") {
	using G = permutation_group<5>;
	deep_paths<atl::weighted_dsu<G::value_type, G::operation, G::inversion>>(G{});
}
