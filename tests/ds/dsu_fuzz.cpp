#include <atl/ds/dsu.hpp>
#include "../dsu_fuzz_support.hpp"

TEST_CASE("dsu: replayable differential operations and transfers", "[dsu][fuzz]") {
	atl_test::dsu_fuzz::run<atl::dsu>();
}

TEST_CASE("dsu: allocation failure sweeps", "[dsu][allocations]") {
	atl_test::dsu_fuzz::allocations<atl::dsu>();
}
