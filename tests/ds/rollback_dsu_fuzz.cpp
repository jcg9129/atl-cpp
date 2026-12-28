#include <atl/ds/rollback_dsu.hpp>
#include "../dsu_fuzz_support.hpp"

TEST_CASE("rollback_dsu: replayable differential history and transfers", "[rollback_dsu][fuzz]") {
	atl_test::dsu_fuzz::run<atl::rollback_dsu>();
}

TEST_CASE("rollback_dsu: failed history copy preserves the destination", "[rollback_dsu][allocations][regression]") {
	atl_test::dsu_fuzz::allocations<atl::rollback_dsu>();
}
