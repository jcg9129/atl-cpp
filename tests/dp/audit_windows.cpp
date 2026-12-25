// Load dependencies before introducing conventional Windows function-like macros.
#include <atl/dp/concepts.hpp>
#include <atl/dp/detail/wide.hpp>
#include <atl/ds/meldable_heap_forest.hpp>
#include <atl/types/alias.hpp>
#include <atl/types/concepts.hpp>
#include <atl/utils/assert.hpp>
#include <algorithm>
#include <bit>
#include <compare>
#include <concepts>
#include <cstddef>
#include <functional>
#include <initializer_list>
#include <limits>
#include <optional>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#define min(a, b) atl_audit_unprotected_min(a, b)
#define max(a, b) atl_audit_unprotected_max(a, b)
#include <atl/dp/convex_piecewise_linear.hpp>
#include <atl/dp/convex_piecewise_linear_forest.hpp>
#include <atl/dp/interval_merge.hpp>
#include <atl/dp/optimal_partition.hpp>
#include <atl/dp/row_minima.hpp>
#undef max
#undef min
#include <catch2/catch.hpp>

TEST_CASE("audit d1-F15/d2-F9: DP headers tolerate Windows min/max macros", "[dp][audit]") {
	CHECK(atl::detail::fits_index(1));
	atl::convex_piecewise_linear_forest<int, int> forest(1);
	auto f = forest[forest.id(0)];
	f.add_absolute(0, 2);
	f.clip_slopes(-1, 1);
	CHECK(f.leftmost_slope() == -1);
	CHECK(f.rightmost_slope() == 1);
	atl::convex_piecewise_linear<int> single;
	single.add_absolute(1);
	CHECK(single(3) == 2);
	auto cost = [](auto l, auto r) { return int(r - l); };
	CHECK(atl::optimal_partition(3, 2, cost).back() == 3);
	CHECK(atl::optimal_partition_cuts(3, 2, cost).value == 3);
	CHECK(atl::optimal_interval_merge(3, cost).value(0, 3) == 5);
}
