// Load standard dependencies before simulating Windows function-like macros.
#include <algorithm>
#include <array>
#include <bit>
#include <catch2/catch.hpp>
#include <chrono>
#include <climits>
#include <cmath>
#include <compare>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <functional>
#include <limits>
#include <random>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>
#include <version>

#define min(a, b) ((a) < (b) ? (a) : (b))
#define max(a, b) ((a) > (b) ? (a) : (b))
#include <atl/types/detail/int256.hpp>
#include <atl/types/detail/software_int128_format.hpp>
#include <atl/types/detail/wide_arithmetic.hpp>
#include <atl/types/int128.hpp>
#include <atl/types/int128_format.hpp>
#include <atl/utils/counting_sort.hpp>
#include <atl/utils/hash_core.hpp>
#include <atl/utils/hash_extensions.hpp>
#include <atl/utils/hash_seed.hpp>
#include <atl/utils/radix_sort.hpp>

#ifndef min
#error min macro was not preserved
#endif
#ifndef max
#error max macro was not preserved
#endif
#ifdef ATL_DETAIL_WIDE_CARRY_DIVIDE_FAST
#error internal backend macro leaked
#endif
#undef min
#undef max

TEST_CASE("headers coexist with Windows min and max macros", "[types][utils]") {
	STATIC_REQUIRE((std::numeric_limits<atl::detail::software_uint128>::max)().high == UINT64_MAX);
}
