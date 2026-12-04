#include <atl/nt/multiplicative_order.hpp>
#include <atl/types/alias.hpp>
#include <catch2/catch.hpp>
#include <numeric>

namespace {
	using atl::uint64;

	uint64 brute_order(uint64 a, uint64 m) {
		uint64 k = 1, power = a % m;
		while (power != 1 % m) {
			power = power * a % m;
			++k;
		}
		return k;
	}
}

// The narrow header alone: orders and primitive roots without the discrete-log machinery.
static_assert(atl::multiplicative_order(2, 7) == 3);
static_assert(atl::primitive_root(17) == 3);

TEST_CASE("multiplicative order core: orders and primitive roots", "[discrete_log]") {
	for (uint64 m = 1; m <= 60; ++m)
		for (uint64 a = 0; a < m; ++a)
			if (std::gcd(a, m) == 1) REQUIRE(atl::multiplicative_order(a, m) == brute_order(a, m));
	REQUIRE(atl::multiplicative_order(3, 998244353) == 998244352);
	REQUIRE(atl::multiplicative_order(uint64(-3), uint64(-2)) == 2); // odd and even 64-bit engines
	REQUIRE(atl::primitive_root(2) == 1);
	REQUIRE(atl::primitive_root(998244353) == 3);
	REQUIRE(atl::primitive_root(1'000'000'007) == 5);
	REQUIRE(atl::multiplicative_order(atl::primitive_root(4'294'967'291), 4'294'967'291) == 4'294'967'290);
}
