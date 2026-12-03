#include <atl/nt/mod_int_static.hpp>
#include <atl/nt/power_series_ntt.hpp>
#include <iostream>
#include <vector>

int main() {
	using Z = atl::mod_int32<998244353>;
	std::vector<Z> const b{1, 1};
	for (char const *s = ""; auto const v : atl::series_power(b, 1000000000000000000ull, 4)) { std::cout << s << v.value(); s = " "; }
	std::cout << '\n';
}
