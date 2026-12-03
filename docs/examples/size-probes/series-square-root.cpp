#include <atl/nt/mod_int_static.hpp>
#include <atl/nt/power_series_ntt.hpp>
#include <iostream>
#include <vector>

int main() {
	using Z = atl::mod_int32<998244353>;
	std::vector<Z> const sq{0, 0, 4, 4, 1};
	if (auto const r = atl::series_square_root(sq, 7)) {
		for (char const *s = ""; auto const v : *r) { std::cout << s << v.value(); s = " "; }
		std::cout << '\n';
	}
}
