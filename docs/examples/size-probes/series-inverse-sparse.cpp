#include <atl/nt/mod_int_static.hpp>
#include <atl/nt/power_series_ntt.hpp>
#include <iostream>
#include <vector>

int main() {
	using Z = atl::mod_int32<998244353>;
	std::vector<Z> const sparse{1, 0, 0, 0, 0, 0, 0, 0, 1};
	for (char const *s = ""; auto const v : atl::series_inverse_sparse(sparse, 10)) { std::cout << s << v.value(); s = " "; }
	std::cout << '\n';
}
