#include <atl/nt/mod_int_static.hpp>
#include <atl/nt/polynomial_points_ntt.hpp>
#include <iostream>
#include <vector>

int main() {
	using Z = atl::mod_int32<998244353>;
	std::vector<Z> const x{4, 5, 6};
	for (char const *s = ""; auto const v : atl::polynomial_from_roots(x)) { std::cout << s << v.value(); s = " "; }
	std::cout << '\n';
}
