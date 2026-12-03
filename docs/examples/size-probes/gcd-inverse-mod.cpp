#include <atl/nt/mod_int_static.hpp>
#include <atl/nt/polynomial_gcd_ntt.hpp>
#include <iostream>
#include <vector>

int main() {
	using Z = atl::mod_int32<998244353>;
	auto const r = atl::polynomial_inverse_mod(std::vector<Z>{0, 1}, std::vector<Z>{1, 0, 1});
	if (r) {
		for (char const *s = ""; auto const v : *r) { std::cout << s << v.value(); s = " "; }
		std::cout << '\n';
	}
}
