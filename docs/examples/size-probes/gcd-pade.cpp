#include <atl/nt/mod_int_static.hpp>
#include <atl/nt/polynomial_gcd_ntt.hpp>
#include <iostream>
#include <vector>

int main() {
	using Z = atl::mod_int32<998244353>;
	std::vector<Z> const s{0, 1, 1, 2, 3, 5, 8, 13};
	auto const r = atl::pade_approximant(s, 1, 2);
	for (char const *s = ""; auto const v : r->numerator) { std::cout << s << v.value(); s = " "; }
	std::cout << '\n';
	for (char const *s = ""; auto const v : r->denominator) { std::cout << s << v.value(); s = " "; }
	std::cout << '\n';
}
