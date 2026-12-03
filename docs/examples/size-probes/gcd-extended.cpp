#include <atl/nt/mod_int_static.hpp>
#include <atl/nt/polynomial_gcd_ntt.hpp>
#include <iostream>
#include <vector>

int main() {
	using Z = atl::mod_int32<998244353>;
	std::vector<Z> const a{2, 3, 1}, b{3, 4, 1};
	auto const r = atl::polynomial_extended_gcd(a, b);
	for (char const *s = ""; auto const v : r.first_cofactor) { std::cout << s << v.value(); s = " "; }
	std::cout << '\n';
	for (char const *s = ""; auto const v : r.second_cofactor) { std::cout << s << v.value(); s = " "; }
	std::cout << '\n';
}
