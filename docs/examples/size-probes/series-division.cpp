#include <atl/nt/mod_int_static.hpp>
#include <atl/nt/power_series_ntt.hpp>
#include <iostream>
#include <vector>

int main() {
	using Z = atl::mod_int32<998244353>;
	auto const d = atl::polynomial_division(std::vector<Z>{1, 3, 3, 1}, std::vector<Z>{1, 2});
	std::cout << d.quotient.size() << ' ' << d.remainder.size() << '\n';
}
