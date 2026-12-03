#include <atl/nt/convolution.hpp>
#include <iostream>
#include <vector>

int main() {
	using Z = atl::mod_int<atl::uint32, 998244353>;
	std::vector<Z> a{1, 2, 3}, b{4, 5};
	for (char const *s = ""; auto const v : atl::convolution(a, b)) { std::cout << s << v.value(); s = " "; }
	std::cout << '\n';
}
