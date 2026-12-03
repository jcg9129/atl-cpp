#include <atl/nt/convolution_ntt.hpp>
#include <iostream>
#include <vector>

int main() {
	using Z = atl::mod_int<atl::uint32, 998244353>;
	std::vector<Z> spectrum{1, 2, 3, 4};
	atl::ntt(spectrum);
	atl::inverse_ntt(spectrum);
	std::cout << spectrum[3].value() << '\n';
}
