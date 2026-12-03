#include <atl/nt/convolution.hpp>
#include <iostream>
#include <vector>

int main() {
	std::vector<unsigned> c{1, 2, 1};
	auto const e = atl::convolution_uint64(c, c);
	std::cout << e[2] << '\n';
}
