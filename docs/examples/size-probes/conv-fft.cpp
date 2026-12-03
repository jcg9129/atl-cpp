#include <atl/nt/fft.hpp>
#include <iostream>
#include <vector>

int main() {
	std::vector<atl::cplx> s{{1, 0}, {2, 0}};
	atl::fft(s);
	std::cout << s[0].re << '\n';
}
