#include <atl/nt/multiplicative_order.hpp>
#include <iostream>

int main() {
	std::cout << atl::multiplicative_order(2, 7) << ' ' << atl::multiplicative_order(3, 998244353) << '\n';
	std::cout << atl::primitive_root(17) << ' ' << atl::primitive_root(998244353) << '\n';
}
