#include <atl/nt/mod_int_static.hpp>
#include <atl/nt/series_composition_ntt_core.hpp>
#include <iostream>
#include <vector>

int main() {
	using coefficient = atl::mod_int32<998244353>;
	std::vector<coefficient> const outer{1, 2, 3}, inner{0, 1, 1};

	for (char const *separator = ""; auto const value : atl::series_power_projection(outer, inner, 5)) {
		std::cout << separator << value.value();
		separator = " ";
	}
	std::cout << '\n';
}
