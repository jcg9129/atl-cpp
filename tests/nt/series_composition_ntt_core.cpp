#include <atl/nt/mod_int_static.hpp>
#include <atl/nt/series_composition_ntt_core.hpp>
#include <catch2/catch.hpp>
#include <cstddef>
#include <vector>

TEST_CASE("series composition core: large-prime reversion without Newton", "[series_composition]") {
	using C = atl::mod_int32<998244353>;
	using V = std::vector<C>;
	std::size_t const length = 129;
	auto const inverse = atl::series_compositional_inverse(V{0, 1, 1}, length);
	REQUIRE(inverse.size() == length);
	// Check g + g^2 = x independently of the composition implementation.
	auto composed = inverse;
	for (std::size_t i = 0; i < length; ++i)
		for (std::size_t j = 0; j < length - i; ++j) composed[i + j] += inverse[i] * inverse[j];
	V identity(length);
	identity[1] = C(1);
	REQUIRE((composed == identity));
	REQUIRE((atl::series_composition(V{0, 1, 1}, inverse, length) == identity));
	REQUIRE((atl::series_power_projection(V{1, 2, 3}, V{0, 1, 1}, 5) == V{1, 5, 3, 0, 0}));
	REQUIRE(atl::series_compositional_inverse(V{}, 0).empty());
	REQUIRE((atl::series_compositional_inverse(V{0}, 1) == V{0}));
}
