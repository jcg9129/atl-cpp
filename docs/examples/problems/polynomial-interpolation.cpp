// Polynomial Interpolation
#include <atl/io/reader.hpp>
#include <atl/io/writer.hpp>
#include <atl/nt/mod_int_static.hpp>
#include <atl/nt/polynomial_points_ntt.hpp>
#include <cstddef>

int main() {
	using mint = atl::mod_int32<998244353>;
	auto const n = atl::io::read<std::size_t>();
	auto const points = atl::io::read_n<mint>(n);
	auto const values = atl::io::read_n<mint>(n);
	atl::io::writeln(atl::polynomial_interpolation(points, values));
}
