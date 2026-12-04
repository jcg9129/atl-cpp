// Shift of Sampling Points of Polynomial
#include <atl/io/reader.hpp>
#include <atl/io/writer.hpp>
#include <atl/nt/mod_int_static.hpp>
#include <atl/nt/polynomial_points_ntt.hpp>
#include <cstddef>

int main() {
	using mint = atl::mod_int32<998244353>;
	auto const [n, m] = atl::io::read<std::size_t, std::size_t>();
	auto const shift = atl::io::read<mint>();
	auto const samples = atl::io::read_n<mint>(n);
	atl::io::writeln(atl::sample_point_shift(samples, shift, m));
}
