// Convolution
#include <atl/io/reader.hpp>
#include <atl/io/writer.hpp>
#include <atl/nt/convolution_ntt.hpp>
#include <atl/nt/mod_int_static.hpp>
#include <cstddef>

int main() {
	using Z = atl::mod_int32<998244353>;
	auto [n, m] = atl::io::read<std::size_t, std::size_t>();
	auto const a = atl::io::read_n<Z>(n);
	auto const b = atl::io::read_n<Z>(m);
	atl::io::writeln(atl::convolution_ntt(a, b));
}
