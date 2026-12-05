// Composition of Formal Power Series
#include <atl/io/reader.hpp>
#include <atl/io/writer.hpp>
#include <atl/nt/mod_int_static.hpp>
#include <atl/nt/series_composition_ntt_core.hpp>
#include <cstddef>

int main() {
	using mint = atl::mod_int32<998244353>;
	auto const n = atl::io::read<std::size_t>();
	auto const f = atl::io::read_n<mint>(n);
	auto const g = atl::io::read_n<mint>(n);
	atl::io::writeln(atl::series_composition(f, g, n));
}
