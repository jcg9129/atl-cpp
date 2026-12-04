// Kth Term of Linearly Recurrent Sequence
#include <atl/io/reader.hpp>
#include <atl/io/writer.hpp>
#include <atl/nt/linear_recurrence_native.hpp>
#include <atl/nt/mod_int_static.hpp>
#include <atl/types/alias.hpp>
#include <cstddef>

int main() {
	using mint = atl::mod_int32<998244353>;
	auto const [d, k] = atl::io::read<std::size_t, atl::uint64>();
	auto const initial = atl::io::read_n<mint>(d);
	auto const coefficients = atl::io::read_n<mint>(d);
	atl::io::writeln(atl::linear_recurrence_term(coefficients, initial, k));
}
