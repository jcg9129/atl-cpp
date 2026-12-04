// Inv of Polynomials
#include <atl/io/reader.hpp>
#include <atl/io/writer.hpp>
#include <atl/nt/mod_int_static.hpp>
#include <atl/nt/polynomial_gcd_ntt.hpp>
#include <cstddef>

int main() {
	using mint = atl::mod_int32<998244353>;
	auto const [n, m] = atl::io::read<std::size_t, std::size_t>();
	auto const polynomial = atl::io::read_n<mint>(n);
	auto const modulus = atl::io::read_n<mint>(m);
	if (m == 1) {
		atl::io::writeln(0);
		atl::io::writeln();
		return 0;
	}
	auto const inverse = atl::polynomial_inverse_mod(polynomial, modulus);
	if (!inverse) {
		atl::io::writeln(-1);
		return 0;
	}
	atl::io::writeln(inverse->size());
	atl::io::writeln(*inverse);
}
