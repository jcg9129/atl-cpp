// Primitive Root
#include <atl/io/reader.hpp>
#include <atl/io/writer.hpp>
#include <atl/nt/multiplicative_order.hpp>
#include <atl/types/alias.hpp>

int main() {
	int q = atl::io::read<int>();
	while (q--) {
		auto const p = atl::io::read<atl::uint64>();
		atl::io::writeln(atl::primitive_root(p));
	}
}
