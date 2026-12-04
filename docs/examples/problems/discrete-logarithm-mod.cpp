// Discrete Logarithm
#include <atl/io/reader.hpp>
#include <atl/io/writer.hpp>
#include <atl/nt/discrete_log.hpp>
#include <atl/types/alias.hpp>

int main() {
	int t = atl::io::read<int>();
	while (t--) {
		auto [x, y, m] = atl::io::read<atl::uint64, atl::uint64, atl::uint64>();
		auto const answer = atl::discrete_log(x, y, m);
		if (answer)
			atl::io::writeln(*answer);
		else
			atl::io::writeln(-1);
	}
}
