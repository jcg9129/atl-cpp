// Dynamic tree diameter: link, cut, and component diameter in a weighted forest.
// ../../top-tree.md
#include <atl/ds/top_clusters/diameter.hpp>
#include <atl/io/fast_io.hpp>
#include <atl/types/alias.hpp>

int main() {
	auto [n, q] = atl::io::read<atl::uint32, int>();
	atl::diameter_top_tree<long long> tree(n);
	while (q--) {
		int type = atl::io::read<int>();
		if (type == 0) {
			auto [u, v] = atl::io::read<atl::uint32, atl::uint32>();
			auto w = atl::io::read<long long>();
			tree.link(u, v, w);
		} else if (type == 1) {
			auto [u, v] = atl::io::read<atl::uint32, atl::uint32>();
			tree.cut(u, v);
		} else {
			auto v = atl::io::read<atl::uint32>();
			atl::io::writeln(tree.diameter(v));
		}
	}
}
