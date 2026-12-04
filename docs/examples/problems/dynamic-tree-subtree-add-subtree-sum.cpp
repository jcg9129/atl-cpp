// Dynamic Tree Subtree Add Subtree Sum
#include <atl/ds/top_clusters/sum.hpp>
#include <atl/io/fast_io.hpp>
#include <atl/types/alias.hpp>

int main() {
	auto [n, q] = atl::io::read<atl::uint32, int>();
	atl::sum_top_tree<long long> tree(atl::io::read_n<long long>(n));
	for (atl::uint32 i = 1; i < n; ++i) {
		auto [u, v] = atl::io::read<atl::uint32, atl::uint32>();
		tree.link(u, v);
	}
	while (q--) {
		int type = atl::io::read<int>();
		if (type == 0) {
			auto [u, v, w, x] = atl::io::read<atl::uint32, atl::uint32, atl::uint32, atl::uint32>();
			tree.cut(u, v);
			tree.link(w, x);
		} else {
			auto [v, p] = atl::io::read<atl::uint32, atl::uint32>();
			if (type == 1) {
				auto x = atl::io::read<long long>();
				tree.subtree_add(v, p, x);
			} else {
				atl::io::writeln(tree.subtree_sum(v, p));
			}
		}
	}
}
