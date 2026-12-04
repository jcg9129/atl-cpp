// Dynamic Tree Vertex Add Subtree Sum
#include <atl/ds/subtree_link_cut_tree_core.hpp>
#include <atl/io/fast_io.hpp>
#include <atl/types/alias.hpp>
#include <functional>

int main() {
	auto [n, q] = atl::io::read<atl::uint32, int>();
	atl::subtree_link_cut_tree tree(atl::io::read_n<long long>(n), 0LL, std::plus<>{}, std::negate<>{});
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
		} else if (type == 1) {
			auto p = atl::io::read<atl::uint32>();
			auto x = atl::io::read<long long>();
			tree.update(p, [x](long long value) { return value + x; });
		} else {
			auto [v, p] = atl::io::read<atl::uint32, atl::uint32>();
			atl::io::writeln(tree.subtree_fold(v, p));
		}
	}
}
