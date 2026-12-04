// Dynamic Tree Vertex Add Path Sum
#include <atl/ds/link_cut_tree_vertex.hpp>
#include <atl/io/fast_io.hpp>
#include <atl/types/algebraic.hpp>
#include <atl/types/alias.hpp>
#include <functional>

int main() {
	auto [n, q] = atl::io::read<atl::uint32, int>();
	atl::link_cut_tree tree(atl::commutative_fold, atl::io::read_n<long long>(n), 0LL, std::plus<>{});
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
			auto [u, v] = atl::io::read<atl::uint32, atl::uint32>();
			atl::io::writeln(tree.fold(u, v));
		}
	}
}
