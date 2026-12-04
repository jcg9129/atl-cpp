// Dynamic Tree Vertex Set Path Composite
#include <atl/ds/top_tree_engine.hpp>
#include <atl/io/fast_io.hpp>
#include <atl/nt/mod_int_static.hpp>
#include <atl/types/alias.hpp>
#include <vector>

using mint = atl::mod_int32<998244353>;

struct affine {
	mint a{1}, b{};
};

struct point {};

int main() {
	auto [n, q] = atl::io::read<atl::uint32, int>();
	std::vector<affine> values(n);
	for (auto &f : values) atl::io::read(f.a, f.b);
	auto compress = [](affine const &f, affine const &g) { return affine{g.a * f.a, g.a * f.b + g.b}; };
	auto rake = [](point, point) { return point{}; };
	auto add_vertex = [](point, affine const &f) { return f; };
	auto add_edge = [](affine const &) { return point{}; };
	atl::top_tree tree(values, affine{}, point{}, compress, rake, add_vertex, add_edge);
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
			auto [a, b] = atl::io::read<mint, mint>();
			tree.set(p, affine{a, b});
		} else {
			auto [u, v] = atl::io::read<atl::uint32, atl::uint32>();
			auto x = atl::io::read<mint>();
			auto f = tree.fold(u, v);
			atl::io::writeln(f.a * x + f.b);
		}
	}
}
