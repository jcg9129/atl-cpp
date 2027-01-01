#include <atl/graph/long_path_decomposition.hpp>
#include <atl/types/alias.hpp>
#include <array>
#include <cstddef>
#include <iostream>
#include <span>
#include <vector>

int main() {
	using atl::uint32;
	std::array<int, 9> const parents{-1, 0, 0, 1, 1, 2, 2, 3, 3};
	atl::graph::long_path_decomposition const tree(parents);
	std::vector<uint32> buffer(tree.size()), best(tree.size());
	std::size_t mode = 0;
	tree.depth_dp(std::span(buffer), [&](uint32, uint32 child, std::span<uint32> a) {
		a[0] = 1;
		mode = child != atl::graph::none && a[best[child] + 1] > 1 ? std::size_t(best[child]) + 1 : 0; }, [&](uint32, uint32, std::span<uint32> a, std::span<uint32 const> c) {
		for (std::size_t d = 0; d < c.size(); ++d) {
			std::size_t const candidate = d + 1;
			a[candidate] += c[d];
			if (a[candidate] > a[mode] || (a[candidate] == a[mode] && candidate < mode)) mode = candidate;
		} }, [&](uint32 v, std::span<uint32>) { best[v] = uint32(mode); });
	for (uint32 v = 0; v < tree.size(); ++v) std::cout << best[v] << (v + 1 == tree.size() ? '\n' : ' ');
}
