#include <atl/graph/long_path_decomposition.hpp>
#include <atl/types/alias.hpp>
#include <array>
#include <cstddef>
#include <iostream>
#include <vector>

int main() {
	using atl::uint32;
	// For each vertex: which depth below it contains the most subtree vertices?
	// The answer is the smallest depth on ties.
	std::array<int, 9> const parents{-1, 0, 0, 1, 1, 2, 2, 3, 3};
	atl::graph::long_path_decomposition const tree(parents);
	std::vector<uint32> buffer(tree.size()), best(tree.size());
	auto const *order = tree.order().data();
	auto *const data = buffer.data();
	auto *const modes = best.data();
	for (std::size_t i = tree.size(); i-- > 0;) {
		uint32 const v = order[i], long_child = tree.long_child(v), end = tree.exit_slot(v);
		auto at = long_child == atl::graph::none ? end : tree.exit_slot(long_child);
		auto *const a = data + i; // i == tree.slot(v)
		// Match the driver's fast path when this vertex has no short children.
		if (at == end) {
			a[0] = 1;
			modes[v] = long_child != atl::graph::none && a[modes[long_child] + 1] > 1 ? modes[long_child] + 1 : 0;
			continue;
		}
		a[0] = 1;
		// The long child's entire histogram is already at a + 1.
		std::size_t mode = long_child != atl::graph::none && a[modes[long_child] + 1] > 1 ? modes[long_child] + 1 : 0;
		for (; at < end;) {
			uint32 const child = order[at], height = tree.height(child);
			auto const *c = data + at;
			for (std::size_t d = 0; d < height; ++d) {
				std::size_t const candidate = d + 1;
				a[candidate] += c[d];
				if (a[candidate] > a[mode] || (a[candidate] == a[mode] && candidate < mode)) mode = candidate;
			}
			at = tree.exit_slot(child);
		}
		modes[v] = uint32(mode);
	}
	for (uint32 v = 0; v < tree.size(); ++v) std::cout << best[v] << (v + 1 == tree.size() ? '\n' : ' ');
}
