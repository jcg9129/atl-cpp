#include <atl/graph/long_path_decomposition.hpp>
#include <atl/types/alias.hpp>
#include <array>
#include <iostream>
#include <vector>

int main() {
	using atl::uint32;
	// For each vertex: which depth below it contains the most subtree vertices?
	// The answer is the smallest depth on ties. Child lists are ordinary input.
	std::array<int, 9> const parents{-1, 0, 0, 1, 1, 2, 2, 3, 3};
	atl::graph::long_path_decomposition const tree(parents);
	std::vector<std::vector<uint32>> children(tree.size());
	for (uint32 v = 0; v < tree.size(); ++v)
		if (tree.parent(v) != atl::graph::none) children[tree.parent(v)].push_back(v);
	std::vector<uint32> buffer(tree.size(), 0), best(tree.size(), 0);
	for (uint32 const v : tree.postorder()) {
		uint32 const base = tree.slot(v), long_child = tree.long_child(v);
		buffer[base] = 1;
		// The long child's entire histogram is already at base + 1.
		if (long_child != atl::graph::none && buffer[tree.slot(long_child) + best[long_child]] > 1)
			best[v] = best[long_child] + 1;
		for (uint32 const child : children[v]) {
			if (child == long_child) continue;
			for (uint32 d = 0; d < tree.height(child); ++d) {
				uint32 const candidate = d + 1;
				buffer[base + candidate] += buffer[tree.slot(child) + d];
				if (buffer[base + candidate] > buffer[base + best[v]]
					|| (buffer[base + candidate] == buffer[base + best[v]] && candidate < best[v])) best[v] = candidate;
			}
		}
	}
	for (uint32 v = 0; v < tree.size(); ++v) std::cout << best[v] << (v + 1 == tree.size() ? '\n' : ' ');
}
