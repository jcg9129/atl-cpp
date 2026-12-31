#include <atl/ds/segment_tree.hpp>
#include <atl/graph/lca.hpp>
#include <array>
#include <functional>
#include <iostream>
#include <vector>

int main() {
	using atl::graph::vertex_id;
	atl::graph::lca const tree(std::array<vertex_id, 6>{atl::graph::none, 0, 0, 1, 1, 2});
	std::vector<int> ordered(tree.size()), edge_values(tree.size());
	for (vertex_id v = 0; v < tree.size(); ++v) {
		ordered[tree.entry_time(v)] = int(v + 1);
		// Edge (parent(v), v) has weight v + 1; the root slot is unused.
		if (tree.parent(v) != atl::graph::none) edge_values[tree.entry_time(v)] = int(v + 1);
	}
	atl::segment_tree<int, std::plus<>> sums(ordered, 0), edges(edge_values, 0);
	int vertex_sum = 0, edge_sum = 0;
	tree.path(3, 5, [&](atl::uint32 l, atl::uint32 r, bool) { vertex_sum += sums.fold(l, r); });
	tree.path(3, 5, [&](atl::uint32 l, atl::uint32 r, bool) { edge_sum += edges.fold(l, r); }, false);
	std::cout << vertex_sum << ' ' << edge_sum << '\n';
	std::cout << sums.fold(tree.entry_time(1), tree.exit_time(1)) << '\n';
}
