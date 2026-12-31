#include <atl/ds/segment_tree.hpp>
#include <atl/graph/lca.hpp>
#include <array>
#include <functional>
#include <iostream>
#include <vector>

int main() {
	using atl::graph::vertex_id;
	atl::graph::lca const tree(std::array<vertex_id, 6>{atl::graph::none, 0, 0, 1, 1, 2});
	std::vector<int> ordered(tree.size());
	for (vertex_id v = 0; v < tree.size(); ++v) ordered[tree.entry_time(v)] = int(v + 1);
	atl::segment_tree<int, std::plus<>> sums(ordered, 0);
	// One local segment tree per heavy chain, indexed by its head vertex.
	using chain_tree = atl::segment_tree<int, std::plus<>>;
	std::vector<chain_tree> chains(tree.size());
	auto const ends = tree.chain_ends();
	int chain_count = 0, chain_sum = 0;
	for (vertex_id h = 0; h < tree.size(); ++h) {
		if (tree.head(h) != h) continue;
		std::vector<int> values;
		for (auto i = tree.entry_time(h); i < ends[h]; ++i) values.push_back(ordered[i]);
		chains[h] = chain_tree(values, 0);
		++chain_count;
		chain_sum += chains[h].fold();
	}
	std::cout << chain_count << ' ' << chain_sum << '\n';
	// A vertex's local chain index is entry_time(v) - entry_time(head(v)).
	vertex_id const v = 1, h = tree.head(v);
	std::cout << chains[h].at(tree.entry_time(v) - tree.entry_time(h)) << ' ' << ends[v] - tree.entry_time(h) << '\n';
	auto rerooted_sum = [&](vertex_id root, vertex_id vertex) {
		if (root == vertex) return sums.fold();
		if (!tree.is_ancestor(vertex, root)) return sums.fold(tree.entry_time(vertex), tree.exit_time(vertex));
		vertex_id const child = tree.path_vertex(vertex, root, 1);
		return sums.fold(0, tree.entry_time(child)) + sums.fold(tree.exit_time(child), tree.size());
	};
	std::cout << rerooted_sum(3, 1) << ' ' << rerooted_sum(3, 2) << ' ' << rerooted_sum(3, 3) << '\n';
	// Every non-leaf's next preorder vertex is a largest-subtree child.
	vertex_id const heavy = tree.order()[tree.entry_time(1) + 1];
	std::cout << (tree.parent(heavy) == 1 && tree.head(heavy) == tree.head(1)) << '\n';
}
