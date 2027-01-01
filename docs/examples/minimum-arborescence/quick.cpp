#include <atl/graph/minimum_arborescence.hpp>
#include <cstdint>
#include <iostream>
#include <vector>

int main() {
	std::vector<atl::graph::arc<int>> const edges{{0, 1, 7}, {0, 2, 9}, {1, 2, 1}, {2, 1, 2}};
	auto const tree = atl::graph::minimum_arborescence<std::int64_t>(3, edges, 0);
	if (!tree.is_feasible) {
		std::cout << "infeasible\n";
		return 0;
	}
	std::cout << "total " << tree.total << '\n';
	for (atl::graph::vertex_id v = 0; v < 3; ++v) {
		std::cout << v << ": ";
		if (tree.parent_edge[v] == atl::graph::none)
			std::cout << "root\n";
		else
			std::cout << "edge " << tree.parent_edge[v] << '\n';
	}
}
