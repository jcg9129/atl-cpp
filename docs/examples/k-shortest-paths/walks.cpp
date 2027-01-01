#include <atl/graph/k_shortest_walks.hpp>
#include <cstddef>
#include <iostream>
#include <vector>

int main() {
	std::vector<atl::graph::arc<int>> const edges{
		{0, 1, 1}, {1, 2, 1}, {0, 2, 6}, {2, 1, 2}};
	auto const walks = atl::graph::k_shortest_walks<long long>(3, edges, 0, 2, 3);
	for (std::size_t i = 0; i < walks.lengths.size(); ++i) {
		std::cout << walks.lengths[i] << ':';
		for (auto j = walks.offsets[i]; j < walks.offsets[i + 1]; ++j)
			std::cout << ' ' << walks.edge_ids[j];
		std::cout << '\n';
	}
}
