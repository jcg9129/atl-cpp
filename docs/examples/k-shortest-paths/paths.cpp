#include <atl/graph/k_shortest_paths.hpp>
#include <cstddef>
#include <iostream>
#include <vector>

int main() {
	std::vector<atl::graph::arc<int>> const edges{
		{0, 1, 1}, {1, 2, 1}, {0, 2, 6}, {2, 1, 2}};
	auto const paths = atl::graph::k_shortest_paths<long long>(3, edges, 0, 2, 3);
	for (std::size_t i = 0; i < paths.lengths.size(); ++i) {
		std::cout << paths.lengths[i] << ':';
		for (auto j = paths.offsets[i]; j < paths.offsets[i + 1]; ++j)
			std::cout << ' ' << paths.edge_ids[j];
		std::cout << '\n';
	}
}
