#include <atl/graph/csr.hpp>
#include <atl/graph/two_edge_connected_components.hpp>
#include <iostream>
#include <vector>

int main() {
	std::vector<atl::graph::arc<>> const arcs{{0, 1}, {0, 1}, {1, 2}};
	auto const graph = atl::graph::undirected_csr(3, arcs);
	auto const components = atl::graph::two_edge_connected_components(graph);
	std::cout << components.count() << '\n';
	std::vector<atl::graph::arc<>> result;
	atl::graph::bridges(graph, result);
	for (auto const &bridge : result) std::cout << bridge.from << ' ' << bridge.to << '\n';
}
