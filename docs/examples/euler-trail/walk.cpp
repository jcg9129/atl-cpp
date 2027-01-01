#include <atl/graph/euler_trail.hpp>
#include <array>
#include <iostream>

int main() {
	using namespace atl::graph;
	std::array<arc<>, 3> const edges{{{1, 0}, {1, 2}, {2, 0}}};
	auto const trail = euler_trail_undirected(3, edges);
	if (!trail.is_feasible) return 1;
	auto at = trail.start;
	std::cout << at;
	for (auto id : trail.edge_ids) {
		auto const &edge = edges[id];
		at = edge.from == at ? edge.to : edge.from;
		std::cout << " --" << id << "--> " << at;
	}
	std::cout << '\n';
}
