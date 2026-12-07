#include <atl/graph/csr.hpp>
#include <atl/graph/dijkstra.hpp>
#include <array>
#include <iostream>

int main() {
	using namespace atl::graph;
	std::array<arc<int>, 5> const arcs{{{0, 1, 8}, {0, 1, 2}, {1, 2, 3}, {0, 2, 9}, {2, 3, 1}}};
	csr const graph(4, arcs);
	auto search = dijkstra(graph, 0);
	for (auto [v, parent, distance] : search) {
		std::cout << v << " via " << parent << " at " << distance << '\n';
		if (v == 2) break;
	}
	std::cout << "path:";
	for (auto v : search.path_to(2)) std::cout << ' ' << v;
	std::cout << "\nweights:";
	for (auto const &e : search.edges_to(2)) std::cout << ' ' << e.weight;
	std::cout << "\nsettled(3): " << search.reachable(3) << '\n';
	search.finish();
	std::cout << "distance(3): " << search.distance(3) << '\n';
}
