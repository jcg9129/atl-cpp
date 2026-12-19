#include <atl/graph/kruskal_reconstruction_forest.hpp>
#include <atl/graph/lca.hpp>
#include <iostream>
#include <vector>

int main() {
	namespace g = atl::graph;
	constexpr g::vertex_id n = 4;
	std::vector<g::arc<int>> edges{{0, 1, -2}, {1, 2, 3}, {0, 2, 7}};
	auto forest = g::kruskal_reconstruction_forest(n, edges);
	std::vector<g::vertex_id> parent(n + forest.merges.size(), g::none);
	for (std::size_t i = 0; i < forest.merges.size(); ++i) {
		auto const &merge = forest.merges[i];
		parent[merge.left] = parent[merge.right] = g::vertex_id(n + i);
	}
	g::lca index(parent); // Its own size bound also applies; see the LCA guide.
	auto answer = [&](g::vertex_id u, g::vertex_id v) {
		auto node = index(u, v);
		if (node == g::none)
			std::cout << "disconnected\n";
		else if (node < n)
			std::cout << "same vertex\n";
		else
			std::cout << forest.merges[node - n].weight << '\n';
	};
	answer(0, 2);
	answer(0, 3);
	answer(1, 1);
}
