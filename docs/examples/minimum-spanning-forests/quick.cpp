#include <atl/graph/dense_prim.hpp>
#include <atl/graph/kruskal.hpp>
#include <cstdint>
#include <iostream>
#include <optional>
#include <vector>

int main() {
	namespace g = atl::graph;
	std::vector<g::arc<int>> edges{{0, 1, -2}, {1, 2, 3}, {0, 2, 7}};
	auto forest = g::kruskal<std::int64_t>(4, edges);
	std::cout << forest.components << ' ' << forest.total << '\n';
	for (auto id : forest.edge_ids) std::cout << id << ' ';
	std::cout << '\n';
	std::vector<g::vertex_id> selected;
	selected.reserve(3);
	auto info = g::kruskal<std::int64_t>(4, edges, selected);
	std::cout << info.components << ' ' << info.total << '\n';
	auto dense = g::dense_prim<std::int64_t>(4, [](g::vertex_id u, g::vertex_id v) -> std::optional<int> {
		if (v == 3) return std::nullopt;
		return int(u + v);
	});
	std::cout << dense.components << ' ' << dense.total << '\n';
	for (auto p : dense.parent) {
		if (p == g::none)
			std::cout << "root ";
		else
			std::cout << p << ' ';
	}
	std::cout << '\n';
}
