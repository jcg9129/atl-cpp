#include <atl/graph/boruvka.hpp>
#include <array>
#include <cstdint>
#include <iostream>

int main() {
	namespace g = atl::graph;
	std::array<unsigned, 4> values{0, 1, 4, 5};
	// A reference complete-graph oracle. Replace the nested scan with a binary
	// trie for large inputs; the component-cut contract stays the same.
	auto oracle = [&](auto component, auto best, auto const &comp) {
		for (g::vertex_id u = 0; u < values.size(); ++u) {
			for (g::vertex_id v = u + 1; v < values.size(); ++v) {
				auto a = component[u], b = component[v];
				if (a == b) continue;
				auto weight = values[u] ^ values[v];
				for (auto c : {a, b}) {
					if (!best[c] || comp(weight, best[c]->e.weight)) best[c] = g::cut_edge<unsigned>{{u, v, weight}};
				}
			}
		}
	};
	auto forest = g::boruvka<unsigned, std::uint64_t>(g::vertex_id(values.size()), oracle);
	std::cout << forest.components << ' ' << forest.total << '\n';
	for (auto const &e : forest.edges) std::cout << e.from << ' ' << e.to << '\n';
}
