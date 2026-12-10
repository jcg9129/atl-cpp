#include <atl/graph/csr.hpp>
#include <atl/graph/topological_order.hpp>
#include <algorithm>
#include <cstddef>
#include <functional>
#include <iostream>
#include <vector>

int main() {
	using namespace atl::graph;
	csr const graph(3, std::vector<arc<>>{{2, 0}});
	auto const lexicographic = lexicographic_topological_order(graph, std::less<>{});
	auto positions = lexicographic_topological_order(reversed_csr(graph), std::greater<>{});
	if (!lexicographic || !positions) return 1;
	std::ranges::reverse(positions.order);
	for (auto const &order : {lexicographic.order, positions.order}) {
		for (std::size_t i = 0; i < order.size(); ++i) {
			if (i != 0) std::cout << ' ';
			std::cout << order[i] + 1;
		}
		std::cout << '\n';
	}
}
