#include <atl/ds/indexed_d_ary_heap.hpp>
#include <atl/graph/dijkstra.hpp>
#include <cstdint>
#include <iostream>
#include <vector>

int main() {
	std::vector<std::vector<atl::graph::edge<int>>> graph{{{1, 7}, {2, 20}}, {{2, 2}}, {}};
	atl::indexed_d_ary_heap<std::int64_t> heap;
	auto search = atl::graph::dijkstra(graph, 0, heap);
	search.finish();
	std::cout << search.distance(2) << '\n';
}
