#include <atl/graph/condensation.hpp>
#include <atl/graph/scc.hpp>
#include <iostream>
#include <vector>

int main() {
	using namespace atl::graph;
	csr const graph(3, std::vector<arc<>>{{0, 1}, {1, 0}, {0, 2}, {1, 2}, {2, 2}});
	auto const partition = scc(graph);
	auto const dag = condensation(graph, partition);
	auto const parallel = condensation(graph, partition, keep_parallel_arcs);
	std::cout << dag.vertex_count() << ' ' << dag.edge_count() << '\n';
	std::cout << parallel.edge_count() << '\n';
}
