#include <atl/graph/csr.hpp>
#include <atl/graph/max_flow.hpp>
#include <cstddef>
#include <iostream>
#include <vector>

int main() {
	namespace g = atl::graph;
	std::size_t const n = 4;
	g::vertex_id const source = 0, sink = 3;
	std::vector<g::flow_arc<int>> const edges{{0, 1, 3}, {0, 2, 2}, {1, 2, 1}, {1, 3, 2}, {2, 3, 3}};
	auto const result = g::max_flow<long long>(n, edges, source, sink);

	// Store an incidence at each endpoint, with the original edge id as its weight.
	std::vector<g::arc<std::size_t>> incidences;
	for (std::size_t id = 0; id < edges.size(); ++id) {
		auto const &e = edges[id];
		incidences.push_back({e.from, e.to, id});
		incidences.push_back({e.to, e.from, id});
	}
	g::csr const incidence(n, incidences);
	std::vector<atl::uint8> reached(n, 0);
	std::vector<g::vertex_id> queue{source};
	reached[source] = 1;
	for (std::size_t at = 0; at < queue.size(); ++at) {
		auto const v = queue[at];
		for (auto const &a : incidence.out_edges(v)) {
			if (!reached[a.to] && g::residual_capacity<long long>(edges[a.weight], result.edge_flow[a.weight], v) > 0) {
				reached[a.to] = 1;
				queue.push_back(a.to);
			}
		}
	}

	// Check the computed source set is a minimum cut for this maximum flow.
	if (!reached[source] || reached[sink]) return 1;
	long long cut_capacity = 0;
	for (std::size_t id = 0; id < edges.size(); ++id) {
		auto const &e = edges[id];
		if (reached[e.from] && !reached[e.to]) {
			if (g::residual_capacity<long long>(e, result.edge_flow[id], e.from) != 0) return 1;
			cut_capacity += e.capacity;
		}
		if (reached[e.to] && !reached[e.from]
			&& g::residual_capacity<long long>(e, result.edge_flow[id], e.to) != 0) return 1;
	}
	if (cut_capacity != result.value) return 1;
	std::cout << "residual source set:";
	for (std::size_t v = 0; v < n; ++v)
		if (reached[v]) std::cout << ' ' << v;
	std::cout << '\n';
}
