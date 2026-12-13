#include <atl/graph/min_cost_flow.hpp>
#include <atl/graph/min_cost_flow_capacity_scaling.hpp>
#include <atl/graph/min_cost_flow_cost_scaling.hpp>
#include <iostream>
#include <vector>

int main() {
	using namespace atl::graph;
	// A negative cycle can improve cost without changing terminal flow value.
	std::vector<flow_arc<int, long long>> const edges{
		{0, 1, 3, -2}, {1, 0, 2, 1}, {1, 2, 3, 4}, {3, 3, 2, -3}};
	auto const cost_scaled = min_cost_max_flow_by_cost_scaling(4, edges, 0, 2, 2);
	auto const capacity_scaled = min_cost_max_flow_by_capacity_scaling(4, edges, 0, 2, 2);
	std::cout << cost_scaled.value << ' ' << cost_scaled.cost << '\n';
	std::cout << capacity_scaled.value << ' ' << capacity_scaled.cost << '\n';
	std::cout << min_cost_flow_potentials(4, edges, capacity_scaled.edge_flow).size() << '\n';
}
