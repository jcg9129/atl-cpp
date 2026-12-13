#include <atl/graph/min_cost_flow_cost_scaling.hpp>
#include <array>
#include <concepts>

// Instantiate the public surface before the other solvers arrive.
inline auto cost_scaling_before_extensions() {
	std::array<atl::graph::flow_arc<int, int>, 2> const edges{{{0, 1, 3, -2}, {1, 0, 2, 1}}};
	return atl::graph::min_cost_max_flow_by_cost_scaling(2, edges, 0, 1, 1);
}

static_assert(std::same_as<decltype(cost_scaling_before_extensions()), atl::graph::min_cost_flow_result<int, int>>);

#include <atl/graph/min_cost_flow.hpp>
#include <atl/graph/min_cost_flow_capacity_scaling.hpp>
#include <catch2/catch.hpp>

TEST_CASE("min cost flow headers compose after early cost scaling instantiation", "[graph][header_layers]") {
	std::array<atl::graph::flow_arc<int, int>, 2> const edges{{{0, 1, 3, -2}, {1, 0, 2, 1}}};
	auto const early = cost_scaling_before_extensions();
	auto const capacity = atl::graph::min_cost_max_flow_by_capacity_scaling(2, edges, 0, 1, 1);
	auto const simplex = atl::graph::min_cost_max_flow(2, edges, 0, 1, 1);
	REQUIRE(early.cost == simplex.cost);
	REQUIRE(capacity.cost == simplex.cost);
	REQUIRE(atl::graph::min_cost_flow_potentials(2, edges, early.edge_flow).size() == 2);
}
