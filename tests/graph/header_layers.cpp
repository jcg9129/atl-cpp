#include <atl/graph/bipartite_matching.hpp>
#include <array>

// Instantiate chain cover before any other flow header is included directly.
inline auto chain_cover_before_flow_extensions() {
	std::array<atl::graph::arc<>, 4> const edges{{{0, 2}, {1, 2}, {2, 3}, {2, 4}}};
	return atl::graph::minimum_chain_cover(5, edges);
}

#include <atl/graph/min_cost_flow_cost_scaling.hpp>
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

TEST_CASE("chain cover headers compose before flow extensions", "[graph][header_layers]") {
	auto const cover = chain_cover_before_flow_extensions();
	REQUIRE(cover.count == 2);
	REQUIRE(cover.chains().size() == 2);
}
