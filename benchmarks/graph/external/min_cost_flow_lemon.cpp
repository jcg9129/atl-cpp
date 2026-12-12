/** @file
 * @brief Native LEMON flow solvers on a prepared StaticDigraph (Boost Software License 1.0).
 */
// LEMON 1.3.1 capacity_scaling.h requires RangeMap to be declared first.
#include <lemon/maps.h>

#include <lemon/capacity_scaling.h>
#include <lemon/config.h>
#include <lemon/cost_scaling.h>
#include <lemon/network_simplex.h>
#include <lemon/static_graph.h>
#include <stdexcept>
#include <utility>
#include "min_cost_flow.hpp"

namespace min_cost_flow_bench::external {
	/** @brief Immutable native graph and capacity/cost maps. */
	struct lemon_prepared final : prepared {
		/** @brief Native graph preserves input order within each source, including parallel arcs. */
		lemon::StaticDigraph graph;
		/** @brief Upper capacities shared by all solves. */
		lemon::StaticDigraph::ArcMap<std::int64_t> capacity;
		/** @brief Input unit costs. */
		lemon::StaticDigraph::ArcMap<std::int64_t> costs;
		/** @brief Requested net source flow, independently measured by atl. */
		std::int64_t value;
		/** @brief NetworkSimplex (0), CostScaling (1), or CapacityScaling (2). */
		int method;
		/** @brief Native terminals. */
		lemon::StaticDigraph::Node source;
		/** @brief Native sink. */
		lemon::StaticDigraph::Node sink;

		/** @brief Add vertices and arcs once, outside measured calls. */
		lemon_prepared(std::size_t n, std::vector<arc> const &arcs, std::uint32_t s, std::uint32_t t, std::int64_t target, int algorithm)
			: capacity(graph), costs(graph), value(target), method(algorithm) {
			// Stable source grouping, matching the library's per-vertex arc order.
			std::vector<std::uint32_t> cursor(n + 1, 0);
			for (auto const &a : arcs) ++cursor[a.from + 1];
			for (std::size_t i = 1; i <= n; ++i) cursor[i] += cursor[i - 1];
			std::vector<std::pair<int, int>> endpoints(arcs.size());
			std::vector<std::uint32_t> order(arcs.size());
			for (std::size_t i = 0; i < arcs.size(); ++i) {
				auto const &a = arcs[i];
				auto at = cursor[a.from]++;
				endpoints[at] = {static_cast<int>(a.from), static_cast<int>(a.to)};
				order[at] = static_cast<std::uint32_t>(i);
			}
			graph.build(static_cast<int>(n), endpoints.begin(), endpoints.end());
			source = graph.nodeFromId(static_cast<int>(s));
			sink = graph.nodeFromId(static_cast<int>(t));
			for (std::size_t i = 0; i < arcs.size(); ++i) {
				auto e = graph.arcFromId(static_cast<int>(i));
				capacity[e] = arcs[order[i]].capacity;
				costs[e] = arcs[order[i]].cost;
			}
		}

		/** @brief Allocate fresh algorithm state and verify feasibility before returning its objective. */
		template<typename Solver>
		result solve() {
			Solver solver(graph);
			solver.upperMap(capacity).costMap(costs).stSupply(source, sink, value);
			if (solver.run() != Solver::OPTIMAL) throw std::runtime_error("LEMON min-cost flow failed");
			std::int64_t flow = 0;
			for (lemon::StaticDigraph::OutArcIt e(graph, source); e != lemon::INVALID; ++e) flow += solver.flow(e);
			for (lemon::StaticDigraph::InArcIt e(graph, source); e != lemon::INVALID; ++e) flow -= solver.flow(e);
			return {flow, solver.template totalCost<std::int64_t>()};
		}

		/** @copydoc prepared::run */
		result run() override {
			if (method == 0) return solve<lemon::NetworkSimplex<lemon::StaticDigraph, std::int64_t, std::int64_t>>();
			if (method == 1) return solve<lemon::CostScaling<lemon::StaticDigraph, std::int64_t, std::int64_t>>();
			return solve<lemon::CapacityScaling<lemon::StaticDigraph, std::int64_t, std::int64_t>>();
		}
	};

	std::unique_ptr<prepared> prepare_lemon(std::size_t n, std::vector<arc> const &arcs, std::uint32_t s, std::uint32_t t, std::int64_t value, int method) {
		return std::make_unique<lemon_prepared>(n, arcs, s, t, value, method);
	}

	std::string lemon_version() { return LEMON_VERSION; }
}
