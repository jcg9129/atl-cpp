/** @file
 * @brief Native OR-Tools SimpleMinCostFlow (Apache License 2.0).
 */
#include <ortools/base/version.h>
#include <ortools/graph/min_cost_flow.h>
#include <stdexcept>
#include "min_cost_flow.hpp"

namespace min_cost_flow_bench::external {
	/** @brief Prepared native arc arrays; Solve allocates fresh internal solver storage. */
	struct ortools_prepared final : prepared {
		/** @brief Native solver with 64-bit capacities and costs. */
		operations_research::SimpleMinCostFlow solver;
		/** @brief Dense terminal indices. */
		int source;
		/** @brief Native sink. */
		int sink;

		/** @brief Prepare native input in the original arc order. */
		ortools_prepared(std::size_t n, std::vector<arc> const &arcs, std::uint32_t s, std::uint32_t t, std::int64_t value)
			: solver(static_cast<int>(n), static_cast<int>(arcs.size())), source(static_cast<int>(s)), sink(static_cast<int>(t)) {
			for (auto const &a : arcs) solver.AddArcWithCapacityAndUnitCost(static_cast<int>(a.from), static_cast<int>(a.to), a.capacity, a.cost);
			// The constructor reserves capacity; this also materializes isolated trailing nodes.
			solver.SetNodeSupply(static_cast<int>(n - 1), 0);
			solver.SetNodeSupply(source, value);
			solver.SetNodeSupply(sink, -value);
		}

		/** @copydoc prepared::run */
		result run() override {
			if (solver.Solve() != operations_research::SimpleMinCostFlow::OPTIMAL)
				throw std::runtime_error("OR-Tools min-cost flow failed");
			std::int64_t flow = 0;
			for (int e = 0; e < solver.NumArcs(); ++e) {
				if (solver.Tail(e) == source) flow += solver.Flow(e);
				if (solver.Head(e) == source) flow -= solver.Flow(e);
			}
			return {flow, solver.OptimalCost()};
		}
	};

	std::unique_ptr<prepared> prepare_ortools(std::size_t n, std::vector<arc> const &arcs, std::uint32_t s, std::uint32_t t, std::int64_t value) {
		return std::make_unique<ortools_prepared>(n, arcs, s, t, value);
	}

	std::string ortools_version() { return operations_research::OrToolsVersionString(); }
}
