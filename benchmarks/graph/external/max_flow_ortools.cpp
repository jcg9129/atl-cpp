/** @file
 * @brief OR-Tools GenericMaxFlow on a prepared static graph (Apache License 2.0).
 */
#include <ortools/base/version.h>
#include <ortools/graph/generic_max_flow.h>
#include <ortools/graph/graph.h>
#include <stdexcept>
#include "max_flow.hpp"

namespace max_flow_bench::external {
	/** @brief Immutable native topology and capacities; fresh solver state per call. */
	struct ortools_prepared final : prepared {
		/** @brief Native static graph with implicit reverse arcs and 32-bit indices. */
		using graph_type = util::ReverseArcStaticGraph<>;
		/** @brief Prepared topology. */
		graph_type graph;
		/** @brief Capacities permuted to native arc order. */
		std::vector<std::int64_t> capacity;
		/** @brief Dense source index. */
		int source;
		/** @brief Dense sink index. */
		int sink;

		/** @brief Build the native graph and map capacities outside timing. */
		ortools_prepared(std::size_t n, std::vector<arc> const &arcs, std::uint32_t s, std::uint32_t t)
			: graph(static_cast<int>(n), static_cast<int>(arcs.size())), capacity(arcs.size()),
			  source(static_cast<int>(s)), sink(static_cast<int>(t)) {
			graph.AddNode(static_cast<int>(n - 1));
			for (auto const &a : arcs) graph.AddArc(static_cast<int>(a.from), static_cast<int>(a.to));
			std::vector<int> permutation;
			graph.Build(&permutation);
			for (std::size_t i = 0; i < arcs.size(); ++i)
				capacity[permutation.empty() ? i : static_cast<std::size_t>(permutation[i])] = arcs[i].capacity;
		}

		/** @copydoc prepared::run */
		std::int64_t run() override {
			operations_research::GenericMaxFlow<graph_type, std::int64_t, std::int64_t> solver(&graph, source, sink);
			for (int e = 0; e < graph.num_arcs(); ++e) solver.SetArcCapacity(e, capacity[static_cast<std::size_t>(e)]);
			if (!solver.Solve() || solver.status() != decltype(solver)::OPTIMAL) throw std::runtime_error("OR-Tools max flow failed");
			return solver.GetOptimalFlow();
		}
	};

	std::unique_ptr<prepared> prepare_ortools(std::size_t n, std::vector<arc> const &arcs, std::uint32_t s, std::uint32_t t) {
		return std::make_unique<ortools_prepared>(n, arcs, s, t);
	}

	std::string ortools_version() { return operations_research::OrToolsVersionString(); }
}
