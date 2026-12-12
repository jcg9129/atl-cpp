/** @file
 * @brief Native LEMON flow solvers on a prepared StaticDigraph (Boost Software License 1.0).
 */
#include <lemon/config.h>
#include <lemon/preflow.h>
#include <lemon/static_graph.h>
#include <stdexcept>
#include <utility>
#include "max_flow.hpp"

namespace max_flow_bench::external {
	/** @brief Immutable native graph and capacity/cost maps. */
	struct lemon_prepared final : prepared {
		/** @brief Native graph preserves input order within each source, including parallel arcs. */
		lemon::StaticDigraph graph;
		/** @brief Upper capacities shared by all solves. */
		lemon::StaticDigraph::ArcMap<std::int64_t> capacity;
		/** @brief Native terminals. */
		lemon::StaticDigraph::Node source;
		/** @brief Native sink. */
		lemon::StaticDigraph::Node sink;

		/** @brief Add vertices and arcs once, outside measured calls. */
		lemon_prepared(std::size_t n, std::vector<arc> const &arcs, std::uint32_t s, std::uint32_t t, int)
			: capacity(graph) {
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
			}
		}

		/** @copydoc prepared::run */
		std::int64_t run() override {
			lemon::Preflow<lemon::StaticDigraph, lemon::StaticDigraph::ArcMap<std::int64_t>> solver(graph, capacity, source, sink);
			solver.run();
			return solver.flowValue();
		}
	};

	std::unique_ptr<prepared> prepare_lemon(std::size_t n, std::vector<arc> const &arcs, std::uint32_t s, std::uint32_t t, int method) {
		return std::make_unique<lemon_prepared>(n, arcs, s, t, method);
	}

	std::string lemon_version() { return LEMON_VERSION; }
}
