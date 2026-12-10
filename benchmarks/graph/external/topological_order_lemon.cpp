/** @file
 * @brief LEMON StaticDigraph topologicalSort and checkedTopologicalSort, C++17.
 * LEMON is distributed under the Boost Software License 1.0.
 */
#include <lemon/config.h>
#include <lemon/connectivity.h>
#include <lemon/static_graph.h>
#include "topological_order.hpp"

namespace topological_bench::external {
	/** @brief Prepared vendor graph with per-call algorithm storage. */
	struct lemon_prepared final : prepared {
		lemon::StaticDigraph graph; ///< CSR retaining input row order.

		/** @brief Build the immutable graph outside timing. */
		lemon_prepared(std::size_t n, std::vector<arc> const &arcs) {
			graph.build(int(n), arcs.begin(), arcs.end());
		}

		/** @brief Allocate scratch storage and produce an order or failed DAG test. */
		result run(bool checked) const override {
			result answer;
			lemon::StaticDigraph::NodeMap<int> position(graph);
			if (checked)
				answer.is_dag = lemon::checkedTopologicalSort(graph, position);
			else
				lemon::topologicalSort(graph, position);
			if (answer.is_dag) {
				answer.order.resize(std::size_t(graph.nodeNum()));
				for (lemon::StaticDigraph::NodeIt v(graph); v != lemon::INVALID; ++v)
					answer.order[std::size_t(position[v])] = vertex(graph.id(v));
			}
			return answer;
		}
	};

	std::unique_ptr<prepared> prepare_lemon(std::size_t n, std::vector<arc> const &arcs) {
		return std::make_unique<lemon_prepared>(n, arcs);
	}

	std::string lemon_version() { return LEMON_VERSION; }
}
