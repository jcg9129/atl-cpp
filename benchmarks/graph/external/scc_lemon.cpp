/** @file
 * @brief LEMON stronglyConnectedComponents on StaticDigraph, Boost Software License 1.0.
 */
#include <lemon/config.h>
#include <lemon/connectivity.h>
#include <lemon/static_graph.h>
#include "scc.hpp"

namespace scc_bench::external {
	/** @brief Native immutable graph prepared outside the measured calls. */
	struct lemon_prepared final : prepared {
		/** @brief Adjacency storage shared by all runs. */
		lemon::StaticDigraph graph;

		/** @brief Construct the native graph from source-sorted arcs. */
		lemon_prepared(std::size_t n, std::vector<arc> const &arcs) {
			graph.build(int(n), arcs.begin(), arcs.end());
		}

		/** @brief Write native node-map results directly into the returned label array. */
		struct component_map {
			/** @brief Native node key required by the LEMON map concept. */
			using Key = lemon::StaticDigraph::Node;
			/** @brief Component label produced by LEMON. */
			using Value = int;
			/** @brief Owning result labels, indexed by native node id. */
			std::vector<vertex> &labels;

			/** @brief Store a component label without an intermediate native map. */
			void set(Key node, Value value) { labels[lemon::StaticDigraph::id(node)] = vertex(value); }
		};

		/** @copydoc prepared::run */
		result run() const override {
			result answer{std::vector<vertex>(std::size_t(graph.nodeNum())), 0};
			component_map map{answer.component};
			answer.count = std::size_t(lemon::stronglyConnectedComponents(graph, map));
			return answer;
		}
	};

	std::unique_ptr<prepared> prepare_lemon(std::size_t n, std::vector<arc> const &arcs) {
		return std::make_unique<lemon_prepared>(n, arcs);
	}

	std::string lemon_version() { return LEMON_VERSION; }
}
