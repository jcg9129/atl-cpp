/** @file
 * @brief LEMON native MST algorithms (Boost Software License 1.0), C++17.
 */
#include <lemon/config.h>
#include <lemon/kruskal.h>
#include <lemon/smart_graph.h>
#include "minimum_spanning_forest.hpp"

namespace mst_bench::external {
	struct lemon_prepared final : prepared {
		lemon::SmartGraph graph;
		lemon::SmartGraph::EdgeMap<std::uint64_t> weights;
		lemon::SmartGraph::EdgeMap<std::int64_t> original;

		lemon_prepared(std::size_t n, std::vector<edge> const &edges, bool) : weights(graph), original(graph) {
			graph.reserveNode(static_cast<int>(n));
			graph.reserveEdge(static_cast<int>(edges.size()));
			for (std::size_t v = 0; v < n; ++v) graph.addNode();
			for (auto const &e : edges) {
				auto id = graph.addEdge(graph.nodeFromId(static_cast<int>(e.from)), graph.nodeFromId(static_cast<int>(e.to)));
				weights[id] = static_cast<std::uint64_t>(e.weight) ^ (std::uint64_t(1) << 63);
				original[id] = e.weight;
			}
		}

		total run() const override {
			total answer;
			lemon::SmartGraph::EdgeMap<bool> selected(graph, false);
			// Unsigned mapped costs preserve order and make LEMON's unused sum defined.
			lemon::kruskal(graph, weights, selected);
			for (lemon::SmartGraph::EdgeIt e(graph); e != lemon::INVALID; ++e)
				if (selected[e]) answer += original[e];
			return answer;
		}
	};

	std::unique_ptr<prepared> prepare_lemon(std::size_t n, std::vector<edge> const &edges, bool prim) { return std::make_unique<lemon_prepared>(n, edges, prim); }

	std::string lemon_version() { return LEMON_VERSION; }
}
