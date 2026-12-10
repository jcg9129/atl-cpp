/** @file
 * @brief LEMON native bridge classes and cut edges on SmartGraph (C++17).
 * LEMON is distributed under the Boost Software License 1.0.
 */
#include <lemon/config.h>
#include <lemon/connectivity.h>
#include <lemon/smart_graph.h>
#include "two_edge_connected_components.hpp"

namespace tecc_bench::external {
	struct lemon_prepared final : prepared {
		lemon::SmartGraph graph;
		bool cut_edges;

		lemon_prepared(std::size_t n, std::vector<edge> const &edges, bool cuts) : cut_edges(cuts) {
			graph.reserveNode(static_cast<int>(n));
			graph.reserveEdge(static_cast<int>(edges.size()));
			for (std::size_t v = 0; v < n; ++v) graph.addNode();
			for (auto const &e : edges) graph.addEdge(graph.nodeFromId(static_cast<int>(e.first)), graph.nodeFromId(static_cast<int>(e.second)));
		}

		result run() const override {
			result answer;
			if (cut_edges) {
				lemon::SmartGraph::EdgeMap<bool> cuts(graph, false);
				answer.count = static_cast<std::size_t>(lemon::biEdgeConnectedCutEdges(graph, cuts));
				answer.bridge.resize(static_cast<std::size_t>(graph.edgeNum()));
				for (lemon::SmartGraph::EdgeIt e(graph); e != lemon::INVALID; ++e)
					answer.bridge[static_cast<std::size_t>(graph.id(e))] = static_cast<std::uint8_t>(cuts[e]);
			} else {
				lemon::SmartGraph::NodeMap<int> classes(graph);
				answer.count = static_cast<std::size_t>(lemon::biEdgeConnectedComponents(graph, classes));
				answer.component.resize(static_cast<std::size_t>(graph.nodeNum()));
				for (lemon::SmartGraph::NodeIt v(graph); v != lemon::INVALID; ++v)
					answer.component[static_cast<std::size_t>(graph.id(v))] = static_cast<vertex>(classes[v]);
			}
			return answer;
		}
	};

	std::unique_ptr<prepared> prepare_lemon(std::size_t n, std::vector<edge> const &edges, bool cut_edges) {
		return std::make_unique<lemon_prepared>(n, edges, cut_edges);
	}

	std::string lemon_version() { return LEMON_VERSION; }
}
