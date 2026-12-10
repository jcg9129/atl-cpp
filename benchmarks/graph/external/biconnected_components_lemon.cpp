/** @file
 * @brief LEMON blocks and cut nodes on SmartGraph (C++17).
 * LEMON is distributed under the Boost Software License 1.0.
 */
#include <lemon/config.h>
#include <lemon/connectivity.h>
#include <lemon/smart_graph.h>
#include "biconnected_components.hpp"

namespace bcc_bench::external {
	struct lemon_prepared final : prepared {
		lemon::SmartGraph graph;

		lemon_prepared(std::size_t n, std::vector<arc> const &arcs) {
			graph.reserveNode(int(n));
			graph.reserveEdge(int(arcs.size()));
			for (std::size_t v = 0; v < n; ++v) graph.addNode();
			edge_ids.reserve(arcs.size());
			for (auto const &e : arcs) {
				if (e.first == e.second)
					edge_ids.push_back(absent);
				else
					edge_ids.push_back(vertex(graph.id(graph.addEdge(graph.nodeFromId(int(e.first)), graph.nodeFromId(int(e.second))))));
			}
		}

		result run(method algorithm) const override {
			result answer;
			if (algorithm == method::blocks) {
				lemon::SmartGraph::EdgeMap<int> blocks(graph);
				lemon::biNodeConnectedComponents(graph, blocks);
				answer.blocks.resize(std::size_t(graph.edgeNum()));
				for (lemon::SmartGraph::EdgeIt e(graph); e != lemon::INVALID; ++e) answer.blocks[std::size_t(graph.id(e))] = vertex(blocks[e]);
			} else {
				lemon::SmartGraph::NodeMap<bool> cuts(graph, false);
				lemon::biNodeConnectedCutNodes(graph, cuts);
				answer.cuts.resize(std::size_t(graph.nodeNum()));
				for (lemon::SmartGraph::NodeIt v(graph); v != lemon::INVALID; ++v) answer.cuts[std::size_t(graph.id(v))] = std::uint8_t(cuts[v]);
			}
			return answer;
		}
	};

	std::unique_ptr<prepared> prepare_lemon(std::size_t n, std::vector<arc> const &arcs) { return std::make_unique<lemon_prepared>(n, arcs); }

	std::string lemon_version() { return LEMON_VERSION; }
}
