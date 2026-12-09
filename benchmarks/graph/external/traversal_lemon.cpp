/** @file
 * @brief LEMON StaticDigraph run(s) and step-API traversals, compiled as C++17.
 * LEMON is distributed under the Boost Software License 1.0.
 */
#include <lemon/bfs.h>
#include <lemon/config.h>
#include <lemon/dfs.h>
#include <lemon/static_graph.h>
#include "traversal.hpp"

namespace traversal_bench::external {
	using graph_type = lemon::StaticDigraph;

	/** @brief Distance writes report discoveries without adding another per-vertex map. */
	struct distance_map : graph_type::NodeMap<int> {
		result &answer;
		vertex target;
		std::vector<vertex> *order;

		distance_map(graph_type const &graph, result &r, vertex t, std::vector<vertex> *o)
			: graph_type::NodeMap<int>(graph), answer(r), target(t), order(o) {}

		void set(graph_type::Node node, int depth) {
			graph_type::NodeMap<int>::set(node, depth);
			answer.discover(vertex(graph_type::id(node)), vertex(depth), target, order);
		}
	};

	struct lemon_prepared final : prepared {
		graph_type graph;
		vertex source;

		lemon_prepared(std::size_t n, vertex s, std::vector<arc> const &arcs) : source(s) {
			graph.build(int(n), arcs.begin(), arcs.end());
		}

		result run(method algorithm, vertex target, std::vector<vertex> *order) const override {
			result answer;
			distance_map distances(graph, answer, target, order);
			auto s = graph.node(int(source));
			if (algorithm == method::bfs) {
				using bfs = lemon::Bfs<graph_type>::SetDistMap<distance_map>::Create;
				bfs search(graph);
				search.distMap(distances);
				if (target == no_target)
					search.run(s);
				else {
					search.init();
					search.addSource(s);
					// A step expands a whole row; discoveries after the target are not consumed.
					while (!search.emptyQueue() && !answer.target_reached) search.processNextNode();
				}
			} else {
				using dfs = lemon::Dfs<graph_type>::SetDistMap<distance_map>::Create;
				dfs search(graph);
				search.distMap(distances);
				if (target == no_target)
					search.run(s);
				else {
					search.init();
					search.addSource(s);
					while (!search.emptyQueue() && !answer.target_reached) search.processNextArc();
				}
			}
			return answer;
		}
	};

	std::unique_ptr<prepared> prepare_lemon(std::size_t n, vertex source, std::vector<arc> const &arcs) {
		return std::make_unique<lemon_prepared>(n, source, arcs);
	}

	std::string lemon_version() { return LEMON_VERSION; }
}
