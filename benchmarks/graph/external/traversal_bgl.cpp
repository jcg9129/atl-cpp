/** @file
 * @brief BGL CSR searches with vector color maps and throwing stop visitors.
 * Boost Graph is distributed under the Boost Software License 1.0.
 */
#include <boost/graph/breadth_first_search.hpp>
#include <boost/graph/compressed_sparse_row_graph.hpp>
#include <boost/graph/depth_first_search.hpp>
#include <boost/version.hpp>
#include "traversal.hpp"

namespace traversal_bench::external {
	struct target_discovered {};

	template<typename Base>
	struct visitor : Base {
		result &answer;
		vertex target;
		std::vector<vertex> *order;
		std::vector<vertex> *depths;

		visitor(result &r, vertex t, std::vector<vertex> *o, std::vector<vertex> *d = nullptr)
			: answer(r), target(t), order(o), depths(d) {}

		template<typename Graph>
		void tree_edge(typename Graph::edge_descriptor e, Graph const &graph) const {
			if (depths) (*depths)[boost::target(e, graph)] = (*depths)[boost::source(e, graph)] + 1;
		}

		template<typename Graph>
		void discover_vertex(vertex v, Graph const &) const {
			answer.discover(v, depths ? (*depths)[v] : 0, target, order);
			if (answer.target_reached) throw target_discovered{};
		}
	};

	struct bgl_prepared final : prepared {
		using graph_type = boost::compressed_sparse_row_graph<boost::directedS, boost::no_property, boost::no_property, boost::no_property, vertex, vertex>;
		graph_type graph;
		vertex source;

		bgl_prepared(std::size_t n, vertex s, std::vector<arc> const &arcs)
			: graph(boost::edges_are_sorted, arcs.begin(), arcs.end(), vertex(n), vertex(arcs.size())), source(s) {}

		result run(method algorithm, vertex target, std::vector<vertex> *order) const override {
			result answer;
			std::vector<boost::default_color_type> colors(boost::num_vertices(graph), boost::white_color);
			auto color_map = boost::make_iterator_property_map(colors.begin(), boost::get(boost::vertex_index, graph));
			try {
				if (algorithm == method::bfs) {
					// Depths are not native to BGL BFS; track them only in the untimed check, like atl's rows.
					std::vector<vertex> depths(order ? colors.size() : 0, 0);
					boost::breadth_first_search(graph, source, boost::color_map(color_map).visitor(visitor<boost::default_bfs_visitor>(answer, target, order, order ? &depths : nullptr)));
				} else
					boost::depth_first_visit(graph, source, visitor<boost::default_dfs_visitor>(answer, target, order), color_map);
			} catch (target_discovered const &) {
			}
			return answer;
		}
	};

	std::unique_ptr<prepared> prepare_bgl(std::size_t n, vertex source, std::vector<arc> const &arcs) {
		return std::make_unique<bgl_prepared>(n, source, arcs);
	}

	std::string bgl_version() { return std::to_string(BOOST_VERSION / 100000) + "." + std::to_string(BOOST_VERSION / 100 % 1000) + "." + std::to_string(BOOST_VERSION % 100); }
}
