/** @file
 * @brief BGL CSR and no-color-map Dijkstra, with the standard throwing stop visitor.
 * Boost Graph is distributed under the Boost Software License 1.0.
 */
#include <boost/graph/compressed_sparse_row_graph.hpp>
#include <boost/graph/dijkstra_shortest_paths_no_color_map.hpp>
#include <boost/version.hpp>
#include <utility>
#include "dijkstra.hpp"

namespace dijkstra_bench::external {
	struct target_examined {};

	struct stop_visitor : boost::default_dijkstra_visitor {
		vertex target;

		explicit stop_visitor(vertex t) : target(t) {}

		template<typename Graph>
		void examine_vertex(vertex v, Graph const &) const {
			if (v == target) throw target_examined{};
		}
	};

	template<typename Dist>
	struct bgl_prepared final : prepared<Dist> {
		using graph_type = boost::compressed_sparse_row_graph<boost::directedS, boost::no_property, boost::property<boost::edge_weight_t, Dist>, boost::no_property, vertex, vertex>;
		graph_type graph;
		vertex source;

		bgl_prepared(std::size_t n, vertex s, std::vector<arc<Dist>> const &arcs) : source(s) {
			std::vector<std::pair<vertex, vertex>> endpoints;
			std::vector<Dist> weights;
			endpoints.reserve(arcs.size());
			weights.reserve(arcs.size());
			for (auto a : arcs) {
				endpoints.emplace_back(a.from, a.to);
				weights.push_back(a.weight);
			}
			graph = graph_type(boost::edges_are_sorted, endpoints.begin(), endpoints.end(), weights.begin(), vertex(n), vertex(arcs.size()));
		}

		struct search final : result<Dist> {
			std::vector<Dist> distances;
			std::vector<vertex> parents;

			search(bgl_prepared const &g, vertex target) : distances(boost::num_vertices(g.graph)), parents(distances.size()) {
				auto index = boost::get(boost::vertex_index, g.graph);
				try {
					boost::dijkstra_shortest_paths_no_color_map(g.graph, g.source,
																boost::distance_map(boost::make_iterator_property_map(distances.begin(), index))
																	.predecessor_map(boost::make_iterator_property_map(parents.begin(), index))
																	.visitor(stop_visitor(target)));
				} catch (target_examined const &) {
				}
			}

			Dist distance(vertex v) const override { return distances[v]; }
		};

		std::unique_ptr<result<Dist>> run(vertex target, heap) const override { return std::make_unique<search>(*this, target); }
	};

	template<typename Dist>
	std::unique_ptr<prepared<Dist>> prepare_bgl(std::size_t n, vertex source, std::vector<arc<Dist>> const &arcs) {
		return std::make_unique<bgl_prepared<Dist>>(n, source, arcs);
	}

	template std::unique_ptr<prepared<int>> prepare_bgl(std::size_t, vertex, std::vector<arc<int>> const &);
	template std::unique_ptr<prepared<std::int64_t>> prepare_bgl(std::size_t, vertex, std::vector<arc<std::int64_t>> const &);
	template std::unique_ptr<prepared<double>> prepare_bgl(std::size_t, vertex, std::vector<arc<double>> const &);

	std::string bgl_version() { return std::to_string(BOOST_VERSION / 100000) + "." + std::to_string(BOOST_VERSION / 100 % 1000) + "." + std::to_string(BOOST_VERSION % 100); }
}
