/** @file
 * @brief Boost Graph native MST algorithms (Boost Software License 1.0).
 */
#include <boost/graph/adjacency_list.hpp>
#include <boost/graph/kruskal_min_spanning_tree.hpp>
#include <boost/graph/prim_minimum_spanning_tree.hpp>
#include <boost/version.hpp>
#include <iterator>
#include <limits>
#include <utility>
#include "minimum_spanning_forest.hpp"

namespace mst_bench::external {
	struct bgl_prepared final : prepared {
		// A virtual root joins components with edges strictly above every real key.
		using key = std::pair<bool, std::uint64_t>;
		using properties = boost::property<boost::edge_weight_t, key, boost::property<boost::edge_index_t, std::int64_t>>;
		using graph_type = boost::adjacency_list<boost::vecS, boost::vecS, boost::undirectedS, boost::no_property, properties>;
		graph_type graph;
		bool prim;

		bgl_prepared(std::size_t n, std::vector<edge> const &edges, bool p) : graph(n + std::size_t(p)), prim(p) {
			for (auto const &e : edges) {
				if (e.from == e.to) continue; // BGL Prim does not support self loops.
				auto id = boost::add_edge(e.from, e.to, graph).first;
				boost::put(boost::edge_weight, graph, id, key{false, static_cast<std::uint64_t>(e.weight) ^ (std::uint64_t(1) << 63)});
				boost::put(boost::edge_index, graph, id, e.weight);
			}
			if (prim)
				for (std::size_t v = 0; v < n; ++v) {
					auto id = boost::add_edge(n, v, graph).first;
					boost::put(boost::edge_weight, graph, id, key{true, 0});
				}
		}

		total run() const override {
			total answer;
			if (!prim) {
				std::vector<graph_type::edge_descriptor> selected;
				boost::kruskal_minimum_spanning_tree(graph, std::back_inserter(selected));
				for (auto e : selected) answer += boost::get(boost::edge_index, graph, e);
			} else {
				auto n = boost::num_vertices(graph);
				std::vector<graph_type::vertex_descriptor> parent(n);
				std::vector<key> distance(n);
				auto index = boost::get(boost::vertex_index, graph);
				boost::prim_minimum_spanning_tree(graph, parent.data(), boost::root_vertex(n - 1).distance_map(boost::make_iterator_property_map(distance.begin(), index)).distance_inf(key{true, (std::numeric_limits<std::uint64_t>::max)()}).distance_zero(key{false, 0}));
				for (std::size_t v = 0; v + 1 < n; ++v)
					if (parent[v] != v && !distance[v].first) {
						// Recover the exact selected weight from its order-preserving key.
						auto bits = distance[v].second ^ (std::uint64_t(1) << 63);
						auto w = bits <= static_cast<std::uint64_t>((std::numeric_limits<std::int64_t>::max)())
								   ? static_cast<std::int64_t>(bits)
								   : -1 - static_cast<std::int64_t>(~bits);
						answer += w;
					}
			}
			return answer;
		}
	};

	std::unique_ptr<prepared> prepare_bgl(std::size_t n, std::vector<edge> const &edges, bool prim) { return std::make_unique<bgl_prepared>(n, edges, prim); }

	std::string bgl_version() { return std::to_string(BOOST_VERSION / 100000) + "." + std::to_string(BOOST_VERSION / 100 % 1000) + "." + std::to_string(BOOST_VERSION % 100); }
}
