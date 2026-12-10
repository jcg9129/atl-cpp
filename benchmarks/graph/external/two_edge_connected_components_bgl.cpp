/** @file
 * @brief Bridges derived from Boost biconnected edge blocks (C++17).
 * Boost Graph is distributed under the Boost Software License 1.0.
 */
#include <algorithm>
#include <boost/graph/adjacency_list.hpp>
#include <boost/graph/biconnected_components.hpp>
#include <boost/version.hpp>
#include <limits>
#include <numeric>
#include "two_edge_connected_components.hpp"

namespace tecc_bench::external {
	struct bgl_prepared final : prepared {
		using graph_type = boost::adjacency_list<boost::vecS, boost::vecS, boost::undirectedS, boost::no_property, boost::property<boost::edge_index_t, std::size_t>>;
		graph_type graph;
		std::vector<std::size_t> original_edge;
		std::vector<vertex> multiplicity;

		bgl_prepared(std::size_t n, std::vector<edge> const &edges) : graph(n), original_edge(edges.size(), (std::numeric_limits<std::size_t>::max)()) {
			// BGL skips by parent vertex: collapse parallel copies before its DFS,
			// then disqualify singleton blocks whose original multiplicity exceeds one.
			std::vector<std::size_t> order(edges.size());
			std::iota(order.begin(), order.end(), std::size_t{0});
			auto canonical = [&](std::size_t i) { return (std::minmax)(edges[i].first, edges[i].second); };
			std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return canonical(a) < canonical(b); });
			edge previous{};
			bool have_previous = false;
			for (auto i : order) {
				edge const e = canonical(i);
				if (e.first == e.second) continue;
				if (!have_previous || e != previous) {
					auto const id = multiplicity.size();
					boost::add_edge(e.first, e.second, id, graph);
					multiplicity.push_back(0);
					previous = e;
					have_previous = true;
				}
				original_edge[i] = multiplicity.size() - 1;
				++multiplicity.back();
			}
		}

		result run() const override {
			std::vector<std::size_t> blocks(multiplicity.size());
			auto const map = boost::make_iterator_property_map(blocks.begin(), boost::get(boost::edge_index, graph));
			auto const count = boost::biconnected_components(graph, map);
			std::vector<vertex> sizes(count, 0);
			for (auto b : blocks) ++sizes[b];
			result answer;
			answer.bridge.resize(original_edge.size(), 0);
			for (std::size_t i = 0; i < original_edge.size(); ++i) {
				auto const e = original_edge[i];
				if (e != (std::numeric_limits<std::size_t>::max)() && multiplicity[e] == 1 && sizes[blocks[e]] == 1) {
					answer.bridge[i] = 1;
					++answer.count;
				}
			}
			return answer;
		}
	};

	std::unique_ptr<prepared> prepare_bgl(std::size_t n, std::vector<edge> const &edges) {
		return std::make_unique<bgl_prepared>(n, edges);
	}

	std::string bgl_version() { return std::to_string(BOOST_VERSION / 100000) + "." + std::to_string(BOOST_VERSION / 100 % 1000) + "." + std::to_string(BOOST_VERSION % 100); }
}
