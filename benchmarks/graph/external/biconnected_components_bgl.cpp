/** @file
 * @brief Boost Graph blocks and cuts over compact undirected CSR (C++17).
 * Boost Graph is distributed under the Boost Software License 1.0.
 */
#include <algorithm>
#include <boost/graph/biconnected_components.hpp>
#include <boost/iterator/counting_iterator.hpp>
#include <boost/iterator/iterator_facade.hpp>
#include <boost/version.hpp>
#include <iterator>
#include <numeric>
#include "biconnected_components.hpp"

namespace bcc_bench::external {
	/** @brief Undirected incidence graph adapter; both arcs share an edge id. */
	struct bgl_graph {
		struct edge {
			vertex from, to, id;

			bool operator==(edge const &other) const { return id == other.id; }

			bool operator!=(edge const &other) const { return !(*this == other); }
		};

		struct entry {
			vertex to, id;
		};

		struct iterator : boost::iterator_facade<iterator, edge, boost::forward_traversal_tag, edge> {
			entry const *at = nullptr;
			vertex from = 0;
			iterator() = default;

			iterator(entry const *p, vertex u) : at(p), from(u) {}

			void increment() { ++at; }

			bool equal(iterator const &other) const { return at == other.at; }

			edge dereference() const { return {from, at->to, at->id}; }
		};

		std::vector<vertex> offsets;
		std::vector<entry> adjacency;
	};

	inline std::pair<bgl_graph::iterator, bgl_graph::iterator> out_edges(vertex u, bgl_graph const &g) {
		return {{g.adjacency.data() + g.offsets[u], u}, {g.adjacency.data() + g.offsets[u + 1], u}};
	}

	inline vertex source(bgl_graph::edge e, bgl_graph const &) { return e.from; }

	inline vertex target(bgl_graph::edge e, bgl_graph const &) { return e.to; }

	inline std::size_t num_vertices(bgl_graph const &g) { return g.offsets.size() - 1; }

	inline std::size_t out_degree(vertex u, bgl_graph const &g) { return g.offsets[u + 1] - g.offsets[u]; }

	inline auto vertices(bgl_graph const &g) {
		return std::make_pair(boost::counting_iterator<vertex>(0), boost::counting_iterator<vertex>(vertex(num_vertices(g))));
	}

	inline boost::typed_identity_property_map<vertex> get(boost::vertex_index_t, bgl_graph const &) { return {}; }

	struct edge_index_map {
		using key_type = bgl_graph::edge;
		using value_type = vertex;
		using reference = vertex;
		using category = boost::readable_property_map_tag;
	};

	inline vertex get(edge_index_map, bgl_graph::edge e) { return e.id; }
}

namespace boost {
	template<>
	struct graph_traits<bcc_bench::external::bgl_graph> {
		using vertex_descriptor = bcc_bench::external::vertex;
		using edge_descriptor = bcc_bench::external::bgl_graph::edge;
		using out_edge_iterator = bcc_bench::external::bgl_graph::iterator;
		using vertex_iterator = counting_iterator<vertex_descriptor>;
		using directed_category = undirected_tag;
		using edge_parallel_category = disallow_parallel_edge_tag;

		struct traversal_category : vertex_list_graph_tag, incidence_graph_tag {};

		using vertices_size_type = std::size_t;
		using edges_size_type = std::size_t;
		using degree_size_type = std::size_t;

		static vertex_descriptor null_vertex() { return bcc_bench::external::absent; }
	};

	template<>
	struct graph_traits<bcc_bench::external::bgl_graph const> : graph_traits<bcc_bench::external::bgl_graph> {};

	template<>
	struct property_map<bcc_bench::external::bgl_graph, vertex_index_t> {
		using type = typed_identity_property_map<bcc_bench::external::vertex>;
		using const_type = type;
	};
}

namespace bcc_bench::external {
	struct bgl_prepared final : prepared {
		bgl_graph graph;
		std::size_t edges = 0;

		bgl_prepared(std::size_t n, std::vector<arc> const &arcs) {
			// BGL skips all arcs to the DFS parent. Collapse parallel copies before
			// searching; their block is identical, and loops do not belong to blocks.
			edge_ids.assign(arcs.size(), absent);
			std::vector<vertex> order(arcs.size());
			std::iota(order.begin(), order.end(), vertex{0});
			auto endpoints = [&](vertex i) { return (std::minmax)(arcs[i].first, arcs[i].second); };
			std::sort(order.begin(), order.end(), [&](vertex a, vertex b) { return endpoints(a) < endpoints(b); });
			graph.offsets.assign(n + 1, 0);
			arc previous{absent, absent};
			for (auto i : order) {
				arc const e = endpoints(i);
				if (e.first == e.second) continue;
				if (e != previous) {
					++graph.offsets[e.first + 1];
					++graph.offsets[e.second + 1];
					++edges;
					previous = e;
				}
				edge_ids[i] = vertex(edges - 1);
			}
			std::partial_sum(graph.offsets.begin(), graph.offsets.end(), graph.offsets.begin());
			graph.adjacency.resize(2 * edges);
			auto cursor = graph.offsets;
			previous = {absent, absent};
			for (auto i : order) {
				arc const e = endpoints(i);
				if (e.first == e.second || e == previous) continue;
				graph.adjacency[cursor[e.first]++] = {e.second, edge_ids[i]};
				graph.adjacency[cursor[e.second]++] = {e.first, edge_ids[i]};
				previous = e;
			}
		}

		result run(method algorithm) const override {
			result answer;
			if (algorithm == method::blocks) {
				answer.blocks.assign(edges, absent);
				auto blocks = boost::make_iterator_property_map(answer.blocks.begin(), edge_index_map{});
				boost::biconnected_components(graph, blocks);
			} else {
				answer.cuts.assign(num_vertices(graph), 0);
				std::vector<vertex> cuts;
				boost::articulation_points(graph, std::back_inserter(cuts));
				for (auto v : cuts) answer.cuts[v] = 1;
			}
			return answer;
		}
	};

	std::unique_ptr<prepared> prepare_bgl(std::size_t n, std::vector<arc> const &arcs) { return std::make_unique<bgl_prepared>(n, arcs); }

	std::string bgl_version() { return std::to_string(BOOST_VERSION / 100000) + "." + std::to_string(BOOST_VERSION / 100 % 1000) + "." + std::to_string(BOOST_VERSION % 100); }
}
