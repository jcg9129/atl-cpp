/** @file
 * @brief Native Boost Graph flow solvers (Boost Software License 1.0).
 */
#include <boost/graph/boykov_kolmogorov_max_flow.hpp>
#include <boost/graph/compressed_sparse_row_graph.hpp>
#include <boost/graph/push_relabel_max_flow.hpp>
#include <boost/iterator/counting_iterator.hpp>
#include <boost/iterator/transform_iterator.hpp>
#include <boost/version.hpp>
#include "max_flow.hpp"

namespace max_flow_bench::external {
	/** @brief Mutable residual graph; each algorithm resets it on entry. */
	struct bgl_prepared final : prepared {
		/** @brief Compact 32-bit native edge descriptor. */
		using edge = boost::graph_traits<boost::compressed_sparse_row_graph<boost::directedS,
																			boost::no_property, boost::no_property, boost::no_property, std::uint32_t, std::uint32_t>>::edge_descriptor;
		/** @brief Native capacity, residual and reverse-edge maps. */
		using properties = boost::property<boost::edge_capacity_t, std::int64_t,
										   boost::property<boost::edge_residual_capacity_t, std::int64_t,
														   boost::property<boost::edge_reverse_t, edge>>>;
		/** @brief Stable source-grouped CSR avoids per-edge heap nodes on the largest families. */
		using graph_type = boost::compressed_sparse_row_graph<boost::directedS, boost::no_property, properties,
															  boost::no_property, std::uint32_t, std::uint32_t>;
		/** @brief Prepared topology and mutable residual properties. */
		graph_type graph;
		/** @brief Dense terminal indices. */
		std::uint32_t source;
		/** @brief Native sink. */
		std::uint32_t sink;
		/** @brief Select the first (0) or second (1) native algorithm. */
		int method;

		/** @brief Stable native graph construction, preserving input order within each vertex. */
		static graph_type build(std::size_t n, std::vector<arc> const &arcs) {
			auto endpoints = [&](std::size_t i) {
				auto const &a = arcs[i / 2];
				return i % 2 == 0 ? std::make_pair(a.from, a.to) : std::make_pair(a.to, a.from);
			};
			auto property = [&](std::size_t i) {
				properties p;
				boost::get_property_value(p, boost::edge_capacity) = i % 2 == 0 ? arcs[i / 2].capacity : 0;
				return p;
			};
			auto first = boost::counting_iterator<std::size_t>(0);
			graph_type net(boost::edges_are_unsorted_multi_pass,
						   boost::make_transform_iterator(first, endpoints),
						   boost::make_transform_iterator(first + 2 * arcs.size(), endpoints),
						   boost::make_transform_iterator(first, property), static_cast<std::uint32_t>(n));
			auto reverse = boost::get(boost::edge_reverse, net);
			std::vector<std::uint32_t> cursor(n, 0);
			// CSR stably groups the forward/reverse input stream by source.
			// Replaying that stream identifies mates without sorting or merging arcs.
			for (auto const &a : arcs) {
				auto e = *(boost::out_edges(a.from, net).first + cursor[a.from]++);
				auto r = *(boost::out_edges(a.to, net).first + cursor[a.to]++);
				reverse[e] = r;
				reverse[r] = e;
			}
			return net;
		}

		/** @brief Prepare native forward/reverse pairs outside timing. */
		bgl_prepared(std::size_t n, std::vector<arc> const &arcs, std::uint32_t s, std::uint32_t t, int algorithm)
			: graph(build(n, arcs)), source(s), sink(t), method(algorithm) {}

		/** @copydoc prepared::run */
		std::int64_t run() override {
			if (method == 0) return boost::push_relabel_max_flow(graph, source, sink);
			// The named-parameter overload requires vertex maps not stored in our graph.
			std::vector<graph_type::edge_descriptor> predecessor(boost::num_vertices(graph));
			std::vector<boost::default_color_type> color(boost::num_vertices(graph));
			std::vector<std::size_t> distance(boost::num_vertices(graph));
			auto index = boost::get(boost::vertex_index, graph);
			return boost::boykov_kolmogorov_max_flow(graph,
													 boost::get(boost::edge_capacity, graph), boost::get(boost::edge_residual_capacity, graph),
													 boost::get(boost::edge_reverse, graph), boost::make_iterator_property_map(predecessor.begin(), index),
													 boost::make_iterator_property_map(color.begin(), index), boost::make_iterator_property_map(distance.begin(), index),
													 index, source, sink);
		}
	};

	std::unique_ptr<prepared> prepare_bgl(std::size_t n, std::vector<arc> const &arcs, std::uint32_t s, std::uint32_t t, int method) {
		return std::make_unique<bgl_prepared>(n, arcs, s, t, method);
	}

	std::string bgl_version() { return std::to_string(BOOST_VERSION / 100000) + "." + std::to_string(BOOST_VERSION / 100 % 1000) + "." + std::to_string(BOOST_VERSION % 100); }
}
