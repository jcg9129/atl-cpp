/** @file
 * @brief Boost Graph CSR topological_sort, with its iterative DFS implementation.
 * Boost Graph is distributed under the Boost Software License 1.0.
 */
#include <algorithm>
#include <boost/graph/compressed_sparse_row_graph.hpp>
#include <boost/graph/topological_sort.hpp>
#include <boost/version.hpp>
#include <iterator>
#include "topological_order.hpp"

namespace topological_bench::external {
	/** @brief Prepared vendor graph with per-call algorithm storage. */
	struct bgl_prepared final : prepared {
		using graph_type = boost::compressed_sparse_row_graph<boost::directedS, boost::no_property, boost::no_property, boost::no_property, vertex, vertex>;
		graph_type graph; ///< CSR retaining input row order.

		/** @brief Build the immutable graph outside timing. */
		bgl_prepared(std::size_t n, std::vector<arc> const &arcs)
			: graph(boost::edges_are_sorted, arcs.begin(), arcs.end(), vertex(n), vertex(arcs.size())) {}

		/** @brief Allocate scratch storage and produce an order or failed DAG test. */
		result run(bool) const override {
			result answer;
			answer.order.resize(boost::num_vertices(graph));
			std::vector<boost::default_color_type> colors(boost::num_vertices(graph));
			auto map = boost::make_iterator_property_map(colors.begin(), boost::get(boost::vertex_index, graph));
			try {
				boost::topological_sort(graph, answer.order.rbegin(), boost::color_map(map));
			} catch (boost::not_a_dag const &) {
				answer.order.clear();
				answer.is_dag = false;
			}
			return answer;
		}
	};

	std::unique_ptr<prepared> prepare_bgl(std::size_t n, std::vector<arc> const &arcs) {
		return std::make_unique<bgl_prepared>(n, arcs);
	}

	std::string bgl_version() { return std::to_string(BOOST_VERSION / 100000) + "." + std::to_string(BOOST_VERSION / 100 % 1000) + "." + std::to_string(BOOST_VERSION % 100); }
}
