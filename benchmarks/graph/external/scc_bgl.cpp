/** @file
 * @brief Boost Graph iterative Tarjan on CSR, Boost Software License 1.0.
 */
#include <boost/graph/compressed_sparse_row_graph.hpp>
#include <boost/graph/strong_components.hpp>
#include <boost/version.hpp>
#include "scc.hpp"

namespace scc_bench::external {
	/** @brief Native immutable graph prepared outside the measured calls. */
	struct bgl_prepared final : prepared {
		/** @brief Compact native CSR storage with 32-bit indices. */
		using graph_type = boost::compressed_sparse_row_graph<boost::directedS, boost::no_property, boost::no_property, boost::no_property, vertex, vertex>;
		/** @brief Adjacency storage shared by all runs. */
		graph_type graph;

		/** @brief Construct the native graph from source-sorted arcs. */
		bgl_prepared(std::size_t n, std::vector<arc> const &arcs)
			: graph(boost::edges_are_sorted, arcs.begin(), arcs.end(), vertex(n), vertex(arcs.size())) {}

		/** @copydoc prepared::run */
		result run() const override {
			result answer{std::vector<vertex>(boost::num_vertices(graph)), 0};
			auto map = boost::make_iterator_property_map(answer.component.begin(), boost::get(boost::vertex_index, graph));
			answer.count = boost::strong_components(graph, map);
			return answer;
		}
	};

	std::unique_ptr<prepared> prepare_bgl(std::size_t n, std::vector<arc> const &arcs) {
		return std::make_unique<bgl_prepared>(n, arcs);
	}

	std::string bgl_version() { return std::to_string(BOOST_VERSION / 100000) + "." + std::to_string(BOOST_VERSION / 100 % 1000) + "." + std::to_string(BOOST_VERSION % 100); }
}
