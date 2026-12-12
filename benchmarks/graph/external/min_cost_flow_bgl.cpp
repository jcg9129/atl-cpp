/** @file
 * @brief Native Boost Graph flow solvers (Boost Software License 1.0).
 */
#include <boost/graph/adjacency_list.hpp>
#include <boost/graph/cycle_canceling.hpp>
#include <boost/graph/push_relabel_max_flow.hpp>
#include <boost/graph/successive_shortest_path_nonnegative_weights.hpp>
#include <boost/version.hpp>
#include "min_cost_flow.hpp"

namespace min_cost_flow_bench::external {
	/** @brief Mutable residual graph; each algorithm resets it on entry. */
	struct bgl_prepared final : prepared {
		/** @brief Edge descriptor used for explicit reverse edges. */
		using traits = boost::adjacency_list_traits<boost::vecS, boost::vecS, boost::directedS>;
		/** @brief Native capacities, residuals, reverse links and signed costs. */
		using properties = boost::property<boost::edge_capacity_t, std::int64_t,
										   boost::property<boost::edge_residual_capacity_t, std::int64_t,
														   boost::property<boost::edge_reverse_t, traits::edge_descriptor, boost::property<boost::edge_weight_t, std::int64_t>>>>;
		/** @brief Native directed multigraph, including one reverse arc per input arc. */
		using graph_type = boost::adjacency_list<boost::vecS, boost::vecS, boost::directedS, boost::no_property, properties>;
		/** @brief Prepared topology and edge maps. */
		graph_type graph;
		/** @brief Dense terminal indices. */
		std::uint32_t source;
		/** @brief Native sink. */
		std::uint32_t sink;
		/** @brief Select the first (0) or second (1) native algorithm. */
		int method;

		/** @brief Construct forward/reverse pairs in original input order. */
		bgl_prepared(std::size_t n, std::vector<arc> const &arcs, std::uint32_t s, std::uint32_t t, int algorithm)
			: graph(n), source(s), sink(t), method(algorithm) {
			auto cap = boost::get(boost::edge_capacity, graph);
			auto rev = boost::get(boost::edge_reverse, graph);
			auto weight = boost::get(boost::edge_weight, graph);
			for (auto const &a : arcs) {
				auto e = boost::add_edge(a.from, a.to, graph).first;
				auto r = boost::add_edge(a.to, a.from, graph).first;
				cap[e] = a.capacity;
				cap[r] = 0;
				rev[e] = r;
				rev[r] = e;
				weight[e] = a.cost;
				weight[r] = -a.cost;
			}
		}

		/** @copydoc prepared::run */
		result run() override {
			if (method == 0) {
				// Boost adds infinity to the potentials of unreachable vertices.
				// Unsigned distance maps make that bookkeeping defined; reachable
				// distances and reduced costs in these inputs fit signed 64 bits.
				// A residual augmentation cannot make an unreachable vertex reachable.
				std::vector<std::uint64_t> distance(boost::num_vertices(graph)), potential(boost::num_vertices(graph));
				auto index = boost::get(boost::vertex_index, graph);
				boost::successive_shortest_path_nonnegative_weights(graph, source, sink,
																	boost::distance_map(boost::make_iterator_property_map(distance.begin(), index))
																		.distance_map2(boost::make_iterator_property_map(potential.begin(), index)));
			} else {
				boost::push_relabel_max_flow(graph, source, sink);
				boost::cycle_canceling(graph);
			}
			auto cap = boost::get(boost::edge_capacity, graph);
			auto residual = boost::get(boost::edge_residual_capacity, graph);
			auto weight = boost::get(boost::edge_weight, graph);
			result answer{0, 0};
			for (auto range = boost::edges(graph); range.first != range.second; ++range.first) {
				auto e = *range.first;
				// Reverse arcs have zero original capacity; retain parallel and antiparallel inputs.
				if (cap[e] == 0) continue;
				auto flow = cap[e] - residual[e];
				answer.cost += flow * weight[e];
				if (boost::source(e, graph) == source) answer.value += flow;
				if (boost::target(e, graph) == source) answer.value -= flow;
			}
			return answer;
		}
	};

	std::unique_ptr<prepared> prepare_bgl(std::size_t n, std::vector<arc> const &arcs, std::uint32_t s, std::uint32_t t, std::int64_t, int method) {
		return std::make_unique<bgl_prepared>(n, arcs, s, t, method);
	}

	std::string bgl_version() { return std::to_string(BOOST_VERSION / 100000) + "." + std::to_string(BOOST_VERSION / 100 % 1000) + "." + std::to_string(BOOST_VERSION % 100); }
}
