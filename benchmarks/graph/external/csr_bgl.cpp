/** @file
 * @brief Boost CSR from unsorted multipass edges and add_edge adjacency lists.
 * Boost Graph is distributed under the Boost Software License 1.0.
 */
#include <boost/graph/adjacency_list.hpp>
#include <boost/graph/compressed_sparse_row_graph.hpp>
#include <boost/iterator/transform_iterator.hpp>
#include <boost/version.hpp>
#include "csr.hpp"

namespace csr_bench::external {
	template<typename Graph, bool Weighted>
	struct bgl_result final : result {
		Graph graph;

		template<typename... Args>
		explicit bgl_result(Args &&...args) : graph(std::forward<Args>(args)...) {}

		std::size_t edge_count() const override { return boost::num_edges(graph); }

		std::uint64_t row_checksum(vertex u) const override {
			std::uint64_t sum = 0;
			auto range = boost::out_edges(u, graph);
			for (auto it = range.first; it != range.second; ++it) {
				std::int64_t w = 0;
				if constexpr (Weighted) w = boost::get(boost::edge_weight, graph, *it);
				sum += fingerprint(vertex(boost::target(*it, graph)), w);
			}
			return sum;
		}
	};

	template<typename Direction, typename Arc>
	auto build_adjacency(std::size_t n, std::vector<Arc> const &arcs, bool doubled) {
		constexpr bool weighted = std::is_same_v<Arc, weighted_arc>;
		using property = std::conditional_t<weighted, boost::property<boost::edge_weight_t, std::int64_t>, boost::no_property>;
		using graph = boost::adjacency_list<boost::vecS, boost::vecS, Direction, boost::no_property, property>;
		auto built = std::make_unique<bgl_result<graph, weighted>>(n);
		for (auto const &a : arcs) {
			auto [u, v] = endpoints(a);
			if constexpr (weighted) {
				boost::add_edge(u, v, property(a.weight), built->graph);
				if (doubled) boost::add_edge(v, u, property(a.weight), built->graph);
			} else {
				boost::add_edge(u, v, built->graph);
				if (doubled) boost::add_edge(v, u, built->graph);
			}
		}
		return built;
	}

	template<typename Arc>
	std::unique_ptr<result> build_bgl(std::size_t n, std::vector<Arc> const &arcs, bool doubled, bgl_kind kind) {
		if (kind == bgl_kind::adjacency) return build_adjacency<boost::directedS>(n, arcs, doubled);
		if (kind == bgl_kind::bidirectional) return build_adjacency<boost::bidirectionalS>(n, arcs, doubled);
		constexpr bool weighted = std::is_same_v<Arc, weighted_arc>;
		using property = std::conditional_t<weighted, boost::property<boost::edge_weight_t, std::int64_t>, boost::no_property>;
		using graph = boost::compressed_sparse_row_graph<boost::directedS, boost::no_property, property, boost::no_property, vertex, vertex>;
		// Expansion is part of construction; the original input remains untouched.
		std::vector<Arc> expanded;
		if (doubled) {
			expanded.reserve(2 * arcs.size());
			for (auto a : arcs) {
				expanded.push_back(a);
				if constexpr (weighted)
					std::swap(a.from, a.to);
				else
					std::swap(a.first, a.second);
				expanded.push_back(a);
			}
		}
		auto const &input = doubled ? expanded : arcs;
		auto project = [](Arc const &a) { return endpoints(a); };
		auto first = boost::make_transform_iterator(input.begin(), project);
		auto last = boost::make_transform_iterator(input.end(), project);
		if constexpr (weighted) {
			auto weights = boost::make_transform_iterator(input.begin(), [](Arc const &a) { return a.weight; });
			return std::make_unique<bgl_result<graph, weighted>>(boost::edges_are_unsorted_multi_pass, first, last, weights, vertex(n));
		} else
			return std::make_unique<bgl_result<graph, weighted>>(boost::edges_are_unsorted_multi_pass, first, last, vertex(n));
	}

	template std::unique_ptr<result> build_bgl(std::size_t, std::vector<arc> const &, bool, bgl_kind);
	template std::unique_ptr<result> build_bgl(std::size_t, std::vector<weighted_arc> const &, bool, bgl_kind);

	std::string bgl_version() { return std::to_string(BOOST_VERSION / 100000) + "." + std::to_string(BOOST_VERSION / 100 % 1000) + "." + std::to_string(BOOST_VERSION % 100); }
}
