/** @file
 * @brief LEMON sort + StaticDigraph::build, SmartDigraph and ListDigraph.
 * LEMON is distributed under the Boost Software License 1.0; this TU is C++17.
 */
#include <algorithm>
#include <iterator>
#include <lemon/config.h>
#include <lemon/list_graph.h>
#include <lemon/smart_graph.h>
#include <lemon/static_graph.h>
#include "csr.hpp"

namespace csr_bench::external {
	template<typename Graph, bool Weighted>
	struct lemon_result final : result {
		Graph graph;
		using weights_type = std::conditional_t<Weighted, typename Graph::template ArcMap<std::int64_t>, int>;
		std::unique_ptr<weights_type> weights;

		std::size_t edge_count() const override { return lemon::countArcs(graph); }

		std::uint64_t row_checksum(vertex u) const override {
			std::uint64_t sum = 0;
			for (typename Graph::OutArcIt a(graph, graph.nodeFromId(int(u))); a != lemon::INVALID; ++a) {
				std::int64_t w = 0;
				if constexpr (Weighted) w = (*weights)[a];
				sum += fingerprint(vertex(graph.id(graph.target(a))), w);
			}
			return sum;
		}
	};

	/** @brief Forward projection avoids a second endpoint copy for weighted builds. */
	template<typename Iterator>
	struct endpoint_iterator {
		using iterator_category = std::forward_iterator_tag;
		using value_type = arc;
		using difference_type = std::ptrdiff_t;
		using reference = arc;
		using pointer = void;
		Iterator it;

		arc operator*() const { return endpoints(*it); }

		endpoint_iterator &operator++() {
			++it;
			return *this;
		}

		endpoint_iterator operator++(int) {
			auto previous = *this;
			++*this;
			return previous;
		}

		bool operator==(endpoint_iterator other) const { return it == other.it; }

		bool operator!=(endpoint_iterator other) const { return !(*this == other); }
	};

	template<typename Graph, typename Arc>
	auto build_dynamic(std::size_t n, std::vector<Arc> const &arcs, bool doubled) {
		constexpr bool weighted = std::is_same_v<Arc, weighted_arc>;
		auto built = std::make_unique<lemon_result<Graph, weighted>>();
		for (std::size_t u = 0; u < n; ++u) built->graph.addNode();
		if constexpr (weighted) built->weights = std::make_unique<typename Graph::template ArcMap<std::int64_t>>(built->graph);
		auto add = [&](vertex u, vertex v, Arc const &a) {
			auto edge = built->graph.addArc(built->graph.nodeFromId(int(u)), built->graph.nodeFromId(int(v)));
			if constexpr (weighted) (*built->weights)[edge] = weight(a);
		};
		for (auto const &a : arcs) {
			auto [u, v] = endpoints(a);
			add(u, v, a);
			if (doubled) add(v, u, a);
		}
		return built;
	}

	template<typename Arc>
	std::unique_ptr<result> build_lemon(std::size_t n, std::vector<Arc> const &arcs, bool doubled, lemon_kind kind) {
		if (kind == lemon_kind::smart) return build_dynamic<lemon::SmartDigraph>(n, arcs, doubled);
		if (kind == lemon_kind::list) return build_dynamic<lemon::ListDigraph>(n, arcs, doubled);
		constexpr bool weighted = std::is_same_v<Arc, weighted_arc>;
		auto built = std::make_unique<lemon_result<lemon::StaticDigraph, weighted>>();
		std::vector<Arc> sorted;
		sorted.reserve(arcs.size() * (doubled ? 2 : 1));
		for (auto a : arcs) {
			sorted.push_back(a);
			if (doubled) {
				if constexpr (weighted)
					std::swap(a.from, a.to);
				else
					std::swap(a.first, a.second);
				sorted.push_back(a);
			}
		}
		std::sort(sorted.begin(), sorted.end(), [](Arc const &a, Arc const &b) { return endpoints(a) < endpoints(b); });
		using iterator = typename std::vector<Arc>::const_iterator;
		built->graph.build(int(n), endpoint_iterator<iterator>{sorted.begin()}, endpoint_iterator<iterator>{sorted.end()});
		if constexpr (weighted) {
			built->weights = std::make_unique<lemon::StaticDigraph::ArcMap<std::int64_t>>(built->graph);
			for (std::size_t i = 0; i < sorted.size(); ++i) (*built->weights)[built->graph.arc(int(i))] = sorted[i].weight;
		}
		return built;
	}

	template std::unique_ptr<result> build_lemon(std::size_t, std::vector<arc> const &, bool, lemon_kind);
	template std::unique_ptr<result> build_lemon(std::size_t, std::vector<weighted_arc> const &, bool, lemon_kind);

	std::string lemon_version() { return LEMON_VERSION; }
}
