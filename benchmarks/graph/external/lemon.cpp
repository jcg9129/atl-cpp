/** @file
 * @brief LEMON StaticDigraph searches, compiled as C++17 for LEMON 1.3.1.
 * LEMON is distributed under the Boost Software License 1.0.
 */
#include <lemon/config.h>
#include <lemon/dheap.h>
#include <lemon/dijkstra.h>
#include <lemon/radix_heap.h>
#include <lemon/static_graph.h>
#include <type_traits>
#include <utility>
#include "dijkstra.hpp"

namespace dijkstra_bench::external {
	using lemon_graph = lemon::StaticDigraph;
	using cross_reference = lemon_graph::NodeMap<int>;

	template<typename Dist>
	struct lemon_prepared final : prepared<Dist> {
		lemon_graph graph;
		typename lemon_graph::ArcMap<Dist> weights;
		vertex source;

		lemon_prepared(std::size_t n, vertex s, std::vector<arc<Dist>> const &arcs) : weights(graph), source(s) {
			std::vector<std::pair<int, int>> endpoints;
			endpoints.reserve(arcs.size());
			for (auto a : arcs) endpoints.emplace_back(int(a.from), int(a.to));
			graph.build(int(n), endpoints.begin(), endpoints.end());
			for (std::size_t i = 0; i < arcs.size(); ++i) weights[graph.arc(int(i))] = arcs[i].weight;
		}

		template<typename Algorithm>
		struct search final : result<Dist> {
			Algorithm algorithm;

			search(lemon_prepared const &g, vertex target) : algorithm(g.graph, g.weights) {
				algorithm.init();
				algorithm.addSource(g.graph.node(int(g.source)));
				while (!algorithm.emptyQueue()) {
					auto v = algorithm.processNextNode();
					if (target != no_target && g.graph.id(v) == int(target)) break;
				}
			}

			Dist distance(vertex v) const override {
				auto node = lemon_graph::nodeFromId(int(v));
				return algorithm.processed(node) ? algorithm.dist(node) : (std::numeric_limits<Dist>::max)();
			}
		};

		std::unique_ptr<result<Dist>> run(vertex target, heap method) const override {
			using binary = lemon::Dijkstra<lemon_graph, typename lemon_graph::ArcMap<Dist>>;
			using four = typename binary::template SetStandardHeap<lemon::DHeap<Dist, cross_reference, 4>>::Create;
			if (method == heap::four_ary) return std::make_unique<search<four>>(*this, target);
			if constexpr (std::is_same_v<Dist, int>) {
				using radix = typename binary::template SetStandardHeap<lemon::RadixHeap<cross_reference>>::Create;
				if (method == heap::radix) return std::make_unique<search<radix>>(*this, target);
			}
			return std::make_unique<search<binary>>(*this, target);
		}
	};

	template<typename Dist>
	std::unique_ptr<prepared<Dist>> prepare_lemon(std::size_t n, vertex source, std::vector<arc<Dist>> const &arcs) {
		return std::make_unique<lemon_prepared<Dist>>(n, source, arcs);
	}

	template std::unique_ptr<prepared<int>> prepare_lemon(std::size_t, vertex, std::vector<arc<int>> const &);
	template std::unique_ptr<prepared<std::int64_t>> prepare_lemon(std::size_t, vertex, std::vector<arc<std::int64_t>> const &);
	template std::unique_ptr<prepared<double>> prepare_lemon(std::size_t, vertex, std::vector<arc<double>> const &);

	std::string lemon_version() { return LEMON_VERSION; }
}
