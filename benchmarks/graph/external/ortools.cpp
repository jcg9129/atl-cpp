/** @file
 * @brief OR-Tools StaticGraph and direct single-source bounded Dijkstra.
 * OR-Tools is distributed under the Apache License 2.0.
 */
#include <ortools/base/version.h>
#include <ortools/graph/bounded_dijkstra.h>
#include <ortools/graph/graph.h>
#include "dijkstra.hpp"

namespace dijkstra_bench::external {
	template<typename Dist>
	struct ortools_prepared final : prepared<Dist> {
		util::StaticGraph<> graph;
		std::vector<Dist> weights;
		vertex source;

		ortools_prepared(std::size_t n, vertex s, std::vector<arc<Dist>> const &arcs) : graph(int(n), int(arcs.size())), source(s) {
			weights.reserve(arcs.size());
			// Sorted tails preserve arc ids through Build(), so weights need no permutation.
			for (auto a : arcs) {
				graph.AddArc(int(a.from), int(a.to));
				weights.push_back(a.weight);
			}
			graph.Build();
		}

		struct search final : result<Dist> {
			operations_research::BoundedDijkstraWrapper<util::StaticGraph<>, Dist> algorithm;

			search(ortools_prepared const &g, vertex target) : algorithm(&g.graph, &g.weights) {
				auto limit = (std::numeric_limits<Dist>::max)();
				if (target == no_target)
					algorithm.RunBoundedDijkstra(int(g.source), limit);
				else
					algorithm.OneToOneShortestPath(int(g.source), int(target), limit);
			}

			Dist distance(vertex v) const override { return algorithm.IsReachable(int(v)) ? algorithm.distances()[v] : (std::numeric_limits<Dist>::max)(); }
		};

		std::unique_ptr<result<Dist>> run(vertex target, heap) const override { return std::make_unique<search>(*this, target); }
	};

	template<typename Dist>
	std::unique_ptr<prepared<Dist>> prepare_ortools(std::size_t n, vertex source, std::vector<arc<Dist>> const &arcs) {
		return std::make_unique<ortools_prepared<Dist>>(n, source, arcs);
	}

	template std::unique_ptr<prepared<int>> prepare_ortools(std::size_t, vertex, std::vector<arc<int>> const &);
	template std::unique_ptr<prepared<std::int64_t>> prepare_ortools(std::size_t, vertex, std::vector<arc<std::int64_t>> const &);
	template std::unique_ptr<prepared<double>> prepare_ortools(std::size_t, vertex, std::vector<arc<double>> const &);

	std::string ortools_version() { return operations_research::OrToolsVersionString(); }
}
