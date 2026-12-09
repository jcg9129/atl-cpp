/** @file
 * @brief OR-Tools SCC on StaticGraph, Apache License 2.0.
 */
#include <ortools/base/version.h>
#include <ortools/graph/graph.h>
#include <ortools/graph/strongly_connected_components.h>
#include "scc.hpp"

namespace scc_bench::external {
	/** @brief Native immutable graph prepared outside the measured calls. */
	struct ortools_prepared final : prepared {
		/** @brief Adjacency storage shared by all runs. */
		util::StaticGraph<> graph;

		/** @brief Construct the native graph from source-sorted arcs. */
		ortools_prepared(std::size_t n, std::vector<arc> const &arcs) : graph(int(n), int(arcs.size())) {
			for (auto const &a : arcs) graph.AddArc(int(a.first), int(a.second));
			graph.Build();
		}

		/** @brief Native SCC output writes a dense partition without per-component vectors. */
		struct output {
			/** @brief Owning partition receiving the native SCC output. */
			result &answer;

			/** @brief Assign one label to every member of the next emitted component. */
			void emplace_back(int const *first, int const *last) {
				auto const id = vertex(answer.count++);
				for (; first != last; ++first) answer.component[*first] = id;
			}
		};

		/** @copydoc prepared::run */
		result run() const override {
			result answer{std::vector<vertex>(std::size_t(graph.num_nodes())), 0};
			output sink{answer};
			FindStronglyConnectedComponents(graph.num_nodes(), graph, &sink);
			return answer;
		}
	};

	std::unique_ptr<prepared> prepare_ortools(std::size_t n, std::vector<arc> const &arcs) {
		return std::make_unique<ortools_prepared>(n, arcs);
	}

	std::string ortools_version() { return operations_research::OrToolsVersionString(); }
}
