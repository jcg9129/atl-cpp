/** @file
 * @brief OR-Tools native MST algorithms (Apache License 2.0).
 */
#include <algorithm>
#include <limits>
#include <ortools/base/version.h>
#include <ortools/graph/graph.h>
#include <ortools/graph/minimum_spanning_tree.h>
#include "minimum_spanning_forest.hpp"

namespace mst_bench::external {
	struct ordered_cost {
		bool virtual_edge = false;
		std::int64_t weight = 0;

		ordered_cost &operator=(int value) {
			virtual_edge = false;
			weight = value;
			return *this;
		}

		friend bool operator<(ordered_cost a, ordered_cost b) {
			return a.virtual_edge != b.virtual_edge ? !a.virtual_edge : a.weight < b.weight;
		}

		friend bool operator>(ordered_cost a, ordered_cost b) { return b < a; }
	};
}

namespace std {
	template<>
	struct numeric_limits<mst_bench::external::ordered_cost> : numeric_limits<std::int64_t> {
		static constexpr mst_bench::external::ordered_cost(max)() noexcept { return {true, (numeric_limits<std::int64_t>::max)()}; }
	};
}

namespace mst_bench::external {
	struct ortools_prepared final : prepared {
		using graph_type = util::ListGraph<>;
		graph_type graph;
		std::vector<std::int64_t> weights;
		bool prim;
		std::size_t real_arcs;

		ortools_prepared(std::size_t n, std::vector<edge> const &edges, bool p)
			: graph(static_cast<int>(n + std::size_t(p)), static_cast<int>(p ? 2 * (edges.size() + n) : edges.size())), prim(p), real_arcs((p ? 2U : 1U) * edges.size()) {
			graph.AddNode(static_cast<int>(n + std::size_t(p) - 1));
			auto add = [&](std::uint32_t u, std::uint32_t v, std::int64_t w) {
				graph.AddArc(static_cast<int>(u), static_cast<int>(v));
				weights.push_back(w);
				if (prim) {
					graph.AddArc(static_cast<int>(v), static_cast<int>(u));
					weights.push_back(w);
				}
			};
			for (auto const &e : edges) add(e.from, e.to, e.weight);
			if (prim)
				for (std::uint32_t v = 0; v < n; ++v) add(static_cast<std::uint32_t>(n), v, (std::numeric_limits<std::int64_t>::max)());
		}

		total run() const override {
			auto cost = [&](int arc) { auto id = static_cast<std::size_t>(arc); return ordered_cost{id >= real_arcs, weights[id]}; };
			auto selected = prim ? operations_research::BuildPrimMinimumSpanningTree(graph, cost)
								 : operations_research::BuildKruskalMinimumSpanningTree(graph, [&](int a, int b) { return cost(a) < cost(b); });
			total answer;
			for (auto e : selected)
				if (static_cast<std::size_t>(e) < real_arcs) answer += weights[static_cast<std::size_t>(e)];
			return answer;
		}
	};

	std::unique_ptr<prepared> prepare_ortools(std::size_t n, std::vector<edge> const &edges, bool prim) { return std::make_unique<ortools_prepared>(n, edges, prim); }

	std::string ortools_version() { return operations_research::OrToolsVersionString(); }
}
