/** @file
 * @brief OR-Tools AddArc + Build construction, including weight permutation.
 * OR-Tools is distributed under the Apache License 2.0.
 */
#include <ortools/base/version.h>
#include <ortools/graph/graph.h>
#include "csr.hpp"

namespace csr_bench::external {
	template<typename Graph, bool Weighted>
	struct ortools_result final : result {
		Graph graph;
		std::vector<std::int64_t> weights;

		ortools_result(std::size_t n, std::size_t m) : graph(int(n), int(m)) {}

		std::size_t edge_count() const override { return graph.num_arcs(); }

		std::uint64_t row_checksum(vertex u) const override {
			std::uint64_t sum = 0;
			for (auto a : graph.OutgoingArcs(int(u))) {
				std::int64_t w = 0;
				if constexpr (Weighted) w = weights[a];
				sum += fingerprint(vertex(graph.Head(a)), w);
			}
			return sum;
		}
	};

	template<typename Graph, typename Arc>
	auto build_graph(std::size_t n, std::vector<Arc> const &arcs, bool doubled) {
		constexpr bool weighted = std::is_same_v<Arc, weighted_arc>;
		auto built = std::make_unique<ortools_result<Graph, weighted>>(n, arcs.size() * (doubled ? 2 : 1));
		if constexpr (weighted) built->weights.reserve(arcs.size() * (doubled ? 2 : 1));
		for (auto const &a : arcs) {
			auto [u, v] = endpoints(a);
			built->graph.AddArc(int(u), int(v));
			if constexpr (weighted) built->weights.push_back(a.weight);
			if (doubled) {
				built->graph.AddArc(int(v), int(u));
				if constexpr (weighted) built->weights.push_back(a.weight);
			}
		}
		if constexpr (weighted && !std::is_same_v<Graph, util::ListGraph<>>) {
			std::vector<int> permutation;
			built->graph.Build(&permutation);
			if (!permutation.empty()) {
				std::vector<std::int64_t> permuted(built->weights.size());
				for (std::size_t i = 0; i < permutation.size(); ++i) permuted[permutation[i]] = built->weights[i];
				built->weights.swap(permuted);
			}
		} else
			built->graph.Build();
		return built;
	}

	template<typename Arc>
	std::unique_ptr<result> build_ortools(std::size_t n, std::vector<Arc> const &arcs, bool doubled, ortools_kind kind) {
		if (kind == ortools_kind::reverse_static) return build_graph<util::ReverseArcStaticGraph<>>(n, arcs, doubled);
		if (kind == ortools_kind::list) return build_graph<util::ListGraph<>>(n, arcs, doubled);
		return build_graph<util::StaticGraph<>>(n, arcs, doubled);
	}

	template std::unique_ptr<result> build_ortools(std::size_t, std::vector<arc> const &, bool, ortools_kind);
	template std::unique_ptr<result> build_ortools(std::size_t, std::vector<weighted_arc> const &, bool, ortools_kind);

	std::string ortools_version() { return operations_research::OrToolsVersionString(); }
}
