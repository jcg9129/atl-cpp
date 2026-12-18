#pragma once
#include <atl/graph/csr.hpp>
#include <cstddef>
#include <random>
#include <vector>

namespace atl_bench {
	/** @brief Matching stored and freshly allocated rows; graph construction is outside timing. */
	template<typename Run>
	void generated_row_inputs(bool undirected, Run run) {
		namespace g = atl::graph;
		std::mt19937 rng(1729);
		for (bool const star : {true, false}) {
			auto const n = std::size_t(star ? 4097 : 32768);
			std::vector<g::arc<>> arcs;
			for (g::vertex_id v = 1; v < n; ++v) arcs.push_back({star ? 0 : v - 1, v});
			// Keep the directed star out of SCC's terminal-singleton shortcut.
			if (star && !undirected) arcs.push_back({static_cast<g::vertex_id>(n - 1), 0});
			if (!star)
				for (std::size_t k = 0; k < 4 * n; ++k)
					arcs.push_back({static_cast<g::vertex_id>(rng() % n), static_cast<g::vertex_id>(rng() % n)});
			auto const stored = undirected ? g::csr<g::vertex_id>::undirected(n, arcs) : g::csr<g::vertex_id>(n, arcs);
			g::implicit_graph const generated(n, [&](g::vertex_id v) {
				auto const row = stored.out_edges(v);
				return std::vector<g::vertex_id>(row.begin(), row.end());
			});
			run(star ? (undirected ? "star n=4097" : "star n=4097 with return arc") : "random n=32768", stored, generated);
		}
	}
}
