/** @file
 * @brief Catch registration helpers for unpacked workload graph inputs.
 * All loading and graph construction happen outside timed rows.
 */
#pragma once
#include <atl/graph/csr.hpp>
#include <algorithm>
#include <catch2/catch.hpp>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>
#include "inputs.hpp"

namespace atl_bench {
	inline constexpr char const *real_graph_files[]{
		"web-NotreDame.txt", "web-Stanford.txt", "soc-Slashdot0902.txt", "roadNet-PA.txt", "USA-road-t.NY.gr"};

	inline bool is_road(std::string_view name) {
		return name == "roadNet-PA.txt" || name == "USA-road-t.NY.gr";
	}

	/** @brief Load exactly once per generated Catch test case; SKIP each absent
	 * file independently so later available inputs are still exercised.
	 */
	inline graph_input real_graph(char const *name) {
		auto const directory = std::getenv("ATL_BENCH_DATA");
		if (directory == nullptr) SKIP("Set ATL_BENCH_DATA to the directory containing " << name);
		auto const path = std::filesystem::path(directory) / name;
		if (std::string_view(name) == "USA-road-t.NY.gr") {
			auto weighted = read_dimacs_gr(path);
			if (!weighted) SKIP("Cannot read " << path.string());
			graph_input input{weighted->vertex_count, {}};
			input.arcs.reserve(weighted->arcs.size());
			for (auto const &arc : weighted->arcs) input.arcs.push_back({arc.from, arc.to});
			return input;
		}
		auto input = read_snap(path);
		if (!input) SKIP("Cannot read " << path.string());
		return std::move(*input);
	}

	/** @brief Make vertex 0 a source that reaches a large part of the graph.
	 * Traversal rows start at vertex 0, but after first-seen compaction vertex 0 of
	 * web-Stanford reaches only 29 vertices. Among three cheap candidates (vertex 0,
	 * the largest out-degree, the largest in-degree; smallest id on ties) the one
	 * reaching the most vertices (earliest candidate on ties) swaps labels with 0.
	 */
	inline void reaching_source_first(graph_input &input) {
		auto const n = input.vertex_count;
		if (n == 0) return;
		std::vector<std::size_t> offsets(n + 1, 0), in_degree(n, 0);
		for (auto const &arc : input.arcs) {
			++offsets[arc.from + 1];
			++in_degree[arc.to];
		}
		for (std::size_t v = 0; v < n; ++v) offsets[v + 1] += offsets[v];
		std::vector<atl::graph::vertex_id> targets(input.arcs.size());
		{
			auto cursor = offsets;
			for (auto const &arc : input.arcs) targets[cursor[arc.from]++] = arc.to;
		}
		std::size_t max_out = 0, max_in = 0;
		for (std::size_t v = 1; v < n; ++v) {
			if (offsets[v + 1] - offsets[v] > offsets[max_out + 1] - offsets[max_out]) max_out = v;
			if (in_degree[v] > in_degree[max_in]) max_in = v;
		}
		std::vector<unsigned char> seen(n);
		std::vector<atl::graph::vertex_id> queue;
		auto reach = [&](std::size_t source) {
			std::ranges::fill(seen, static_cast<unsigned char>(0));
			queue.assign(1, static_cast<atl::graph::vertex_id>(source));
			seen[source] = 1;
			for (std::size_t head = 0; head < queue.size(); ++head)
				for (auto i = offsets[queue[head]]; i < offsets[queue[head] + 1]; ++i)
					if (seen[targets[i]] == 0) {
						seen[targets[i]] = 1;
						queue.push_back(targets[i]);
					}
			return queue.size();
		};
		std::size_t best = 0, best_reach = reach(0);
		for (auto const candidate : {max_out, max_in})
			if (auto const r = reach(candidate); r > best_reach) {
				best = candidate;
				best_reach = r;
			}
		if (best == 0) return;
		auto const zero = atl::graph::vertex_id{0}, chosen = static_cast<atl::graph::vertex_id>(best);
		auto const swap_label = [&](atl::graph::vertex_id v) { return v == zero ? chosen : v == chosen ? zero
																									   : v; };
		for (auto &arc : input.arcs) {
			arc.from = swap_label(arc.from);
			arc.to = swap_label(arc.to);
		}
	}

	/** @brief Roads already contain both directions. Retain one occurrence
	 * per undirected edge for external adapters and nested-vector preparation;
	 * duplicates in each direction remain parallel edges. The timed CSR itself
	 * uses the original arcs, without another symmetrization.
	 */
	inline void road_edges(std::vector<atl::graph::arc<>> &arcs) {
		std::erase_if(arcs, [](auto const &arc) { return arc.from > arc.to; });
	}
}
