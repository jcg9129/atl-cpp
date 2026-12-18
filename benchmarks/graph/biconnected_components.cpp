/** @file
 * @brief Block throughput: library Gabow boundaries, single-array state,
 * low-link arrays, paired vertex/index boundaries and two-pass chains (cuts only).
 * Whole calls, including allocation, are timed on symmetric undirected inputs.
 * External graph preparation is excluded; blocks and cuts are checked outside
 * timing by edge partition up to relabeling. Every row reports peak allocation.
 * See docs/graph-components.md for server measurements.
 */
#include "external/biconnected_components.hpp"
#include <atl/experimental/graph/biconnected_components_variants.hpp>
#include <atl/graph/biconnected_components.hpp>
#include <atl/graph/csr.hpp>
#include <atl/types/alias.hpp>
#include <catch2/catch.hpp>
#include <cstddef>
#include <iostream>
#include <random>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
#include "../memory.hpp"
#include "forward_rows.hpp"
#include "generated_rows.hpp"
#include "workload_inputs.hpp"

namespace g = atl::graph;
namespace ex = atl::experimental;
using atl::uint32;

namespace {
	using graph_t = g::csr<g::vertex_id>;

	std::vector<uint32> edge_labels(std::vector<g::arc<>> const &arcs, g::block_decomposition const &blocks) {
		std::vector<uint32> labels;
		labels.reserve(arcs.size());
		for (auto const &a : arcs) labels.push_back(a.from == a.to ? g::none : blocks.edge_block(a.from, a.to));
		return labels;
	}

	bool same_partition(std::vector<uint32> const &a, std::vector<uint32> const &b) {
		if (a.size() != b.size()) return false;
		// A bijection checks both splits and merges, independent of DFS ordering.
		std::vector<uint32> forward(a.size(), g::none), reverse(a.size(), g::none);
		for (std::size_t i = 0; i < a.size(); ++i) {
			if (a[i] == g::none || b[i] == g::none) {
				if (a[i] != b[i]) return false;
				continue;
			}
			if (a[i] >= a.size() || b[i] >= b.size()) return false;
			if (forward[a[i]] == g::none) forward[a[i]] = b[i];
			if (reverse[b[i]] == g::none) reverse[b[i]] = a[i];
			if (forward[a[i]] != b[i] || reverse[b[i]] != a[i]) return false;
		}
		return true;
	}

}

namespace {
	void race(char const *name, std::vector<g::arc<>> arcs, std::size_t vertices, bool symmetric = false) {
		auto const net = symmetric ? graph_t(vertices, arcs) : graph_t::undirected(vertices, arcs);
		if (symmetric) atl_bench::road_edges(arcs);
		auto const lib = g::biconnected_components(net);
		auto const expected = edge_labels(arcs, lib);
		auto const cuts = lib.cut_vertex_mask();
		auto agrees = [&](g::block_decomposition const &candidate) {
			return candidate.count() == lib.count() && same_partition(expected, edge_labels(arcs, candidate)) && cuts == candidate.cut_vertex_mask();
		};
		auto measure = [&](char const *method, auto run) {
			atl_bench::measure(std::string(name) + " | " + method, run);
		};
		REQUIRE(agrees(ex::biconnected_components_by_single_array(net)));
		REQUIRE(agrees(ex::biconnected_components_by_low_link(net)));
		REQUIRE(lib.cut_vertex_mask() == ex::cut_vertex_mask_by_chain_decomposition(net));

		measure("library", [&] { return g::biconnected_components(net); });
		measure("by single array", [&] { return ex::biconnected_components_by_single_array(net); });
		measure("by low link", [&] { return ex::biconnected_components_by_low_link(net); });
		measure("by chain decomposition (cuts only)", [&] { return ex::cut_vertex_mask_by_chain_decomposition(net); });

#if defined(ATL_BENCH_HAS_BGL) || defined(ATL_BENCH_HAS_LEMON)
		std::vector<bcc_bench::external::arc> input;
		input.reserve(arcs.size());
		for (auto const &a : arcs) input.emplace_back(a.from, a.to);
		auto external = [&](char const *block_method, char const *cut_method, auto const &prepared) {
			{
				auto const answer = prepared->run(bcc_bench::external::method::blocks);
				std::vector<uint32> labels;
				labels.reserve(arcs.size());
				for (auto id : prepared->edge_ids) labels.push_back(id == g::none ? g::none : answer.blocks[id]);
				REQUIRE(same_partition(expected, labels));
				REQUIRE(prepared->run(bcc_bench::external::method::cuts).cuts == cuts);
			}
			atl_bench::measure(std::string(name) + " | " + block_method, [&] { return prepared->run(bcc_bench::external::method::blocks); }, true);
			atl_bench::measure(std::string(name) + " | " + cut_method, [&] { return prepared->run(bcc_bench::external::method::cuts); }, true);
		};
#ifdef ATL_BENCH_HAS_BGL
		external("Boost Graph biconnected_components", "Boost Graph articulation_points (cuts only)", bcc_bench::external::prepare_bgl(vertices, input));
#endif
#ifdef ATL_BENCH_HAS_LEMON
		external("LEMON biNodeConnectedComponents", "LEMON biNodeConnectedCutNodes (cuts only)", bcc_bench::external::prepare_lemon(vertices, input));
#endif
#endif

		std::vector<std::vector<g::vertex_id>> pushed(vertices);
		for (auto const &a : arcs) {
			pushed[a.from].push_back(a.to);
			pushed[a.to].push_back(a.from);
		}
		// copied so each row is allocated in vertex order, the layout
		// forward_rows gets too: rows grown by push_back scatter over the heap
		std::vector<std::vector<g::vertex_id>> const lists(pushed.begin(), pushed.end());
		auto const rows = atl_bench::forward_rows(lists);
		REQUIRE(agrees(ex::biconnected_components_by_paired_boundaries(net)));
		REQUIRE(agrees(g::biconnected_components(lists)));
		REQUIRE(agrees(g::biconnected_components(rows)));
		REQUIRE(agrees(ex::biconnected_components_by_paired_boundaries(rows)));
		measure("by paired boundaries", [&] { return ex::biconnected_components_by_paired_boundaries(net); });
		measure("library on nested vectors", [&] { return g::biconnected_components(lists); });
		measure("library on forward-only rows", [&] { return g::biconnected_components(rows); });
		measure("by paired boundaries on forward-only rows", [&] { return ex::biconnected_components_by_paired_boundaries(rows); });
		measure("groups()", [&] { return lib.groups(); });
	}
}

TEST_CASE("biconnected_components contenders", "[biconnected_components]") {
	constexpr std::size_t n = 1'000'000;
	std::mt19937 rng(1);
#ifdef ATL_BENCH_HAS_BGL
	std::cout << "ATL_BENCH_EXTERNAL\tBoost Graph\t" << bcc_bench::external::bgl_version() << '\n';
#endif
#ifdef ATL_BENCH_HAS_LEMON
	std::cout << "ATL_BENCH_EXTERNAL\tLEMON\t" << bcc_bench::external::lemon_version() << '\n';
#endif

	{
		constexpr std::size_t vertices = 100'000;
		std::vector<g::arc<>> arcs;
		arcs.reserve(4 * vertices);
		for (std::size_t i = 0; i < 4 * vertices; ++i) arcs.push_back({uint32(rng() % vertices), uint32(rng() % vertices)});
		race("random n=1e5 m=4e5", std::move(arcs), vertices);
	}

	{
		std::vector<g::arc<>> arcs;
		for (std::size_t i = 0; i < 4 * n; ++i)
			arcs.push_back({uint32(rng() % n), uint32(rng() % n)});
		race("random m=4e6", std::move(arcs), n);
	}
	{
		std::vector<g::arc<>> arcs;
		for (uint32 v = 0; v < n; ++v) arcs.push_back({v, uint32((v + 1) % n)});
		for (std::size_t i = 0; i < n; ++i) arcs.push_back({uint32(rng() % n), uint32(rng() % n)});
		race("giant cycle", std::move(arcs), n);
	}
	{
		std::vector<g::arc<>> arcs;
		for (uint32 v = 0; v + 1 < n; ++v) arcs.push_back({v, v + 1});
		for (std::size_t i = 0; i < n; ++i) {
			uint32 const a = uint32(rng() % (n - 1));
			arcs.push_back({a, uint32(a + 1 + rng() % (n - 1 - a))});
		}
		race("deep path + chords", std::move(arcs), n);
	}
	{
		std::vector<g::arc<>> arcs;
		for (uint32 v = 1; v < n; ++v) arcs.push_back({uint32(rng() % v), v});
		race("random tree", std::move(arcs), n);
	}
	{
		std::size_t const big = 4'000'000;
		std::vector<g::arc<>> arcs;
		for (uint32 v = 0; v + 1 < big; ++v) arcs.push_back({v, v + 1});
		for (std::size_t i = 0; i < big; ++i) {
			uint32 const a = uint32(rng() % (big - 1));
			arcs.push_back({a, uint32(a + 1 + rng() % (big - 1 - a))});
		}
		race("deep path + chords n=4e6", std::move(arcs), big);
	}
	{
		constexpr std::size_t vertices = 4'000'000;
		std::vector<g::arc<>> arcs;
		arcs.reserve(4 * vertices);
		for (std::size_t i = 0; i < 4 * vertices; ++i) arcs.push_back({uint32(rng() % vertices), uint32(rng() % vertices)});
		race("random n=4e6 m=1.6e7", std::move(arcs), vertices);
	}
	{
		std::vector<g::arc<>> arcs;
		// Consecutive triangles share exactly one articulation vertex.
		for (uint32 v = 0; v + 2 < n; v += 2) {
			arcs.push_back({v, v + 1});
			arcs.push_back({v + 1, v + 2});
			arcs.push_back({v + 2, v});
		}
		arcs.push_back({uint32(n - 2), uint32(n - 1)});
		race("cactus n=1e6", std::move(arcs), n);
	}
	{
		std::vector<g::arc<>> arcs;
		for (uint32 v = 1; v < n; ++v) arcs.push_back({uint32(rng() % v), v});
		for (uint32 i = 0; i < 1000; ++i) arcs.push_back({uint32(rng() % n), uint32(rng() % n)});
		race("many bridges n=1e6", std::move(arcs), n);
	}
	{
		constexpr uint32 side = 2000;
		std::vector<g::arc<>> arcs;
		arcs.reserve(2 * side * (side - 1));
		for (uint32 y = 0; y < side; ++y)
			for (uint32 x = 0; x < side; ++x) {
				uint32 const v = y * side + x;
				if (x + 1 < side) arcs.push_back({v, v + 1});
				if (y + 1 < side) arcs.push_back({v, v + side});
			}
		race("grid 2000x2000", std::move(arcs), std::size_t(side) * side);
	}
	{
		std::vector<g::arc<>> arcs;
		for (uint32 v = 0; v + 1 < n; ++v) arcs.push_back({v, v + 1});
		race("path n=1e6", std::move(arcs), n);
	}
}

#if defined(ATL_BENCH_HAS_BGL) || defined(ATL_BENCH_HAS_LEMON)
TEST_CASE("biconnected_components external multigraph validation", "[biconnected_components]") {
	std::vector<g::arc<>> const arcs{{0, 0}, {0, 1}, {1, 0}, {1, 2}, {2, 3}, {3, 1}, {3, 4}, {4, 5}, {5, 3}, {6, 6}};
	auto const lib = g::biconnected_components(graph_t::undirected(8, arcs));
	auto const expected = edge_labels(arcs, lib);
	std::vector<bcc_bench::external::arc> input;
	for (auto const &a : arcs) input.emplace_back(a.from, a.to);
	auto check = [&](auto const &prepared) {
		auto const answer = prepared->run(bcc_bench::external::method::blocks);
		std::vector<uint32> labels;
		for (auto id : prepared->edge_ids) labels.push_back(id == g::none ? g::none : answer.blocks[id]);
		REQUIRE(same_partition(expected, labels));
		REQUIRE(prepared->run(bcc_bench::external::method::cuts).cuts == lib.cut_vertex_mask());
	};
#ifdef ATL_BENCH_HAS_BGL
	check(bcc_bench::external::prepare_bgl(8, input));
#endif
#ifdef ATL_BENCH_HAS_LEMON
	check(bcc_bench::external::prepare_lemon(8, input));
#endif
}
#endif

TEST_CASE("biconnected_components R-MAT", "[workload][rmat]") {
	auto scale = GENERATE(16u, 19u);
	auto input = atl_bench::rmat(scale);
	auto name = "R-MAT scale=" + std::to_string(scale);
	race(name.c_str(), std::move(input.arcs), input.vertex_count);
}

TEST_CASE("biconnected_components real graphs", "[workload][real]") {
	auto file = GENERATE(from_range(atl_bench::real_graph_files));
	auto input = atl_bench::real_graph(file);
	race(file, std::move(input.arcs), input.vertex_count, atl_bench::is_road(file));
}

TEST_CASE("biconnected_components generated rows", "[generated]") {
	atl_bench::generated_row_inputs(true, [](char const *name, auto const &stored, auto const &generated) {
		auto const expected = g::biconnected_components(stored);
		auto const actual = g::biconnected_components(generated);
		REQUIRE(actual.block == expected.block);
		REQUIRE(actual.top_vertices == expected.top_vertices);
		atl_bench::measure(std::string(name) + " | library on csr", [&] { return g::biconnected_components(stored); });
		atl_bench::measure(std::string(name) + " | library on generated vectors", [&] { return g::biconnected_components(generated); });
	});
}
