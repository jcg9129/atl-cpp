/** @file
 * @brief Bridge-component comparisons on random, cactus, bridge-heavy, grid,
 * path and multigraph inputs. Whole searches allocate their own working storage;
 * graph preparation and partition/bridge verification are outside timing.
 * External rows use C++17 adapter translation units. Peak search allocations
 * are reported by the common benchmark memory harness.
 */
#include "external/two_edge_connected_components.hpp"
#include <atl/experimental/graph/two_edge_connected_components_variants.hpp>
#include <atl/graph/csr.hpp>
#include <atl/graph/two_edge_connected_components.hpp>
#include <atl/types/alias.hpp>
#include <algorithm>
#include <catch2/catch.hpp>
#include <cstddef>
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

	using external_edge = tecc_bench::external::edge;

	void check(std::vector<g::arc<>> const &edges, g::vertex_partition const &expected, g::vertex_partition const &actual) {
		REQUIRE(actual.count() == expected.count());
		REQUIRE(actual.component.size() == expected.component.size());
		std::vector<uint32> forward(expected.count(), g::none), backward(actual.count(), g::none);
		bool same = true;
		for (std::size_t v = 0; v < expected.component.size(); ++v) {
			auto const a = expected.component[v], b = actual.component[v];
			if (b >= actual.count()) {
				same = false;
				break;
			}
			if (forward[a] == g::none) forward[a] = b;
			if (backward[b] == g::none) backward[b] = a;
			same = same && forward[a] == b && backward[b] == a;
		}
		for (auto const &e : edges)
			same = same && ((expected.component[e.from] != expected.component[e.to]) == (actual.component[e.from] != actual.component[e.to]));
		REQUIRE(same);
	}

#if defined(ATL_BENCH_HAS_BGL) || defined(ATL_BENCH_HAS_LEMON)
	void check_external(std::vector<g::arc<>> const &edges, g::vertex_partition const &expected, tecc_bench::external::result result) {
		if (!result.component.empty() || expected.component.empty()) {
			check(edges, expected, g::vertex_partition{std::move(result.component), result.count});
			return;
		}
		REQUIRE(result.bridge.size() == edges.size());
		std::vector<uint32> parent(expected.component.size());
		for (std::size_t v = 0; v < parent.size(); ++v) parent[v] = uint32(v);
		auto root = [&](uint32 v) {
			while (parent[v] != v) {
				parent[v] = parent[parent[v]];
				v = parent[v];
			}
			return v;
		};
		std::size_t bridges = 0;
		bool same_bridges = true;
		for (std::size_t i = 0; i < edges.size(); ++i) {
			auto const &e = edges[i];
			bool const bridge = result.bridge[i] != 0;
			same_bridges = same_bridges && (bridge == (expected.component[e.from] != expected.component[e.to]));
			bridges += std::size_t(bridge);
			if (!bridge) parent[root(e.from)] = root(e.to);
		}
		REQUIRE(same_bridges);
		REQUIRE(bridges == result.count);
		std::vector<uint32> ids(parent.size(), g::none), component(parent.size());
		std::size_t count = 0;
		for (std::size_t v = 0; v < parent.size(); ++v) {
			auto const r = root(uint32(v));
			if (ids[r] == g::none) ids[r] = uint32(count++);
			component[v] = ids[r];
		}
		check(edges, expected, g::vertex_partition{std::move(component), count});
	}
#endif

}

namespace {
	void race(char const *name, std::size_t vertices, std::vector<g::arc<>> arcs, bool symmetric = false) {
		auto const net = symmetric ? graph_t(vertices, arcs) : graph_t::undirected(vertices, arcs);
		if (symmetric) atl_bench::road_edges(arcs);
		auto const lib = g::two_edge_connected_components(net);
		auto measure = [&]<typename Run>(char const *method, Run run)
			requires std::is_invocable_r_v<std::size_t, Run &>
		{
			atl_bench::measure(std::string(name) + " | " + method, std::move(run));
		};
		check(arcs, lib, ex::two_edge_connected_components_by_low_link(net));
		check(arcs, lib, ex::two_edge_connected_components_by_gabow(net));
		check(arcs, lib, ex::two_edge_connected_components_by_chain_decomposition(net));

		measure("library", [&] { return g::two_edge_connected_components(net).count(); });
		measure("by low link", [&] { return ex::two_edge_connected_components_by_low_link(net).count(); });
		measure("by gabow", [&] { return ex::two_edge_connected_components_by_gabow(net).count(); });
		measure("by chain decomposition", [&] { return ex::two_edge_connected_components_by_chain_decomposition(net).count(); });

		// Compare the complete bridge set, including multiplicities, outside timing.
		auto const reference = ex::two_edge_connected_components_by_low_link(net);
		std::vector<std::pair<g::vertex_id, g::vertex_id>> expected_bridges, library_bridges;
		for (auto const &e : arcs)
			if (!reference.same(e.from, e.to)) expected_bridges.emplace_back((std::min)(e.from, e.to), (std::max)(e.from, e.to));
		for (auto const &e : g::bridges(net)) library_bridges.emplace_back((std::min)(e.from, e.to), (std::max)(e.from, e.to));
		std::ranges::sort(expected_bridges);
		std::ranges::sort(library_bridges);
		REQUIRE(library_bridges == expected_bridges);
		measure("bridges library", [&] { return g::bridges(net).size(); });

#if defined(ATL_BENCH_HAS_BGL) || defined(ATL_BENCH_HAS_LEMON)
		std::vector<external_edge> edges;
		edges.reserve(arcs.size());
		for (auto const &e : arcs) edges.emplace_back(e.from, e.to);
		auto external = [&](std::string const &method, std::unique_ptr<tecc_bench::external::prepared> prepared) {
			check_external(arcs, lib, prepared->run());
			atl_bench::measure(std::string(name) + " | " + method, [&] { return prepared->run(); }, true);
		};
#ifdef ATL_BENCH_HAS_BGL
		external("Boost " + tecc_bench::external::bgl_version() + " biconnected_components singleton blocks", tecc_bench::external::prepare_bgl(vertices, edges));
#endif
#ifdef ATL_BENCH_HAS_LEMON
		external("LEMON " + tecc_bench::external::lemon_version() + " biEdgeConnectedComponents", tecc_bench::external::prepare_lemon(vertices, edges, false));
		external("LEMON " + tecc_bench::external::lemon_version() + " biEdgeConnectedCutEdges", tecc_bench::external::prepare_lemon(vertices, edges, true));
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
		check(arcs, lib, g::two_edge_connected_components(lists));
		measure("library on nested vectors", [&] { return g::two_edge_connected_components(lists).count(); });
		auto const rows = atl_bench::forward_rows(lists);
		check(arcs, lib, g::two_edge_connected_components(rows));
		measure("library on forward-only rows", [&] { return g::two_edge_connected_components(rows).count(); });
	}
}

TEST_CASE("two_edge_connected_components contenders", "[two_edge_connected_components]") {
	constexpr std::size_t n = 1'000'000;
	std::mt19937 rng(1);

	{
		std::vector<g::arc<>> arcs;
		for (std::size_t i = 0; i < 4 * n; ++i)
			arcs.push_back({uint32(rng() % n), uint32(rng() % n)});
		race("random m=4e6", n, std::move(arcs));
	}
	{
		std::vector<g::arc<>> arcs;
		for (uint32 v = 0; v < n; ++v) arcs.push_back({v, uint32((v + 1) % n)});
		for (std::size_t i = 0; i < n; ++i) arcs.push_back({uint32(rng() % n), uint32(rng() % n)});
		race("giant cycle", n, std::move(arcs));
	}
	{
		std::vector<g::arc<>> arcs;
		for (uint32 v = 0; v + 1 < n; ++v) arcs.push_back({v, v + 1});
		for (std::size_t i = 0; i < n; ++i) {
			uint32 const a = uint32(rng() % (n - 1));
			arcs.push_back({a, uint32(a + 1 + rng() % (n - 1 - a))});
		}
		race("deep path + chords", n, std::move(arcs));
	}
	{
		std::vector<g::arc<>> arcs;
		for (uint32 v = 1; v < n; ++v) arcs.push_back({uint32(rng() % v), v});
		race("random tree", n, std::move(arcs));
	}
	for (auto const vertices : {std::size_t{100'000}, std::size_t{4'000'000}}) {
		std::vector<g::arc<>> arcs;
		arcs.reserve(4 * vertices);
		for (std::size_t i = 0; i < 4 * vertices; ++i)
			arcs.push_back({uint32(rng() % vertices), uint32(rng() % vertices)});
		race(vertices == 100'000 ? "random n=1e5 m=4e5" : "random n=4e6 m=1.6e7", vertices, std::move(arcs));
	}
	{
		// Triangles share one articulation vertex; any leftover vertex is a leaf.
		std::vector<g::arc<>> arcs;
		for (uint32 v = 1; v < n; v += 2) {
			auto const parent = uint32((v - 1) / 2);
			arcs.push_back({parent, v});
			if (v + 1 < n) {
				arcs.push_back({v, v + 1});
				arcs.push_back({v + 1, parent});
			}
		}
		race("cactus n=1e6", n, std::move(arcs));
	}
	{
		std::vector<g::arc<>> arcs;
		for (uint32 v = 1; v < n; ++v) arcs.push_back({uint32(rng() % v), v});
		for (std::size_t i = 0; i < 100; ++i) arcs.push_back({uint32(rng() % n), uint32(rng() % n)});
		race("many bridges", n, std::move(arcs));
	}
	{
		constexpr uint32 side = 2000;
		std::vector<g::arc<>> arcs;
		arcs.reserve(2 * std::size_t(side) * (side - 1));
		for (uint32 y = 0; y < side; ++y) {
			for (uint32 x = 0; x < side; ++x) {
				auto const v = y * side + x;
				if (x + 1 < side) arcs.push_back({v, v + 1});
				if (y + 1 < side) arcs.push_back({v, v + side});
			}
		}
		race("grid 2000x2000", std::size_t(side) * side, std::move(arcs));
	}
	{
		std::vector<g::arc<>> arcs;
		for (uint32 v = 1; v < n; ++v) arcs.push_back({v - 1, v});
		race("path n=1e6", n, std::move(arcs));
	}
	{
		// Alternate doubled edges and single bridges; include loops as well.
		std::vector<g::arc<>> arcs;
		for (uint32 v = 1; v < n; ++v) {
			arcs.push_back({v - 1, v});
			if (v % 2 != 0) arcs.push_back({v - 1, v});
			if (v % 1024 == 0) arcs.push_back({v, v});
		}
		race("parallel edges", n, std::move(arcs));
	}
}

#if defined(ATL_BENCH_HAS_BGL) || defined(ATL_BENCH_HAS_LEMON)
TEST_CASE("two_edge_connected_components external adapter edge cases", "[two_edge_connected_components]") {
	struct fixture {
		std::vector<g::arc<>> edges;
		g::vertex_partition expected;
	};

	// Include disconnected vertices, loops, reversed parallel copies and
	// a bridge adjacent to doubled edges; expected classes are explicit.
	std::vector<fixture> const cases{
		{{}, {{}, 0}},
		{{}, {{0, 1, 2}, 3}},
		{{{0, 0}, {0, 1}, {1, 0}, {1, 2}, {2, 3}, {2, 3}, {4, 4}}, {{0, 0, 1, 1, 2, 3}, 4}},
		{{{0, 1}, {1, 2}, {2, 0}, {2, 3}, {3, 4}, {4, 5}, {5, 3}}, {{0, 0, 0, 1, 1, 1}, 2}},
	};
	for (auto const &test : cases) {
		std::vector<external_edge> edges;
		for (auto const &e : test.edges) edges.emplace_back(e.from, e.to);
		auto const n = test.expected.component.size();
#ifdef ATL_BENCH_HAS_BGL
		check_external(test.edges, test.expected, tecc_bench::external::prepare_bgl(n, edges)->run());
#endif
#ifdef ATL_BENCH_HAS_LEMON
		check_external(test.edges, test.expected, tecc_bench::external::prepare_lemon(n, edges, false)->run());
		check_external(test.edges, test.expected, tecc_bench::external::prepare_lemon(n, edges, true)->run());
#endif
	}
}
#endif

TEST_CASE("two_edge_connected_components R-MAT", "[workload][rmat]") {
	auto scale = GENERATE(16u, 19u);
	auto input = atl_bench::rmat(scale);
	auto name = "R-MAT scale=" + std::to_string(scale);
	race(name.c_str(), input.vertex_count, std::move(input.arcs));
}

TEST_CASE("two_edge_connected_components real graphs", "[workload][real]") {
	auto file = GENERATE(from_range(atl_bench::real_graph_files));
	auto input = atl_bench::real_graph(file);
	race(file, input.vertex_count, std::move(input.arcs), atl_bench::is_road(file));
}

TEST_CASE("two_edge_connected_components generated rows", "[generated]") {
	atl_bench::generated_row_inputs(true, [](char const *name, auto const &stored, auto const &generated) {
		auto const expected = g::two_edge_connected_components(stored);
		auto const actual = g::two_edge_connected_components(generated);
		REQUIRE(actual.component == expected.component);
		atl_bench::measure(std::string(name) + " | library on csr", [&] { return g::two_edge_connected_components(stored); });
		atl_bench::measure(std::string(name) + " | library on generated vectors", [&] { return g::two_edge_connected_components(generated); });
	});
}
