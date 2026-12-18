/** @file
 * @brief Whole-call SCC comparisons, including per-row peak allocation census.
 * Graph construction and partition checks are outside timing. External adapters
 * use native immutable graphs and allocate fresh search storage on every call.
 * Historical row names are retained; see docs/graph-components.md for server data.
 */
#include "external/scc.hpp"
#include <atl/experimental/graph/scc_variants.hpp>
#include <atl/graph/csr.hpp>
#include <atl/graph/scc.hpp>
#include <atl/types/alias.hpp>
#include <algorithm>
#include <catch2/catch.hpp>
#include <cstddef>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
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

	bool agrees(graph_t const &net, g::vertex_partition const &a, std::vector<uint32> const &labels,
				std::size_t count, bool topological) {
		if (a.count() != count || labels.size() != net.vertex_count()) return false;
		std::vector<uint32> forward(count, g::none), reverse(count, g::none);
		for (uint32 v = 0; v < net.vertex_count(); ++v) {
			auto const ac = a.component[v], bc = labels[v];
			if (ac >= count || bc >= count) return false;
			if (forward[ac] == g::none) forward[ac] = bc;
			if (reverse[bc] == g::none) reverse[bc] = ac;
			if (forward[ac] != bc || reverse[bc] != ac) return false;
		}
		if (topological)
			for (uint32 v = 0; v < net.vertex_count(); ++v)
				for (uint32 const w : net.out_edges(v))
					if (labels[v] > labels[w]) return false;
		return true;
	}

	bool agrees(graph_t const &net, g::vertex_partition const &a, g::vertex_partition const &b) {
		return agrees(net, a, b.component, b.count(), true);
	}

	void external_rows(char const *name, graph_t const &net, g::vertex_partition const &lib, bool timed = true) {
#if defined(ATL_BENCH_HAS_BGL) || defined(ATL_BENCH_HAS_LEMON) || defined(ATL_BENCH_HAS_ORTOOLS)
		namespace external = scc_bench::external;
		std::vector<external::arc> arcs;
		arcs.reserve(net.edge_count());
		for (uint32 u = 0; u < net.vertex_count(); ++u)
			for (auto v : net.out_edges(u)) arcs.emplace_back(u, v);
		auto check = [&](char const *method, std::string const &version, std::unique_ptr<external::prepared> prepared) {
			INFO(method << " " << version);
			std::cout << "ATL_BENCH_EXTERNAL\t" << method << '\t' << version << '\n';
			{
				auto const answer = prepared->run();
				REQUIRE(agrees(net, lib, answer.component, answer.count, false));
			}
			if (timed) atl_bench::measure(std::string(name) + " | " + method, [&] { return prepared->run(); }, true);
		};
#ifdef ATL_BENCH_HAS_BGL
		check("Boost strong_components", external::bgl_version(), external::prepare_bgl(net.vertex_count(), arcs));
#endif
#ifdef ATL_BENCH_HAS_LEMON
		check("LEMON stronglyConnectedComponents", external::lemon_version(), external::prepare_lemon(net.vertex_count(), arcs));
#endif
#ifdef ATL_BENCH_HAS_ORTOOLS
		check("OR-Tools FindStronglyConnectedComponents", external::ortools_version(), external::prepare_ortools(net.vertex_count(), arcs));
#endif
#else
		(void)name;
		(void)net;
		(void)lib;
		(void)timed;
#endif
	}
}

namespace {
	void race(char const *name, std::size_t vertices, std::vector<g::arc<>> arcs) {
		graph_t net(vertices, arcs);
		auto const lib = g::scc(net);
		auto measure = [&](char const *method, auto run) {
			atl_bench::measure(std::string(name) + " | " + method, run);
		};
		REQUIRE(agrees(net, lib, lib));
		REQUIRE(agrees(net, lib, ex::scc_by_tarjan_events(net)));
		REQUIRE(agrees(net, lib, ex::scc_by_tarjan(net)));
		REQUIRE(agrees(net, lib, ex::scc_by_gabow(net)));
		REQUIRE(agrees(net, lib, ex::scc_by_kosaraju(net)));

		measure("library", [&] { return g::scc(net); });
		measure("by tarjan events", [&] { return ex::scc_by_tarjan_events(net); });
		measure("by tarjan", [&] { return ex::scc_by_tarjan(net); });
		measure("by gabow", [&] { return ex::scc_by_gabow(net); });
		measure("by kosaraju", [&] { return ex::scc_by_kosaraju(net); });

		std::vector<std::vector<g::vertex_id>> pushed(vertices);
		for (auto const &a : arcs) pushed[a.from].push_back(a.to);
		// copied so each row is allocated in vertex order, the layout
		// forward_rows gets too: rows grown by push_back scatter over the heap
		std::vector<std::vector<g::vertex_id>> const lists(pushed.begin(), pushed.end());
		auto const rows = atl_bench::forward_rows(lists);
		REQUIRE(agrees(net, lib, g::scc(lists)));
		REQUIRE(agrees(net, lib, g::scc(rows)));
		measure("library on nested vectors", [&] { return g::scc(lists); });
		measure("library on forward-only rows", [&] { return g::scc(rows); });
		measure("groups()", [&] { return lib.groups(); });
		external_rows(name, net, lib);
	}
}

TEST_CASE("scc contenders", "[scc]") {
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
		race("deep DAG", n, std::move(arcs));
	}
	for (auto const vertices : {std::size_t(100'000), std::size_t(4'000'000)}) {
		std::vector<g::arc<>> arcs;
		arcs.reserve(4 * vertices);
		for (std::size_t i = 0; i < 4 * vertices; ++i)
			arcs.push_back({uint32(rng() % vertices), uint32(rng() % vertices)});
		race(vertices == 100'000 ? "random n=1e5 m=4e5" : "random n=4e6 m=1.6e7", vertices, std::move(arcs));
	}
	{
		std::vector<g::arc<>> arcs;
		arcs.reserve(2 * n);
		for (uint32 first = 0; first < n;) {
			uint32 length = 2 + uint32(rng() % 7);
			if (n - first <= 8)
				length = uint32(n) - first;
			else if (first + length == n - 1)
				--length;
			for (uint32 j = 0; j < length; ++j) arcs.push_back({first + j, first + (j + 1) % length});
			if (first + length < n) arcs.push_back({first, first + length});
			first += length;
		}
		race("many tiny SCCs", n, std::move(arcs));
	}
	{
		// A random Hamiltonian cycle guarantees strong connectivity; random arcs add density.
		std::vector<uint32> order(n);
		std::iota(order.begin(), order.end(), uint32(0));
		std::shuffle(order.begin(), order.end(), rng);
		std::vector<g::arc<>> arcs;
		arcs.reserve(4 * n);
		for (std::size_t i = 0; i < n; ++i) arcs.push_back({order[i], order[(i + 1) % n]});
		for (std::size_t i = n; i < 4 * n; ++i) arcs.push_back({uint32(rng() % n), uint32(rng() % n)});
		race("one giant SCC", n, std::move(arcs));
	}
	for (bool const bidirectional : {true, false}) {
		constexpr uint32 side = 2000;
		std::vector<g::arc<>> arcs;
		arcs.reserve(std::size_t(side) * side * (bidirectional ? 4 : 2));
		for (uint32 row = 0; row < side; ++row)
			for (uint32 col = 0; col < side; ++col) {
				uint32 const u = row * side + col;
				auto add = [&](uint32 v) {
					arcs.push_back({u, v});
					if (bidirectional) arcs.push_back({v, u});
				};
				if (col + 1 < side) add(u + 1);
				if (row + 1 < side) add(u + side);
			}
		race(bidirectional ? "grid 2000x2000 both directions" : "grid 2000x2000 right/down", std::size_t(side) * side, std::move(arcs));
	}
	{
		std::vector<g::arc<>> arcs;
		arcs.reserve(n - 1);
		for (uint32 v = 0; v + 1 < n; ++v) arcs.push_back({v, v + 1});
		race("path n=1e6", n, std::move(arcs));
	}
}

TEST_CASE("external SCC edge cases", "[scc]") {
	for (auto const vertices : {std::size_t(0), std::size_t(7)}) {
		std::vector<g::arc<>> const arcs = vertices == 0 ? std::vector<g::arc<>>{} : std::vector<g::arc<>>{{0, 3}, {0, 1}, {0, 3}, {0, 0}, {1, 2}, {3, 2}, {2, 0}, {4, 5}};
		graph_t const net(vertices, arcs);
		external_rows("edge cases", net, g::scc(net), false);
	}
}

TEST_CASE("scc R-MAT", "[workload][rmat]") {
	auto scale = GENERATE(16u, 19u);
	auto input = atl_bench::rmat(scale);
	auto name = "R-MAT scale=" + std::to_string(scale);
	race(name.c_str(), input.vertex_count, std::move(input.arcs));
}

TEST_CASE("scc real graphs", "[workload][real]") {
	auto file = GENERATE(from_range(atl_bench::real_graph_files));
	auto input = atl_bench::real_graph(file);
	race(file, input.vertex_count, std::move(input.arcs));
}

TEST_CASE("scc generated rows", "[generated]") {
	atl_bench::generated_row_inputs(false, [](char const *name, auto const &stored, auto const &generated) {
		auto const expected = g::scc(stored);
		auto const actual = g::scc(generated);
		REQUIRE(actual.component == expected.component);
		atl_bench::measure(std::string(name) + " | library on csr", [&] { return g::scc(stored); });
		atl_bench::measure(std::string(name) + " | library on generated vectors", [&] { return g::scc(generated); });
	});
}
