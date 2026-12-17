#include <atl/experimental/graph/scc_variants.hpp>
#include <atl/graph/csr.hpp>
#include <atl/graph/scc.hpp>
#include <algorithm>
#include <array>
#include <catch2/catch.hpp>
#include <cstddef>
#include <forward_list>
#include <limits>
#include <random>
#include <span>
#include <vector>
#include "../expect_abort.hpp"

namespace g = atl::graph;
using atl::uint64;

namespace {
	/** @brief Mutual reachability by transitive closure — the tiny-n oracle. */
	std::vector<std::vector<bool>> closure(std::size_t n, std::vector<g::arc<>> const &arcs) {
		std::vector reach(n, std::vector<bool>(n, false));
		for (std::size_t v = 0; v < n; ++v) reach[v][v] = true;
		for (auto const &a : arcs) reach[a.from][a.to] = true;
		for (std::size_t k = 0; k < n; ++k)
			for (std::size_t i = 0; i < n; ++i)
				if (reach[i][k])
					for (std::size_t j = 0; j < n; ++j)
						if (reach[k][j]) reach[i][j] = true;
		return reach;
	}
}

TEST_CASE("scc: components are mutual-reachability classes in topological order", "[graph]") {
	auto seed = GENERATE(take(8, random(uint64(0), (std::numeric_limits<uint64>::max)())));
	std::mt19937_64 rng(seed);
	std::size_t const n = std::size_t(1 + rng() % 40);
	std::size_t const m = std::size_t(rng() % (3 * n));
	std::vector<g::arc<>> arcs;
	for (std::size_t i = 0; i < m; ++i)
		arcs.push_back({g::vertex_id(rng() % n), g::vertex_id(rng() % n)});
	g::csr const net(n, arcs);

	auto const s = g::scc(net);
	auto const reach = closure(n, arcs);

	REQUIRE(s.component.size() == n);
	for (std::size_t u = 0; u < n; ++u) {
		REQUIRE(s.component[u] < s.count());
		for (std::size_t v = 0; v < n; ++v) {
			bool const is_mutually_reachable = reach[u][v] && reach[v][u];
			REQUIRE(s.same(g::vertex_id(u), g::vertex_id(v)) == is_mutually_reachable);
		}
	}
	for (auto const &a : arcs) REQUIRE(s.component[a.from] <= s.component[a.to]);

	auto const oracle = atl::experimental::scc_by_kosaraju(net);
	REQUIRE(oracle.count() == s.count());
	for (std::size_t u = 0; u < n; ++u)
		for (std::size_t v = 0; v < n; ++v)
			REQUIRE((oracle.component[u] == oracle.component[v])
					== s.same(g::vertex_id(u), g::vertex_id(v)));

	auto const grouped = s.groups();
	REQUIRE(grouped.size() == s.count());
	std::size_t total = 0;
	for (std::size_t c = 0; c < grouped.size(); ++c) {
		REQUIRE(!grouped[c].empty());
		for (auto const v : grouped[c]) REQUIRE(s.component[v] == c);
		total += grouped[c].size();
	}
	REQUIRE(total == n);
}

TEST_CASE("scc: canonical shapes", "[graph]") {
	std::size_t const n = std::size_t(1000);
	std::vector<g::arc<>> cyc;
	for (g::vertex_id v = 0; v < n; ++v) cyc.push_back({v, g::vertex_id((v + 1) % n)});
	auto const one = g::scc(g::csr(n, cyc));
	REQUIRE(one.count() == 1);

	std::vector<g::arc<>> chain;
	for (g::vertex_id v = 0; v + 1 < n; ++v) chain.push_back({v, g::vertex_id(v + 1)});
	auto const dag = g::scc(g::csr(n, chain));
	REQUIRE(dag.count() == n);
	for (g::vertex_id v = 0; v + 1 < n; ++v) REQUIRE(dag.component[v] < dag.component[v + 1]);

	std::vector<g::arc<>> two{{0, 1}, {1, 0}, {2, 3}, {3, 2}, {1, 2}};
	auto const pair = g::scc(g::csr(4, two));
	REQUIRE(pair.count() == 2);
	REQUIRE(pair.same(0, 1));
	REQUIRE(pair.same(2, 3));
	REQUIRE(pair.component[0] < pair.component[2]);

	std::size_t const deep = 1'000'000;
	std::vector<std::vector<g::vertex_id>> path(deep);
	for (g::vertex_id v = 0; v + 1 < deep; ++v) path[v].push_back(v + 1);
	auto const line = g::scc(path);
	REQUIRE(line.count() == deep);
}

TEST_CASE("scc: every experimental variant against the closure oracle", "[graph]") {
	namespace ex = atl::experimental;
	auto seed = GENERATE(take(30, random(uint64(0), (std::numeric_limits<uint64>::max)())));
	std::mt19937_64 rng(seed);
	std::size_t const n = std::size_t(rng() % 30);
	std::size_t const m = std::size_t(n == 0 ? 0 : rng() % (4 * n));
	std::vector<g::arc<>> arcs;
	for (std::size_t i = 0; i < m; ++i) {
		g::vertex_id const u = g::vertex_id(rng() % n), v = rng() % 4 ? g::vertex_id(rng() % n) : u;
		arcs.push_back({u, v});
		if (rng() % 4 == 0) arcs.push_back({u, v});
	}
	g::csr const net(n, arcs);
	std::vector<std::vector<g::vertex_id>> lists(n);
	for (auto const &a : arcs) lists[a.from].push_back(a.to);
	auto const reach = closure(n, arcs);

	auto const check = [&](g::vertex_partition const &p) {
		REQUIRE(p.component.size() == n);
		for (std::size_t u = 0; u < n; ++u) {
			REQUIRE(p.component[u] < p.count());
			for (std::size_t v = 0; v < n; ++v)
				REQUIRE(p.same(g::vertex_id(u), g::vertex_id(v)) == (reach[u][v] && reach[v][u]));
		}
		for (auto const &a : arcs) REQUIRE(p.component[a.from] <= p.component[a.to]);
	};
	check(g::scc(net));
	check(g::scc(lists));
	check(ex::scc_by_kosaraju(net));
	check(ex::scc_by_tarjan_events(net));
	check(ex::scc_by_tarjan_events(lists));
	check(ex::scc_by_tarjan(net));
	check(ex::scc_by_gabow(net));
}

TEST_CASE("scc: an out-of-range edge target is asserted", "[graph]") {
	std::vector<std::vector<int>> const bad{{1}, {7}};
	REQUIRE(atl_test::aborts([&] { (void)g::scc(bad); }));
}

namespace {
	/** @brief Exercise owned generated rows and borrowed spans in constant evaluation. */
	constexpr bool generated_components() {
		std::array<std::array<g::vertex_id, 3>, 6> const rows{{{1, 2, 3}, {2, 0, 1}, {0, 2, 3}, {4, 3, 5}, {3, 4, 5}, {5, 5, 5}}};
		g::implicit_graph const owned(rows.size(), [&](g::vertex_id v) { return rows[v]; });
		g::implicit_graph const borrowed(rows.size(), [&](g::vertex_id v) { return std::span<g::vertex_id const>(rows[v]); });
		auto const a = g::scc(owned), b = g::scc(borrowed);
		return a.count() == 3 && a.component == b.component
			&& a.same(0, 1) && a.same(0, 2) && a.same(3, 4)
			&& a.component[2] < a.component[3] && a.component[4] < a.component[5];
	}

	static_assert(generated_components());
}

TEST_CASE("scc: retained forward rows and generated inline rows", "[graph]") {
	REQUIRE(generated_components());
	std::vector<std::forward_list<g::vertex_id>> const rows{{1, 2, 3}, {2, 0, 1}, {0, 2, 3}, {4, 3, 5}, {3, 4, 5}, {5, 5, 5}};
	auto const p = g::scc(rows);
	REQUIRE(p.count() == 3);
	REQUIRE(p.same(0, 1));
	REQUIRE(p.same(0, 2));
	REQUIRE(p.same(3, 4));
	REQUIRE(p.component[2] < p.component[3]);
	REQUIRE(p.component[4] < p.component[5]);
}

TEST_CASE("scc: every contender handles deep paths and cycles without recursion", "[graph]") {
	constexpr g::vertex_id n = 100'000;
	for (bool const cycle : {false, true}) {
		std::vector<g::arc<>> arcs;
		arcs.reserve(n);
		for (g::vertex_id v = 0; v + 1 < n; ++v) arcs.push_back({v, v + 1});
		if (cycle) arcs.push_back({n - 1, 0});
		g::csr const net(n, arcs);
		auto check = [&](g::vertex_partition const &p) {
			REQUIRE(p.count() == (cycle ? 1 : n));
			for (g::vertex_id v = 0; v < n; ++v)
				if (p.component[v] != (cycle ? 0 : v)) FAIL("incorrect deep component at " << v);
		};
		check(g::scc(net));
		check(atl::experimental::scc_by_tarjan_events(net));
		check(atl::experimental::scc_by_tarjan(net));
		check(atl::experimental::scc_by_gabow(net));
		check(atl::experimental::scc_by_kosaraju(net));
	}
}

TEST_CASE("scc: exhaustive four-vertex digraphs", "[graph]") {
	// Includes self-loops, every placement of cross/back edges, and both
	// vertex label orientations. Reachability is independent of DFS state.
	for (atl::uint32 mask = 0; mask < (atl::uint32(1) << 16); ++mask) {
		std::vector<g::arc<>> arcs;
		for (g::vertex_id u = 0; u < 4; ++u)
			for (g::vertex_id v = 0; v < 4; ++v)
				if (mask & (atl::uint32(1) << (4 * u + v))) arcs.push_back({u, v});
		g::csr const net(4, arcs);
		auto const reach = closure(4, arcs);
		auto check = [&](g::vertex_partition const &p) {
			for (g::vertex_id u = 0; u < 4; ++u) {
				if (p.component[u] >= p.count()) FAIL("invalid component for mask " << mask);
				for (g::vertex_id v = 0; v < 4; ++v)
					if (p.same(u, v) != (reach[u][v] && reach[v][u])) FAIL("incorrect partition for mask " << mask);
			}
			for (auto const &a : arcs)
				if (p.component[a.from] > p.component[a.to]) FAIL("incorrect component order for mask " << mask);
		};
		check(g::scc(net));
		check(atl::experimental::scc_by_tarjan(net));
		check(atl::experimental::scc_by_gabow(net));
		check(atl::experimental::scc_by_tarjan_events(net));
	}
	SUCCEED("all 65,536 directed graphs agree with mutual reachability");
}

TEST_CASE("scc: reverse-labelled path and a deep path ending in a cycle", "[graph]") {
	constexpr g::vertex_id n = 100'000;
	for (bool const tail_cycle : {false, true}) {
		std::vector<g::arc<>> arcs;
		arcs.reserve(n);
		for (g::vertex_id v = 1; v < n; ++v)
			arcs.push_back(tail_cycle ? g::arc<>{v - 1, v} : g::arc<>{v, v - 1});
		if (tail_cycle) arcs.push_back({n - 1, n - 2});
		g::csr const net(n, arcs);
		auto check = [&](g::vertex_partition const &p) {
			REQUIRE(p.count() == n - (tail_cycle ? 1 : 0));
			for (g::vertex_id v = 0; v < n; ++v) {
				auto const expected = tail_cycle ? (std::min)(v, n - 2) : n - 1 - v;
				if (p.component[v] != expected) FAIL("incorrect path component at " << v);
			}
		};
		check(g::scc(net));
		check(atl::experimental::scc_by_tarjan(net));
		check(atl::experimental::scc_by_gabow(net));
		check(atl::experimental::scc_by_tarjan_events(net));
		check(atl::experimental::scc_by_kosaraju(net));
	}
}

TEST_CASE("scc: recycled ranks preserve open siblings across closed child components", "[graph]") {
	// Vertex 4 reaches the already completed, still-open vertex 2. The
	// singleton children 5/6 and the cycle 7/8 return ranks while 0's SCC
	// remains open. Vertex 9 is settled by the terminal singleton shortcut.
	std::vector<g::arc<>> const arcs{{0, 1}, {0, 4}, {0, 7}, {1, 2}, {1, 3}, {2, 0}, {3, 1}, {3, 5}, {4, 2}, {4, 6}, {5, 5}, {6, 6}, {7, 8}, {8, 7}, {8, 5}, {9, 9}};
	g::csr const net(10, arcs);
	auto const reach = closure(10, arcs);
	g::vertex_partition result;
	for (int pass = 0; pass < 2; ++pass) {
		g::scc(net, result);
		REQUIRE(result.count() == 5);
		for (g::vertex_id u = 0; u < 10; ++u)
			for (g::vertex_id v = 0; v < 10; ++v)
				REQUIRE(result.same(u, v) == (reach[u][v] && reach[v][u]));
		for (auto const &arc : arcs) REQUIRE(result.component[arc.from] <= result.component[arc.to]);
	}
}

namespace {
	/** @brief A whole-prefix close normalizes the already settled singleton suffix. */
	constexpr bool whole_prefix_with_suffix() {
		std::vector<std::vector<g::vertex_id>> const rows{{1, 3}, {0, 2}, {3}, {4}, {}};
		g::vertex_partition out;
		out.component.reserve(64);
		auto const *storage = out.component.data();
		auto const capacity = out.component.capacity();
		g::scc(rows, out);
		return out.count() == 4 && out.component == std::vector<g::vertex_id>{0, 0, 1, 2, 3}
			&& out.component.data() == storage && out.component.capacity() == capacity;
	}

	static_assert(whole_prefix_with_suffix());
}

TEST_CASE("scc: whole-prefix close preserves the singleton suffix and reused storage", "[graph]") {
	REQUIRE(whole_prefix_with_suffix());
	std::vector<g::arc<>> const arcs{{0, 1}, {0, 3}, {1, 0}, {1, 2}, {2, 3}, {3, 4}};
	auto const result = g::scc(g::csr(5, arcs));
	REQUIRE(result.component == std::vector<g::vertex_id>{0, 0, 1, 2, 3});
	REQUIRE(result.count() == 4);
}

namespace scc_adl_audit {
	struct graph {
		std::size_t vertex_count() const { return 1; }

		std::span<unsigned const> out_edges([[maybe_unused]] unsigned u) const { return {}; }
	};

	[[maybe_unused]] void scc(graph const &, atl::graph::vertex_partition &) {}

}

TEST_CASE("scc: owning calls ignore unrelated ADL overloads", "[graph]") {
	scc_adl_audit::graph net;
	REQUIRE(atl::graph::scc(net).component.size() == 1);
}
