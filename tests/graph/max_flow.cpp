#include <atl/experimental/graph/max_flow_variants.hpp>
#include <atl/graph/concepts.hpp>
#include <atl/types/int128.hpp>
#include <algorithm>
#include <array>
#include <catch2/catch.hpp>
#include <concepts>
#include <cstddef>
#include <deque>
#include <forward_list>
#include <limits>
#include <random>
#include <ranges>
#include <span>
#include <type_traits>
#include <vector>
#include "../../benchmarks/graph/inputs.hpp"
#include "../expect_abort.hpp"

namespace g = atl::graph;
namespace ex = atl::experimental;
using atl::int64;
using atl::uint64;

namespace {
	/** @brief Feasibility and cut equality certify optimality by weak duality. */
	template<g::signed_flow_value Flow, typename Capacity>
	void certify(std::size_t n, std::vector<g::flow_arc<Capacity>> const &edges, g::vertex_id s,
				 g::vertex_id t, g::max_flow_result<Flow> const &r) {
		REQUIRE(r.edge_flow.size() == edges.size());
		REQUIRE(r.source_side.size() == n);

		std::vector<Flow> net(n, 0);
		for (std::size_t i = 0; i < edges.size(); ++i) {
			REQUIRE(r.edge_flow[i] >= 0);
			REQUIRE(r.edge_flow[i] <= Flow(edges[i].capacity));
			net[edges[i].from] -= r.edge_flow[i];
			net[edges[i].to] += r.edge_flow[i];
		}
		for (g::vertex_id v = 0; v < n; ++v)
			if (v != s && v != t) REQUIRE(net[v] == 0);
		REQUIRE(net[s] == -r.value);
		REQUIRE(net[t] == r.value);

		// a valid cut with every forward edge saturated and every backward
		// edge empty has capacity == value: optimal
		REQUIRE(r.source_side[s] == 1);
		REQUIRE(r.source_side[t] == 0);
		Flow cut_capacity = 0;
		for (std::size_t i = 0; i < edges.size(); ++i) {
			if (r.source_side[edges[i].from] && !r.source_side[edges[i].to]) {
				REQUIRE(g::residual_capacity<Flow>(edges[i], r.edge_flow[i], edges[i].from) == 0);
				cut_capacity += Flow(edges[i].capacity);
			}
			if (!r.source_side[edges[i].from] && r.source_side[edges[i].to])
				REQUIRE(g::residual_capacity<Flow>(edges[i], r.edge_flow[i], edges[i].to) == 0);
		}
		REQUIRE(cut_capacity == r.value);
	}
}

static_assert(g::capacitated_edge<g::flow_arc<int>>);
static_assert(!g::bounded_capacitated_edge<g::flow_arc<int>>);

namespace {
	struct bounded_arc {
		g::vertex_id from, to;
		int lower, capacity;
	};
}

static_assert(g::bounded_capacitated_edge<bounded_arc>);

namespace {
	template<typename A>
	concept accepted_by_max_flow = requires(std::vector<A> b) {
		g::max_flow(std::size_t(4), b, g::vertex_id(0), g::vertex_id(1));
	};

	template<typename A>
	concept accepted_by_scaling = requires(std::vector<A> b) {
		ex::max_flow_by_capacity_scaling_dinic(std::size_t(4), b, g::vertex_id(0), g::vertex_id(1));
		ex::max_flow_by_capacity_scaling_edmonds_karp(std::size_t(4), b, g::vertex_id(0), g::vertex_id(1));
	};
}

static_assert(accepted_by_max_flow<g::flow_arc<int>>);
static_assert(!accepted_by_max_flow<bounded_arc>);
static_assert(accepted_by_max_flow<g::flow_arc<double>>);
static_assert(accepted_by_scaling<g::flow_arc<int>>);
static_assert(!accepted_by_scaling<g::flow_arc<double>>);

TEST_CASE("max_flow: random networks are certified optimal", "[graph]") {
	auto seed = GENERATE(take(12, random(uint64(0), std::numeric_limits<uint64>::max())));
	std::mt19937_64 rng(seed);
	std::size_t const n = 2 + std::size_t(rng() % 12);
	std::size_t const m = std::size_t(rng() % 30);
	std::vector<g::flow_arc<int64>> edges;
	for (std::size_t i = 0; i < m; ++i)
		edges.push_back({g::vertex_id(rng() % n), g::vertex_id(rng() % n), int64(rng() % 11)});
	g::vertex_id const s = g::vertex_id(rng() % n);
	g::vertex_id t = g::vertex_id(rng() % n);
	while (t == s) t = g::vertex_id(rng() % n);

	auto const ek = ex::max_flow_by_edmonds_karp(n, edges, s, t);
	certify(n, edges, s, t, ek);

	auto const di = ex::max_flow_by_dinic(n, edges, s, t);
	REQUIRE(di.value == ek.value);
	certify(n, edges, s, t, di);

	auto const is = ex::max_flow_by_isap(n, edges, s, t);
	REQUIRE(is.value == ek.value);
	certify(n, edges, s, t, is);

	auto const compact = g::max_flow_compact(n, edges, s, t);
	certify(n, edges, s, t, compact);
	REQUIRE(g::max_flow_compact_value(n, edges, s, t) == compact.value);
	auto const hl = g::max_flow(n, edges, s, t);
	REQUIRE(compact.value == hl.value);
	REQUIRE(hl.value == ek.value);
	certify(n, edges, s, t, hl);

	auto const sek = ex::max_flow_by_capacity_scaling_edmonds_karp(n, edges, s, t);
	REQUIRE(sek.value == ek.value);
	certify(n, edges, s, t, sek);

	auto const sdi = ex::max_flow_by_capacity_scaling_dinic(n, edges, s, t);
	REQUIRE(sdi.value == ek.value);
	certify(n, edges, s, t, sdi);

	REQUIRE(g::max_flow_value(n, edges, s, t) == ek.value);
}

TEST_CASE("max_flow: mid-size networks with wide capacities are certified for every contender", "[graph]") {
	// Wide capacities exercise up to 51 threshold levels.
	auto seed = GENERATE(take(6, random(uint64(0), std::numeric_limits<uint64>::max())));
	std::mt19937_64 rng(seed);
	std::size_t const n = 200 + std::size_t(rng() % 1800);
	std::size_t const m = 2 * n + std::size_t(rng() % (4 * n));
	// the preflow puts the whole source out-capacity on one excess, so the
	// widest rung stays sufficiently below 2^63 for any source degree here
	int64 const cap = rng() % 2 ? int64(1'000'000'000) : int64(1) << 50;
	std::vector<g::flow_arc<int64>> edges;
	for (std::size_t i = 0; i < m; ++i)
		edges.push_back({g::vertex_id(rng() % n), g::vertex_id(rng() % n), int64(rng() % uint64(cap + 1))});
	g::vertex_id const s = g::vertex_id(rng() % n);
	g::vertex_id t = g::vertex_id(rng() % n);
	while (t == s) t = g::vertex_id(rng() % n);

	auto const compact = g::max_flow_compact(n, edges, s, t);
	certify(n, edges, s, t, compact);
	REQUIRE(g::max_flow_compact_value(n, edges, s, t) == compact.value);
	auto const hl = g::max_flow(n, edges, s, t);
	REQUIRE(compact.value == hl.value);
	certify(n, edges, s, t, hl);
	auto const check = [&](g::max_flow_result<int64> const &r) {
		REQUIRE(r.value == hl.value);
		certify(n, edges, s, t, r);
	};
	check(ex::max_flow_by_edmonds_karp(n, edges, s, t));
	check(ex::max_flow_by_dinic(n, edges, s, t));
	check(ex::max_flow_by_isap(n, edges, s, t));
	check(ex::max_flow_by_capacity_scaling_edmonds_karp(n, edges, s, t));
	check(ex::max_flow_by_capacity_scaling_dinic(n, edges, s, t));
	REQUIRE(g::max_flow_value(n, edges, s, t) == hl.value);
}

TEST_CASE("max_flow: dyadic floating-point capacities are exact", "[graph]") {
	// These small eighth-integer capacities and their accumulated values fit
	// the significand, so the integer twin gives an exact certificate.
	auto seed = GENERATE(take(4, random(uint64(0), std::numeric_limits<uint64>::max())));
	std::mt19937_64 rng(seed);
	std::size_t const n = 2 + std::size_t(rng() % 10);
	std::size_t const m = std::size_t(rng() % 25);
	std::vector<g::flow_arc<double>> edges;
	std::vector<g::flow_arc<int64>> scaled;
	for (std::size_t i = 0; i < m; ++i) {
		auto const a = g::vertex_id(rng() % n), b = g::vertex_id(rng() % n);
		int64 const eighths = int64(rng() % 64);
		edges.push_back({a, b, double(eighths) / 8.0});
		scaled.push_back({a, b, eighths});
	}
	g::vertex_id const s = g::vertex_id(rng() % n);
	g::vertex_id t = g::vertex_id(rng() % n);
	while (t == s) t = g::vertex_id(rng() % n);

	double const want = double(g::max_flow(n, scaled, s, t).value) / 8.0;
	// The integer twin certifies every non-scaling contender exactly.
	auto const check = [&](g::max_flow_result<double> const &r) {
		REQUIRE(r.value == want);
		certify(n, edges, s, t, r);
	};
	check(g::max_flow(n, edges, s, t));
	check(g::max_flow_compact(n, edges, s, t));
	REQUIRE(g::max_flow_compact_value(n, edges, s, t) == want);
	check(ex::max_flow_by_edmonds_karp(n, edges, s, t));
	check(ex::max_flow_by_dinic(n, edges, s, t));
	check(ex::max_flow_by_isap(n, edges, s, t));
}

TEST_CASE("max_flow: canonical networks", "[graph]") {
	auto const run = []<typename Solve>(Solve const &solve)
		requires std::is_invocable_r_v<g::max_flow_result<int>, Solve const &, std::size_t,
									   std::vector<g::flow_arc<int>> const &, g::vertex_id, g::vertex_id>
	{
		std::vector<g::flow_arc<int>> path{{0, 1, 5}, {1, 2, 3}, {2, 3, 7}};
		auto const chain = solve(std::size_t(4), path, 0, 3);
		REQUIRE(chain.value == 3);
		REQUIRE(chain.edge_flow == std::vector<int>{3, 3, 3});
		certify(4, path, 0, 3, chain);

		std::vector<g::flow_arc<int>> par{{0, 1, 2}, {0, 1, 3}};
		auto const both = solve(std::size_t(2), par, 0, 1);
		REQUIRE(both.value == 5);
		REQUIRE(both.edge_flow == std::vector<int>{2, 3});
		certify(2, par, 0, 1, both);

		std::vector<g::flow_arc<int>> dia{{0, 1, 10}, {0, 2, 10}, {1, 2, 1}, {1, 3, 10}, {2, 3, 10}};
		auto const cross = solve(std::size_t(4), dia, 0, 3);
		REQUIRE(cross.value == 20);
		certify(4, dia, 0, 3, cross);

		std::vector<g::flow_arc<int>> split{{0, 1, 4}, {2, 3, 4}};
		auto const cut_off = solve(std::size_t(4), split, 0, 3);
		REQUIRE(cut_off.value == 0);
		REQUIRE(cut_off.edge_flow == std::vector<int>{0, 0});
		certify(4, split, 0, 3, cut_off);

		std::vector<g::flow_arc<int>> loops{{0, 0, 9}, {0, 1, 2}, {1, 0, 5}};
		auto const looped = solve(std::size_t(2), loops, 0, 1);
		REQUIRE(looped.value == 2);
		REQUIRE(looped.edge_flow[0] == 0);
		certify(2, loops, 0, 1, looped);

		std::vector<g::flow_arc<int>> bip{{0, 1, 1}, {0, 2, 1}, {0, 3, 1}, {1, 4, 1}, {1, 5, 1}, {2, 4, 1}, {3, 6, 1}, {4, 7, 1}, {5, 7, 1}, {6, 7, 1}};
		auto const match = solve(std::size_t(8), bip, 0, 7);
		REQUIRE(match.value == 3);
		certify(8, bip, 0, 7, match);
	};
	run([](std::size_t n, std::vector<g::flow_arc<int>> const &e, g::vertex_id s, g::vertex_id t) { return g::max_flow(n, e, s, t); });
	run([](std::size_t n, std::vector<g::flow_arc<int>> const &e, g::vertex_id s, g::vertex_id t) { return g::max_flow_compact(n, e, s, t); });
	run([](std::size_t n, std::vector<g::flow_arc<int>> const &e, g::vertex_id s, g::vertex_id t) { return ex::max_flow_by_edmonds_karp(n, e, s, t); });
	run([](std::size_t n, std::vector<g::flow_arc<int>> const &e, g::vertex_id s, g::vertex_id t) { return ex::max_flow_by_dinic(n, e, s, t); });
	run([](std::size_t n, std::vector<g::flow_arc<int>> const &e, g::vertex_id s, g::vertex_id t) { return ex::max_flow_by_isap(n, e, s, t); });
	run([](std::size_t n, std::vector<g::flow_arc<int>> const &e, g::vertex_id s, g::vertex_id t) { return ex::max_flow_by_capacity_scaling_edmonds_karp(n, e, s, t); });
	run([](std::size_t n, std::vector<g::flow_arc<int>> const &e, g::vertex_id s, g::vertex_id t) { return ex::max_flow_by_capacity_scaling_dinic(n, e, s, t); });
}

namespace {
	template<typename Capacity>
	concept feasible_flow_accepts = requires(std::vector<g::bounded_flow_arc<Capacity>> const &edges,
											 std::vector<Capacity> const &supply) { g::feasible_flow(2, edges, supply); };
}

TEST_CASE("max_flow: capacity sums that cannot be represented are rejected", "[graph]") {
	static_assert(feasible_flow_accepts<int>);
	static_assert(feasible_flow_accepts<long long>);
	static_assert(!feasible_flow_accepts<unsigned>);
	static_assert(!feasible_flow_accepts<unsigned long long>);

	long long const huge = 5'000'000'000'000'000'000LL;
	std::vector<g::flow_arc<long long>> const overflowing{{0, 1, huge}, {0, 2, huge}, {1, 3, 7}, {2, 3, 8}};
	REQUIRE(atl_test::aborts([&] { (void)g::max_flow(4, overflowing, 0, 3); }));
	REQUIRE(atl_test::aborts([&] { (void)g::max_flow_value(4, overflowing, 0, 3); }));
	long long const large = 4'000'000'000'000'000'000LL; // the sum still fits
	std::vector<g::flow_arc<long long>> const fitting{{0, 1, large}, {0, 2, large}, {1, 3, 7}, {2, 3, 8}};
	REQUIRE(g::max_flow(4, fitting, 0, 3).value == 15);
	REQUIRE(g::max_flow_value(4, fitting, 0, 3) == 15);
}

TEST_CASE("max_flow: million-vertex paths use heap storage", "[graph]") {
	g::vertex_id const n = 1'000'000;
	std::vector<g::flow_arc<int>> edges;
	edges.reserve(n - 1);
	for (g::vertex_id v = 1; v < n; ++v) edges.push_back({v - 1, v, 1});
	auto check = [&](g::max_flow_result<int> const &result) {
		REQUIRE(result.value == 1);
		REQUIRE(result.edge_flow.size() == edges.size());
		REQUIRE(std::ranges::all_of(result.edge_flow, [](int flow) { return flow == 1; }));
		REQUIRE(result.source_side.size() == n);
		REQUIRE(result.source_side.front() == 1);
		REQUIRE(result.source_side.back() == 0);
		certify(n, edges, 0, n - 1, result);
	};
	check(g::max_flow(n, edges, 0, n - 1));
	check(g::max_flow_compact(n, edges, 0, n - 1));
	REQUIRE(g::max_flow_compact_value(n, edges, 0, n - 1) == 1);
	REQUIRE(g::max_flow_value(n, edges, 0, n - 1) == 1);
	check(ex::max_flow_by_edmonds_karp(n, edges, 0, n - 1));
	check(ex::max_flow_by_dinic(n, edges, 0, n - 1));
	check(ex::max_flow_by_isap(n, edges, 0, n - 1));
	check(ex::max_flow_by_capacity_scaling_edmonds_karp(n, edges, 0, n - 1));
	check(ex::max_flow_by_capacity_scaling_dinic(n, edges, 0, n - 1));
}

namespace {
	/**
	 * @brief Cherkassky--Goldberg AK network: 4k+6 vertices, source 0, sink 1,
	 *        value 2k+3. Highest-first discharge alone sends one unit at a time
	 *        down its chains, so these sizes run the downward sweep rounds.
	 */
	[[nodiscard]] std::vector<g::flow_arc<int64>> ak_network(g::vertex_id k) {
		std::vector<g::flow_arc<int64>> arcs;
		auto const add = [&](g::vertex_id u, g::vertex_id v, int64 capacity) { arcs.push_back({u - 1, v - 1, capacity}); };
		for (g::vertex_id i = 0; i < k; ++i) {
			add(i + 3, i + 4, int64(k - i + 1));
			add(i + 3, k + 4, 1);
		}
		add(k + 3, 2 * k + 4, 1);
		add(k + 3, k + 4, 1);
		for (g::vertex_id i = k + 3; i <= 2 * k + 2; ++i) add(i + 1, i + 2, int64(k + 1));
		g::vertex_id const d = 2 * k + 4;
		for (g::vertex_id i = d; i <= 2 * k + d; ++i) add(i + 1, i + 2, int64(k));
		for (g::vertex_id i = 0; i < k; ++i) add(i + d + 1, 2 * k + 2 - i + d, 1);
		add(1, 3, 1000000);
		add(1, d + 1, 1000000);
		add(d, 2, 1000000);
		add(4 * k + 6, 2, 1000000);
		return arcs;
	}
}

TEST_CASE("max_flow: AK networks are certified after the downward sweep rounds", "[graph]") {
	for (g::vertex_id const k : {2u, 300u, 1000u}) {
		auto arcs = ak_network(k);
		std::size_t const n = 4 * std::size_t(k) + 6;
		for (int pass = 0; pass < 2; ++pass) {
			auto const result = g::max_flow(n, arcs, 0, 1);
			REQUIRE(result.value == 2 * int64(k) + 3);
			certify(n, arcs, 0, 1, result);
			auto const compact = g::max_flow_compact(n, arcs, 0, 1);
			REQUIRE(compact.value == result.value);
			certify(n, arcs, 0, 1, compact);
			REQUIRE(g::max_flow_compact_value(n, arcs, 0, 1) == result.value);
			REQUIRE(g::max_flow_value(n, arcs, 0, 1) == 2 * int64(k) + 3);
			std::ranges::reverse(arcs); // the same network in the opposite arc order
		}
	}
}

TEST_CASE("max_flow: excess behind a small cut drains back through its own region", "[graph]") {
	// The source floods a few vertices whose exits are narrow; the large random
	// remainder carries the flow on to the sink, so phase 2 works only near the source.
	std::mt19937 rng(20261216);
	for (int round = 0; round < 20; ++round) {
		g::vertex_id const front = 2 + rng() % 6, rest = 2000;
		std::size_t const n = 2 + front + rest;
		g::vertex_id const s = 0, t = g::vertex_id(n - 1);
		std::vector<g::flow_arc<int64>> arcs;
		for (g::vertex_id v = 1; v <= front; ++v) {
			arcs.push_back({s, v, 1'000'000});
			for (int k = 0; k < 3; ++k) arcs.push_back({v, g::vertex_id(1 + front + rng() % rest), int64(1 + rng() % 50)});
			if (v > 1) arcs.push_back({v, v - 1, int64(rng() % 1000)});
		}
		for (g::vertex_id v = 1 + front; v < t; ++v) {
			for (int k = 0; k < 6; ++k) arcs.push_back({v, g::vertex_id(1 + front + rng() % rest), int64(1 + rng() % 1000)});
			if (rng() % 4 == 0) arcs.push_back({v, t, int64(1 + rng() % 1000)});
		}
		auto const result = g::max_flow(n, arcs, s, t);
		certify(n, arcs, s, t, result);
		auto const compact = g::max_flow_compact(n, arcs, s, t);
		REQUIRE(compact.value == result.value);
		certify(n, arcs, s, t, compact);
		REQUIRE(g::max_flow_compact_value(n, arcs, s, t) == result.value);
		REQUIRE(result.value == ex::max_flow_by_dinic(n, arcs, s, t).value);
	}
}

TEST_CASE("max_flow: exact dyadic arithmetic at the double significand bound", "[graph]") {
	// Every capacity and the source sum, in eighths, is at most 2^53.
	double const half = 0x1p49;
	std::vector<g::flow_arc<double>> const edges{{0, 1, half}, {0, 2, half}, {1, 3, half}, {2, 3, half - 0.125}};
	auto const r = g::max_flow(4, edges, 0, 3);
	REQUIRE(r.value == 0x1p50 - 0.125);
	certify(4, edges, 0, 3, r);
	auto const compact = g::max_flow_compact(4, edges, 0, 3);
	REQUIRE(compact.value == r.value);
	certify(4, edges, 0, 3, compact);
	REQUIRE(g::max_flow_compact_value(4, edges, 0, 3) == r.value);
	REQUIRE(g::max_flow_value(4, edges, 0, 3) == r.value);
	REQUIRE(ex::max_flow_by_edmonds_karp(4, edges, 0, 3).value == r.value);
	REQUIRE(ex::max_flow_by_dinic(4, edges, 0, 3).value == r.value);
	REQUIRE(ex::max_flow_by_isap(4, edges, 0, 3).value == r.value);
}

TEST_CASE("max_flow: vertex and residual sizing checks precede allocation", "[graph]") {
	std::array<g::flow_arc<int>, 0> const empty{};
	REQUIRE(atl_test::aborts([&] { (void)g::max_flow(std::numeric_limits<std::size_t>::max(), empty, 0, 1); }));
	auto const excessive = std::views::iota(uint64(0), uint64(1) << 31)
						 | std::views::transform([](uint64) { return g::flow_arc<int>{0, 1, 1}; });
	REQUIRE(atl_test::aborts([&] { (void)g::max_flow(2, excessive, 0, 1); }));
}

namespace max_flow_audit {
	struct edge {
		unsigned from, to;
		int lower, capacity;
	};

	[[maybe_unused]] int capacity(edge const &) { return 0; }

	[[maybe_unused]] int lower(edge const &) { return 0; }
}

TEST_CASE("feasible flow: a lower-bounded self-loop leaves supplies unchanged", "[graph]") {
	int const bound = (std::numeric_limits<int>::max)();
	g::bounded_flow_arc<int> edges[]{{0, 0, 2, 2}, {1, 0, 0, bound}};
	auto result = g::feasible_flow(2, edges, {-bound, bound});
	REQUIRE(result);
	REQUIRE((*result)[0] == 2);
	REQUIRE((*result)[1] == bound);
}

TEST_CASE("feasible flow: edge validation precedes an unbalanced-supply return", "[graph]") {
	REQUIRE(atl_test::aborts([] { g::bounded_flow_arc<int> edges[]{{0,0,2,1}}; (void)g::feasible_flow(1,edges,{1}); }));
	REQUIRE(atl_test::aborts([] { g::flow_arc<int> edges[]{{0,1,1}}; (void)g::feasible_flow(1,edges,{1}); }));
}

TEST_CASE("flow reductions: unrelated ADL capacity and lower functions are ignored", "[graph]") {
	max_flow_audit::edge edges[]{{0, 1, 1, 2}};
	auto feasible = g::feasible_flow<int>(2, edges, {1, -1});
	REQUIRE(feasible);
	REQUIRE((*feasible)[0] == 1);
	REQUIRE(g::bounded_max_flow<int>(2, edges, 0, 1)->value == 2);
	REQUIRE(g::bounded_min_flow<int>(2, edges, 0, 1)->value == 1);
}

namespace {
	/** @brief Check both representations and both value paths against Edmonds-Karp. */
	template<typename F>
	void certify_compact(std::size_t n, std::vector<g::flow_arc<F>> const &edges, g::vertex_id source, g::vertex_id sink) {
		auto const reference = ex::max_flow_by_edmonds_karp(n, edges, source, sink);
		certify(n, edges, source, sink, reference);
		auto check = [&](auto const &result) {
			REQUIRE(result.value == reference.value);
			certify(n, edges, source, sink, result);
			for (std::size_t i = 0; i < edges.size(); ++i)
				if (edges[i].from == edges[i].to) REQUIRE(result.edge_flow[i] == 0);
		};
		check(g::max_flow(n, edges, source, sink));
		check(g::max_flow_compact(n, edges, source, sink));
		REQUIRE(g::max_flow_value(n, edges, source, sink) == reference.value);
		REQUIRE(g::max_flow_compact_value(n, edges, source, sink) == reference.value);
	}

	template<typename R>
	concept compact_accepts = requires(R const &edges) { g::max_flow_compact(2, edges, 0, 1); };

	template<typename R>
	concept compact_value_accepts = requires(R const &edges) { g::max_flow_compact_value(2, edges, 0, 1); };
}

static_assert(compact_accepts<std::vector<g::flow_arc<int>>>);
static_assert(!compact_accepts<std::forward_list<g::flow_arc<int>>>);
static_assert(!compact_value_accepts<std::forward_list<g::flow_arc<int>>>);
static_assert(!compact_accepts<std::vector<g::bounded_flow_arc<int>>>);
static_assert(!compact_accepts<std::vector<g::flow_arc<bool>>>);

TEST_CASE("max_flow: label-gap and compact certificates on random multigraphs", "[graph]") {
	std::mt19937_64 rng(20261219);
	for (int trial = 0; trial < 100; ++trial) {
		auto const n = std::size_t(2 + rng() % 180);
		std::vector<g::flow_arc<int64>> edges;
		for (std::size_t j = 0, m = rng() % (8 * n); j < m; ++j)
			edges.push_back({g::vertex_id(rng() % n), g::vertex_id(rng() % n), int64(rng() % (uint64(1) << (trial % 2 ? 45 : 4)))});
		auto const source = g::vertex_id(rng() % n);
		auto const sink = g::vertex_id((source + 1 + rng() % (n - 1)) % n);
		certify_compact(n, edges, source, sink);
		if (trial < 20) {
			std::vector<g::flow_arc<double>> dyadic;
			std::vector<g::flow_arc<float>> integral_float;
			for (auto const &edge : edges) {
				dyadic.push_back({edge.from, edge.to, double(edge.capacity % 64) / 8});
				integral_float.push_back({edge.from, edge.to, float(edge.capacity % 16)});
			}
			certify_compact(n, dyadic, source, sink);
			certify_compact(n, integral_float, source, sink);
		}
	}
}

TEST_CASE("max_flow: label-gap and compact certificates on structured networks", "[graph]") {
	auto check = [](atl_bench::max_flow_input input) {
		for (int order = 0; order < 2; ++order) {
			certify_compact(input.vertex_count, input.arcs, input.source, input.sink);
			std::ranges::reverse(input.arcs);
		}
	};
	check(atl_bench::washington_dinic_killer(258));
	check(atl_bench::washington_goldberg_killer(81));
	check(atl_bench::ak(300));
	check(atl_bench::ac(80, 13502460));
	check(atl_bench::washington_rlg(8, 40, 10000, 13502460));
	check(atl_bench::washington_line(40, 4, 12, 13502460));
	check(atl_bench::genrmf(4, 8, 1, 10000, 13502460));
	std::vector<g::flow_arc<int64>> edges{{0, 0, 17}, {0, 1, 1'000'000}, {1, 2, 1}, {2, 1, 9}, {0, 1, 0}};
	for (g::vertex_id v = 2; v < 1999; ++v) edges.push_back({v, v + 1, 100});
	certify_compact(2000, edges, 0, 1999);
	certify_compact<int64>(2, {}, 0, 1);
	certify_compact<int64>(6, {{0, 1, 0}, {0, 0, 3}, {2, 3, 5}, {4, 5, 0}}, 0, 5);
}

TEST_CASE("max_flow: compact ranges and widened arithmetic", "[graph]") {
	std::vector<g::flow_arc<int>> const edges{{0, 1, 10}, {1, 2, 4}, {0, 2, 2}};
	std::forward_list<g::flow_arc<int>> const forward(edges.begin(), edges.end());
	REQUIRE(g::max_flow<int64>(3, forward, 0, 2).value == 6);
	certify(3, edges, 0, 2, g::max_flow<int64>(3, forward, 0, 2));
	REQUIRE(g::max_flow_value<int64>(3, forward, 0, 2) == 6);
	auto const view = std::span(edges);
	REQUIRE(g::max_flow_compact<int64>(3, view, 0, 2).value == 6);
	certify(3, edges, 0, 2, g::max_flow_compact<int64>(3, view, 0, 2));
	REQUIRE(g::max_flow_compact_value<int64>(3, view, 0, 2) == 6);
	std::deque<g::flow_arc<int>> const noncontiguous(edges.begin(), edges.end());
	REQUIRE(g::max_flow_compact<int64>(3, noncontiguous, 0, 2).value == 6);
	certify(3, edges, 0, 2, g::max_flow_compact<int64>(3, noncontiguous, 0, 2));
	REQUIRE(g::max_flow_compact_value<int64>(3, noncontiguous, 0, 2) == 6);
	auto const by_value = edges | std::views::transform([](auto edge) { return edge; });
	REQUIRE(g::max_flow_compact<int64>(3, by_value, 0, 2).value == 6);
	certify(3, edges, 0, 2, g::max_flow_compact<int64>(3, by_value, 0, 2));
	REQUIRE(g::max_flow_compact_value<int64>(3, by_value, 0, 2) == 6);
	REQUIRE(g::max_flow_compact(2, std::vector<g::flow_arc<int>>{{0, 1, 3}}, 0, 1).edge_flow == std::vector<int>{3});

	atl::int128 const huge = atl::int128(1) << 90;
	certify_compact<atl::int128>(4, {{0, 1, huge}, {0, 2, huge}, {1, 3, huge - 1}, {2, 3, huge}}, 0, 3);
}

TEST_CASE("max_flow: compact and default share asserted preconditions", "[graph]") {
	std::array<g::flow_arc<int>, 0> const empty{};
	REQUIRE(atl_test::aborts([&] { (void)g::max_flow(2, empty, 0, 0); }));
	REQUIRE(atl_test::aborts([&] { (void)g::max_flow_value(2, empty, 0, 0); }));
	REQUIRE(atl_test::aborts([&] { (void)g::max_flow_compact(2, empty, 0, 0); }));
	REQUIRE(atl_test::aborts([&] { (void)g::max_flow_compact_value(2, empty, 0, 0); }));
	REQUIRE(atl_test::aborts([&] { (void)g::max_flow_compact((std::numeric_limits<std::size_t>::max)(), empty, 0, 1); }));
	REQUIRE(atl_test::aborts([&] { (void)g::max_flow_compact_value((std::numeric_limits<std::size_t>::max)(), empty, 0, 1); }));
	auto const excessive = std::views::iota(uint64(0), uint64(1) << 31)
						 | std::views::transform([](uint64) { return g::flow_arc<int>{0, 1, 1}; });
	REQUIRE(atl_test::aborts([&] { (void)g::max_flow_compact(2, excessive, 0, 1); }));
	REQUIRE(atl_test::aborts([&] { (void)g::max_flow_compact_value(2, excessive, 0, 1); }));
	std::vector<g::flow_arc<int>> const invalid{{0, 2, 1}};
	REQUIRE(atl_test::aborts([&] { (void)g::max_flow_compact(2, invalid, 0, 1); }));
	REQUIRE(atl_test::aborts([&] { (void)g::max_flow_compact_value(2, invalid, 0, 1); }));
	std::vector<g::flow_arc<int>> const negative{{0, 1, -1}};
	REQUIRE(atl_test::aborts([&] { (void)g::max_flow_compact(2, negative, 0, 1); }));
	REQUIRE(atl_test::aborts([&] { (void)g::max_flow_compact_value(2, negative, 0, 1); }));
	int64 const huge = 5'000'000'000'000'000'000LL;
	std::vector<g::flow_arc<int64>> const overflowing{{0, 1, huge}, {0, 2, huge}, {1, 3, 7}, {2, 3, 8}};
	REQUIRE(atl_test::aborts([&] { (void)g::max_flow_compact(4, overflowing, 0, 3); }));
	REQUIRE(atl_test::aborts([&] { (void)g::max_flow_compact_value(4, overflowing, 0, 3); }));
}

namespace residual_capacity_audit {
	/** @brief Lower-bounded edge accessed entirely through graph_traits. */
	struct edge {
		g::vertex_id start, finish; ///< Endpoints.
		unsigned minimum, maximum;	///< Capacity bounds.
	};
}

template<>
struct atl::graph::graph_traits<residual_capacity_audit::edge> {
	/** @brief Source endpoint. */
	static constexpr auto source(residual_capacity_audit::edge const &e) { return e.start; }

	/** @brief Target endpoint. */
	static constexpr auto target(residual_capacity_audit::edge const &e) { return e.finish; }

	/** @brief Upper bound. */
	static constexpr auto capacity(residual_capacity_audit::edge const &e) { return e.maximum; }

	/** @brief Lower bound. */
	static constexpr auto lower(residual_capacity_audit::edge const &e) { return e.minimum; }
};

TEST_CASE("residual_capacity: directions, self-loops, bounds and computation types", "[graph]") {
	constexpr g::flow_arc<int> plain{1, 2, 9};
	static_assert(g::residual_capacity(plain, 4, 1) == 5);
	static_assert(g::residual_capacity(plain, 4, 2) == 4);
	static_assert(std::same_as<decltype(g::residual_capacity<int64>(plain, 4, 1)), int64>);
	REQUIRE(g::residual_capacity(plain, 9, 1) == 0);
	REQUIRE(g::residual_capacity(plain, 0, 2) == 0);
	constexpr g::flow_arc<int> loop{1, 1, 9};
	static_assert(g::residual_capacity(loop, 4, 1) == 5);
	constexpr g::bounded_flow_arc<int> bounded{1, 2, 3, 9};
	static_assert(g::residual_capacity(bounded, 4, 1) == 5);
	static_assert(g::residual_capacity(bounded, 4, 2) == 1);
	constexpr g::bounded_flow_arc<int> bounded_loop{1, 1, 3, 9};
	static_assert(g::residual_capacity(bounded_loop, 4, 1) == 5);
	constexpr residual_capacity_audit::edge adapted{1, 2, 3, 9};
	static_assert(g::residual_capacity<int64>(adapted, 4, 1) == 5);
	static_assert(g::residual_capacity<int64>(adapted, 4, 2) == 1);
	constexpr g::bounded_flow_arc<unsigned> wide{1, 2, 3'000'000'000u, 4'000'000'000u};
	static_assert(g::residual_capacity<int64>(wide, int64(3'500'000'000), 1) == 500'000'000);
	static_assert(g::residual_capacity<int64>(wide, int64(3'500'000'000), 2) == 500'000'000);
	constexpr g::flow_arc<double> floating{0, 1, 1.5};
	static_assert(g::residual_capacity(floating, 0.5, 0) == 1.0);
	static_assert(g::residual_capacity(floating, 0.5, 1) == 0.5);
	REQUIRE(atl_test::aborts([&] { (void)g::residual_capacity(plain, 4, 0); }));
}

static_assert([] {
	std::array<g::flow_arc<int>, 3> const edges{{{0, 1, 9}, {1, 2, 3}, {0, 2, 2}}};
	auto const result = g::max_flow_compact(3, edges, 0, 2);
	return result.value == 5 && result.source_side[0] && !result.source_side[2]
		&& result.edge_flow[0] == 3 && result.edge_flow[1] == 3 && result.edge_flow[2] == 2
		&& g::max_flow_compact_value(3, edges, 0, 2) == 5;
}());
