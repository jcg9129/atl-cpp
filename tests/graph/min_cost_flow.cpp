#include <atl/experimental/graph/min_cost_flow_variants.hpp>
#include <atl/graph/max_flow.hpp>
#include <atl/graph/min_cost_flow.hpp>
#include <atl/graph/min_cost_flow_capacity_scaling.hpp>
#include <atl/graph/min_cost_flow_cost_scaling.hpp>
#include <algorithm>
#include <catch2/catch.hpp>
#include <cstddef>
#include <limits>
#include <optional>
#include <random>
#include <ranges>
#include <utility>
#include <vector>
#include "../expect_abort.hpp"

namespace g = atl::graph;
namespace ex = atl::experimental;
using atl::int64;
using atl::uint32;
using atl::uint64;

namespace {
	/** @brief Min-cost flow is doubly certifying: feasibility + maximum value (the
	 * max_flow cross-check) + the dual (non-negative reduced costs on every
	 * residual arc proves cost-optimality by LP duality). */
	void certify(std::size_t n, std::vector<g::flow_arc<int64, int64>> const &edges, g::vertex_id s,
				 g::vertex_id t, g::min_cost_flow_result<int64, int64> const &r,
				 int64 limit = std::numeric_limits<int64>::max()) {
		REQUIRE(r.edge_flow.size() == edges.size());

		std::vector<int64> net(n, 0);
		int64 cost = 0;
		for (std::size_t i = 0; i < edges.size(); ++i) {
			REQUIRE(r.edge_flow[i] >= 0);
			REQUIRE(r.edge_flow[i] <= edges[i].capacity);
			net[edges[i].from] -= r.edge_flow[i];
			net[edges[i].to] += r.edge_flow[i];
			cost += r.edge_flow[i] * edges[i].cost;
		}
		for (g::vertex_id v = 0; v < n; ++v)
			if (v != s && v != t) REQUIRE(net[v] == 0);
		REQUIRE(net[t] == r.value);
		REQUIRE(cost == r.cost);

		std::vector<g::flow_arc<int64>> plain;
		for (auto const &e : edges) plain.push_back({e.from, e.to, e.capacity});
		REQUIRE(r.value == std::min(limit, g::max_flow_value(n, plain, s, t)));

		auto const potential = g::min_cost_flow_potentials(n, edges, r.edge_flow);
		REQUIRE(potential.size() == n);
		for (std::size_t i = 0; i < edges.size(); ++i) {
			auto const reduced = edges[i].cost + potential[edges[i].from] - potential[edges[i].to];
			if (r.edge_flow[i] < edges[i].capacity) REQUIRE(reduced >= 0);
			if (r.edge_flow[i] > 0) REQUIRE(-reduced >= 0);
		}
	}
}

static_assert(g::cost_capacitated_edge<g::flow_arc<int, int>>);
static_assert(!g::cost_capacitated_edge<g::flow_arc<int>>);
static_assert(g::capacitated_edge<g::flow_arc<int, int>>);
static_assert(!g::bounded_capacitated_edge<g::flow_arc<int, int>>);
static_assert(g::bounded_capacitated_edge<g::bounded_flow_arc<int, int>>);

TEST_CASE("min_cost_flow: random networks are certified optimal", "[graph]") {
	auto seed = GENERATE(take(10, random(uint64(0), std::numeric_limits<uint64>::max())));
	std::mt19937_64 rng(seed);
	std::size_t const n = 2 + std::size_t(rng() % 10);
	std::size_t const m = std::size_t(rng() % 24);
	bool const negatives = rng() % 2 != 0;
	std::vector<g::flow_arc<int64, int64>> edges;
	for (std::size_t i = 0; i < m; ++i) {
		auto a = g::vertex_id(rng() % n), b = g::vertex_id(rng() % n);
		if (negatives && a == b) continue;
		if (negatives && a > b) std::swap(a, b); // index-ordered: no cycles at all
		edges.push_back({a, b, int64(rng() % 9), int64(rng() % 21) - (negatives ? 10 : 0)});
	}
	g::vertex_id const s = g::vertex_id(rng() % n);
	g::vertex_id t = g::vertex_id(rng() % n);
	while (t == s) t = g::vertex_id(rng() % n);

	auto const oracle = ex::min_cost_max_flow_by_spfa(n, edges, s, t);
	certify(n, edges, s, t, oracle);

	auto const library = g::min_cost_max_flow(n, edges, s, t);
	REQUIRE(library.value == oracle.value);
	REQUIRE(library.cost == oracle.cost);
	certify(n, edges, s, t, library);

	int64 const limit = int64(rng() % 6);
	auto const capped = ex::min_cost_max_flow_by_spfa(n, edges, s, t, limit);
	certify(n, edges, s, t, capped, limit);
	auto const library_capped = g::min_cost_max_flow(n, edges, s, t, limit);
	REQUIRE(library_capped.value == capped.value);
	REQUIRE(library_capped.cost == capped.cost);
	certify(n, edges, s, t, library_capped, limit);
}

TEST_CASE("min_cost_flow: the race contenders agree with the library simplex", "[graph]") {
	// Different pricing orders may select different optima; certify both witnesses.
	// Mixed sizes exercise deep reattachments.
	auto seed = GENERATE(take(40, random(uint64(0), std::numeric_limits<uint64>::max())));
	std::mt19937_64 rng(seed);
	std::size_t const n = 2 + std::size_t(rng() % (rng() % 4 == 0 ? 400 : 12));
	std::size_t const m = std::size_t(rng() % (4 * n + 10));
	std::vector<g::flow_arc<int64, int64>> edges;
	for (std::size_t i = 0; i < m; ++i) {
		auto a = g::vertex_id(rng() % n), b = g::vertex_id(rng() % n);
		if (a == b) continue;
		if (a > b) std::swap(a, b); // acyclic, so cost scaling's precondition holds with negative costs
		edges.push_back({a, b, int64(rng() % 20), int64(rng() % 61) - 20});
	}
	g::vertex_id const s = g::vertex_id(rng() % n);
	g::vertex_id t = g::vertex_id(rng() % n);
	while (t == s) t = g::vertex_id(rng() % n);
	auto const library = g::min_cost_max_flow(n, edges, s, t);

	auto const partial = g::min_cost_max_flow_by_cost_scaling(n, edges, s, t);
	REQUIRE(partial.value == library.value);
	REQUIRE(partial.cost == library.cost);
	certify(n, edges, s, t, partial);

	auto const scaled = ex::min_cost_max_flow_by_cost_scaling_price_update(n, edges, s, t);
	REQUIRE(scaled.value == library.value);
	REQUIRE(scaled.cost == library.cost);
	certify(n, edges, s, t, scaled);

	std::vector<int64> b(n, 0);
	for (std::size_t k = 0; k < n; ++k) { // a feasible b-flow: route random units along edges
		if (edges.empty()) break;
		auto const &e = edges[std::size_t(rng() % edges.size())];
		int64 const units = e.capacity ? int64(rng() % uint64(e.capacity + 1)) : 0;
		b[e.from] += units;
		b[e.to] -= units;
	}
	auto with_reward = edges;
	with_reward.push_back({t, s, 1000, -100000});
	auto const agree = [&](std::vector<g::flow_arc<int64, int64>> const &net, std::vector<int64> const &supply) {
		auto const want = g::detail::network_simplex(n, net, supply);
		auto const got = ex::detail::network_simplex_by_adjacency(n, net, supply);
		REQUIRE(want.has_value() == got.has_value());
		if (want) {
			auto const check = [&](std::vector<int64> const &flow) {
				REQUIRE(flow.size() == net.size());
				std::vector<int64> divergence(n, 0);
				int64 objective = 0;
				auto const potential = g::min_cost_flow_potentials(n, net, flow);
				for (std::size_t a = 0; a < net.size(); ++a) {
					REQUIRE(flow[a] >= 0);
					REQUIRE(flow[a] <= net[a].capacity);
					divergence[net[a].from] += flow[a];
					divergence[net[a].to] -= flow[a];
					objective += flow[a] * net[a].cost;
					auto const rc = net[a].cost + potential[net[a].from] - potential[net[a].to];
					if (flow[a] < net[a].capacity) REQUIRE(rc >= 0);
					if (flow[a] > 0) REQUIRE(rc <= 0);
				}
				REQUIRE(divergence == supply);
				return objective;
			};
			REQUIRE(check(*want) == check(*got));
		}
	};
	agree(edges, b);
	agree(with_reward, std::vector<int64>(n, 0));
}

TEST_CASE("min_cost_flow: canonical networks", "[graph]") {
	std::vector<g::flow_arc<int64, int64>> par{{0, 1, 2, 1}, {0, 1, 3, 5}};
	auto const both = ex::min_cost_max_flow_by_spfa(std::size_t(2), par, 0, 1);
	REQUIRE(both.value == 5);
	REQUIRE(both.cost == 2 * 1 + 3 * 5);
	auto const two = ex::min_cost_max_flow_by_spfa(std::size_t(2), par, 0, 1, int64(2));
	REQUIRE(two.value == 2);
	REQUIRE(two.cost == 2);

	std::vector<g::flow_arc<int64, int64>> dia{
		{0, 1, 5, 1}, {0, 2, 5, 10}, {1, 3, 5, 1}, {2, 3, 5, 10}};
	auto const cheap = ex::min_cost_max_flow_by_spfa(std::size_t(4), dia, 0, 3);
	REQUIRE(cheap.value == 10);
	REQUIRE(cheap.cost == 5 * 2 + 5 * 20);
	certify(4, dia, 0, 3, cheap);

	std::vector<g::flow_arc<int64, int64>> neg{{0, 1, 4, -3}, {1, 2, 4, 1}};
	auto const bonus = ex::min_cost_max_flow_by_spfa(std::size_t(3), neg, 0, 2);
	REQUIRE(bonus.value == 4);
	REQUIRE(bonus.cost == 4 * (-3) + 4 * 1);
	certify(3, neg, 0, 2, bonus);

	auto const none =
		ex::min_cost_max_flow_by_spfa(std::size_t(3), std::vector<g::flow_arc<int64, int64>>{{0, 1, 4, 2}}, 0, 2);
	REQUIRE(none.value == 0);
	REQUIRE(none.cost == 0);
}

TEST_CASE("min_cost_flow: negative cycles are saturated", "[graph]") {
	// 1 -> 2 -> 1 is a negative cycle (total -3) off the s-t path; the
	// optimum must run 4 units around it even though s-t flow ignores it
	std::vector<g::flow_arc<int64, int64>> edges{
		{0, 1, 2, 1}, {1, 2, 4, -5}, {2, 1, 4, 2}, {1, 3, 2, 1}};
	auto const r = g::min_cost_max_flow(std::size_t(4), edges, 0, 3);
	REQUIRE(r.value == 2);
	REQUIRE(r.edge_flow == std::vector<int64>{2, 4, 4, 2});
	REQUIRE(r.cost == 2 * 1 + 4 * (-5) + 4 * 2 + 2 * 1);
	auto const potential = g::min_cost_flow_potentials(std::size_t(4), edges, r.edge_flow);
	for (std::size_t i = 0; i < edges.size(); ++i) {
		auto const rc = edges[i].cost + potential[edges[i].from] - potential[edges[i].to];
		if (r.edge_flow[i] < edges[i].capacity) REQUIRE(rc >= 0);
		if (r.edge_flow[i] > 0) REQUIRE(rc <= 0);
	}
}

namespace {
	/** @brief b-flow optimality is certified without an oracle: bounds + exact
	 * divergence prove feasibility, and the dual (rc >= 0 off the upper
	 * bound, rc <= 0 off the lower) proves optimality by LP duality. */
	void certify_b_flow(std::size_t n, std::vector<g::bounded_flow_arc<int64, int64>> const &edges,
						std::vector<int64> const &b,
						g::min_cost_flow_result<int64, int64> const &r) {
		REQUIRE(r.edge_flow.size() == edges.size());
		std::vector<int64> divergence(n, 0);
		int64 cost = 0;
		for (std::size_t i = 0; i < edges.size(); ++i) {
			REQUIRE(r.edge_flow[i] >= edges[i].lower);
			REQUIRE(r.edge_flow[i] <= edges[i].capacity);
			divergence[edges[i].from] += r.edge_flow[i];
			divergence[edges[i].to] -= r.edge_flow[i];
			cost += r.edge_flow[i] * edges[i].cost;
		}
		for (g::vertex_id v = 0; v < n; ++v) REQUIRE(divergence[v] == b[v]);
		REQUIRE(cost == r.cost);
		auto const potential = g::min_cost_flow_potentials(n, edges, r.edge_flow);
		for (std::size_t i = 0; i < edges.size(); ++i) {
			auto const rc = edges[i].cost + potential[edges[i].from] - potential[edges[i].to];
			if (r.edge_flow[i] < edges[i].capacity) REQUIRE(rc >= 0);
			if (r.edge_flow[i] > edges[i].lower) REQUIRE(rc <= 0);
		}
	}
}

static_assert(g::cost_capacitated_edge<g::bounded_flow_arc<int64, int64>>);
static_assert(g::bounded_capacitated_edge<g::bounded_flow_arc<int64, int64>>);

TEST_CASE("min_cost_feasible_flow: witnessed instances are certified optimal", "[graph]") {
	auto seed = GENERATE(take(10, random(uint64(0), std::numeric_limits<uint64>::max())));
	std::mt19937_64 rng(seed);
	std::size_t const n = 2 + std::size_t(rng() % 10);
	std::size_t const m = std::size_t(rng() % 24);
	// build a witness flow first, then derive bounds and supplies from it:
	// feasibility is guaranteed by construction
	std::vector<g::bounded_flow_arc<int64, int64>> edges;
	std::vector<int64> b(n, 0);
	for (std::size_t i = 0; i < m; ++i) {
		auto const from = g::vertex_id(rng() % n), to = g::vertex_id(rng() % n);
		int64 const witness = int64(rng() % 7);
		int64 const lower = witness <= 0 ? 0 : int64(rng() % (witness + 1));
		int64 const capacity = witness + int64(rng() % 7);
		edges.push_back({from, to, lower, capacity, int64(rng() % 21) - 10});
		b[from] += witness;
		b[to] -= witness;
	}
	auto const r = g::min_cost_feasible_flow(n, edges, b);
	REQUIRE(r.has_value());
	certify_b_flow(n, edges, b, *r);
}

TEST_CASE("min_cost_feasible_flow: canonical and infeasible", "[graph]") {
	// forced expensive path: supply 3 at 0, demand 3 at 2, lower bound 2
	// forces the detour
	std::vector<g::bounded_flow_arc<int64, int64>> chain{
		{0, 2, 0, 3, 1}, {0, 1, 2, 5, 3}, {1, 2, 0, 5, 3}};
	auto const forced = g::min_cost_feasible_flow(std::size_t(3), chain, std::vector<int64>{3, 0, -3});
	REQUIRE(forced.has_value());
	REQUIRE(forced->edge_flow == std::vector<int64>{1, 2, 2});
	REQUIRE(forced->cost == 1 + 2 * 3 + 2 * 3);
	REQUIRE(forced->value == 3);
	certify_b_flow(3, chain, {3, 0, -3}, *forced);

	// zero b with a profitable (negative) cycle: the optimum is not the zero flow
	std::vector<g::bounded_flow_arc<int64, int64>> loop{{0, 1, 0, 4, -2}, {1, 0, 0, 4, 1}};
	auto const cycle = g::min_cost_feasible_flow(std::size_t(2), loop, std::vector<int64>{0, 0});
	REQUIRE(cycle.has_value());
	REQUIRE(cycle->edge_flow == std::vector<int64>{4, 4});
	REQUIRE(cycle->cost == -4);
	certify_b_flow(2, loop, {0, 0}, *cycle);

	REQUIRE(!g::min_cost_feasible_flow(std::size_t(2), loop, std::vector<int64>{1, 0}).has_value());
	std::vector<g::bounded_flow_arc<int64, int64>> dry{{0, 1, 0, 5, 1}};
	REQUIRE(!g::min_cost_feasible_flow(std::size_t(3), dry, std::vector<int64>{1, 0, -1}).has_value());
	std::vector<g::bounded_flow_arc<int64, int64>> stuck{{0, 1, 3, 5, 1}};
	REQUIRE(!g::min_cost_feasible_flow(std::size_t(2), stuck, std::vector<int64>{1, -1}).has_value());
	auto const empty = g::min_cost_feasible_flow(
		std::size_t(2), std::vector<g::bounded_flow_arc<int64, int64>>{}, std::vector<int64>{0, 0});
	REQUIRE(empty.has_value());
	REQUIRE(empty->cost == 0);
}

TEST_CASE("min_cost_flow: several unbounded source edges do not overflow", "[graph]") {
	long long const unbounded = 1LL << 62;
	std::vector<g::flow_arc<long long, long long>> const edges{
		{0, 1, unbounded, 1}, {0, 2, unbounded, 2}, {1, 3, 7, 1}, {2, 3, 8, 1}};
	auto const r = g::min_cost_max_flow(4, edges, 0, 3);
	REQUIRE(r.value == 15);
	REQUIRE(r.cost == 7 * 2 + 8 * 3);
	REQUIRE(r.edge_flow == std::vector<long long>{7, 8, 7, 8});
	auto const limited = g::min_cost_max_flow(4, edges, 0, 3, 10LL);
	REQUIRE(limited.value == 10);
	REQUIRE(limited.cost == 7 * 2 + 3 * 3);
}

TEST_CASE("min-cost flow: bad input is asserted at entry", "[graph]") {
	std::vector<g::flow_arc<long long, long long>> const out_of_range{{0, 1, 4, 1}, {1, 9, 4, 1}};
	std::vector<g::flow_arc<long long, long long>> const negative{{0, 1, 4, 1}, {1, 2, -1, 1}};
	REQUIRE(atl_test::aborts([&] { (void)g::min_cost_max_flow(3, out_of_range, 0, 2); }));
	REQUIRE(atl_test::aborts([&] { (void)g::min_cost_max_flow(3, negative, 0, 2); }));
	REQUIRE(atl_test::aborts([&] { (void)g::min_cost_max_flow(3, std::vector<g::flow_arc<long long, long long>>{{0, 2, 4, 1}}, 0, 2, -1LL); }));
	std::vector<long long> const b{1, 0, -1};
	REQUIRE(atl_test::aborts([&] { (void)g::min_cost_feasible_flow(3, out_of_range, b); }));
	REQUIRE(atl_test::aborts([&] { (void)g::min_cost_feasible_flow(3, negative, b); }));
}

struct renamed_cost_arc {
	uint32 tail, head;
	int64 cap, price;
};

template<>
struct atl::graph::graph_traits<renamed_cost_arc> {
	static vertex_id source(renamed_cost_arc const &e) { return e.tail; }

	static vertex_id target(renamed_cost_arc const &e) { return e.head; }

	static int64 capacity(renamed_cost_arc const &e) { return e.cap; }

	static int64 cost(renamed_cost_arc const &e) { return e.price; }
};

static_assert(g::cost_capacitated_edge_list<std::vector<renamed_cost_arc>>);

TEST_CASE("min_cost_flow: the scaling variants read endpoints through graph_traits", "[graph]") {
	std::vector<renamed_cost_arc> const edges{{0, 1, 5, 1}, {0, 2, 4, 3}, {1, 2, 2, 1}, {1, 3, 3, 4}, {2, 3, 6, 2}, {0, 3, 1, 9}};
	std::vector<g::flow_arc<int64, int64>> plain;
	for (auto const &e : edges) plain.push_back({e.tail, e.head, e.cap, e.price});
	auto const want = g::min_cost_max_flow(std::size_t(4), plain, 0, 3);
	auto const scaled = g::min_cost_max_flow_by_capacity_scaling(std::size_t(4), edges, 0, 3);
	auto const cost_scaled = g::min_cost_max_flow_by_cost_scaling(std::size_t(4), edges, 0, 3);
	REQUIRE(scaled.value == want.value);
	REQUIRE(scaled.cost == want.cost);
	REQUIRE(cost_scaled.value == want.value);
	REQUIRE(cost_scaled.cost == want.cost);
}

TEST_CASE("min_cost_flow: the SPFA oracle and zkw assert on a negative cycle", "[graph]") {
	std::vector<g::flow_arc<int64, int64>> const cycle{{0, 1, 1, -1}, {1, 0, 1, -1}};
	CHECK(atl_test::aborts([&] { (void)ex::min_cost_max_flow_by_spfa(std::size_t(2), cycle, 0, 1); }));
	CHECK(atl_test::aborts([&] { (void)ex::min_cost_max_flow_by_zkw(std::size_t(2), cycle, 0, 1); }));
	CHECK(atl_test::aborts([&] { (void)ex::min_cost_max_flow_by_dijkstra(std::size_t(2), cycle, 0, 1); }));
}

TEST_CASE("min_cost_flow: costs near the documented n^2 max|cost| bound stay exact", "[graph]") {
	std::mt19937_64 rng(212);
	std::size_t const n = 50, m = 600;
	std::vector<g::flow_arc<int64, int64>> edges;
	for (std::size_t i = 0; i < m; ++i) {
		auto const a = g::vertex_id(rng() % n), b = g::vertex_id(rng() % n);
		edges.push_back({a, b, int64(1 + rng() % 3), int64(90'000'000'000'000) + int64(rng() % 10'000'000'000'000)});
	}
	auto const r = g::min_cost_max_flow(n, edges, 0, 1);
	certify(n, edges, 0, 1, r);
	auto const oracle = ex::min_cost_max_flow_by_spfa(n, edges, 0, 1);
	REQUIRE(r.value == oracle.value);
	REQUIRE(r.cost == oracle.cost);
}

TEST_CASE("min_cost_flow: a cost past the bound is asserted, not wrapped", "[graph]") {
	std::vector<g::flow_arc<int64, int64>> const edges{{0, 1, 1, int64(1) << 61}, {1, 2, 1, 1}};
	CHECK(atl_test::aborts([&] { (void)g::min_cost_max_flow(std::size_t(3), edges, 0, 2); }));
	CHECK(atl_test::aborts(
		[&] { (void)g::min_cost_feasible_flow(std::size_t(3), edges, std::vector<int64>{1, 0, -1}); }));
	std::vector<g::flow_arc<int64, int64>> const fitting{{0, 1, 1, int64(1) << 40}, {1, 2, 1, 1}};
	CHECK(g::min_cost_max_flow(std::size_t(3), fitting, 0, 2).value == 1);
}

namespace {
	template<typename Cost>
	concept min_cost_accepts = requires(std::vector<g::flow_arc<int, int>> const &edges) {
		g::min_cost_max_flow<void, Cost>(std::size_t(2), edges, 0u, 1u);
	};

	template<typename Capacity>
	concept min_cost_accepts_capacity = requires(std::vector<g::flow_arc<Capacity, int>> const &edges) {
		g::min_cost_max_flow(std::size_t(2), edges, 0u, 1u);
	};

	template<typename Flow>
	concept feasible_min_cost_accepts = requires(std::vector<g::flow_arc<int, int>> const &edges) {
		g::min_cost_feasible_flow<Flow>(std::size_t(2), edges, std::vector<Flow>(2));
	};
}

static_assert(min_cost_accepts<int64> && min_cost_accepts<double> && !min_cost_accepts<unsigned>);
static_assert(feasible_min_cost_accepts<int64> && !feasible_min_cost_accepts<uint32>);
static_assert(!min_cost_accepts_capacity<uint32> && min_cost_accepts_capacity<int>);

TEST_CASE("min-cost feasibility accepts supplies through the signed capacity bound", "[graph]") {
	int64 const amount = std::numeric_limits<int64>::max();
	std::vector<g::flow_arc<int64, int64>> const edges{{0, 1, amount, 0}};
	auto const r = g::min_cost_feasible_flow(2, edges, std::vector<int64>{amount, -amount});
	REQUIRE(r.has_value());
	REQUIRE(r->value == amount);
	REQUIRE(r->edge_flow[0] == amount);
	REQUIRE(r->cost == 0);
}

TEST_CASE("zkw uses heap frames on a million-vertex path", "[graph]") {
	uint32 const count = 1'000'000;
	std::vector<g::flow_arc<int64, int64>> edges;
	edges.reserve(count - 1);
	for (uint32 v = 1; v < count; ++v) edges.push_back({v - 1, v, 1, 1});
	auto const r = ex::min_cost_max_flow_by_zkw(count, edges, 0, count - 1);
	REQUIRE(r.value == 1);
	REQUIRE(r.cost == count - 1);
	REQUIRE(std::ranges::all_of(r.edge_flow, [](int64 value) { return value == 1; }));
}

TEST_CASE("min-cost flow rejects objective and supply overflow without wrapping", "[graph]") {
	int64 const cap = std::numeric_limits<int64>::max();
	REQUIRE(atl_test::aborts([&] {
		(void)g::min_cost_max_flow(2, std::vector<g::flow_arc<int64, int64>>{{0, 1, cap, 2}}, 0, 1);
	}));
	REQUIRE(atl_test::aborts([&] {
		(void)g::min_cost_feasible_flow(3, std::vector<g::flow_arc<int64, int64>>{}, std::vector<int64>{cap, 1, -cap});
	}));
	atl::int128 const wide = atl::int128(1) << 80;
	std::vector<g::flow_arc<int, atl::int128>> const edges{{0, 1, 2, wide}, {1, 2, 2, -wide / 2}};
	auto const r = g::min_cost_max_flow(3, edges, 0, 2);
	REQUIRE(r.cost == wide);
	REQUIRE(g::min_cost_flow_potentials(3, edges, r.edge_flow).size() == 3);
}

TEST_CASE("cost certificates honor negative lower bounds with representable residuals", "[graph]") {
	std::vector<g::bounded_flow_arc<int64, int64>> const edges{{0, 1, -2, 3, 1}};
	auto const p = g::min_cost_flow_potentials(2, edges, std::vector<int64>{-2});
	REQUIRE(1 + p[0] - p[1] >= 0);
	std::vector<g::bounded_flow_arc<int64, int64>> const overflowing{{0, 1, -1, std::numeric_limits<int64>::max(), 0}};
	REQUIRE(atl_test::aborts([&] { (void)g::min_cost_flow_potentials(2, overflowing, std::vector<int64>{-1}); }));
	REQUIRE(atl_test::aborts([&] { (void)g::min_cost_feasible_flow(2, edges, std::vector<int64>{-2, 2}); }));
}

TEST_CASE("simplex costs at the checked arithmetic threshold remain exact", "[graph]") {
	int64 const feasible_cost = std::numeric_limits<int64>::max() / 5 / 3 - 1;
	std::vector<g::flow_arc<int, int64>> const feasible{{0, 1, 1, feasible_cost}};
	REQUIRE(g::min_cost_feasible_flow(2, feasible, std::vector<int>{1, -1})->cost == feasible_cost);
	int64 const maximum_cost = (feasible_cost - 1) / 2;
	std::vector<g::flow_arc<int, int64>> const maximum{{0, 1, 1, maximum_cost}};
	REQUIRE(g::min_cost_max_flow(2, maximum, 0, 1).cost == maximum_cost);
	REQUIRE(atl_test::aborts([&] {
		(void)g::min_cost_feasible_flow(2, std::vector<g::flow_arc<int, int64>>{{0, 1, 1, feasible_cost + 1}}, std::vector<int>{1, -1});
	}));
	REQUIRE(atl_test::aborts([&] {
		(void)g::min_cost_max_flow(2, std::vector<g::flow_arc<int, int64>>{{0, 1, 1, maximum_cost + 1}}, 0, 1);
	}));
}

TEST_CASE("min-cost flow represents the finite floating capacity bound exactly", "[graph]") {
	double const capacity = std::numeric_limits<double>::max();
	std::vector<g::flow_arc<double, double>> const edges{{0, 1, capacity, 0}};
	auto const r = g::min_cost_max_flow(2, edges, 0, 1);
	REQUIRE(r.value == capacity);
	REQUIRE(r.edge_flow[0] == capacity);
	REQUIRE(r.cost == 0);
	REQUIRE(g::min_cost_flow_potentials(2, edges, r.edge_flow) == std::vector<double>{0, 0});
}

TEST_CASE("cost scaling checks the absolute scaled cost", "[graph]") {
	std::vector<g::flow_arc<int, int64>> const edges{{0, 1, 1, std::numeric_limits<int64>::lowest() / 4}};
	REQUIRE(atl_test::aborts([&] { (void)ex::min_cost_max_flow_by_cost_scaling(3, edges, 0, 2); }));
}

TEST_CASE("min_cost_flow: degenerate cyclic supply problems match exhaustive optima", "[graph]") {
	// Tiny capacities make exhaustive enumeration cheap, including infeasible
	// supplies, zero-capacity arcs, parallel arcs and negative self-loops.
	std::mt19937 rng(73);
	for (int trial = 0; trial < 80; ++trial) {
		std::vector<g::flow_arc<int64, int64>> edges;
		for (int a = 0; a < 7; ++a)
			edges.push_back({uint32(rng() % 4), uint32(rng() % 4), int64(rng() % 3), int64(rng() % 5) - 2});
		std::vector<int64> b(4, 0);
		for (std::size_t v = 0; v < 3; ++v) {
			b[v] = int64(rng() % 5) - 2;
			b[3] -= b[v];
		}
		std::optional<int64> optimum;
		std::vector<int64> candidate(edges.size(), 0);
		while (true) {
			std::vector<int64> divergence(4, 0);
			int64 objective = 0;
			for (std::size_t a = 0; a < edges.size(); ++a) {
				divergence[edges[a].from] += candidate[a];
				divergence[edges[a].to] -= candidate[a];
				objective += candidate[a] * edges[a].cost;
			}
			if (divergence == b && (!optimum || objective < *optimum)) optimum = objective;
			std::size_t a = 0;
			while (a < edges.size() && candidate[a] == edges[a].capacity) candidate[a++] = 0;
			if (a == edges.size()) break;
			++candidate[a];
		}
		auto const result = g::min_cost_feasible_flow(4, edges, b);
		REQUIRE(result.has_value() == optimum.has_value());
		if (result) {
			REQUIRE(result->cost == *optimum);
			std::vector<g::bounded_flow_arc<int64, int64>> bounded;
			for (auto const &e : edges) bounded.push_back({e.from, e.to, 0, e.capacity, e.cost});
			certify_b_flow(4, bounded, b, *result);
		}
	}
}

TEST_CASE("min_cost_flow: a supply sum of max(Flow) stays feasible", "[graph]") {
	// Root throughput reaches max(Flow) exactly; an artificial arc saturated
	// along itself must not leave the tree and strand its flow.
	int const top = std::numeric_limits<int>::max();
	std::vector<g::flow_arc<int, int64>> const edges{
		{0, 0, 0, 0}, {2, 1, top, 0}, {2, 2, 0, 0}, {1, 2, top, 0}, {0, 2, top, 0}, {1, 2, top, 0}, {2, 0, top, -1}, {0, 1, 0, 0}, {0, 0, 0, 0}, {1, 0, 0, 0}, {1, 0, 0, 0}, {2, 0, top, 0}, {2, 2, top, 0}, {2, 2, 0, 0}};
	auto const result = g::min_cost_feasible_flow(3, edges, std::vector<int>{0, -top, top});
	REQUIRE(result.has_value());
	REQUIRE(result->value == top);
	REQUIRE(result->cost == -int64(top));
}

TEST_CASE("partial augment cost scaling certifies cyclic random networks and limits", "[graph]") {
	std::mt19937_64 rng(0x1979);
	for (int trial = 0; trial < 240; ++trial) {
		std::size_t const n = 2 + std::size_t(rng() % 29);
		std::vector<g::flow_arc<int64, int64>> edges;
		for (std::size_t a = 0, m = std::size_t(rng() % (6 * n)); a < m; ++a)
			edges.push_back({uint32(rng() % n), uint32(rng() % n), int64(rng() % 12), int64(rng() % 51) - 25});
		uint32 const s = uint32(rng() % n), t = uint32((s + 1 + rng() % (n - 1)) % n);
		int64 const limit = trial % 3 == 0 ? std::numeric_limits<int64>::max() : int64(rng() % 21);
		auto const expected = g::min_cost_max_flow(n, edges, s, t, limit);
		auto const actual = g::min_cost_max_flow_by_cost_scaling(n, edges, s, t, limit);
		REQUIRE(actual.value == expected.value);
		REQUIRE(actual.cost == expected.cost);
		certify(n, edges, s, t, actual, limit);
	}
}

TEST_CASE("partial augment cost scaling handles loops parallel arcs and disconnected terminals", "[graph]") {
	std::vector<g::flow_arc<int64, int64>> const edges{
		{0, 1, 0, -20}, {0, 1, 3, -4}, {0, 1, 2, 7}, {1, 2, 9, 1}, {0, 0, 3, -9}, {1, 1, 2, 0}, {2, 2, 4, 8}, {3, 4, 2, -5}, {4, 3, 2, 1}};
	for (int64 const limit : {int64(0), int64(2), int64(100)}) {
		auto const expected = g::min_cost_max_flow(6, edges, 0, 2, limit);
		auto const actual = g::min_cost_max_flow_by_cost_scaling(6, edges, 0, 2, limit);
		REQUIRE(actual.value == expected.value);
		REQUIRE(actual.cost == expected.cost);
		certify(6, edges, 0, 2, actual, limit);
	}
	auto const disconnected = g::min_cost_max_flow_by_cost_scaling(6, edges, 0, 5);
	REQUIRE(disconnected.value == 0);
	REQUIRE(disconnected.cost == g::min_cost_max_flow(6, edges, 0, 5).cost);
	certify(6, edges, 0, 5, disconnected);
	std::vector<g::flow_arc<int64, int64>> const empty;
	certify(2, empty, 0, 1, g::min_cost_max_flow_by_cost_scaling(2, empty, 0, 1));
	// The shared s-t API requires distinct terminals, even when disconnected.
	REQUIRE(atl_test::aborts([&] { (void)g::min_cost_max_flow_by_cost_scaling(6, edges, 5, 5); }));
}

TEST_CASE("partial augment cost scaling checks its arithmetic bound", "[graph]") {
	int64 const bound = std::numeric_limits<int64>::max() / 128 / 3 / 3;
	for (int64 const sign : {int64(-1), int64(1)}) {
		std::vector<g::flow_arc<int64, int64>> const edges{{0, 1, 1, sign * (bound - 1)}};
		auto const actual = g::min_cost_max_flow_by_cost_scaling(2, edges, 0, 1);
		REQUIRE(actual.value == 1);
		REQUIRE(actual.cost == edges[0].cost);
		certify(2, edges, 0, 1, actual);
		REQUIRE(actual.cost == g::min_cost_max_flow(2, edges, 0, 1).cost);
		std::vector<g::flow_arc<int64, int64>> const outside{{0, 1, 1, sign * bound}};
		REQUIRE(atl_test::aborts([&] { (void)g::min_cost_max_flow_by_cost_scaling(2, outside, 0, 1); }));
	}
	std::vector<g::flow_arc<int64, int64>> const lowest{{0, 1, 1, std::numeric_limits<int64>::lowest()}};
	REQUIRE(atl_test::aborts([&] { (void)g::min_cost_max_flow_by_cost_scaling(2, lowest, 0, 1); }));
}

TEST_CASE("partial augment cost scaling certifies a broad zero-cost supply region", "[graph]") {
	std::vector<g::flow_arc<int64, int64>> edges;
	for (uint32 v = 1; v <= 12; ++v) {
		edges.push_back({0, v, 3, 0});
		edges.push_back({v, v + 12, 4, int64(v) - 8});
		edges.push_back({v + 12, 25, 3, int64(v % 3)});
		edges.push_back({v, v % 12 + 1, 2, -1});
	}
	for (int64 const limit : {int64(5), int64(100)}) {
		auto const actual = g::min_cost_max_flow_by_cost_scaling(26, edges, 0, 25, limit);
		auto const expected = g::min_cost_max_flow(26, edges, 0, 25, limit);
		REQUIRE(actual.value == expected.value);
		REQUIRE(actual.cost == expected.cost);
		certify(26, edges, 0, 25, actual, limit);
	}
}

TEST_CASE("capacity scaling: random cyclic multigraphs are certified", "[graph][capacity_scaling]") {
	std::mt19937_64 rng(0xcab5ca1e);
	for (int trial = 0; trial < 300; ++trial) {
		std::size_t const n = 2 + std::size_t(rng() % 40);
		g::vertex_id const source = g::vertex_id(rng() % n);
		g::vertex_id sink = g::vertex_id(rng() % n);
		while (sink == source) sink = g::vertex_id(rng() % n);
		std::vector<g::flow_arc<int64, int64>> edges;
		std::size_t const m = std::size_t(rng() % (5 * n));
		for (std::size_t a = 0; a < m; ++a)
			edges.push_back({g::vertex_id(rng() % n), g::vertex_id(rng() % n), int64(rng() % 1025), int64(rng() % 64) - 32});
		for (int64 const limit : {int64(0), int64(1), int64(257), (std::numeric_limits<int64>::max)()}) {
			CAPTURE(trial, n, limit);
			auto const want = g::min_cost_max_flow(n, edges, source, sink, limit);
			auto const got = g::min_cost_max_flow_by_capacity_scaling(n, edges, source, sink, limit);
			REQUIRE(got.value == want.value);
			REQUIRE(got.cost == want.cost);
			certify(n, edges, source, sink, got, limit);
		}
	}
}

TEST_CASE("capacity scaling: ordered witness and disconnected terminals", "[graph][capacity_scaling]") {
	std::vector<g::flow_arc<int64, int64>> const edges{
		{0, 0, 99, 0}, {0, 1, 0, 1}, {0, 1, 3, 5}, {0, 1, 2, 1}, {1, 1, 99, 7}, {1, 2, 5, 2}, {2, 0, 8, 0}, {3, 3, 1000, 0}};
	auto const got = g::min_cost_max_flow_by_capacity_scaling(4, edges, 0, 2, int64(4));
	REQUIRE(got.edge_flow == std::vector<int64>{0, 0, 2, 2, 0, 4, 0, 0});
	certify(4, edges, 0, 2, got, 4);
	for (auto const &net : {edges, std::vector<g::flow_arc<int64, int64>>{}}) {
		auto const none = g::min_cost_max_flow_by_capacity_scaling(4, net, 0, 3);
		REQUIRE(none.value == 0);
		REQUIRE(none.cost == 0);
		certify(4, net, 0, 3, none);
	}
}

TEST_CASE("capacity scaling: checked arithmetic boundaries", "[graph][capacity_scaling]") {
	using atl::int32;
	std::vector<g::flow_arc<int64, int64>> const maximum{{0, 1, (std::numeric_limits<int64>::max)(), 0}};
	auto const maximum_result = g::min_cost_max_flow_by_capacity_scaling(2, maximum, 0, 1);
	REQUIRE(maximum_result.value == (std::numeric_limits<int64>::max)());
	certify(2, maximum, 0, 1, maximum_result);
	int32 constexpr flow_bound = (std::numeric_limits<int32>::max)();
	// Several source arcs at the capacity bound: the default limit caps their sum.
	std::vector<g::flow_arc<int32, int64>> const capacious{{0, 1, flow_bound, 1}, {0, 1, flow_bound, 2}};
	auto const full = g::min_cost_max_flow_by_capacity_scaling(2, capacious, 0, 1);
	REQUIRE(full.value == flow_bound);
	REQUIRE(full.cost == int64(flow_bound));
	REQUIRE(full.edge_flow == std::vector<int32>{flow_bound, 0});
	// Exercise the sufficient potential bound with a wider library oracle.
	int32 constexpr cost_bound = flow_bound / 16 / 3 - 1;
	std::vector<g::flow_arc<int64, int32>> const expensive{{0, 1, 1, cost_bound}};
	auto const at_bound = g::min_cost_max_flow_by_capacity_scaling(2, expensive, 0, 1);
	auto const oracle = g::min_cost_max_flow<int64, int64>(2, expensive, 0, 1);
	REQUIRE(at_bound.value == oracle.value);
	REQUIRE(at_bound.cost == oracle.cost);
	REQUIRE(at_bound.edge_flow == oracle.edge_flow);
	REQUIRE(atl_test::aborts([&] {
		std::vector<g::flow_arc<int64, int32>> const too_costly{{0, 1, 1, int32(cost_bound + 1)}};
		(void)g::min_cost_max_flow_by_capacity_scaling(2, too_costly, 0, 1);
	}));
	REQUIRE(atl_test::aborts([&] {
		std::vector<g::flow_arc<int64, int32>> const product{{0, 1, 60, cost_bound}};
		(void)g::min_cost_max_flow_by_capacity_scaling(2, product, 0, 1);
	}));
	REQUIRE(atl_test::aborts([&] {
		std::vector<g::flow_arc<int64, int32>> const sum{{0, 1, 30, cost_bound}, {0, 1, 30, cost_bound}};
		(void)g::min_cost_max_flow_by_capacity_scaling(2, sum, 0, 1);
	}));
}

TEST_CASE("capacity scaling: invalid inputs assert", "[graph][capacity_scaling]") {
	using edges = std::vector<g::flow_arc<int64, int64>>;
	for (auto const &net : {edges{{0, 2, 1, 0}}, edges{{0, 1, -1, 0}}})
		REQUIRE(atl_test::aborts([&] { (void)g::min_cost_max_flow_by_capacity_scaling(2, net, 0, 1); }));
	REQUIRE(atl_test::aborts([&] { (void)g::min_cost_max_flow_by_capacity_scaling(2, edges{}, 0, 0); }));
	REQUIRE(atl_test::aborts([&] { (void)g::min_cost_max_flow_by_capacity_scaling(2, edges{}, 0, 1, int64(-1)); }));
}

namespace min_cost_audit {
	struct edge {
		unsigned from, to;
		int lower, capacity, cost;
	};

	[[maybe_unused]] int capacity(edge const &) { return 0; }

	[[maybe_unused]] int lower(edge const &) { return 0; }

	[[maybe_unused]] int cost(edge const &) { return 0; }

	using arc_type = g::flow_arc<int, int>;

	struct stop {
		arc_type const *position;

		friend bool operator!=(arc_type const *it, stop s) { return it != s.position; }
	};

	struct edges {
		arc_type data[2]{{0, 1, 1, 1}, {0, 1, 1, 2}};

		arc_type const *begin() const { return data; }

		stop end() const { return {data + 1}; }

		friend arc_type const *end(edges const &range) { return range.data + 2; }
	};
}

TEST_CASE("min-cost flow: CPO iteration observes every edge", "[graph]") {
	min_cost_audit::edges edges;
	auto result = g::min_cost_max_flow(2, edges, 0, 1);
	REQUIRE(result.value == 2);
	REQUIRE(result.cost == 3);
	REQUIRE(result.edge_flow.size() == 2);
	REQUIRE(g::max_flow(2, edges, 0, 1).value == 2);
	auto capacity_scaled = g::min_cost_max_flow_by_capacity_scaling(2, edges, 0, 1);
	REQUIRE(capacity_scaled.value == 2);
	REQUIRE(capacity_scaled.cost == 3);
	auto cost_scaled = g::min_cost_max_flow_by_cost_scaling(2, edges, 0, 1);
	REQUIRE(cost_scaled.value == 2);
	REQUIRE(cost_scaled.cost == 3);
	auto feasible = g::feasible_flow(2, edges, {2, -2});
	REQUIRE(feasible);
	REQUIRE(*feasible == std::vector<int>{1, 1});
}

TEST_CASE("min-cost flow: customization calls ignore unrelated ADL functions", "[graph]") {
	min_cost_audit::edge edges[]{{0, 1, 1, 2, 3}};
	auto result = g::min_cost_feasible_flow<int, int>(2, edges, {2, -2});
	REQUIRE(result);
	REQUIRE(result->cost == 6);
	REQUIRE(result->edge_flow[0] == 2);
}

TEST_CASE("min-cost feasible flow: validate edges before returning unbalanced supplies", "[graph]") {
	REQUIRE(atl_test::aborts([] { g::bounded_flow_arc<int,int> edges[]{{0,0,2,1,0}}; (void)g::min_cost_feasible_flow(1,edges,{1}); }));
	REQUIRE(atl_test::aborts([] { g::flow_arc<int,int> edges[]{{0,1,1,0}}; (void)g::min_cost_feasible_flow(1,edges,{1}); }));
}

TEST_CASE("min-cost feasible flow: shifted positive supplies must fit Flow", "[graph]") {
	REQUIRE(atl_test::aborts([] {
		using flow = atl::int16;
		using edge = g::bounded_flow_arc<flow, long long>;
		constexpr flow amount = 16384;
		std::vector<edge> edges;
		for (unsigned v = 0; v < 8; v += 2) {
			edges.push_back({v + 1, v, amount, amount, 0});
			if (v != 0) {
				edges.push_back({v, 0, 0, amount, -1});
				edges.push_back({1, v + 1, 0, amount, -1});
			}
		}
		(void)g::min_cost_feasible_flow(8, edges, std::vector<flow>(8));
	}));
}

TEST_CASE("min-cost simplex: floating supplies may equal the lowest value", "[graph]") {
	float const amount = (std::numeric_limits<float>::max)();
	g::flow_arc<float, float> edges[]{{0, 1, amount, 0}};
	auto result = g::min_cost_feasible_flow(2, edges, {amount, -amount});
	REQUIRE(result);
	REQUIRE(result->value == amount);
	REQUIRE(result->cost == 0);
	REQUIRE(result->edge_flow[0] == amount);
}

TEST_CASE("min-cost feasible flow: a fixed self-loop does not shift supplies", "[graph]") {
	int const bound = (std::numeric_limits<int>::max)();
	g::bounded_flow_arc<int, int> edges[]{{0, 0, 2, 2, 0}, {1, 0, 0, bound, 0}};
	auto result = g::min_cost_feasible_flow(2, edges, {-bound, bound});
	REQUIRE(result);
	REQUIRE(result->edge_flow == std::vector<int>{2, bound});
	REQUIRE(result->cost == 0);
}
