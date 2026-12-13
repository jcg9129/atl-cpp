#include <atl/graph/min_cost_flow.hpp>
#include <atl/graph/min_cost_flow_capacity_scaling.hpp>
#include <atl/graph/min_cost_flow_cost_scaling.hpp>
#include <atl/types/alias.hpp>
#include <array>
#include <catch2/catch.hpp>
#include <cstddef>
#include <limits>
#include <random>
#include <vector>
#include "../expect_abort.hpp"

namespace g = atl::graph;

namespace {
	template<bool capacity_scaling, typename F, typename C>
	auto solve(std::size_t n, std::vector<g::flow_arc<F, C>> const &edges, g::vertex_id s, g::vertex_id t,
			   F limit = (std::numeric_limits<F>::max)()) {
		if constexpr (capacity_scaling)
			return g::min_cost_max_flow_by_capacity_scaling(n, edges, s, t, limit);
		else
			return g::min_cost_max_flow_by_cost_scaling(n, edges, s, t, limit);
	}

	// Widen the independent conservation/objective checks and dual certificate.
	// The simplex oracle has stricter internal cost bounds than capacity scaling.
	template<typename F, typename C>
	void certify(std::size_t n, std::vector<g::flow_arc<F, C>> const &edges, g::vertex_id s, g::vertex_id t,
				 g::min_cost_flow_result<F, C> const &got, F limit) {
		using W = atl::int128;
		auto const want = g::min_cost_max_flow<F, W>(n, edges, s, t, limit);
		REQUIRE(got.value == want.value);
		REQUIRE(W(got.cost) == want.cost);
		REQUIRE(got.edge_flow.size() == edges.size());
		auto const pi = g::min_cost_flow_potentials<F, W>(n, edges, got.edge_flow);
		std::vector<W> divergence(n, 0);
		W objective = 0;
		for (std::size_t i = 0; i < edges.size(); ++i) {
			auto const &e = edges[i];
			F const f = got.edge_flow[i];
			REQUIRE(f >= 0);
			REQUIRE(f <= e.capacity);
			divergence[e.from] += W(f);
			divergence[e.to] -= W(f);
			objective += W(f) * W(e.cost);
			W const reduced = W(e.cost) + pi[e.from] - pi[e.to];
			if (f < e.capacity) REQUIRE(reduced >= 0);
			if (f > 0) REQUIRE(reduced <= 0);
		}
		REQUIRE(objective == W(got.cost));
		for (std::size_t v = 0; v < n; ++v)
			REQUIRE(divergence[v] == (v == s ? W(got.value) : v == t ? -W(got.value)
																	 : W(0)));
	}

	template<bool capacity_scaling, typename F, typename C>
	void random_networks() {
		std::mt19937_64 rng(0x73c05ca1e);
		for (int trial = 0; trial < 180; ++trial) {
			std::size_t const n = 2 + std::size_t(rng() % 35);
			g::vertex_id const s = g::vertex_id(rng() % n), t = g::vertex_id((s + 1 + rng() % (n - 1)) % n);
			std::vector<g::flow_arc<F, C>> edges;
			for (std::size_t i = 0, m = std::size_t(rng() % (8 * n)); i < m; ++i)
				edges.push_back({g::vertex_id(rng() % n), g::vertex_id(rng() % n), F(rng() % 260), C(C(rng() % 51) - C(25))});
			// Always include a negative cycle, a zero-capacity arc and parallel arcs.
			edges.push_back({s, t, F(7), C(-4)});
			edges.push_back({t, s, F(9), C(1)});
			edges.push_back({s, t, F(0), C(-5)});
			for (F const limit : {F(0), F(1), F(257), (std::numeric_limits<F>::max)()}) {
				CAPTURE(trial, n, limit, capacity_scaling);
				certify(n, edges, s, t, solve<capacity_scaling>(n, edges, s, t, limit), limit);
			}
		}
	}

	template<bool capacity_scaling, typename F>
	void special_networks() {
		using C = F;
		std::vector<g::flow_arc<F, C>> const edges{
			{0, 1, 0, -20}, {0, 1, 3, -4}, {0, 1, 2, 7}, {1, 2, 9, 1}, {0, 0, 3, -9}, {1, 1, 2, 0}, {2, 2, 4, 8}, {3, 4, 2, -5}, {4, 3, 2, 1}, {4, 4, 3, -2}};
		for (F const limit : {F(0), F(2), F(100)}) {
			certify(6, edges, 0, 2, solve<capacity_scaling>(6, edges, 0, 2, limit), limit);
			certify(6, edges, 0, 5, solve<capacity_scaling>(6, edges, 0, 5, limit), limit);
		}
		std::vector<g::flow_arc<F, C>> const empty;
		certify(2, empty, 0, 1, solve<capacity_scaling>(2, empty, 0, 1), (std::numeric_limits<F>::max)());
		for (auto const &bad : {std::vector<g::flow_arc<F, C>>{{0, 2, 1, 0}}, {{0, 1, -1, 0}}, {{0, 1, 1, std::numeric_limits<C>::lowest()}}})
			REQUIRE(atl_test::aborts([&] { (void)solve<capacity_scaling>(2, bad, 0, 1); }));
		REQUIRE(atl_test::aborts([&] { (void)solve<capacity_scaling>(2, empty, 0, 0); }));
		REQUIRE(atl_test::aborts([&] { (void)solve<capacity_scaling>(2, empty, 0, 1, F(-1)); }));
		REQUIRE(atl_test::aborts([&] { (void)solve<capacity_scaling>(2, empty, 0, 2); }));
	}
}

TEMPLATE_TEST_CASE("public scaling solvers certify negative cyclic networks", "[graph][min_cost_flow_scaling]", atl::int32, atl::int64) {
	random_networks<false, TestType, TestType>();
	random_networks<true, TestType, TestType>();
	special_networks<false, TestType>();
	special_networks<true, TestType>();
}

TEMPLATE_TEST_CASE("public scaling solvers enforce numeric bounds", "[graph][min_cost_flow_scaling]", atl::int32, atl::int64) {
	using F = TestType;
	using C = TestType;
	F const full = (std::numeric_limits<F>::max)();
	std::vector<g::flow_arc<F, C>> const maximum{{0, 1, full, 0}};
	certify(2, maximum, 0, 1, solve<false>(2, maximum, 0, 1), full);
	certify(2, maximum, 0, 1, solve<true>(2, maximum, 0, 1), full);

	C const cost_bound = (std::numeric_limits<C>::max)() / C(128) / C(3) / C(3);
	for (C const sign : {C(-1), C(1)}) {
		std::vector<g::flow_arc<F, C>> const at_bound{{0, 1, 1, C(sign * (cost_bound - 1))}};
		certify(2, at_bound, 0, 1, solve<false>(2, at_bound, 0, 1), full);
		std::vector<g::flow_arc<F, C>> const beyond{{0, 1, 1, C(sign * cost_bound)}};
		REQUIRE(atl_test::aborts([&] { (void)solve<false>(2, beyond, 0, 1); }));
	}
	// Products and input-order partial sums are checked separately.
	for (auto const &overflow : {std::vector<g::flow_arc<F, C>>{{0, 1, 2000, C(cost_bound - 1)}},
								 {{0, 1, 800, C(cost_bound - 1)}, {0, 1, 800, C(cost_bound - 1)}}})
		REQUIRE(atl_test::aborts([&] { (void)solve<false>(2, overflow, 0, 1); }));
	std::vector<g::flow_arc<F, C>> const source_sum{{0, 1, full, 1}, {0, 1, full, 1}};
	REQUIRE(atl_test::aborts([&] { (void)solve<false>(2, source_sum, 0, 1); }));
	// An infinite negative arc is forbidden even on a self-loop.
	for (auto const &bad : {std::vector<g::flow_arc<F, C>>{{0, 1, full, -1}}, {{0, 0, full, -1}}, {{0, 1, F(full - 1), -1}, {0, 1, 2, -1}}, {{0, 1, F(full - 1), -1}, {2, 1, 2, -1}}})
		REQUIRE(atl_test::aborts([&] { (void)solve<true>(3, bad, 0, 2); }));

	// Both negative-capacity sums may reach max(F) exactly. A zero limit keeps
	// terminal injection separate; the optimal negative circulation is retained.
	std::vector<g::flow_arc<F, C>> const saturated{{0, 1, F(full - 1), -1}, {0, 1, 1, -1}, {1, 0, full, 0}};
	certify(2, saturated, 0, 1, solve<true>(2, saturated, 0, 1, F(0)), F(0));
	// Cost scaling can also reach the exact negative objective bound.
	std::vector<g::flow_arc<F, C>> const loop{{1, 1, full, -1}};
	certify(2, loop, 0, 1, solve<false>(2, loop, 0, 1), full);

	C const reward_bound = C(((std::numeric_limits<C>::max)() - 1) / 2);
	std::vector<g::flow_arc<F, C>> const costly{{0, 1, 1, reward_bound}};
	certify(2, costly, 0, 1, solve<true>(2, costly, 0, 1), full);
	// A negative cost can put a reduced closure cost exactly at max(C).
	C const negative_bound = C(((std::numeric_limits<C>::max)() - 1) / 3);
	std::vector<g::flow_arc<F, C>> const negative{{0, 1, 1, C(-negative_bound)}};
	certify(2, negative, 0, 1, solve<true>(2, negative, 0, 1), full);
	std::vector<g::flow_arc<F, C>> const too_costly{{0, 1, 1, C(reward_bound + 1)}};
	REQUIRE(atl_test::aborts([&] { (void)solve<true>(2, too_costly, 0, 1); }));
	for (auto const &overflow : {std::vector<g::flow_arc<F, C>>{{0, 1, 3, reward_bound}},
								 {{0, 1, 2, reward_bound}, {0, 1, 2, reward_bound}}})
		REQUIRE(atl_test::aborts([&] { (void)solve<true>(2, overflow, 0, 1); }));
}
