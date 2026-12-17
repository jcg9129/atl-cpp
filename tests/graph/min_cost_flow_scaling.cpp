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
	// The wider oracle also accepts costs at the scaling solvers' boundaries.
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

	C const reward_bound = C((std::numeric_limits<C>::max)() / C(16) / C(3) - 1);
	std::vector<g::flow_arc<F, C>> const costly{{0, 1, 1, reward_bound}};
	certify(2, costly, 0, 1, solve<true>(2, costly, 0, 1), full);
	std::vector<g::flow_arc<F, C>> const negative{{0, 1, 1, C(-reward_bound)}};
	certify(2, negative, 0, 1, solve<true>(2, negative, 0, 1), full);
	std::vector<g::flow_arc<F, C>> const too_costly{{0, 1, 1, C(reward_bound + 1)}};
	REQUIRE(atl_test::aborts([&] { (void)solve<true>(2, too_costly, 0, 1); }));
	for (auto const &overflow : {std::vector<g::flow_arc<F, C>>{{0, 1, 60, reward_bound}},
								 {{0, 1, 30, reward_bound}, {0, 1, 30, reward_bound}}})
		REQUIRE(atl_test::aborts([&] { (void)solve<true>(2, overflow, 0, 1); }));
}

TEMPLATE_TEST_CASE("capacity scaling bounds negative initialization and closure prices", "[graph][min_cost_flow_scaling]", atl::int32, atl::int64) {
	using C = TestType;
	using E = g::flow_arc<C, C>;
	C const full = (std::numeric_limits<C>::max)();
	// The review reproducer passed the former reward-only entry check and
	// overflowed a potential addition after the initial circulation solve.
	C const old_bound = C((full - 1) / 3);
	std::vector<E> const repro{{0, 1, 0, 0}, {1, 0, 0, old_bound}, {0, 2, 1, C(-old_bound)}};
	REQUIRE(atl_test::aborts([&] { (void)solve<true>(3, repro, 0, 1, C(1)); }));
	C const bound = C(full / C(16) / C(4) - 1);
	for (C const sign : {C(-1), C(1)}) {
		std::vector<E> const at_bound{{0, 1, 0, 0}, {1, 0, 0, bound}, {0, 2, 1, C(sign * bound)}};
		certify(3, at_bound, 0, 1, solve<true>(3, at_bound, 0, 1, C(1)), C(1));
		std::vector<E> const cyclic{{0, 2, 1, C(-bound)}, {2, 0, 1, 0}, {2, 1, 1, bound}, {1, 1, 1, C(-bound)}};
		certify(3, cyclic, 0, 1, solve<true>(3, cyclic, 0, 1, C(1)), C(1));
		std::vector<E> const beyond{{0, 1, 1, C(sign * (bound + 1))}};
		REQUIRE(atl_test::aborts([&] { (void)solve<true>(3, beyond, 0, 1, C(1)); }));
	}
}

TEMPLATE_TEST_CASE("cost scaling caps source injection before its value-only pass", "[graph][min_cost_flow_scaling]", atl::int32, atl::int64) {
	using F = TestType;
	F const full = (std::numeric_limits<F>::max)();
	// Three vertices in the zero-cost source region, out of sixteen, select
	// the value-only path. Its source-capacity sum exceeds max(F), while
	// the bottleneck and the objective products fit even with Cost=Flow.
	std::vector<g::flow_arc<F, F>> const edges{{0, 1, F(full - 2), 0}, {0, 2, F(full / 4 * 3), 0}, {1, 15, 1, 1}, {2, 15, 1, 1}};
	for (F const limit : {F(0), F(1), F(2)})
		certify(16, edges, 0, 15, solve<false>(16, edges, 0, 15, limit), limit);
	// The original int32-capacity reproducer also works with wider costs.
	std::vector<g::flow_arc<atl::int32, atl::int64>> const repro{{0, 1, 2147483645, 1}, {0, 2, 1606722641, 1}, {1, 3, 1, 0}, {2, 3, 1, 0}};
	certify(4, repro, 0, 3, solve<false>(4, repro, 0, 3, atl::int32(1)), atl::int32(1));
}

TEST_CASE("cost scaling skips cost bounds for zero-cost networks", "[graph][min_cost_flow_scaling]") {
	for (std::size_t const n : {std::size_t(4096), std::size_t(40000)}) {
		// The larger case also exceeds what n+1 can represent in int16 Cost.
		std::vector<g::flow_arc<atl::int32, atl::int16>> const edges{{0, g::vertex_id(n - 1), 7, 0}, {1, 2, 3, 0}, {2, 1, 3, 0}, {1, 1, 2, 0}};
		for (atl::int32 const limit : {0, 4, 10})
			certify(n, edges, 0, g::vertex_id(n - 1), solve<false>(n, edges, 0, g::vertex_id(n - 1), limit), limit);
	}
	std::vector<g::flow_arc<atl::int32, atl::int32>> const repro{{0, 4095, 1, 0}};
	certify(4096, repro, 0, 4095, solve<false>(4096, repro, 0, 4095, atl::int32(1)), atl::int32(1));
}

TEST_CASE("scaling objectives allow saturated zero-cost cycles with wide arithmetic", "[graph][min_cost_flow_scaling]") {
	using F = atl::int32;
	using C = atl::int64;
	std::vector<g::flow_arc<F, C>> const capacity_repro{{0, 1, 1814111227, 20}, {1, 0, 2147483645, 0}, {1, 0, 1390987679, -20}, {1, 1, 2, -20}, {0, 1, 0, 14}};
	auto const capacity = solve<true>(2, capacity_repro, 1, 0, F(0));
	certify(2, capacity_repro, 1, 0, capacity, F(0));
	REQUIRE(capacity.cost == -40);
	std::vector<g::flow_arc<F, C>> const cost_repro{{2, 1, 2147483646, -20}, {1, 2, 2147483645, 20}};
	auto const cost = solve<false>(3, cost_repro, 0, 2, F(0));
	certify(3, cost_repro, 0, 2, cost, F(0));
	REQUIRE(cost.cost == 0);
	// These witnesses may retain a zero-cost cycle. Their products require
	// more than int32 even though the simplex's chosen objective is small.
	REQUIRE(C(capacity.edge_flow[0]) * 20 > (std::numeric_limits<F>::max)());
	REQUIRE(C(cost.edge_flow[0]) * 20 > (std::numeric_limits<F>::max)());
}

TEST_CASE("bounded potential normalization preserves eligible reduced costs", "[graph][min_cost_flow_scaling]") {
	using F = atl::int32;
	using C = atl::int32;
	std::vector<g::flow_arc<F, C>> const edges{{0, 1, 2, -5}, {1, 2, 2, 2}, {2, 0, 2, 5}, {3, 0, 1, -100}};
	g::detail::cost_residual<F, C> net(4, edges);
	std::vector<C> price{-100, -105, -103, -1000000};
	g::detail::normalize_cost_potentials(net, price, F(2), C(0));
	REQUIRE(price == std::vector<C>{0, -5, -3, 0});
	// A negative original cycle is permitted with integer slack. This is
	// the relaxed strict epsilon invariant used by cost scaling's guard.
	std::vector<g::flow_arc<F, C>> const cycle{{0, 1, 1, -3}, {1, 0, 1, -3}, {2, 2, 1, -3}};
	g::detail::cost_residual<F, C> relaxed(3, cycle);
	price = {-1000000, -1000000, -2000000};
	g::detail::normalize_cost_potentials(relaxed, price, F(0), C(3));
	REQUIRE(price == std::vector<C>{0, 0, 0});
	for (g::vertex_id v = 0; v < 3; ++v)
		for (atl::uint32 a = relaxed.offset[v]; a < relaxed.offset[v + 1]; ++a)
			if (relaxed.capacity[a] > 0) REQUIRE(relaxed.cost[a] + price[v] - price[relaxed.head[a]] > -4);
	price = {-1000000, -1000000, -2000000};
	std::vector<F> const excess{1, -1, 0};
	g::detail::normalize_unreached_cost_potentials(relaxed, price, excess, C(3));
	// Preserve the deficit and its active predecessor, raising only the
	// disconnected component. This retains local relabel progress.
	REQUIRE(price == std::vector<C>{-1000000, -1000000, 0});
}

TEST_CASE("scaling solvers instantiate with sixteen-bit arithmetic", "[graph][min_cost_flow_scaling]") {
	using F = atl::int16;
	std::vector<g::flow_arc<F, F>> const edges{{0, 1, 2, -1}, {1, 2, 2, 2}, {2, 0, 1, 0}, {1, 1, 1, -2}};
	certify(3, edges, 0, 2, solve<true>(3, edges, 0, 2, F(1)), F(1));
	certify(3, edges, 0, 2, solve<false>(3, edges, 0, 2, F(1)), F(1));
}

TEST_CASE("capacity scaling: fractional flow limits violate the integral limit contract", "[graph]") {
	REQUIRE(atl_test::aborts([] {
		std::vector<g::flow_arc<double, int>> edges;
		(void)g::min_cost_max_flow_by_capacity_scaling(2, edges, 0, 1, 0.5);
	}));
	std::vector<g::flow_arc<double, int>> edges{{0, 1, 2, 3}};
	REQUIRE(g::min_cost_max_flow_by_capacity_scaling(2, edges, 0, 1, 1.0).value == 1.0);
}
