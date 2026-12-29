#include <atl/graph/min_cost_flow.hpp>
#include <atl/graph/min_cost_flow_capacity_scaling.hpp>
#include <atl/graph/min_cost_flow_cost_scaling.hpp>
#include <array>
#include <forward_list>
#include <limits>
#include <ranges>
#include <span>
#include <vector>
#include "../expect_abort.hpp"
#include "../graph_fuzz_support.hpp"

namespace gf = atl_test::graph_fuzz;
namespace fuzz = atl_test::fuzz;
namespace g = atl::graph;
using gf::I;
using gf::V;
using gf::W;

namespace {
	template<typename E, typename F, typename C>
	void certify(std::size_t n, std::vector<E> const &edges, g::min_cost_flow_result<F, C> const &result, std::vector<W> const &balance, W expected_cost) {
		REQUIRE(gf::divergence(n, edges, result.edge_flow) == balance);
		W objective = 0;
		for (std::size_t i = 0; i < edges.size(); ++i) objective += W(result.edge_flow[i]) * W(edges[i].cost);
		REQUIRE(objective == W(result.cost));
		REQUIRE(objective == expected_cost);
		auto const potentials = g::min_cost_flow_potentials<F, C>(n, edges, result.edge_flow);
		REQUIRE(potentials.size() == n);
		for (std::size_t i = 0; i < edges.size(); ++i) {
			auto const &edge = edges[i];
			W const reduced = W(edge.cost) + W(potentials[edge.from]) - W(potentials[edge.to]);
			if (W(result.edge_flow[i]) < W(edge.capacity)) REQUIRE(reduced >= 0);
			if (W(result.edge_flow[i]) > gf::lower(edge)) REQUIRE(reduced <= 0);
		}
	}

	template<typename F = I, typename C = I, typename E>
	void all_variants(std::size_t n, std::vector<E> const &edges, V s, V t, W value, W cost, F limit = (std::numeric_limits<F>::max)()) {
		auto const results = std::array{
			g::min_cost_max_flow<F, C>(n, edges, s, t, limit),
			g::min_cost_max_flow_by_capacity_scaling<F, C>(n, edges, s, t, limit),
			g::min_cost_max_flow_by_cost_scaling<F, C>(n, edges, s, t, limit)};
		for (auto const &result : results) {
			REQUIRE(W(result.value) == value);
			certify(n, edges, result, gf::terminal_balance(n, s, t, value), cost);
		}
	}

	template<typename R>
	concept accepts_cost = requires(R const &range, std::vector<I> const &flow) {
		g::min_cost_max_flow(2, range, 0, 1);
		g::min_cost_max_flow_by_capacity_scaling(2, range, 0, 1);
		g::min_cost_max_flow_by_cost_scaling(2, range, 0, 1);
		g::min_cost_feasible_flow(2, range, std::vector<I>(2));
		g::min_cost_flow_potentials(2, range, flow);
	};
	static_assert(accepts_cost<std::forward_list<gf::Edge>>);
	static_assert(!accepts_cost<gf::InputOnly<gf::Edge>>);
}

TEST_CASE("min cost flow fuzz: exhaustive signed cyclic networks", "[graph][fuzz]") {
	fuzz::sequence([](auto &random, std::uint64_t) {
		std::size_t const n = 2 + std::size_t(random() % 5);
		auto const edges = gf::random_edges(random, n, std::size_t(random() % 9), 2);
		V const s = V(random() % n), t = V((s + 1 + random() % (n - 1)) % n);
		I const limit = I(random() % 6);
		auto const expected = gf::brute_cost_max(n, edges, s, t, limit);
		all_variants(n, edges, s, t, expected.value, expected.cost, limit);
		auto const unlimited = gf::brute_cost_max(n, edges, s, t, (std::numeric_limits<I>::max)());
		REQUIRE(W(unlimited.value) == gf::edmonds_karp(n, edges, s, t));
		all_variants(n, edges, s, t, unlimited.value, unlimited.cost);
	},
				   800);
}

TEST_CASE("min cost flow fuzz: Bellman-Ford SSP on signed costs without negative cycles", "[graph][fuzz]") {
	fuzz::sequence([](auto &random, std::uint64_t step) {
		std::size_t const n = 2 + std::size_t(random() % 11);
		auto edges = gf::random_edges(random, n, std::size_t(random() % (4 * n + 1)), 7);
		std::vector<I> potential(n);
		for (auto &price : potential) price = I(random() % 15) - 7;
		for (auto &edge : edges) edge.cost = I(random() % 3) + potential[edge.to] - potential[edge.from];
		V const s = V(random() % n), t = V((s + 1 + random() % (n - 1)) % n);
		I const limit = step % 3 == 0 ? 1000 : I(random() % 10);
		auto const expected = gf::bellman_ford_ssp(n, edges, s, t, limit);
		all_variants(n, edges, s, t, expected.value, expected.cost, limit);
		if (n <= 5 && edges.size() <= 7) {
			auto const brute = gf::brute_cost_max(n, edges, s, t, limit);
			REQUIRE(expected.value == brute.value);
			REQUIRE(expected.cost == brute.cost);
		}
	},
				   1000);
}

TEST_CASE("min cost flow fuzz: bounded supplies by exhaustive enumeration", "[graph][fuzz]") {
	fuzz::sequence([](auto &random, std::uint64_t) {
		std::size_t const n = std::size_t(random() % 7);
		auto const base = gf::random_edges(random, n, std::size_t(random() % 8), 2);
		std::vector<gf::Bounded> edges;
		std::vector<I> supply(n, 0);
		for (auto const &edge : base) {
			I const lower = I(random() % 3), witness = lower + I(random() % std::uint64_t(edge.capacity + 1));
			edges.push_back({edge.from, edge.to, lower, lower + edge.capacity, edge.cost});
			supply[edge.from] += witness;
			supply[edge.to] -= witness;
		}
		if (n && random() % 2) {
			++supply[0];
			--supply[n - 1];
		}
		if (n && random() % 3 == 0) ++supply[0];
		auto const expected = gf::brute_feasible_cost(n, edges, supply);
		auto const result = g::min_cost_feasible_flow(n, edges, supply);
		REQUIRE(bool(result) == bool(expected));
		if (result) {
			I positive = 0;
			for (I b : supply)
				if (b > 0) positive += b;
			REQUIRE(result->value == positive);
			certify(n, edges, *result, std::vector<W>(supply.begin(), supply.end()), *expected);
		}
		// The same supplies can be infeasible after removing all lower bounds.
		auto const plain_expected = gf::brute_feasible_cost(n, base, supply);
		auto const plain = g::min_cost_feasible_flow(n, base, supply);
		REQUIRE(bool(plain) == bool(plain_expected));
		if (plain) certify(n, base, *plain, std::vector<W>(supply.begin(), supply.end()), *plain_expected);
	},
				   1000);
}

TEST_CASE("min cost flow fuzz: disconnected negative cycles limits ties and long paths", "[graph][fuzz]") {
	std::vector<gf::Edge> const cyclic{{0, 1, 2, 1}, {0, 1, 1, 1}, {1, 2, 3, 0}, {0, 0, 2, -3}, {2, 2, 2, 4}, {3, 4, 2, -4}, {4, 3, 2, 1}, {4, 4, 1, -2}, {5, 0, 0, -9}};
	for (I limit : {I(0), I(1), I(4)}) {
		auto const expected = gf::brute_cost_max(6, cyclic, 0, 2, limit);
		all_variants(6, cyclic, 0, 2, expected.value, expected.cost, limit);
	}
	all_variants(2, std::vector<gf::Edge>{}, 0, 1, 0, 0);
	for (V n : {V(6), V(32)}) {
		std::vector<gf::Edge> paths, layered;
		for (V v = 1; v < n; ++v) {
			paths.push_back({v - 1, v, 3, -1});
			for (V w = v + 1; w < n; ++w) layered.push_back({v - 1, w, 2, I(w) - I(v - 1)});
		}
		for (auto edges : {paths, layered}) {
			auto const expected = gf::bellman_ford_ssp(n, edges, 0, n - 1, 1000);
			all_variants(n, edges, 0, n - 1, expected.value, expected.cost);
			std::ranges::reverse(edges);
			all_variants(n, edges, 0, n - 1, expected.value, expected.cost);
		}
	}
}

TEST_CASE("min cost flow fuzz: widened unsigned capacities and arithmetic headroom", "[graph][fuzz]") {
	I const full = (std::numeric_limits<I>::max)();
	all_variants(2, std::vector<gf::Edge>{{0, 1, full, 0}}, 0, 1, full, 0);
	all_variants<atl::int32, atl::int32>(2, std::vector<g::flow_arc<atl::int32, atl::int32>>{{0, 1, (std::numeric_limits<atl::int32>::max)(), 0}}, 0, 1, (std::numeric_limits<atl::int32>::max)(), 0);
	I const huge = full / 8;
	all_variants(2, std::vector<gf::Edge>{{0, 1, huge, -2}}, 0, 1, W(huge), W(huge) * -2);
	all_variants(2, std::vector<g::flow_arc<atl::uint32, atl::int32>>{{0, 1, 4'000'000'000u, -1}}, 0, 1, 4'000'000'000LL, -4'000'000'000LL);
	for (I sign : {I(-1), I(1)}) {
		atl::int32 const price = atl::int32(sign * ((std::numeric_limits<atl::int32>::max)() / 4096 - 1));
		all_variants<atl::int32, atl::int32>(3, std::vector<g::flow_arc<atl::int32, atl::int32>>{{0, 2, 1, price}}, 0, 2, 1, price);
		I const wide_price = sign * ((std::numeric_limits<I>::max)() / 4096 - 1);
		all_variants(3, std::vector<gf::Edge>{{0, 2, 1, wide_price}}, 0, 2, 1, wide_price);
	}
}

TEST_CASE("min cost flow fuzz: range readers and replacing previous results", "[graph][fuzz]") {
	std::vector<gf::Edge> const edges{{0, 1, 3, -2}, {1, 2, 2, 1}, {0, 2, 1, 0}, {1, 1, 2, -1}};
	auto check = [&](auto const &range) {
		auto const results = std::array{g::min_cost_max_flow(3, range, 0, 2), g::min_cost_max_flow_by_capacity_scaling(3, range, 0, 2), g::min_cost_max_flow_by_cost_scaling(3, range, 0, 2)};
		for (auto const &r : results) {
			REQUIRE(r.value == 3);
			certify(3, edges, r, gf::terminal_balance(3, 0, 2, 3), -4);
		}
		auto const supplied = g::min_cost_feasible_flow(3, range, std::vector<I>{2, 0, -2});
		REQUIRE(supplied);
		certify(3, edges, *supplied, gf::terminal_balance(3, 0, 2, 2), -4);
	};
	check(edges);
	check(std::span(edges));
	check(std::forward_list<gf::Edge>(edges.begin(), edges.end()));
	auto read = fuzz::reentrant_callback([&] { return edges[0].cost; }, [&](std::size_t i) { return edges[i]; });
	check(std::views::iota(std::size_t(0), edges.size()) | std::views::transform(std::ref(read)));
	auto filtered = edges | std::views::filter([](auto const &) { return true; });
	check(std::ranges::subrange(filtered.begin(), filtered.end()));
	std::vector<gf::Bounded> const bounded{{0, 1, 1, 3, -2}, {1, 2, 1, 3, 1}, {1, 1, 0, 2, -1}};
	auto bounded_read = fuzz::reentrant_callback([&] { return bounded[0].lower; }, [&](std::size_t i) { return bounded[i]; });
	auto const generated = std::views::iota(std::size_t(0), bounded.size()) | std::views::transform(std::ref(bounded_read));
	auto supplied = g::min_cost_feasible_flow(3, generated, std::vector<I>{2, 0, -2});
	REQUIRE(supplied);
	certify(3, bounded, *supplied, gf::terminal_balance(3, 0, 2, 2), -4);
	auto dual = g::min_cost_flow_potentials(3, std::span(bounded), supplied->edge_flow);
	for (int repeat = 0; repeat < 2; ++repeat) {
		supplied = g::min_cost_feasible_flow(0, std::vector<gf::Bounded>{}, std::vector<I>{});
		REQUIRE(supplied);
		REQUIRE(supplied->value == 0);
		REQUIRE(supplied->cost == 0);
		REQUIRE(supplied->edge_flow.empty());
		dual = g::min_cost_flow_potentials(0, std::vector<gf::Bounded>{}, supplied->edge_flow);
		REQUIRE(dual.empty());
		supplied = g::min_cost_feasible_flow(2, std::vector<gf::Bounded>{}, std::vector<I>{1, -1});
		REQUIRE_FALSE(supplied);
	}
	for (unsigned algorithm = 0; algorithm < 3; ++algorithm) {
		auto solve = [&](std::size_t n, auto const &arcs) {
			if (algorithm == 0) return g::min_cost_max_flow(n, arcs, 0, 1);
			if (algorithm == 1) return g::min_cost_max_flow_by_capacity_scaling(n, arcs, 0, 1);
			return g::min_cost_max_flow_by_cost_scaling(n, arcs, 0, 1);
		};
		auto result = solve(8, edges);
		for (int repeat = 0; repeat < 2; ++repeat) {
			result = solve(2, std::vector<gf::Edge>{});
			REQUIRE(result.value == 0);
			certify(2, std::vector<gf::Edge>{}, result, std::vector<W>(2, 0), 0);
		}
	}
}

TEST_CASE("min cost flow fuzz: allocation retries for solvers and dual", "[graph][fuzz][allocations]") {
	std::vector<gf::Edge> const edges{{0, 1, 3, -2}, {1, 2, 2, 1}, {0, 2, 1, 0}, {1, 1, 2, -1}};
	auto check = [&](auto const &r) { REQUIRE(r.value == 3); certify(3, edges, r, gf::terminal_balance(3, 0, 2, 3), -4); };
	gf::allocation_retry([&] { return g::min_cost_max_flow(3, edges, 0, 2); }, check);
	gf::allocation_retry([&] { return g::min_cost_max_flow_by_capacity_scaling(3, edges, 0, 2); }, check);
	gf::allocation_retry([&] { return g::min_cost_max_flow_by_cost_scaling(3, edges, 0, 2); }, check);
	std::vector<gf::Bounded> const bounded{{0, 1, 1, 3, -2}, {1, 2, 1, 3, 1}, {1, 1, 0, 2, -1}};
	gf::allocation_retry([&] { return g::min_cost_feasible_flow(3, bounded, std::vector<I>{2, 0, -2}); }, [&](auto const &r) { REQUIRE(r); REQUIRE(r->value == 2); certify(3, bounded, *r, gf::terminal_balance(3, 0, 2, 2), -4); });
	auto const flow = g::min_cost_max_flow(3, edges, 0, 2).edge_flow;
	gf::allocation_retry([&] { return g::min_cost_flow_potentials(3, edges, flow); }, [&](auto const &p) {
		REQUIRE(p.size() == 3);
		for (std::size_t i = 0; i < edges.size(); ++i) {
			W const reduced = W(edges[i].cost) + W(p[edges[i].from]) - W(p[edges[i].to]);
			if (flow[i] < edges[i].capacity) REQUIRE(reduced >= 0);
			if (flow[i] > 0) REQUIRE(reduced <= 0);
		} });
}

TEST_CASE("min cost flow fuzz: cheap vertex-count boundary", "[graph][fuzz]") {
	std::vector<gf::Edge> const empty;
	REQUIRE(atl_test::aborts([&] { (void)g::min_cost_max_flow(std::size_t(g::none) - 1, empty, 0, 1); }));
	REQUIRE(atl_test::aborts([&] { (void)g::min_cost_max_flow_by_cost_scaling(std::size_t(g::none) - 1, empty, 0, 1); }));
	REQUIRE(atl_test::aborts([&] { (void)g::min_cost_max_flow_by_capacity_scaling(std::size_t(g::none) - 1, empty, 0, 1); }));
}

TEST_CASE("min cost flow fuzz: saturated negative self-loop at the excess limit", "[graph][fuzz][regression]") {
	// The sink's excess starts at -INT32_MAX; saturating its negative self-loop must not debit it first.
	using F = atl::int32;
	using C = atl::int64;
	F const top = (std::numeric_limits<F>::max)();
	std::vector<g::flow_arc<F, C>> const edges{{0, 1, top, 1}, {1, 1, 2, -1}};
	auto const check = [&](auto const &result) {
		REQUIRE(result.value == top);
		REQUIRE(result.cost == C(top) - 2);
		REQUIRE(result.edge_flow == std::vector<F>{top, 2});
	};
	check(g::min_cost_max_flow(2, edges, 0, 1));
	check(g::min_cost_max_flow_by_cost_scaling(2, edges, 0, 1));
	check(g::min_cost_max_flow_by_capacity_scaling(2, edges, 0, 1));
}

TEST_CASE("min cost flow fuzz: unbalanced supplies still check edge costs", "[graph][fuzz][regression]") {
	using C = atl::int32;
	std::vector<g::flow_arc<int, C>> const edges{{0, 0, 1, std::numeric_limits<C>::lowest()}};
	REQUIRE(atl_test::aborts([&] { (void)g::min_cost_feasible_flow(1, edges, {1}); }));
	std::vector<g::flow_arc<int, C>> const valid{{0, 0, 1, -5}};
	REQUIRE(!g::min_cost_feasible_flow(1, valid, {1}));
}
