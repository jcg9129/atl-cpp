#include <atl/graph/max_flow.hpp>
#include <array>
#include <deque>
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
	template<typename E, typename F>
	void certify(std::size_t n, std::vector<E> const &edges, V s, V t, g::max_flow_result<F> const &result, W expected, bool maximum = true) {
		REQUIRE(W(result.value) == expected);
		REQUIRE(gf::divergence(n, edges, result.edge_flow) == gf::terminal_balance(n, s, t, expected));
		REQUIRE(result.source_side.size() == n);
		REQUIRE(result.source_side[s] == 1);
		REQUIRE(result.source_side[t] == 0);
		for (auto side : result.source_side) REQUIRE(side <= 1);
		W cut = 0;
		for (std::size_t i = 0; i < edges.size(); ++i) {
			auto const &edge = edges[i];
			W const flow(result.edge_flow[i]);
			REQUIRE(W(g::residual_capacity<F>(edge, result.edge_flow[i], edge.from)) == W(edge.capacity) - flow);
			if (edge.from != edge.to) REQUIRE(W(g::residual_capacity<F>(edge, result.edge_flow[i], edge.to)) == flow - gf::lower(edge));
			if (result.source_side[edge.from] && !result.source_side[edge.to]) {
				cut += maximum ? W(edge.capacity) : gf::lower(edge);
				REQUIRE(flow == (maximum ? W(edge.capacity) : gf::lower(edge)));
			}
			if (!result.source_side[edge.from] && result.source_side[edge.to]) {
				cut -= maximum ? gf::lower(edge) : W(edge.capacity);
				REQUIRE(flow == (maximum ? gf::lower(edge) : W(edge.capacity)));
			}
		}
		REQUIRE(cut == expected);
	}

	template<typename F = I, typename E>
	void plain(std::size_t n, std::vector<E> const &edges, V s, V t) {
		auto const expected = gf::edmonds_karp(n, edges, s, t);
		if (n <= 6) REQUIRE(gf::minimum_cut(n, edges, s, t) == expected);
		certify(n, edges, s, t, g::max_flow<F>(n, edges, s, t), expected);
		certify(n, edges, s, t, g::max_flow_compact<F>(n, edges, s, t), expected);
		REQUIRE(W(g::max_flow_value<F>(n, edges, s, t)) == expected);
		REQUIRE(W(g::max_flow_compact_value<F>(n, edges, s, t)) == expected);
	}

	template<typename R>
	concept accepts_plain = requires(R const &range) { g::max_flow(2, range, 0, 1); g::max_flow_value(2, range, 0, 1); };
	template<typename R>
	concept accepts_compact = requires(R const &range) { g::max_flow_compact(2, range, 0, 1); g::max_flow_compact_value(2, range, 0, 1); };
	template<typename R>
	concept accepts_bounded = requires(R const &range) { g::feasible_flow(2, range, std::vector<I>(2)); g::bounded_max_flow(2, range, 0, 1); g::bounded_min_flow(2, range, 0, 1); };
	static_assert(std::ranges::input_range<gf::InputOnly<gf::Edge>>);
	static_assert(!accepts_plain<gf::InputOnly<gf::Edge>>);
	static_assert(!accepts_compact<gf::InputOnly<gf::Edge>>);
	static_assert(!accepts_bounded<gf::InputOnly<gf::Bounded>>);
	static_assert(accepts_plain<std::forward_list<gf::Edge>>);
	static_assert(!accepts_compact<std::forward_list<gf::Edge>>);
}

TEST_CASE("max flow fuzz: matrix and exhaustive cut oracles", "[graph][fuzz]") {
	fuzz::sequence([](auto &random, std::uint64_t step) {
		std::size_t const n = 2 + std::size_t(random() % 9);
		auto edges = gf::random_edges(random, n, std::size_t(random() % (n * n + 1)));
		V const s = V(random() % n), t = V((s + 1 + random() % (n - 1)) % n);
		if (step % 4 == 0) edges.clear();
		if (step % 4 == 1)
			for (auto &edge : edges)
				if (edge.from >= n / 2 || edge.to >= n / 2) edge.capacity = 0;
		plain(n, edges, s, t);
		std::vector<g::flow_arc<atl::int32>> narrow;
		std::vector<g::flow_arc<atl::uint32>> unsigned_edges;
		for (auto const &edge : edges) {
			narrow.push_back({edge.from, edge.to, atl::int32(edge.capacity)});
			unsigned_edges.push_back({edge.from, edge.to, atl::uint32(edge.capacity)});
		}
		plain<atl::int32>(n, narrow, s, t);
		plain<atl::uint32>(n, unsigned_edges, s, t);
	},
				   1000);
}

TEST_CASE("max flow fuzz: bounded extrema and infeasibility by enumeration", "[graph][fuzz]") {
	fuzz::sequence([](auto &random, std::uint64_t) {
		std::size_t const n = 2 + std::size_t(random() % 5);
		auto const base = gf::random_edges(random, n, std::size_t(random() % 8), 2);
		std::vector<gf::Bounded> edges;
		std::vector<I> supply(n, 0);
		for (auto const &edge : base) {
			I const lower = I(random() % 3), witness = lower + I(random() % std::uint64_t(edge.capacity + 1));
			edges.push_back({edge.from, edge.to, lower, lower + edge.capacity, edge.cost});
			supply[edge.from] += witness;
			supply[edge.to] -= witness;
		}
		V const s = V(random() % n), t = V((s + 1 + random() % (n - 1)) % n);
		auto const expected = gf::brute_extrema(n, edges, s, t);
		auto const maximum = g::bounded_max_flow(n, edges, s, t), minimum = g::bounded_min_flow(n, edges, s, t);
		REQUIRE(bool(maximum) == bool(expected.maximum));
		REQUIRE(bool(minimum) == bool(expected.minimum));
		if (maximum) certify(n, edges, s, t, *maximum, W(*expected.maximum));
		if (minimum) certify(n, edges, s, t, *minimum, W(*expected.minimum), false);
		if (random() % 2) {
			++supply[s];
			--supply[t];
		}
		if (random() % 3 == 0) ++supply[s];
		auto const feasible = gf::brute_feasible_cost(n, edges, supply);
		auto const result = g::feasible_flow(n, edges, supply);
		REQUIRE(bool(result) == bool(feasible));
		if (result) REQUIRE(gf::divergence(n, edges, *result) == std::vector<W>(supply.begin(), supply.end()));
	},
				   1000);
	auto const empty = g::feasible_flow(0, std::vector<gf::Bounded>{}, std::vector<I>{});
	REQUIRE(empty);
	REQUIRE(empty->empty());
	auto const loop = g::feasible_flow(1, std::vector<gf::Bounded>{{0, 0, 2, 4, 0}}, std::vector<I>{0});
	REQUIRE(loop);
	REQUIRE((*loop)[0] >= 2);
	REQUIRE((*loop)[0] <= 4);
}

TEST_CASE("max flow fuzz: paths layers stars and numeric boundaries", "[graph][fuzz]") {
	for (V n : {V(2), V(6), V(24)}) {
		std::vector<gf::Edge> path, star, layered;
		for (V v = 1; v < n; ++v) {
			path.push_back({v - 1, v, I(v % 3 + 1), 0});
			star.push_back({0, v, 3, 0});
			star.push_back({v, n - 1, 2, 0});
			for (V w = v + 1; w < n; ++w) layered.push_back({v - 1, w, 1, 0});
		}
		for (auto edges : {path, star, layered}) {
			plain(n, edges, 0, n - 1);
			std::ranges::reverse(edges);
			plain(n, edges, 0, n - 1);
		}
	}
	plain(6, std::vector<gf::Edge>{{0, 1, 2, 0}, {0, 2, 2, 0}, {1, 3, 1, 0}, {1, 4, 1, 0}, {2, 3, 1, 0}, {2, 4, 1, 0}, {3, 5, 2, 0}, {4, 5, 2, 0}}, 0, 5);
	I const huge = (std::numeric_limits<I>::max)();
	plain<I>(3, std::vector<g::flow_arc<I>>{{0, 0, huge}, {0, 1, huge}, {1, 2, huge}}, 0, 2);
	plain<atl::int32>(2, std::vector<g::flow_arc<atl::int32>>{{0, 1, (std::numeric_limits<atl::int32>::max)()}}, 0, 1);
	plain<atl::uint64>(2, std::vector<g::flow_arc<atl::uint64>>{{0, 1, (std::numeric_limits<atl::uint64>::max)()}}, 0, 1);
	plain<I>(2, std::vector<g::flow_arc<atl::uint32>>{{0, 1, 4'000'000'000u}, {0, 1, 4'000'000'000u}}, 0, 1);
	std::vector<gf::Bounded> const bounded{{0, 1, huge - 1, huge - 1, 0}};
	certify(2, bounded, 0, 1, *g::bounded_max_flow(2, bounded, 0, 1), W(huge - 1));
	certify(2, bounded, 0, 1, *g::bounded_min_flow(2, bounded, 0, 1), W(huge - 1), false);
}

TEST_CASE("max flow fuzz: ranges callbacks and replacing larger outputs", "[graph][fuzz]") {
	std::vector<gf::Edge> const edges{{0, 0, 9, 0}, {0, 1, 4, 0}, {0, 1, 2, 0}, {1, 2, 3, 0}, {0, 2, 1, 0}};
	auto check = [&](auto const &range) {
		certify(3, edges, 0, 2, g::max_flow(3, range, 0, 2), 4);
		REQUIRE(g::max_flow_value(3, range, 0, 2) == 4);
		if constexpr (accepts_compact<std::remove_cvref_t<decltype(range)>>) {
			certify(3, edges, 0, 2, g::max_flow_compact(3, range, 0, 2), 4);
			REQUIRE(g::max_flow_compact_value(3, range, 0, 2) == 4);
		}
	};
	check(edges);
	check(std::span(edges));
	check(std::deque<gf::Edge>(edges.begin(), edges.end()));
	check(std::forward_list<gf::Edge>(edges.begin(), edges.end()));
	auto read = fuzz::reentrant_callback([&] { return edges[1].capacity; }, [&](std::size_t i) { return edges[i]; });
	check(std::views::iota(std::size_t(0), edges.size()) | std::views::transform(std::ref(read)));
	auto filtered = edges | std::views::filter([](auto const &) { return true; });
	check(std::ranges::subrange(filtered.begin(), filtered.end()));
	for (bool compact : {false, true}) {
		auto result = compact ? g::max_flow_compact(8, edges, 0, 2) : g::max_flow(8, edges, 0, 2);
		for (int repeat = 0; repeat < 2; ++repeat) {
			result = compact ? g::max_flow_compact(2, std::vector<gf::Edge>{}, 0, 1) : g::max_flow(2, std::vector<gf::Edge>{}, 0, 1);
			certify(2, std::vector<gf::Edge>{}, 0, 1, result, 0);
		}
	}
	std::vector<gf::Bounded> const bounded{{0, 1, 1, 3, 0}, {1, 2, 0, 3, 0}};
	auto check_bounded = [&](auto const &range) {
		auto const maximum = g::bounded_max_flow(3, range, 0, 2), minimum = g::bounded_min_flow(3, range, 0, 2);
		REQUIRE(maximum);
		REQUIRE(minimum);
		certify(3, bounded, 0, 2, *maximum, 3);
		certify(3, bounded, 0, 2, *minimum, 1, false);
		auto const feasible = g::feasible_flow(3, range, std::vector<I>{2, 0, -2});
		REQUIRE(feasible);
		REQUIRE(gf::divergence(3, bounded, *feasible) == gf::terminal_balance(3, 0, 2, 2));
	};
	check_bounded(std::span(bounded));
	check_bounded(std::forward_list<gf::Bounded>(bounded.begin(), bounded.end()));
	check_bounded(bounded | std::views::transform([](auto edge) { return edge; }));
	auto maximum = g::bounded_max_flow(8, bounded, 0, 2), minimum = g::bounded_min_flow(8, bounded, 0, 2);
	auto feasible = g::feasible_flow(8, bounded, std::vector<I>{2, 0, -2, 0, 0, 0, 0, 0});
	std::vector<gf::Bounded> const no_edges, impossible{{0, 2, 1, 1, 0}};
	for (int repeat = 0; repeat < 2; ++repeat) {
		maximum = g::bounded_max_flow(2, no_edges, 0, 1);
		minimum = g::bounded_min_flow(2, no_edges, 0, 1);
		feasible = g::feasible_flow(2, no_edges, std::vector<I>(2));
		REQUIRE(maximum);
		REQUIRE(minimum);
		REQUIRE(feasible);
		certify(2, no_edges, 0, 1, *maximum, 0);
		certify(2, no_edges, 0, 1, *minimum, 0, false);
		REQUIRE(feasible->empty());
		maximum = g::bounded_max_flow(3, impossible, 0, 1);
		minimum = g::bounded_min_flow(3, impossible, 0, 1);
		feasible = g::feasible_flow(3, impossible, std::vector<I>(3));
		REQUIRE_FALSE(maximum);
		REQUIRE_FALSE(minimum);
		REQUIRE_FALSE(feasible);
	}
}

TEST_CASE("max flow fuzz: allocation failures at every entry point", "[graph][fuzz][allocations]") {
	std::vector<gf::Edge> const edges{{0, 1, 3, 0}, {1, 2, 2, 0}, {0, 2, 1, 0}, {1, 1, 7, 0}};
	gf::allocation_retry([&] { return g::max_flow(3, edges, 0, 2); }, [&](auto const &r) { certify(3, edges, 0, 2, r, 3); });
	gf::allocation_retry([&] { return g::max_flow_compact(3, edges, 0, 2); }, [&](auto const &r) { certify(3, edges, 0, 2, r, 3); });
	gf::allocation_retry([&] { return g::max_flow_value(3, edges, 0, 2); }, [](auto r) { REQUIRE(r == 3); });
	gf::allocation_retry([&] { return g::max_flow_compact_value(3, edges, 0, 2); }, [](auto r) { REQUIRE(r == 3); });
	std::vector<gf::Bounded> const bounded{{0, 1, 1, 3, 0}, {1, 2, 1, 2, 0}};
	gf::allocation_retry([&] { return g::bounded_max_flow(3, bounded, 0, 2); }, [&](auto const &r) { REQUIRE(r); certify(3, bounded, 0, 2, *r, 2); });
	gf::allocation_retry([&] { return g::bounded_min_flow(3, bounded, 0, 2); }, [&](auto const &r) { REQUIRE(r); certify(3, bounded, 0, 2, *r, 1, false); });
	gf::allocation_retry([&] { return g::feasible_flow(3, bounded, std::vector<I>{2, 0, -2}); }, [&](auto const &r) { REQUIRE(r); REQUIRE(gf::divergence(3, bounded, *r) == gf::terminal_balance(3, 0, 2, 2)); });
}

TEST_CASE("max flow fuzz: cheap 32-bit count boundaries", "[graph][fuzz]") {
	std::vector<gf::Edge> const empty;
	REQUIRE(atl_test::aborts([&] { (void)g::max_flow(std::size_t(1) << 31, empty, 0, 1); }));
	REQUIRE(atl_test::aborts([&] { (void)g::bounded_max_flow((std::size_t(1) << 31) - 2, empty, 0, 1); }));
	auto const excessive = std::views::iota(atl::uint64(0), atl::uint64(1) << 31) | std::views::transform([](auto) { return gf::Edge{0, 1, 1, 0}; });
	REQUIRE(atl_test::aborts([&] { (void)g::max_flow_compact(2, excessive, 0, 1); }));
	REQUIRE(atl_test::aborts([&] { (void)g::max_flow_compact_value(2, excessive, 0, 1); }));
}
