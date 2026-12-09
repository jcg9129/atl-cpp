#include <atl/graph/csr.hpp>
#include <atl/graph/topological_order.hpp>
#include <algorithm>
#include <array>
#include <catch2/catch.hpp>
#include <functional>
#include <list>
#include <numeric>
#include <random>
#include <set>
#include <utility>
#include <vector>
#include "../expect_abort.hpp"

namespace g = atl::graph;

namespace {
	using rows = std::vector<std::vector<g::vertex_id>>;

	bool valid(rows const &net, std::vector<g::vertex_id> const &order) {
		if (order.size() != net.size()) return false;
		std::vector<std::size_t> pos(net.size(), net.size());
		for (std::size_t i = 0; i < order.size(); ++i) {
			if (order[i] >= net.size() || pos[order[i]] != net.size()) return false;
			pos[order[i]] = i;
		}
		for (g::vertex_id u = 0; u < net.size(); ++u)
			for (auto v : net[u])
				if (pos[u] >= pos[v]) return false;
		return true;
	}

	void check(rows const &net, g::topological_order_result const &r, bool is_dag) {
		REQUIRE(bool(r) == is_dag);
		if (is_dag) {
			REQUIRE(r.cycle.empty());
			REQUIRE(valid(net, r.order));
		} else {
			REQUIRE(r.order.empty());
			REQUIRE(!r.cycle.empty());
			REQUIRE(std::set(r.cycle.begin(), r.cycle.end()).size() == r.cycle.size());
			for (std::size_t i = 0; i < r.cycle.size(); ++i) {
				auto u = r.cycle[i], v = r.cycle[(i + 1) % r.cycle.size()];
				REQUIRE(u < net.size());
				REQUIRE(std::ranges::find(net[u], v) != net[u].end());
			}
		}
	}

	template<typename Compare>
	std::vector<g::vertex_id> reference(rows const &net, Compare cmp) {
		std::vector<std::size_t> degree(net.size());
		for (auto const &row : net)
			for (auto v : row) ++degree[v];
		std::vector<bool> used(net.size());
		std::vector<g::vertex_id> order;
		for (std::size_t i = 0; i < net.size(); ++i) {
			g::vertex_id best = g::none;
			for (g::vertex_id v = 0; v < net.size(); ++v)
				if (!used[v] && degree[v] == 0 && (best == g::none || cmp(v, best))) best = v;
			if (best == g::none) return {};
			used[best] = true;
			order.push_back(best);
			for (auto v : net[best]) --degree[v];
		}
		return order;
	}
}

TEST_CASE("topological_order: random graphs and DAGs against enumeration and scan reference", "[graph]") {
	std::mt19937 rng(752);
	for (unsigned trial = 0; trial < 240; ++trial) {
		rows net(rng() % 8);
		for (g::vertex_id u = 0; u < net.size(); ++u)
			for (g::vertex_id v = 0; v < net.size(); ++v)
				if ((trial % 2 == 0 || u < v) && rng() % 5 == 0) {
					net[u].push_back(v);
					if (rng() % 3 == 0) net[u].push_back(v);
				}
		std::vector<g::vertex_id> permutation(net.size());
		std::iota(permutation.begin(), permutation.end(), 0U);
		bool is_dag = false;
		do {
			if (valid(net, permutation)) {
				is_dag = true;
				break;
			}
		} while (std::ranges::next_permutation(permutation).found);
		check(net, g::topological_order(net), is_dag);
		auto test_cmp = [&](auto cmp) {
			auto const result = g::topological_order(net, cmp);
			check(net, result, is_dag);
			if (is_dag) REQUIRE(result.order == reference(net, cmp));
		};
		test_cmp(std::less<>{});
		test_cmp(std::greater<>{});
		test_cmp([](auto a, auto b) { return std::pair(a % 3, a) < std::pair(b % 3, b); });
		auto tied = [](auto a, auto b) { return a % 3 < b % 3; };
		auto const tied_result = g::topological_order(net, tied);
		check(net, tied_result, is_dag);
		if (is_dag) {
			// Recompute the ready set at each step: ties may change which
			// vertices become ready next, so compare locally, not to one order.
			std::vector<std::size_t> deg(net.size());
			for (auto const &row : net)
				for (auto v : row) ++deg[v];
			std::vector<bool> used(net.size());
			for (auto v : tied_result.order) {
				for (g::vertex_id w = 0; w < net.size(); ++w)
					if (!used[w] && deg[w] == 0) REQUIRE(!tied(w, v));
				used[v] = true;
				for (auto w : net[v]) --deg[w];
			}
		}
	}
}

TEST_CASE("topological_order: boundary shapes and million-vertex path", "[graph]") {
	check({}, g::topological_order(rows{}), true);
	check({{}}, g::topological_order(rows{{}}), true);
	check({{0}}, g::topological_order(rows{{0}}), false);
	check({{1, 1}, {}}, g::topological_order(rows{{1, 1}, {}}), true);
	check({{1}, {2}, {1, 3}, {}}, g::topological_order(rows{{1}, {2}, {1, 3}, {}}), false);
	std::vector<g::arc<>> arcs;
	for (g::vertex_id v = 0; v + 1 < 1'000'000; ++v) arcs.push_back({v, v + 1});
	g::csr const path(1'000'000, arcs);
	auto const r = g::topological_order(path);
	REQUIRE(bool(r));
	REQUIRE(r.order.size() == 1'000'000);
	REQUIRE(std::ranges::is_sorted(r.order));
	arcs.push_back({999'999, 0});
	auto const cycle = g::topological_order(g::csr(1'000'000, arcs));
	REQUIRE(!cycle);
	REQUIRE(cycle.cycle.size() == 1'000'000);
	for (std::size_t i = 0; i < cycle.cycle.size(); ++i)
		REQUIRE((cycle.cycle[i] + 1) % 1'000'000 == cycle.cycle[(i + 1) % cycle.cycle.size()]);
}

TEST_CASE("topological_order: forward rows, generated rows and positions recipe", "[graph]") {
	std::vector<std::list<int>> const lists{{}, {}, {0}};
	REQUIRE(g::topological_order(lists, std::less<>{}).order == std::vector<g::vertex_id>{1, 2, 0});
	g::implicit_graph generated(3, [](g::vertex_id u) { return u == 2 ? std::vector<int>{0} : std::vector<int>{}; });
	REQUIRE(g::topological_order(generated, std::less<>{}).order == std::vector<g::vertex_id>{1, 2, 0});
	auto r = g::topological_order(g::reversed_csr(generated), std::greater<>{});
	std::ranges::reverse(r.order);
	REQUIRE(r.order == std::vector<g::vertex_id>{2, 0, 1});
	REQUIRE(atl_test::aborts([] { (void)g::topological_order(rows{{1}}); }));
}

TEST_CASE("topological_order: full ready buffer and heap/output boundary", "[graph]") {
	constexpr g::vertex_id n = 4096;
	rows net(n);
	std::vector<g::vertex_id> ascending(n);
	std::iota(ascending.begin(), ascending.end(), g::vertex_id{0});
	REQUIRE(g::topological_order(net).order == ascending);
	REQUIRE(g::topological_order(net, std::less<>{}).order == ascending);
	auto descending = ascending;
	std::ranges::reverse(descending);
	REQUIRE(g::topological_order(net, std::greater<>{}).order == descending);

	// Removing the only source makes every other vertex ready at once.
	net[n - 1].assign(descending.begin() + 1, descending.end());
	REQUIRE(g::topological_order(net).order == descending);
	auto expected = ascending;
	expected.pop_back();
	expected.insert(expected.begin(), n - 1);
	REQUIRE(g::topological_order(net, std::less<>{}).order == expected);
	REQUIRE(g::topological_order(net, std::greater<>{}).order == descending);

	// An enqueue after a pop can refill the ready region right up to the output.
	net.assign(n, {});
	net[0].push_back(n - 1);
	REQUIRE(g::topological_order(net, std::less<>{}).order == ascending);
}
