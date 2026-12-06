/** @file
 * @brief CSR/SCC 2-SAT against nested-vector iterative Tarjan, on random
 * threshold formulas and million-variable planted satisfiable formulas.
 * Benchmarks pending; satisfiability and assignments are checked outside timing.
 */
#include <atl/graph/two_sat.hpp>
#include <algorithm>
#include <catch2/catch.hpp>
#include <cstddef>
#include <optional>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace g = atl::graph;

namespace {
	using clause = std::pair<int, int>;
	using assignment = g::two_sat::assignment;

	// Separate low-link and discovery arrays, with explicit DFS frames to
	// keep the reference usable on large instances without process stack tuning.
	std::optional<assignment> reference(std::size_t n, std::vector<clause> const &clauses) {
		std::vector<std::vector<int>> edges(2 * n);
		for (auto [a, b] : clauses) {
			edges[std::size_t(a ^ 1)].push_back(b);
			edges[std::size_t(b ^ 1)].push_back(a);
		}
		std::vector<int> discovery(2 * n, -1), low(2 * n), component(2 * n, -1), open;
		std::vector<bool> on_stack(2 * n);

		struct frame {
			int vertex;
			std::size_t next;
		};

		std::vector<frame> frames;
		int timer = 0, count = 0;
		auto enter = [&](int v) {
			discovery[std::size_t(v)] = low[std::size_t(v)] = timer++;
			open.push_back(v);
			on_stack[std::size_t(v)] = true;
			frames.push_back({v, 0});
		};
		for (std::size_t root = 0; root < 2 * n; ++root) {
			if (discovery[root] >= 0) continue;
			enter(int(root));
			while (!frames.empty()) {
				auto &f = frames.back();
				auto const u = std::size_t(f.vertex);
				if (f.next < edges[u].size()) {
					auto v = edges[u][f.next++];
					if (discovery[std::size_t(v)] < 0)
						enter(v);
					else if (on_stack[std::size_t(v)])
						low[u] = std::min(low[u], discovery[std::size_t(v)]);
					continue;
				}
				frames.pop_back();
				if (!frames.empty()) {
					auto p = std::size_t(frames.back().vertex);
					low[p] = std::min(low[p], low[u]);
				}
				if (low[u] == discovery[u]) {
					for (;;) {
						auto v = std::size_t(open.back());
						open.pop_back();
						on_stack[v] = false;
						component[v] = count;
						if (v == u) break;
					}
					++count;
				}
			}
		}
		assignment answer(n);
		for (std::size_t v = 0; v < n; ++v) {
			if (component[2 * v] == component[2 * v + 1]) return std::nullopt;
			answer[v] = atl::uint8(component[2 * v + 1] < component[2 * v]);
		}
		return answer;
	}

	bool valid(std::vector<clause> const &clauses, assignment const &a) {
		return std::ranges::all_of(clauses, [&](auto c) {
			auto truth = [&](int l) { return a[std::size_t(l / 2)] == (l & 1); };
			return truth(c.first) || truth(c.second);
		});
	}
}

TEST_CASE("two_sat contenders", "[two_sat]") {
	std::mt19937 rng(81);
	auto race = [&](std::string const &name, std::size_t n, std::size_t m, bool is_planted) {
		assignment planted(n);
		for (auto &v : planted) v = atl::uint8(rng() % 2);
		std::vector<clause> clauses;
		g::two_sat solver(n);
		for (std::size_t i = 0; i < m; ++i) {
			int a = int(rng() % (2 * n)), b = int(rng() % (2 * n));
			if (is_planted && planted[std::size_t(a / 2)] != (a & 1) && planted[std::size_t(b / 2)] != (b & 1)) a ^= 1;
			clauses.push_back({a, b});
			solver.add_clause({std::size_t(a / 2), bool(a & 1)}, {std::size_t(b / 2), bool(b & 1)});
		}
		auto const lib = solver.solve(), ref = reference(n, clauses);
		REQUIRE(bool(lib) == bool(ref));
		if (is_planted) REQUIRE(lib.has_value());
		if (lib) REQUIRE(valid(clauses, *lib));
		if (ref) REQUIRE(valid(clauses, *ref));
		BENCHMARK(name + " | CSR + SCC") { return solver.solve(); };
		BENCHMARK(name + " | vectors + Tarjan") { return reference(n, clauses); };
	};
	race("below threshold", 100'000, 95'000, false);
	race("at threshold", 100'000, 100'000, false);
	race("above threshold", 100'000, 105'000, false);
	race("large satisfiable", 1'000'000, 4'000'000, true);
}

TEST_CASE("two_sat assignment representation", "[two_sat]") {
	constexpr std::size_t n = 1'000'000;
	std::vector<atl::uint32> component(2 * n);
	std::mt19937 rng(91);
	for (auto &c : component) c = atl::uint32(rng());
	auto construct_and_scan = [&]<typename Vector>() {
		Vector answer(n);
		for (std::size_t i = 0; i < n; ++i) answer[i] = component[2 * i + 1] > component[2 * i];
		std::size_t sum = 0;
		for (std::size_t i = 0; i < n; ++i) sum += unsigned(answer[i]);
		return sum;
	};
	REQUIRE(construct_and_scan.operator()<assignment>() == construct_and_scan.operator()<std::vector<bool>>());
	BENCHMARK("byte output construction and scan") { return construct_and_scan.operator()<assignment>(); };
	BENCHMARK("packed output construction and scan") { return construct_and_scan.operator()<std::vector<bool>>(); };
}
