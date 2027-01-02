/**
 * @file
 * @brief Complete simple-path enumeration: plain Yen, Lawler Yen and Lawler
 * with a reverse-distance A* potential. Each row includes CSR construction,
 * searches, candidate deduplication, path reconstruction and allocations.
 * Shapes: random sparse digraphs, weighted road grids, equal-length DAGs,
 * long shortcut fans and parallel-edge chains. Noisy shared aarch64 VM
 * (6 vCPU, CPU model unavailable), GCC 15.2, 2027-01-02. Algorithm TUs use
 * -O2 -DNDEBUG -std=c++23; native adds -march=native. Seven tiny shapes,
 * sum of per-row minima over 3 runs of 3 samples, plain Yen / Lawler / potential:
 * -O2 214.93 / 111.40 / 126.10 us; native 261.12 / 133.54 / 143.62 us.
 * Full sparse n=10000 m=100000 k=10, 3-sample means from one noisy run:
 * -O2 1446 / 889 / 20.7 ms; native 1358 / 1315 / 25.7 ms.
 * Lawler with target potential is the provisional default until the full
 * x86-64 server record. See docs/k-shortest-paths.md.
 */
#include <atl/experimental/graph/k_shortest_paths_variants.hpp>
#include <atl/graph/k_shortest_paths.hpp>
#include <atl/types/alias.hpp>
#include <algorithm>
#include <catch2/catch.hpp>
#include <concepts>
#include <cstddef>
#include <functional>
#include <random>
#include <string>
#include <type_traits>
#include <vector>
#include "../../tests/k_shortest_paths_support.hpp"
#include "../memory.hpp"

namespace {
	namespace g = atl::graph;
	namespace ex = atl::experimental;
	namespace sp = atl_test::simple_paths;
	using V = g::vertex_id;
	using Length = atl::int64;
	using Arc = g::arc<Length>;

	struct Workload {
		std::string label;
		V n;
		std::vector<Arc> edges;
		V source, target;
		std::size_t k;
	};

	Workload random_graph(V n, std::size_t m, std::size_t k) {
		Workload w{"random n=" + std::to_string(n) + " m=" + std::to_string(m), n, {}, 0, V(n - 1), k};
		std::mt19937_64 random(20270101);
		for (V v = 1; v < n; ++v) w.edges.push_back({V(v - 1), v, 1});
		while (w.edges.size() < m) w.edges.push_back({V(random() % n), V(random() % n), Length(random() % 100)});
		return w;
	}

	Workload grid(V side, std::size_t k) {
		V const n = side * side;
		Workload w{"grid side=" + std::to_string(side), n, {}, 0, V(n - 1), k};
		std::mt19937_64 random(20270101);
		auto link = [&](V u, V v) {
			w.edges.push_back({u, v, Length(1 + random() % 100)});
			w.edges.push_back({v, u, Length(1 + random() % 100)});
		};
		for (V v = 0; v < n; ++v) {
			if (v % side != side - 1) link(v, V(v + 1));
			if (v + side < n) link(v, V(v + side));
		}
		return w;
	}

	Workload path(V n, std::size_t k, unsigned shape) {
		Workload w{std::string(shape == 0 ? "equal DAG" : shape == 1 ? "shortcut fans"
																	 : "parallel chain")
					   + " n=" + std::to_string(n),
				   n,
				   {},
				   0,
				   V(n - 1),
				   k};
		for (V v = 1; v < n; ++v) {
			w.edges.push_back({V(v - 1), v, 1});
			if (shape == 0 && v > 1) w.edges.push_back({V(v - 2), v, 2});
			if (shape == 1)
				for (V jump = 2; jump <= 8 && v + jump < n; ++jump) w.edges.push_back({V(v - 1), V(v + jump), Length(jump + 2)});
			if (shape == 2) w.edges.push_back({V(v - 1), v, 1});
		}
		return w;
	}

	template<std::invocable<Workload const &> Run>
	void shapes(bool is_tiny, Run run) {
		for (auto k : {std::size_t(10), std::size_t(100), std::size_t(1000)})
			run(random_graph(is_tiny ? 7 : 10000, is_tiny ? 24 : 100000, is_tiny ? (k == 10 ? 5 : k == 100 ? 10
																										   : 30)
																				 : k));
		run(grid(is_tiny ? 3 : 100, is_tiny ? 10 : 100));
		run(path(is_tiny ? 8 : 96, is_tiny ? 30 : 1000, 0));
		run(path(is_tiny ? 8 : 1500, is_tiny ? 30 : 10, 1));
		run(path(is_tiny ? 8 : 96, is_tiny ? 30 : 1000, 2));
	}

	template<typename Run>
		requires std::invocable<Run &> && std::same_as<std::invoke_result_t<Run &>, g::k_shortest_result<Length>>
	void row(Workload const &w, std::string const &name, Run run, std::vector<Length> const &expected,
			 std::vector<sp::path> const &oracle, bool should_time) {
		auto const out = run();
		(void)sp::certify(w.n, w.edges, w.source, w.target, out);
		REQUIRE(out.lengths == expected);
		if (w.n <= 9) sp::compare(w.n, w.edges, w.source, w.target, w.k, out, oracle);
		if (should_time) atl_bench::measure(w.label + " k=" + std::to_string(w.k) + " / " + name, run);
	}

	void rows(Workload const &w, bool is_production, bool should_time = true) {
		auto const expected = g::k_shortest_paths(w.n, w.edges, w.source, w.target, w.k).lengths;
		// Full workloads have at least k paths; tiny workloads may exhaust and
		// are checked against exhaustive enumeration below.
		if (w.n > 9) REQUIRE(expected.size() == w.k);
		auto const oracle = w.n <= 9 ? sp::exhaustive(w.n, w.edges, w.source, w.target) : std::vector<sp::path>{};
		row(w, "library", [&] { return g::k_shortest_paths(w.n, w.edges, w.source, w.target, w.k); }, expected, oracle, should_time);
		if (is_production) return;
		row(w, "by plain Yen", [&] { return ex::k_shortest_paths_by_plain_yen(w.n, w.edges, w.source, w.target, w.k); }, expected, oracle, should_time);
		row(w, "by Lawler", [&] { return ex::k_shortest_paths_by_lawler(w.n, w.edges, w.source, w.target, w.k); }, expected, oracle, should_time);
		row(w, "by target potential", [&] { return ex::k_shortest_paths_by_target_potential(w.n, w.edges, w.source, w.target, w.k); }, expected, oracle, should_time);
	}
}

TEST_CASE("k shortest paths race", "[k_shortest_paths]") {
	shapes(true, [](Workload const &w) { rows(w, false, false); });
	shapes(false, [](Workload const &w) { rows(w, false); });
}

TEST_CASE("k shortest paths production", "[.][pr]") {
	shapes(false, [](Workload const &w) { rows(w, true); });
}

TEST_CASE("k shortest paths tiny sanity", "[.][ksp_sanity]") {
	shapes(true, [](Workload const &w) { rows(w, false); });
}

TEST_CASE("k shortest paths sparse sanity", "[.][ksp_sparse_sanity]") {
	// One full-size input, for low-sample checks of heuristic preprocessing
	// versus search savings without running the expensive adversarial suite.
	rows(random_graph(10000, 100000, 10), false);
}

TEST_CASE("k shortest paths benchmark certificate boundaries", "[.][ksp_sanity]") {
	g::k_shortest_result<Length> const malformed{{0, 0}, {0, 1, 0}, {}};
	REQUIRE_FALSE(sp::valid_offsets(malformed));
}
