/**
 * @file
 * @brief Complete simple-path enumeration: plain Yen, Lawler Yen and Lawler
 * with a reverse-distance A* potential. Each row includes CSR construction,
 * searches, candidate deduplication, path reconstruction and allocations.
 * Recorder-sized shapes: random n=512 m=5120 k=10/100/1000,
 * weighted 16x16 grid k=100, equal-length DAG n=48 k=1000,
 * shortcut fans n=256 k=10, parallel-edge chain n=48 k=1000.
 * Separate "large" group: random n=10000 m=100000 k=10/100/1000,
 * weighted 100x100 grid k=10/100, equal-length DAG n=2750 k=1000,
 * shortcut fans n=1400 k=10, parallel-edge chain n=1300 k=1000.
 * Plain Yen and forward Lawler run only random k=10 and the four nonrandom
 * recorder-sized shapes; both are skipped at random k=100/1000 and throughout
 * the large group. Library and target potential run every shape. Every enabled
 * row is certified and agrees on lengths before timing; only tiny validation
 * uses the exhaustive oracle and still exercises all contenders.
 * Budget: about 300 ms per recorder-sized call and at most about 2 s per large
 * call on 4-vCPU x86, under about 40 minutes per config for the recorder's
 * 3 runs x 25 samples plus warmup. Large sizes use noisy single-sample shared-
 * aarch64 sizing, GCC 15.2, 2027-01-02, -O2 -g -DNDEBUG -std=c++23 (plain
 * and -march=native). Random k=1000 fits; DAG, fans and chain are reduced to
 * fit the call budget. The dedicated-server record in docs/k-shortest-paths.md
 * covers the unchanged original group. The default is Lawler with the target
 * potential.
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
		bool runs_forward = true;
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
		for (auto k : {std::size_t(10), std::size_t(100), std::size_t(1000)}) {
			auto w = random_graph(is_tiny ? 7 : 512, is_tiny ? 24 : 5120,
								  is_tiny ? (k == 10 ? 5 : k == 100 ? 10
																	: 30)
										  : k);
			w.runs_forward = is_tiny || k == 10;
			run(w);
		}
		run(grid(is_tiny ? 3 : 16, is_tiny ? 10 : 100));
		run(path(is_tiny ? 8 : 48, is_tiny ? 30 : 1000, 0));
		run(path(is_tiny ? 8 : 256, is_tiny ? 30 : 10, 1));
		run(path(is_tiny ? 8 : 48, is_tiny ? 30 : 1000, 2));
	}

	template<std::invocable<Workload const &> Run>
	void large_shapes(Run run) {
		auto large = [&](Workload w) {
			w.label = "large " + w.label;
			w.runs_forward = false;
			run(w);
		};
		for (auto k : {std::size_t(10), std::size_t(100), std::size_t(1000)}) large(random_graph(10000, 100000, k));
		for (auto k : {std::size_t(10), std::size_t(100)}) large(grid(100, k));
		large(path(2750, 1000, 0));
		large(path(1400, 10, 1));
		large(path(1300, 1000, 2));
	}

	template<typename Run>
		requires std::invocable<Run &> && std::same_as<std::invoke_result_t<Run &>, g::k_shortest_result<Length>>
	void row(Workload const &w, std::string const &name, Run run, std::vector<Length> const &expected,
			 std::vector<sp::path<Length>> const &oracle, bool should_time) {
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
		auto const oracle = w.n <= 9 ? sp::exhaustive(w.n, w.edges, w.source, w.target) : std::vector<sp::path<Length>>{};
		row(w, "library", [&] { return g::k_shortest_paths(w.n, w.edges, w.source, w.target, w.k); }, expected, oracle, should_time);
		if (is_production) return;
		if (w.runs_forward) {
			row(w, "by plain Yen", [&] { return ex::k_shortest_paths_by_plain_yen(w.n, w.edges, w.source, w.target, w.k); }, expected, oracle, should_time);
			row(w, "by Lawler", [&] { return ex::k_shortest_paths_by_lawler(w.n, w.edges, w.source, w.target, w.k); }, expected, oracle, should_time);
		}
		row(w, "by target potential", [&] { return ex::k_shortest_paths_by_target_potential(w.n, w.edges, w.source, w.target, w.k); }, expected, oracle, should_time);
	}
}

TEST_CASE("k shortest paths race", "[k_shortest_paths]") {
	shapes(true, [](Workload const &w) { rows(w, false, false); });
	shapes(false, [](Workload const &w) { rows(w, false); });
	large_shapes([](Workload const &w) { rows(w, false); });
}

TEST_CASE("k shortest paths production", "[.][pr]") {
	shapes(false, [](Workload const &w) { rows(w, true); });
	large_shapes([](Workload const &w) { rows(w, true); });
}

TEST_CASE("k shortest paths large sanity", "[.][ksp_large_sanity]") {
	large_shapes([](Workload const &w) { rows(w, false); });
}

TEST_CASE("k shortest paths tiny sanity", "[.][ksp_sanity]") {
	shapes(true, [](Workload const &w) { rows(w, false); });
}

TEST_CASE("k shortest paths sparse sanity", "[.][ksp_sparse_sanity]") {
	// One recorder-sized input, for low-sample checks of heuristic preprocessing
	// versus search savings without running the other shapes.
	rows(random_graph(512, 5120, 10), false);
}

TEST_CASE("k shortest paths benchmark certificate boundaries", "[.][ksp_sanity]") {
	g::k_shortest_result<Length> const malformed{{0, 0}, {0, 1, 0}, {}};
	REQUIRE_FALSE(sp::valid_offsets(malformed));
}
