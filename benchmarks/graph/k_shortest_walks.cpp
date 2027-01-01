/**
 * @file
 * @brief Complete Eppstein searches: library lengths versus flat reconstructed walks,
 * and class/forest child-walk versus version-pop contenders for each meld policy.
 * Times throughput including target Dijkstra, sidetrack staging and allocations on
 * sparse random digraphs, grids, equal-length DAGs, zero cycles and parallel paths.
 * Historical EPYC-Milan GCC 15.2 -O2/-march=native, 2026-11-22 forest-walk tuning:
 * randomized 88.8/94.5 ms, weight-biased 90.9/99.4, rank-leftist 97.8/98.1
 * (n=1e5 m=3e5 k=3e5). No complete four-way record settles the search method;
 * retain randomized forest traversal. See docs/k-shortest-paths.md for evidence.
 */
#include <atl/ds/persistent_heap.hpp>
#include <atl/experimental/ds/persistent_heap_variants.hpp>
#include <atl/experimental/graph/k_shortest_walks.hpp>
#include <atl/experimental/graph/k_shortest_walks_variants.hpp>
#include <atl/graph/k_shortest_walks.hpp>
#include <atl/types/alias.hpp>
#include <algorithm>
#include <catch2/catch.hpp>
#include <concepts>
#include <cstddef>
#include <functional>
#include <queue>
#include <random>
#include <string>
#include <utility>
#include <vector>
#include "../memory.hpp"

namespace {
	namespace g = atl::graph;
	namespace ex = atl::experimental;
	using V = g::vertex_id;
	using Length = atl::int64;
	using Arc = g::arc<Length>;
	using Policy = ex::persistent_heap_algorithm;

	struct Workload {
		std::string label;
		V n;
		std::vector<Arc> edges;
		V source, target;
		std::size_t k;
	};

	Workload random_graph(V n, std::size_t m, std::size_t k) {
		Workload w{"random n=" + std::to_string(n) + " m=" + std::to_string(m), n, {}, 0, V(n - 1), k};
		std::mt19937_64 random(20261023);
		// A cycle guarantees reachability and at least k walks.
		for (V v = 0; v < n; ++v) w.edges.push_back({v, V((v + 1) % n), 1});
		while (w.edges.size() < m) w.edges.push_back({V(random() % n), V(random() % n), Length(random() % 100)});
		return w;
	}

	Workload grid(V side, std::size_t k) {
		V const n = side * side;
		Workload w{"grid side=" + std::to_string(side), n, {}, 0, V(n - 1), k};
		for (V v = 0; v < n; ++v) {
			if (v % side != side - 1) {
				w.edges.push_back({v, V(v + 1), 1});
				w.edges.push_back({V(v + 1), v, 1});
			}
			if (v + side < n) {
				w.edges.push_back({v, V(v + side), 1});
				w.edges.push_back({V(v + side), v, 1});
			}
		}
		return w;
	}

	Workload path(V n, std::size_t k, unsigned shape) {
		Workload w{shape == 0 ? "equal DAG" : shape == 1 ? "zero cycles"
														 : "parallel path",
				   n,
				   {},
				   0,
				   V(n - 1),
				   k};
		w.label += " n=" + std::to_string(n);
		for (V v = 1; v < n; ++v) {
			w.edges.push_back({V(v - 1), v, shape == 1 ? 0 : 1});
			if (shape == 0 && v > 1) w.edges.push_back({V(v - 2), v, 2});
			if (shape == 1) {
				w.edges.push_back({v, v, 0});
				w.edges.push_back({v, V(v - 1), 0});
			}
			if (shape == 2) w.edges.push_back({V(v - 1), v, shape == 1 ? 0 : 1});
		}
		return w;
	}

	template<typename Run>
		requires std::invocable<Run &, Workload const &>
	void shapes(bool is_tiny, Run run) {
		for (auto k : {std::size_t(10), std::size_t(1000), std::size_t(100000)})
			run(random_graph(is_tiny ? 8 : 100000, is_tiny ? 32 : 1000000, is_tiny ? (k == 10 ? 10 : k == 1000 ? 30
																											   : 100)
																				   : k));
		run(grid(is_tiny ? 3 : 100, is_tiny ? 20 : 1000));
		run(path(is_tiny ? 8 : 10000, is_tiny ? 20 : 1000, 0));
		run(path(is_tiny ? 8 : 1000, is_tiny ? 20 : 1000, 1));
		run(path(is_tiny ? 8 : 10000, is_tiny ? 20 : 100, 2));
	}

	std::vector<Length> brute(Workload const &w) {
		std::vector<std::size_t> pops(w.n);
		using Entry = std::pair<Length, V>;
		std::priority_queue<Entry, std::vector<Entry>, std::greater<>> queue;
		queue.emplace(0, w.source);
		std::vector<Length> result;
		while (!queue.empty() && result.size() < w.k) {
			auto const [length, v] = queue.top();
			queue.pop();
			if (pops[v]++ >= w.k) continue;
			if (v == w.target) result.push_back(length);
			for (auto const &e : w.edges)
				if (e.from == v) queue.emplace(length + e.weight, e.to);
		}
		return result;
	}

	template<typename Value>
	bool valid_offsets(g::k_shortest_walks_result<Value> const &out) {
		return out.offsets.size() == out.lengths.size() + 1 && out.offsets.front() == 0
			&& std::ranges::is_sorted(out.offsets) && out.offsets.back() == out.edge_ids.size();
	}

	void certify(Workload const &w, g::k_shortest_walks_result<Length> const &out) {
		REQUIRE(std::ranges::is_sorted(out.lengths));
		// Validate every boundary before any edge_ids access, including later walks.
		REQUIRE(valid_offsets(out));
		for (std::size_t i = 0; i < out.lengths.size(); ++i) {
			V v = w.source;
			Length length = 0;
			for (auto j = out.offsets[i]; j < out.offsets[i + 1]; ++j) {
				auto const id = out.edge_ids[j];
				REQUIRE(id < w.edges.size());
				auto const &e = w.edges[id];
				REQUIRE(e.from == v);
				v = e.to;
				length += e.weight;
			}
			REQUIRE(v == w.target);
			REQUIRE(length == out.lengths[i]);
		}
	}

	template<typename Run>
		requires std::invocable<Run &> && std::same_as<std::invoke_result_t<Run &>, std::vector<Length>>
	void row(std::string const &label, Run run, std::vector<Length> const &expected, bool should_time) {
		auto const result = run();
		REQUIRE(std::ranges::is_sorted(result));
		REQUIRE(result == expected);
		if (should_time) atl_bench::measure(label, run);
	}

	template<typename Heap, typename Forest>
		requires ex::eppstein_class_heap<Heap> && ex::eppstein_forest_heap<Forest>
	void contenders(Workload const &w, std::string const &label, std::vector<Length> const &expected, bool should_time) {
		// Every sample includes preprocessing, just as the library calls do.
		auto run = [&](auto enumerate) {
			auto const tree = ex::shortest_paths_to(w.n, w.edges, w.target);
			auto const lists = ex::sidetracks_of(w.n, w.edges, tree);
			return enumerate(tree, lists);
		};
		row(label + " / by class walk", [&] { return run([&](auto const &t, auto const &l) { return ex::k_shortest_walks_by_class_walk<Heap>(w.n, t, l, w.source, w.target, w.k); }); }, expected, should_time);
		row(label + " / by class pop", [&] { return run([&](auto const &t, auto const &l) { return ex::k_shortest_walks_by_class_pop<Heap>(w.n, t, l, w.source, w.target, w.k); }); }, expected, should_time);
		row(label + " / by forest walk", [&] { return run([&](auto const &t, auto const &l) { return ex::k_shortest_walks_by_forest_walk<Forest>(w.n, t, l, w.source, w.target, w.k); }); }, expected, should_time);
		row(label + " / by forest pop", [&] { return run([&](auto const &t, auto const &l) { return ex::k_shortest_walks_by_forest_pop<Forest>(w.n, t, l, w.source, w.target, w.k); }); }, expected, should_time);
	}

	void rows(Workload const &w, bool is_production, bool should_time = true) {
		auto const label = w.label + " k=" + std::to_string(w.k);
		auto const expected = g::k_shortest_walks(w.n, w.edges, w.source, w.target, w.k, g::lengths_only);
		REQUIRE(expected.size() == w.k);
		REQUIRE(std::ranges::is_sorted(expected));
		if (w.n <= 16) REQUIRE(expected == brute(w));
		{
			auto const out = g::k_shortest_walks(w.n, w.edges, w.source, w.target, w.k);
			certify(w, out);
			REQUIRE(out.lengths == expected);
		}
		row(label + " / library lengths", [&] { return g::k_shortest_walks(w.n, w.edges, w.source, w.target, w.k, g::lengths_only); }, expected, should_time);
		if (should_time) atl_bench::measure(label + " / library walks", [&] { return g::k_shortest_walks(w.n, w.edges, w.source, w.target, w.k); });
		if (is_production) return;
		using Track = ex::sidetrack;
		using Compare = ex::cheaper_sidetrack;
		contenders<atl::persistent_heap<Track, Compare>, atl::persistent_heap_forest<Track, Compare>>(w, label + " / in-arena heapify", expected, should_time);
		auto const policy = [&]<Policy Algorithm>(std::string const &name) {
			using Heap = ex::persistent_heap_by_meld_policy<Track, Compare, Algorithm>;
			using Forest = ex::persistent_heap_forest_by_meld_policy<Track, Compare, Algorithm>;
			contenders<Heap, Forest>(w, label + " / " + name, expected, should_time);
		};
		policy.template operator()<Policy::rank_leftist>("rank leftist");
		policy.template operator()<Policy::weight_biased>("weight biased");
		policy.template operator()<Policy::randomized>("randomized meld");
	}
}

TEST_CASE("k shortest walks race", "[k_shortest_walks]") {
	// Small-input oracle checks cover every contender before large-input timings.
	shapes(true, [](Workload const &w) { rows(w, false, false); });
	shapes(false, [](Workload const &w) { rows(w, false); });
}

TEST_CASE("k shortest walks production", "[.][pr]") {
	shapes(false, [](Workload const &w) { rows(w, true); });
}

TEST_CASE("k shortest walks tiny sanity", "[.][ksw_sanity]") {
	shapes(true, [](Workload const &w) { rows(w, false); });
}

TEST_CASE("k shortest walks benchmark certificate boundaries", "[.][ksw_sanity]") {
	g::k_shortest_walks_result<Length> const malformed{{0, 0}, {0, 1, 0}, {}};
	REQUIRE_FALSE(valid_offsets(malformed));
}
