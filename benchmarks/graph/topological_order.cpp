/** @file
 * @brief Whole topological-order calls on deterministic DAGs and a cyclic graph.
 * Graph construction and output validation are outside timing and memory probes.
 */
#include "external/topological_order.hpp"
#include <atl/graph/csr.hpp>
#include <atl/graph/topological_order.hpp>
#include <algorithm>
#include <catch2/catch.hpp>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>
#include "../memory.hpp"
#include "workload_inputs.hpp"

namespace topo_bench {
	namespace g = atl::graph;
	using vertex = g::vertex_id;
	using graph = g::csr<vertex>;
	using result = g::topological_order_result;

	/** @brief Recover a cycle from Kahn's residual graph, reusing degrees as marks. */
	template<typename Degree>
	result residual_cycle(graph const &net, std::vector<Degree> &degree, result answer) {
		answer.order.clear();
		std::vector<vertex> predecessor(net.vertex_count(), g::none);
		vertex start = g::none;
		for (vertex u = 0; u < net.vertex_count(); ++u)
			if (degree[u] != 0) {
				start = u;
				for (auto v : net.out_edges(u))
					if (degree[v] != 0) predecessor[v] = u;
			}
		while (degree[start] != 0) {
			degree[start] = 0;
			start = predecessor[start];
		}
		auto v = start;
		do {
			answer.cycle.push_back(v);
			v = predecessor[v];
		} while (v != start);
		std::ranges::reverse(answer.cycle);
		return answer;
	}

	enum class ready { fifo,
					   lifo,
					   heap };

	/** @brief Bounded ready storage avoids growth checks on every newly ready vertex. */
	template<ready Method, typename Degree>
	result kahn_run(graph const &net, std::vector<Degree> degree) {
		auto const n = net.vertex_count();
		// CSR owns one flat edge allocation, including across empty rows.
		if (net.edge_count() != 0) {
			auto const *edges = net.out_edges(0).data();
			for (std::size_t i = 0; i < net.edge_count(); ++i) ++degree[edges[i]];
		}
		result answer;
		answer.order.resize(n);
		auto *const order = answer.order.data();
		// A reverse heap shares the output buffer: its root stays at the far end.
		auto const heap_begin = answer.order.rbegin();
		std::size_t tail = 0, head = 0, stack_begin = n, heap_size = 0;
		auto enqueue = [&](vertex v) {
			if constexpr (Method == ready::fifo)
				order[tail++] = v;
			else if constexpr (Method == ready::lifo)
				// Output grows from the front, the ready stack from the back.
				order[--stack_begin] = v;
			else {
				order[n - 1 - heap_size++] = v;
				std::ranges::push_heap(heap_begin, heap_begin + std::ptrdiff_t(heap_size), std::greater<>{});
			}
		};
		if constexpr (Method == ready::heap) {
			for (vertex v = 0; v < n; ++v)
				if (degree[v] == 0) order[n - 1 - heap_size++] = v;
			std::ranges::make_heap(heap_begin, heap_begin + std::ptrdiff_t(heap_size), std::greater<>{});
		} else {
			for (vertex v = 0; v < n; ++v)
				if (degree[v] == 0) enqueue(v);
		}
		for (;;) {
			vertex u;
			if constexpr (Method == ready::fifo) {
				if (head == tail) break;
				u = order[head++];
			} else if constexpr (Method == ready::lifo) {
				if (stack_begin == n) break;
				u = order[stack_begin++];
				order[tail++] = u;
			} else {
				if (heap_size == 0) break;
				std::ranges::pop_heap(heap_begin, heap_begin + std::ptrdiff_t(heap_size), std::greater<>{});
				u = order[n - heap_size--];
				order[tail++] = u;
			}
			for (auto v : net.out_edges(u))
				if (--degree[v] == 0) enqueue(v);
		}
		if (tail == n) return answer;
		return residual_cycle(net, degree, std::move(answer));
	}

	/** @brief Select the same degree width as the library before entering Kahn. */
	template<ready Method>
	result kahn(graph const &net) {
		if (net.edge_count() <= (std::numeric_limits<atl::uint32>::max)())
			return kahn_run<Method>(net, std::vector<atl::uint32>(net.vertex_count()));
		return kahn_run<Method>(net, std::vector<atl::uint64>(net.vertex_count()));
	}

	/** @brief Iterative three-color DFS with bounded frames and forward row scans. */
	result dfs(graph const &net) {
		struct frame {
			vertex v;			///< Active vertex.
			std::uint32_t next; ///< First unscanned outgoing arc on resumption.
		};

		auto const n = net.vertex_count();
		std::vector<unsigned char> color(n);
		auto stack = std::make_unique_for_overwrite<frame[]>(n);
		std::size_t depth = 0;
		result answer;
		answer.order.resize(n);
		std::size_t remaining = n;
		for (vertex root = 0; root < n; ++root) {
			if (color[root] != 0) continue;
			color[root] = 1;
			auto row = net.out_edges(root);
			std::uint32_t next = 0;
			stack[depth++] = {root, next};
			for (;;) {
				if (next == row.size()) {
					auto u = stack[--depth].v;
					color[u] = 2;
					answer.order[--remaining] = u;
					if (depth == 0) break;
					row = net.out_edges(stack[depth - 1].v);
					next = stack[depth - 1].next;
					continue;
				}
				auto v = row[next++];
				if (color[v] == 2) continue;
				if (color[v] == 1) {
					answer.order.clear();
					auto first = depth - 1;
					while (stack[first].v != v) --first;
					answer.cycle.resize(depth - first);
					for (std::size_t i = first; i < depth; ++i) answer.cycle[i - first] = stack[i].v;
					return answer;
				}
				stack[depth - 1].next = next;
				color[v] = 1;
				row = net.out_edges(v);
				next = 0;
				stack[depth++] = {v, next};
			}
		}
		return answer;
	}

	bool valid_order(graph const &net, std::vector<vertex> const &order) {
		auto const n = net.vertex_count();
		if (order.size() != n) return false;
		std::vector<std::size_t> position(n, n);
		for (std::size_t i = 0; i < n; ++i) {
			if (order[i] >= n || position[order[i]] != n) return false;
			position[order[i]] = i;
		}
		for (vertex u = 0; u < n; ++u)
			for (auto v : net.out_edges(u))
				if (position[u] >= position[v]) return false;
		return true;
	}

	bool valid_cycle(graph const &net, std::vector<vertex> const &cycle) {
		if (cycle.empty()) return false;
		std::vector<bool> seen(net.vertex_count());
		for (std::size_t i = 0; i < cycle.size(); ++i) {
			auto u = cycle[i], v = cycle[(i + 1) % cycle.size()];
			if (u >= net.vertex_count() || seen[u]) return false;
			seen[u] = true;
			if (std::ranges::find(net.out_edges(u), v) == net.out_edges(u).end()) return false;
		}
		return true;
	}

	void check(graph const &net, result const &answer, bool is_dag) {
		REQUIRE(bool(answer) == is_dag);
		if (is_dag) {
			REQUIRE(answer.cycle.empty());
			REQUIRE(valid_order(net, answer.order));
		} else {
			REQUIRE(answer.order.empty());
			REQUIRE(valid_cycle(net, answer.cycle));
		}
	}

	void race(std::string const &name, graph const &net, bool is_dag = true) {
		auto contender = [&](std::string const &algorithm, auto run) {
			check(net, run(), is_dag);
			atl_bench::measure(name + " | topo " + algorithm + " | full", run);
		};
		contender("kahn fifo", [&] { return kahn<ready::fifo>(net); });
		contender("kahn lifo", [&] { return kahn<ready::lifo>(net); });
		contender("dfs reverse postorder", [&] { return dfs(net); });
		contender("library fifo", [&] { return g::topological_order(net); });
		contender("kahn lexicographic heap", [&] { return kahn<ready::heap>(net); });
		contender("library lexicographic heap", [&] { return g::lexicographic_topological_order(net, std::less<>{}); });
		// Exact equality additionally checks the lexicographic contract.
		if (is_dag) REQUIRE(g::lexicographic_topological_order(net, std::less<>{}).order == kahn<ready::heap>(net).order);
#if defined(ATL_BENCH_HAS_BGL) || defined(ATL_BENCH_HAS_LEMON)
		namespace ext = topological_bench::external;
		std::vector<ext::arc> arcs;
		for (vertex u = 0; u < net.vertex_count(); ++u)
			for (auto v : net.out_edges(u)) arcs.emplace_back(u, v);
		auto external_row = [&](auto const &prepared, std::string const &library, bool checked) {
			{
				auto answer = prepared->run(checked);
				REQUIRE(answer.is_dag == is_dag);
				if (is_dag) REQUIRE(valid_order(net, answer.order));
			}
			atl_bench::measure(name + " | topo " + library + " | full", [&] { return prepared->run(checked); }, true);
		};
#ifdef ATL_BENCH_HAS_BGL
		{
			auto prepared = ext::prepare_bgl(net.vertex_count(), arcs);
			external_row(prepared, "bgl topological_sort [Boost " + ext::bgl_version() + "; C++17]", true);
		}
#endif
#ifdef ATL_BENCH_HAS_LEMON
		{
			auto prepared = ext::prepare_lemon(net.vertex_count(), arcs);
			auto suffix = " [LEMON " + ext::lemon_version() + "; C++17]";
			if (is_dag) external_row(prepared, "lemon topologicalSort" + suffix, false);
			external_row(prepared, "lemon checkedTopologicalSort" + suffix, true);
		}
#endif
#endif
	}

#if defined(ATL_BENCH_HAS_BGL) || defined(ATL_BENCH_HAS_LEMON)
	/** @brief Exercise external DAG tests and order orientation on boundary shapes. */
	void check_external(graph const &net, bool is_dag) {
		namespace ext = topological_bench::external;
		std::vector<ext::arc> arcs;
		for (vertex u = 0; u < net.vertex_count(); ++u)
			for (auto v : net.out_edges(u)) arcs.emplace_back(u, v);
		auto verify = [&](auto const &prepared) {
			auto answer = prepared->run(true);
			REQUIRE(answer.is_dag == is_dag);
			if (is_dag) {
				REQUIRE(valid_order(net, answer.order));
				REQUIRE(valid_order(net, prepared->run(false).order));
			} else
				REQUIRE(answer.order.empty());
		};
#ifdef ATL_BENCH_HAS_BGL
		verify(ext::prepare_bgl(net.vertex_count(), arcs));
#endif
#ifdef ATL_BENCH_HAS_LEMON
		verify(ext::prepare_lemon(net.vertex_count(), arcs));
#endif
	}
#endif

	/** @brief Randomly relabeled forward arcs; a path optionally forces depth n. */
	graph random_dag(vertex n, std::size_t m, bool deep = false, bool cyclic = false) {
		std::mt19937 rng(51);
		std::vector<vertex> labels(n);
		std::iota(labels.begin(), labels.end(), vertex{0});
		std::ranges::shuffle(labels, rng);
		std::vector<g::arc<>> arcs;
		arcs.reserve(m);
		if (deep || cyclic)
			for (vertex u = 0; u + 1 < n; ++u) arcs.push_back({labels[u], labels[u + 1]});
		if (cyclic) arcs.push_back({labels[n - 1], labels[0]});
		while (arcs.size() < m) {
			auto u = vertex(rng() % (n - 1));
			auto v = vertex(u + 1 + rng() % (n - 1 - u));
			arcs.push_back({labels[u], labels[v]});
		}
		return graph(n, arcs);
	}

	graph wide_dag() {
		constexpr vertex n = 1'000'000, width = n / 16;
		std::mt19937 rng(73);
		std::vector<vertex> labels(n);
		std::iota(labels.begin(), labels.end(), vertex{0});
		std::ranges::shuffle(labels, rng);
		std::vector<g::arc<>> arcs;
		arcs.reserve(4 * n);
		for (vertex i = 0; i < 4 * n; ++i) {
			auto level = vertex(rng() % 15);
			auto u = vertex(level * width + rng() % width);
			auto v = vertex((level + 1) * width + rng() % width);
			arcs.push_back({labels[u], labels[v]});
		}
		return graph(n, arcs);
	}

	graph grid() {
		constexpr vertex side = 2000;
		std::vector<g::arc<>> arcs;
		arcs.reserve(2 * side * (side - 1));
		for (vertex y = 0; y < side; ++y)
			for (vertex x = 0; x < side; ++x) {
				auto u = vertex(y * side + x);
				if (x + 1 < side) arcs.push_back({u, vertex(u + 1)});
				if (y + 1 < side) arcs.push_back({u, vertex(u + side)});
			}
		return graph(side * side, arcs);
	}
}

TEST_CASE("topological order random DAGs", "[topological_order][benchmark]") {
	using namespace topo_bench;
	race("random DAG n=1e5 m=4e5", random_dag(100'000, 400'000));
	race("random DAG n=1e6 m=4e6", random_dag(1'000'000, 4'000'000));
	race("random DAG n=4e6 m=1.6e7", random_dag(4'000'000, 16'000'000));
}

TEST_CASE("topological order structured DAGs and cycle", "[topological_order][benchmark]") {
	using namespace topo_bench;
	race("wide DAG n=1e6 m=4e6 levels=16", wide_dag());
	race("deep DAG n=1e6 m=4e6", random_dag(1'000'000, 4'000'000, true));
	race("grid DAG 2000x2000", grid());
	race("cyclic n=1e6 m=4e6", random_dag(1'000'000, 4'000'000, false, true), false);
}

TEST_CASE("topological order candidate edge cases", "[topological_order][inputs]") {
	using namespace topo_bench;
	for (auto const &arcs : {std::vector<g::arc<>>{}, {{0, 1}, {0, 1}, {2, 3}}, {{0, 0}}, {{0, 1}, {1, 2}, {2, 1}, {2, 3}}}) {
		graph net(5, arcs);
		bool is_dag = arcs.empty() || arcs.size() == 3;
		check(net, kahn<ready::fifo>(net), is_dag);
		check(net, kahn<ready::lifo>(net), is_dag);
		check(net, kahn<ready::heap>(net), is_dag);
		check(net, dfs(net), is_dag);
#if defined(ATL_BENCH_HAS_BGL) || defined(ATL_BENCH_HAS_LEMON)
		check_external(net, is_dag);
#endif
	}
	graph empty(0, std::vector<g::arc<>>{});
	check(empty, kahn<ready::fifo>(empty), true);
	check(empty, kahn<ready::lifo>(empty), true);
	check(empty, kahn<ready::heap>(empty), true);
	check(empty, dfs(empty), true);
#if defined(ATL_BENCH_HAS_BGL) || defined(ATL_BENCH_HAS_LEMON)
	check_external(empty, true);
#endif
}

TEST_CASE("topological order candidate forward scans and bounded depth", "[topological_order][inputs]") {
	using namespace topo_bench;
	// Lock the baseline's ascending roots and forward adjacency independently.
	graph branching(4, std::vector<g::arc<>>{{0, 1}, {0, 2}});
	REQUIRE(dfs(branching).order == std::vector<vertex>{3, 0, 2, 1});
	graph two_cycles(4, std::vector<g::arc<>>{{0, 1}, {0, 3}, {1, 2}, {2, 0}, {3, 0}});
	REQUIRE(dfs(two_cycles).cycle == std::vector<vertex>{0, 1, 2});
	std::mt19937 rng(97);
	for (unsigned trial = 0; trial < 120; ++trial) {
		vertex const n = 12;
		std::vector<g::arc<>> arcs;
		for (vertex u = 0; u < n; ++u)
			for (vertex v = 0; v < n; ++v)
				if ((trial % 2 == 0 || u < v) && rng() % 7 == 0) arcs.push_back({u, v});
		graph net(n, arcs);
		auto const library = g::topological_order(net);
		check(net, dfs(net), bool(library));
		check(net, kahn<ready::fifo>(net), bool(library));
		REQUIRE(kahn<ready::fifo>(net).order == library.order);
	}
	// Ascending labels force full depth with ascending DFS roots.
	constexpr vertex n = 100'000;
	std::vector<g::arc<>> arcs;
	for (vertex u = 0; u + 1 < n; ++u) arcs.push_back({u, u + 1});
	check(graph(n, arcs), dfs(graph(n, arcs)), true);
	arcs.push_back({n - 1, 0});
	graph cyclic(n, arcs);
	auto const answer = dfs(cyclic);
	check(cyclic, answer, false);
	REQUIRE(answer.cycle.size() == n);
}

TEST_CASE("topological order R-MAT DAG", "[workload][rmat]") {
	auto scale = GENERATE(16u, 20u);
	auto input = atl_bench::rmat(scale, true);
	topo_bench::graph net(input.vertex_count, input.arcs);
	topo_bench::race("R-MAT DAG scale=" + std::to_string(scale), net);
}
