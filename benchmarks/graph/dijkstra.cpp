/** @file
 * @brief Dijkstra search throughput including result storage, excluding setup.
 * CGR Rand-4, Rand-Len, Rand-1:4, Square, Wide, Long and PHard, plus optional
 * DIMACS NY roads; full search and median-settled-target stop. Heap contenders
 * differ in lazy deletion versus indexed or pairing decrease-key, or integral
 * radix buckets. Library finish/iteration
 * and the eager callback with the selected heap measure suspension overhead.
 * Optional LEMON/BGL/OR-Tools rows use static graphs built and sorted once in
 * setup. Timed calls include fresh library distance/predecessor maps, heap and
 * search initialization, but exclude graph conversion and correctness queries.
 * External result storage differs from atl's; no extra distance copy/checksum is
 * timed. LEMON also expands the target's outgoing arcs before stopping. Version
 * suffixes in row names survive record.sh unchanged. No measurements recorded.
 * See docs/shortest-paths.md for inputs and protocol.
 */
#include "external/dijkstra.hpp"
#include <atl/ds/indexed_d_ary_heap.hpp>
#include <atl/ds/radix_heap.hpp>
#include <atl/graph/csr.hpp>
#include <atl/graph/dijkstra.hpp>
#include <atl/graph/traversal.hpp>
#include <atl/types/alias.hpp>
#include <algorithm>
#include <catch2/catch.hpp>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <limits>
#include <optional>
#include <queue>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
#include "../memory.hpp"
#include "inputs.hpp"

namespace dijkstra_bench {
	using namespace atl::graph;

	/** @brief Push every improved key; discard obsolete entries at extraction. */
	template<typename Dist>
	struct dijkstra_by_lazy_binary {
		using entry = std::pair<Dist, vertex_id>;
		std::vector<entry> heap;

		explicit dijkstra_by_lazy_binary(std::size_t) {}

		bool empty() const { return heap.empty(); }

		void update(Dist d, vertex_id v) {
			heap.emplace_back(d, v);
			std::ranges::push_heap(heap, std::greater<>{});
		}

		entry pop() {
			std::ranges::pop_heap(heap, std::greater<>{});
			auto result = heap.back();
			heap.pop_back();
			return result;
		}
	};

	/** @brief Pool-backed pairing heap: cut on decrease and two-pass child melding. */
	template<typename Dist>
	struct dijkstra_by_pairing {
		using entry = std::pair<Dist, vertex_id>;

		struct node {
			Dist distance{};
			vertex_id child = none, next = none, previous = none;
			bool is_present = false;
		};

		std::vector<node> nodes;
		std::vector<vertex_id> pairs;
		vertex_id root = none;

		explicit dijkstra_by_pairing(std::size_t n) : nodes(n) {}

		bool empty() const { return root == none; }

		vertex_id meld(vertex_id a, vertex_id b) {
			if (a == none) return b;
			if (b == none) return a;
			if (entry{nodes[b].distance, b} < entry{nodes[a].distance, a}) std::swap(a, b);
			nodes[b].previous = a;
			nodes[b].next = nodes[a].child;
			if (nodes[a].child != none) nodes[nodes[a].child].previous = b;
			nodes[a].child = b;
			return a;
		}

		void update(Dist d, vertex_id v) {
			auto &e = nodes[v];
			e.distance = d;
			if (e.is_present) {
				if (v == root) return;
				auto p = e.previous;
				if (nodes[p].child == v)
					nodes[p].child = e.next;
				else
					nodes[p].next = e.next;
				if (e.next != none) nodes[e.next].previous = p;
				e.previous = e.next = none;
			} else
				e.is_present = true;
			root = meld(root, v);
		}

		entry pop() {
			entry result{nodes[root].distance, root};
			auto at = nodes[root].child;
			nodes[root] = {};
			pairs.clear();
			while (at != none) {
				auto a = at, b = nodes[a].next;
				at = b == none ? none : nodes[b].next;
				nodes[a].previous = nodes[a].next = none;
				if (b != none) nodes[b].previous = nodes[b].next = none;
				pairs.push_back(meld(a, b));
			}
			root = none;
			while (!pairs.empty()) {
				root = meld(pairs.back(), root);
				pairs.pop_back();
			}
			return result;
		}
	};

	/** @brief Eager adapter of the library's selected heap, with no algorithm changes. */
	template<typename Dist>
	struct dijkstra_by_selected {
		typename detail::dijkstra_heap<Dist>::type heap;

		explicit dijkstra_by_selected(std::size_t n) { heap.reset(n); }

		bool empty() const { return heap.empty(); }

		void update(Dist d, vertex_id v) { heap.push(d, v); }

		auto pop() { return heap.pop(); }

		template<std::predicate<std::pair<Dist, vertex_id> const &> Predicate>
			requires requires(typename detail::dijkstra_heap<Dist>::type &queue, Predicate accepts) { queue.pop_valid(accepts); }
		auto pop_valid(Predicate accepts) { return heap.pop_valid(std::move(accepts)); }
	};

	template<typename Dist>
	struct search_result {
		std::vector<Dist> distance;

		struct predecessor {
			vertex_id parent = none;
			atl::uint32 incoming = 0;
		};

		std::vector<predecessor> predecessors;
		dense_marker settled;

		explicit search_result(std::size_t n) : distance(n, (std::numeric_limits<Dist>::max)()), predecessors(n), settled(n) {}
	};

	/** @brief Eager callback loop with the same result arrays as the library search. */
	template<typename Dist, typename Heap, std::invocable<vertex_id, vertex_id, Dist> Callback>
	auto dijkstra_by_eager(csr<edge<Dist>> const &g, vertex_id source, vertex_id target_vertex, Callback callback) {
		search_result<Dist> result(g.vertex_count());
		Heap heap(g.vertex_count());
		result.distance[source] = 0;
		result.predecessors[source].parent = source;
		heap.update(0, source);
		auto accepts = [distance = result.distance.data()](auto const &entry) { return entry.first == distance[entry.second]; };
		while (!heap.empty()) {
			auto entry = [&] {
				if constexpr (requires { heap.pop_valid(accepts); })
					return heap.pop_valid(accepts);
				else
					return std::optional(heap.pop());
			}();
			if (!entry) break;
			auto [d, u] = *entry;
			if (!result.settled.try_visit(u)) continue;
			std::invoke(callback, u, result.predecessors[u].parent, d);
			if (u == target_vertex) break;
			for (atl::uint32 index = 0; auto const &e : g.out_edges(u)) {
				auto nd = Dist(d + e.weight);
				if (nd < result.distance[e.to]) {
					result.distance[e.to] = nd;
					result.predecessors[e.to] = {u, index};
					heap.update(nd, e.to);
				}
				++index;
			}
		}
		return result;
	}

	/** @brief Plain standard priority queue on nested pair adjacency. */
	template<typename Dist>
	auto dijkstra_by_priority_queue(std::vector<std::vector<std::pair<vertex_id, Dist>>> const &g, vertex_id source, vertex_id target_vertex) {
		std::vector<Dist> distance(g.size(), (std::numeric_limits<Dist>::max)());
		std::priority_queue<std::pair<Dist, vertex_id>, std::vector<std::pair<Dist, vertex_id>>, std::greater<>> heap;
		distance[source] = 0;
		heap.emplace(0, source);
		while (!heap.empty()) {
			auto [d, u] = heap.top();
			heap.pop();
			if (distance[u] != d) continue;
			if (u == target_vertex) break;
			for (auto [v, w] : g[u])
				if (Dist(d + w) < distance[v]) {
					distance[v] = Dist(d + w);
					heap.emplace(distance[v], v);
				}
		}
		return distance;
	}

	using atl_bench::measure;

	/** @brief Validate structure before CSR construction; aggregate cheap checks. */
	template<typename Dist>
	void check_input(atl_bench::shortest_path_input<Dist> const &input, std::size_t expected_arcs) {
		REQUIRE(input.vertex_count > 0);
		REQUIRE(input.source < input.vertex_count);
		REQUIRE(input.arcs.size() == expected_arcs);
		bool has_valid_arcs = true;
		for (auto const &a : input.arcs)
			has_valid_arcs &= a.from < input.vertex_count && a.to < input.vertex_count && a.weight >= 0;
		REQUIRE(has_valid_arcs);
	}

	template<typename Dist>
	void race(std::string const &family, atl_bench::shortest_path_input<Dist> input, std::size_t expected_arcs, bool requires_reachability = true, bool includes_pairing = true) {
		check_input(input, expected_arcs);
		auto const n = input.vertex_count;
		auto const source = input.source;
		csr<edge<Dist>> graph(n, input.arcs);
		std::vector<std::vector<std::pair<vertex_id, Dist>>> nested(n);
		for (auto a : input.arcs) nested[a.from].emplace_back(a.to, a.weight);
#if defined(ATL_BENCH_HAS_LEMON) || defined(ATL_BENCH_HAS_BGL) || defined(ATL_BENCH_HAS_ORTOOLS)
		REQUIRE(n <= std::size_t((std::numeric_limits<int>::max)()));
		REQUIRE(input.arcs.size() <= std::size_t((std::numeric_limits<int>::max)()));
		std::vector<external::arc<Dist>> external_arcs;
		external_arcs.reserve(input.arcs.size());
		for (auto a : input.arcs) external_arcs.push_back({a.from, a.to, a.weight});
		std::ranges::sort(external_arcs, [](auto a, auto b) { return std::pair{a.from, a.to} < std::pair{b.from, b.to}; });
#ifdef ATL_BENCH_HAS_LEMON
		auto lemon = external::prepare_lemon(n, source, external_arcs);
#endif
#ifdef ATL_BENCH_HAS_BGL
		auto bgl = external::prepare_bgl(n, source, external_arcs);
#endif
#ifdef ATL_BENCH_HAS_ORTOOLS
		auto ortools = external::prepare_ortools(n, source, external_arcs);
#endif
		external_arcs.clear();
		external_arcs.shrink_to_fit();
#endif
		input.arcs.clear();
		input.arcs.shrink_to_fit();
		std::vector<vertex_id> order;
		auto expected = dijkstra_by_eager<Dist, dijkstra_by_lazy_binary<Dist>>(graph, source, none, [&](vertex_id v, vertex_id, Dist) { order.push_back(v); });
		if (requires_reachability) REQUIRE(order.size() == n);
		REQUIRE_FALSE(order.empty());
		vertex_id median = order[order.size() / 2];
		for (bool is_early : {false, true}) {
			auto target_vertex = is_early ? median : none;
			std::string prefix = family + (is_early ? "/early " : "/full ");
#if defined(ATL_BENCH_HAS_LEMON) || defined(ATL_BENCH_HAS_BGL) || defined(ATL_BENCH_HAS_ORTOOLS)
			auto external_contender = [&](auto const &prepared, std::string const &name, external::heap method = external::heap::binary) {
				{
					auto result = prepared->run(target_vertex, method);
					if (is_early)
						REQUIRE(result->distance(target_vertex) == expected.distance[target_vertex]);
					else {
						bool has_exact_distances = true;
						for (vertex_id v = 0; v < n; ++v) has_exact_distances &= result->distance(v) == expected.distance[v];
						REQUIRE(has_exact_distances);
					}
				}
				measure(prefix + name, [&] { return prepared->run(target_vertex, method); }, true);
			};
#ifdef ATL_BENCH_HAS_LEMON
			auto lemon_suffix = " [LEMON " + external::lemon_version() + "; C++17]";
			external_contender(lemon, "lemon binary heap" + lemon_suffix);
			external_contender(lemon, "lemon 4-ary heap" + lemon_suffix, external::heap::four_ary);
			// LEMON 1.3.1's RadixHeap has int priorities, not a generic key type.
			if constexpr (std::same_as<Dist, int>) external_contender(lemon, "lemon radix heap" + lemon_suffix, external::heap::radix);
#endif
#ifdef ATL_BENCH_HAS_BGL
			// Early stop: exception-runtime storage used by the stop visitor bypasses new, so that
			// row's peak MB is a lower bound (docs/shortest-paths.md). Names stay stable for records.
			external_contender(bgl, "bgl [Boost " + external::bgl_version() + "]");
#endif
#ifdef ATL_BENCH_HAS_ORTOOLS
			external_contender(ortools, "ortools bounded dijkstra [OR-Tools " + external::ortools_version() + "]");
#endif
#endif
			auto noop = [](vertex_id, vertex_id, Dist) {};
			auto contender = [&]<typename Heap>(std::string const &name) {
				{
					auto result = dijkstra_by_eager<Dist, Heap>(graph, source, target_vertex, noop);
					bool has_exact_settlements = true;
					for (vertex_id v = 0; v < n; ++v)
						if (result.settled.visited(v)) has_exact_settlements &= result.distance[v] == expected.distance[v];
					REQUIRE(has_exact_settlements);
					if (is_early)
						REQUIRE(result.settled.visited(target_vertex));
					else
						REQUIRE(result.distance == expected.distance);
				}
				measure(prefix + name, [&] { return dijkstra_by_eager<Dist, Heap>(graph, source, target_vertex, noop); });
			};
			{
				auto view = dijkstra(graph, source);
				for (auto const &node : view)
					if (node.vertex == target_vertex) break;
				bool has_exact_settlements = true;
				for (vertex_id v = 0; v < n; ++v)
					has_exact_settlements &= view.distance(v) == (view.reachable(v) ? expected.distance[v] : (std::numeric_limits<Dist>::max)());
				REQUIRE(has_exact_settlements);
				if (is_early)
					REQUIRE(view.reachable(target_vertex));
				else {
					bool has_all_settlements = true;
					for (auto v : order) has_all_settlements &= view.reachable(v);
					REQUIRE(has_all_settlements);
				}
			}
			{
				auto plain = dijkstra_by_priority_queue(nested, source, target_vertex);
				if (is_early)
					REQUIRE(plain[target_vertex] == expected.distance[target_vertex]);
				else
					REQUIRE(plain == expected.distance);
			}
			if (!is_early) {
				{
					auto search = dijkstra(graph, source);
					search.finish();
					bool has_exact_distances = true;
					for (vertex_id v = 0; v < n; ++v) has_exact_distances &= search.distance(v) == expected.distance[v];
					REQUIRE(has_exact_distances);
				}
				measure(prefix + "library finish", [&] {
					auto search = dijkstra(graph, source);
					search.finish();
					return search;
				});
				auto reusable = dijkstra(graph, source);
				reusable.finish();
				measure(prefix + "library finish restart", [&] {
					reusable.restart(source).finish();
					return reusable.distance(source);
				});
			}
			measure(prefix + "library loop", [&] {
				auto search = dijkstra(graph, source);
				for (auto const &node : search)
					if (node.vertex == target_vertex) break;
				return search;
			});
			{
				auto reusable = dijkstra(graph, source);
				auto run = [&] {
					reusable.restart(source);
					for (auto node : reusable)
						if (node.vertex == target_vertex) break;
					return reusable.distance(is_early ? target_vertex : source);
				};
				REQUIRE(run() == expected.distance[is_early ? target_vertex : source]);
				measure(prefix + "library loop restart", run);
			}
			contender.template operator()<dijkstra_by_selected<Dist>>("by eager selected heap");
			contender.template operator()<dijkstra_by_lazy_binary<Dist>>("by lazy binary");
			auto library_contender = [&]<dijkstra_queue Heap>(std::string const &name) {
				auto run = [&] {
					auto search = dijkstra(graph, source, Heap{});
					if (is_early) {
						for (auto const &node : search)
							if (node.vertex == target_vertex) break;
					} else
						search.finish();
					return search;
				};
				{
					auto result = run();
					bool has_exact_distances = true;
					for (vertex_id v = 0; v < n; ++v)
						has_exact_distances &= result.distance(v) == (result.reachable(v) ? expected.distance[v] : (std::numeric_limits<Dist>::max)());
					REQUIRE(has_exact_distances);
					if (is_early)
						REQUIRE(result.reachable(target_vertex));
					else {
						bool has_all_settlements = true;
						for (auto v : order) has_all_settlements &= result.reachable(v);
						REQUIRE(has_all_settlements);
					}
				}
				measure(prefix + name, run);
				auto reusable = dijkstra(graph, source, Heap{});
				auto restart = [&] {
					reusable.restart(source);
					if (is_early) {
						for (auto node : reusable)
							if (node.vertex == target_vertex) break;
					} else
						reusable.finish();
					return reusable.distance(is_early ? target_vertex : source);
				};
				REQUIRE(restart() == expected.distance[is_early ? target_vertex : source]);
				measure(prefix + name + " restart", restart);
			};
			library_contender.template operator()<atl::indexed_d_ary_heap<Dist, 4>>("library indexed 4-ary");
			library_contender.template operator()<atl::indexed_d_ary_heap<Dist, 2>>("library indexed binary");
			if constexpr (requires { typename atl::radix_heap<Dist, vertex_id>; })
				library_contender.template operator()<atl::radix_heap<Dist, vertex_id>>("library radix heap");
			if (includes_pairing) contender.template operator()<dijkstra_by_pairing<Dist>>("by pairing");
			measure(prefix + "by std priority_queue, nested pairs", [&] { return dijkstra_by_priority_queue(nested, source, target_vertex); });
		}
		if (family == "Rand-4/int") {
			auto consume = [](auto &search) {
				std::uint64_t checksum = 0;
				unsigned count = 0;
				for (auto node : search) {
					checksum += node.vertex + std::uint64_t(node.distance);
					if (++count == 64) break;
				}
				return checksum;
			};
			auto fresh = [&] {
				std::uint64_t checksum = 0;
				for (vertex_id root = 0; root < 1000; ++root) {
					auto search = dijkstra(graph, root);
					checksum += consume(search);
				}
				return checksum;
			};
			auto const expected_checksum = fresh();
			measure(family + "/many small searches fresh", fresh);
			auto reusable = dijkstra(graph, 0);
			auto restart = [&] {
				std::uint64_t checksum = 0;
				for (vertex_id root = 0; root < 1000; ++root) {
					reusable.restart(root);
					checksum += consume(reusable);
				}
				return checksum;
			};
			REQUIRE(restart() == expected_checksum);
			measure(family + "/many small searches restart", restart);
		}
	}
}

// Pairing exceeded the budget cutoff on integral Rand-4, Rand-Len, Wide and PHard.
TEST_CASE("Dijkstra Rand-4", "[dijkstra][benchmark]") {
	dijkstra_bench::race("Rand-4/int", atl_bench::sprand(1 << 20, 4 << 20, 10000, 261), 4 << 20, true, false);
}

TEST_CASE("Dijkstra Rand-4 double", "[dijkstra][benchmark]") {
	dijkstra_bench::race("Rand-4/double", atl_bench::sprand<double>(1 << 20, 4 << 20, 10000, 261), 4 << 20);
}

TEST_CASE("Dijkstra Rand-Len", "[dijkstra][benchmark]") {
	for (int c : {1, 100, 1000000})
		dijkstra_bench::race("Rand-Len/" + std::to_string(c), atl_bench::sprand(1 << 17, 4 << 17, c, 961), 4 << 17, true, false);
}

TEST_CASE("Dijkstra Rand-1:4", "[dijkstra][benchmark]") {
	dijkstra_bench::race("Rand-1:4", atl_bench::sprand(4096, 4096 * 1024, 10000, 551), 4096 * 1024);
}

TEST_CASE("Dijkstra Square", "[dijkstra][benchmark]") {
	dijkstra_bench::race("Square", atl_bench::spgrid(1024, 1024, {}, 571), 3 * 1024 * 1024);
}

TEST_CASE("Dijkstra Wide", "[dijkstra][benchmark]") {
	dijkstra_bench::race("Wide", atl_bench::spgrid(16, 32768, {}, 181), 3 * 16 * 32768, true, false);
}

TEST_CASE("Dijkstra Long", "[dijkstra][benchmark]") {
	dijkstra_bench::race("Long", atl_bench::spgrid(32768, 16, {}, 181), 3 * 32768 * 16);
}

TEST_CASE("Dijkstra PHard", "[dijkstra][benchmark]") {
	// Sum the five forward offsets (1,6,11,16,21): y * (5*x - 55).
	dijkstra_bench::race("PHard", atl_bench::spgrid<std::int64_t>(8192, 32, atl_bench::phard_options(), 611),
						 32 + 8192 * (32 + 64) + 32 * (5 * 8192 - 55), true, false);
}

TEST_CASE("Dijkstra road NY", "[dijkstra][benchmark][road]") {
	auto directory = std::getenv("ATL_BENCH_DATA");
	if (directory == nullptr) SKIP("Set ATL_BENCH_DATA to the directory containing USA-road-t.NY.gr");
	auto input = atl_bench::read_dimacs_gr(std::filesystem::path(directory) / "USA-road-t.NY.gr");
	if (!input) SKIP("USA-road-t.NY.gr is missing or unreadable");
	auto const m = input->arcs.size();
	dijkstra_bench::race("road NY", std::move(*input), m, false);
}

TEST_CASE("Shortest path generator checks", "[dijkstra][inputs]") {
	using namespace dijkstra_bench;
	for (int c : {1, 100, 1000000}) {
		auto input = atl_bench::sprand(16, 64, c, 961);
		check_input(input, 64);
		bool has_cycle = true, has_bounded_lengths = true;
		for (std::size_t i = 0; i < input.arcs.size(); ++i) {
			auto const &a = input.arcs[i];
			if (i < 16) has_cycle &= a.from == i && a.to == (i + 1) % 16 && a.weight == 1;
			has_bounded_lengths &= a.from != a.to && a.weight <= c && (c != 1 || a.weight == 1);
		}
		REQUIRE(has_cycle);
		REQUIRE(has_bounded_lengths);
		auto copy = atl_bench::sprand(16, 64, c, 961);
		bool is_reproducible = true;
		for (std::size_t i = 0; i < input.arcs.size(); ++i)
			is_reproducible &= input.arcs[i].from == copy.arcs[i].from && input.arcs[i].to == copy.arcs[i].to && input.arcs[i].weight == copy.arcs[i].weight;
		REQUIRE(is_reproducible);
	}
	for (bool is_phard : {false, true}) {
		auto input = atl_bench::spgrid<std::int64_t>(32, 4, is_phard ? atl_bench::phard_options() : atl_bench::spgrid_options{}, 611);
		check_input(input, is_phard ? 4 + 32 * (4 + 64) + 4 * (5 * 32 - 55) : 3 * 32 * 4);
		csr<edge<std::int64_t>> graph(input.vertex_count, input.arcs);
		auto search = dijkstra(graph, input.source);
		search.finish();
		bool is_reachable = true;
		for (vertex_id v = 0; v < input.vertex_count; ++v) is_reachable &= search.reachable(v);
		REQUIRE(is_reachable);
	}
	{
		auto options = atl_bench::phard_options();
		options.inter_min = options.inter_max = 7;
		options.linear_multiplier = 2;
		auto input = atl_bench::spgrid<std::int64_t>(32, 4, options, 611);
		bool has_exact_lengths = true;
		for (auto a : input.arcs) {
			if (a.from == input.source)
				has_exact_lengths &= a.weight == 7;
			else if (a.from / 4 != a.to / 4) {
				auto dx = std::int64_t(a.to / 4 - a.from / 4);
				has_exact_lengths &= a.from % 4 == a.to % 4 && dx <= 21 && (dx - 1) % 5 == 0 && a.weight == 7 * (2 * dx) * dx * dx;
			}
		}
		REQUIRE(has_exact_lengths);
	}

	auto acyclic = atl_bench::spacyc(32, 512, 10000, 961);
	check_input(acyclic, 512);
	bool is_forward = true;
	for (auto a : acyclic.arcs) is_forward &= a.from < a.to && a.weight <= 10000;
	REQUIRE(is_forward);
	for (std::size_t i = 0; i < 31; ++i) {
		REQUIRE(acyclic.arcs[i].from == i);
		REQUIRE(acyclic.arcs[i].to == i + 1);
		REQUIRE(acyclic.arcs[i].weight == 1);
	}
}

#if defined(ATL_BENCH_HAS_LEMON) || defined(ATL_BENCH_HAS_BGL) || defined(ATL_BENCH_HAS_ORTOOLS)
TEST_CASE("External Dijkstra edge cases", "[dijkstra][inputs]") {
	using namespace dijkstra_bench;
	auto check = []<typename Dist>() {
		// Parallel unequal arcs, zero cycle, a self-loop and an isolated vertex;
		// fractional doubles and 64-bit lengths also detect accidental narrowing.
		Dist weight = 7;
		if constexpr (std::same_as<Dist, double>) weight = 0.5;
		if constexpr (std::same_as<Dist, std::int64_t>) weight = std::int64_t(1) << 33;
		std::vector<external::arc<Dist>> arcs{{0, 0, 0}, {0, 1, Dist(weight + 2)}, {0, 1, weight}, {1, 2, 0}, {2, 1, 0}};
		std::vector<Dist> expected{0, weight, weight, (std::numeric_limits<Dist>::max)()};
		auto verify = [&](auto const &graph, external::heap method = external::heap::binary) {
			auto full = graph->run(external::no_target, method);
			for (external::vertex v = 0; v < expected.size(); ++v) REQUIRE(full->distance(v) == expected[v]);
			for (external::vertex v = 0; v < expected.size(); ++v) {
				auto early = graph->run(v, method);
				REQUIRE(early->distance(v) == expected[v]);
			}
		};
#ifdef ATL_BENCH_HAS_LEMON
		auto lemon = external::prepare_lemon(4, 0, arcs);
		verify(lemon);
		verify(lemon, external::heap::four_ary);
		if constexpr (std::same_as<Dist, int>) verify(lemon, external::heap::radix);
#endif
#ifdef ATL_BENCH_HAS_BGL
		verify(external::prepare_bgl(4, 0, arcs));
#endif
#ifdef ATL_BENCH_HAS_ORTOOLS
		verify(external::prepare_ortools(4, 0, arcs));
#endif
	};
	check.template operator()<int>();
	check.template operator()<double>();
	check.template operator()<std::int64_t>();
}
#endif
