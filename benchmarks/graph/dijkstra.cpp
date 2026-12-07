/** @file
 * @brief Dijkstra throughput, including result storage: lazy binary deletion,
 * indexed binary/4-ary decrease-key, radix buckets and pairing decrease-key.
 * Full and median-target searches on sparse/dense random graphs, grids and
 * paths; setup is excluded. Library finish/iteration and an eager callback
 * with the selected heap measure view overhead. Local indicative measurements
 * (Apple aarch64, GCC 15, -O2, 2026-12-07) are in docs/shortest-paths.md;
 * sparse small-weight radix 110/124 ms versus binary 253/293 ms; loop/eager
 * geometric mean 1.12x/1.11x. Dedicated x86-64 measurements are still required.
 */
#include <atl/graph/csr.hpp>
#include <atl/graph/dijkstra.hpp>
#include <atl/graph/traversal.hpp>
#include <algorithm>
#include <array>
#include <bit>
#include <catch2/catch.hpp>
#include <concepts>
#include <cstddef>
#include <functional>
#include <limits>
#include <queue>
#include <random>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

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

	/** @brief One live entry per vertex with indexed d-ary decrease-key. */
	template<typename Dist, std::size_t Arity>
	struct dijkstra_by_indexed {
		using entry = std::pair<Dist, vertex_id>;
		std::vector<entry> heap;
		std::vector<std::size_t> position;

		explicit dijkstra_by_indexed(std::size_t n) : position(n, std::size_t(-1)) {}

		bool empty() const { return heap.empty(); }

		void put(std::size_t i, entry e) {
			heap[i] = e;
			position[e.second] = i;
		}

		void update(Dist d, vertex_id v) {
			auto i = position[v];
			if (i == std::size_t(-1)) {
				i = heap.size();
				heap.emplace_back(d, v);
			}
			entry e{d, v};
			while (i && e < heap[(i - 1) / Arity]) {
				put(i, heap[(i - 1) / Arity]);
				i = (i - 1) / Arity;
			}
			put(i, e);
		}

		entry pop() {
			auto result = heap.front();
			auto e = heap.back();
			heap.pop_back();
			position[result.second] = std::size_t(-1);
			if (!heap.empty()) {
				std::size_t i = 0;
				while (i * Arity + 1 < heap.size()) {
					auto best = i * Arity + 1;
					auto const end = (std::min)(best + Arity, heap.size());
					for (auto j = best + 1; j < end; ++j)
						if (heap[j] < heap[best]) best = j;
					if (!(heap[best] < e)) break;
					put(i, heap[best]);
					i = best;
				}
				put(i, e);
			}
			return result;
		}
	};

	/** @brief Monotone integral keys partitioned by their highest differing bit. */
	template<std::integral Dist>
	struct dijkstra_by_radix {
		using key = std::make_unsigned_t<Dist>;
		using entry = std::pair<Dist, vertex_id>;
		std::array<std::vector<entry>, std::numeric_limits<key>::digits + 1> buckets;
		key last = 0;
		std::size_t count = 0;
		std::size_t singleton_bucket = 0;

		explicit dijkstra_by_radix(std::size_t) {}

		bool empty() const { return count == 0; }

		void update(Dist d, vertex_id v) {
			auto const i = std::bit_width(key(d) ^ last);
			singleton_bucket = count == 0 ? std::size_t(i) : buckets.size();
			buckets[i].emplace_back(d, v);
			++count;
		}

		entry pop() {
			if (count == 1 && singleton_bucket != buckets.size()) {
				auto result = buckets[singleton_bucket].back();
				buckets[singleton_bucket].pop_back();
				last = key(result.first);
				--count;
				return result;
			}
			if (buckets[0].empty()) {
				std::size_t i = 1;
				while (buckets[i].empty()) ++i;
				last = key(std::ranges::min(buckets[i]).first);
				for (auto e : buckets[i]) buckets[std::bit_width(key(e.first) ^ last)].push_back(e);
				buckets[i].clear();
			}
			auto result = buckets[0].back();
			buckets[0].pop_back();
			--count;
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

		explicit dijkstra_by_selected(std::size_t) {}

		bool empty() const { return heap.empty(); }

		void update(Dist d, vertex_id v) { heap.push(d, v); }

		auto pop() { return heap.pop(); }
	};

	template<typename Dist>
	struct search_result {
		std::vector<Dist> distance;
		std::vector<vertex_id> parent;
		std::vector<edge<Dist> const *> incoming;
		dense_marker settled;

		explicit search_result(std::size_t n) : distance(n, (std::numeric_limits<Dist>::max)()), parent(n, none), incoming(n), settled(n) {}
	};

	/** @brief Eager callback loop with the same result arrays as the library search. */
	template<typename Dist, typename Heap, std::invocable<vertex_id, vertex_id, Dist> Callback>
	auto dijkstra_by_eager(csr<edge<Dist>> const &g, vertex_id target_vertex, Callback callback) {
		search_result<Dist> result(g.vertex_count());
		Heap heap(g.vertex_count());
		result.distance[0] = 0;
		result.parent[0] = 0;
		heap.update(0, 0);
		while (!heap.empty()) {
			auto [d, u] = heap.pop();
			if (!result.settled.try_visit(u)) continue;
			std::invoke(callback, u, result.parent[u], d);
			if (u == target_vertex) break;
			for (auto const &e : g.out_edges(u)) {
				auto nd = Dist(d + e.weight);
				if (nd < result.distance[e.to]) {
					result.distance[e.to] = nd;
					result.parent[e.to] = u;
					result.incoming[e.to] = &e;
					heap.update(nd, e.to);
				}
			}
		}
		return result;
	}

	/** @brief Plain standard priority queue on nested pair adjacency. */
	template<typename Dist>
	auto dijkstra_by_priority_queue(std::vector<std::vector<std::pair<vertex_id, Dist>>> const &g, vertex_id target_vertex) {
		std::vector<Dist> distance(g.size(), (std::numeric_limits<Dist>::max)());
		std::priority_queue<std::pair<Dist, vertex_id>, std::vector<std::pair<Dist, vertex_id>>, std::greater<>> heap;
		distance[0] = 0;
		heap.emplace(0, 0);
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

	template<typename Dist>
	void race(std::string const &shape, int weight_kind) {
		std::size_t n = shape == "dense" ? 10000 : 1000000;
		std::size_t m = shape == "dense" ? 10000000 : 4000000;
		std::mt19937_64 rng(731);
		std::vector<arc<Dist>> arcs;
		arcs.reserve(m);
		auto weight = [&] { return weight_kind == 0 ? Dist(1 + rng() % 10) : weight_kind == 1 ? Dist(1 + rng() % 1000000000)
																							  : Dist(1 + rng() % 100000) / Dist(100); };
		if (shape == "path") {
			for (vertex_id v = 1; v < n; ++v) arcs.push_back({v - 1, v, weight()});
		} else if (shape == "grid") {
			for (vertex_id v = 0; v < n; ++v) {
				if (v % 1000 != 999) {
					arcs.push_back({v, v + 1, weight()});
					arcs.push_back({v + 1, v, weight()});
				}
				if (v + 1000 < n) {
					arcs.push_back({v, v + 1000, weight()});
					arcs.push_back({v + 1000, v, weight()});
				}
			}
		} else {
			for (std::size_t i = 0; i < m; ++i) arcs.push_back({vertex_id(rng() % n), vertex_id(rng() % n), weight()});
		}
		csr<edge<Dist>> graph(n, arcs);
		std::vector<std::vector<std::pair<vertex_id, Dist>>> nested(n);
		for (auto a : arcs) nested[a.from].emplace_back(a.to, a.weight);
		arcs.clear();
		arcs.shrink_to_fit();
		std::vector<vertex_id> order;
		auto expected = dijkstra_by_eager<Dist, dijkstra_by_lazy_binary<Dist>>(graph, none, [&](vertex_id v, vertex_id, Dist) { order.push_back(v); });
		vertex_id median = order[order.size() / 2];
		for (bool is_early : {false, true}) {
			auto target_vertex = is_early ? median : none;
			std::string prefix = shape + (weight_kind == 0 ? "/small" : weight_kind == 1 ? "/large"
																						 : "/double")
							   + (is_early ? "/early " : "/full ");
			auto noop = [](vertex_id, vertex_id, Dist) {};
			auto check = [&]<typename Heap>() {
				auto result = dijkstra_by_eager<Dist, Heap>(graph, target_vertex, noop);
				bool has_exact_settlements = true;
				for (vertex_id v = 0; v < n; ++v)
					if (result.settled.visited(v)) has_exact_settlements &= result.distance[v] == expected.distance[v];
				REQUIRE(has_exact_settlements);
				if (!is_early) REQUIRE(result.distance == expected.distance);
			};
			check.template operator()<dijkstra_by_indexed<Dist, 2>>();
			check.template operator()<dijkstra_by_indexed<Dist, 4>>();
			check.template operator()<dijkstra_by_pairing<Dist>>();
			auto view = dijkstra(graph, 0);
			for (auto const &node : view)
				if (node.vertex == target_vertex) break;
			bool has_exact_settlements = true;
			for (vertex_id v = 0; v < n; ++v)
				if (view.reachable(v)) has_exact_settlements &= view.distance(v) == expected.distance[v];
			REQUIRE(has_exact_settlements);
			auto plain = dijkstra_by_priority_queue(nested, target_vertex);
			if (is_early)
				REQUIRE(plain[target_vertex] == expected.distance[target_vertex]);
			else
				REQUIRE(plain == expected.distance);
			if (!is_early) {
				BENCHMARK(prefix + "library finish") {
					auto search = dijkstra(graph, 0);
					search.finish();
					return search;
				};
			}
			BENCHMARK(prefix + "library loop") {
				auto search = dijkstra(graph, 0);
				for (auto const &node : search)
					if (node.vertex == target_vertex) break;
				return search;
			};
			BENCHMARK(prefix + "by eager selected heap") { return dijkstra_by_eager<Dist, dijkstra_by_selected<Dist>>(graph, target_vertex, noop); };

			BENCHMARK(prefix + "by lazy binary") { return dijkstra_by_eager<Dist, dijkstra_by_lazy_binary<Dist>>(graph, target_vertex, noop); };
			BENCHMARK(prefix + "by indexed binary") { return dijkstra_by_eager<Dist, dijkstra_by_indexed<Dist, 2>>(graph, target_vertex, noop); };
			BENCHMARK(prefix + "by indexed 4-ary") { return dijkstra_by_eager<Dist, dijkstra_by_indexed<Dist, 4>>(graph, target_vertex, noop); };
			if constexpr (std::integral<Dist>) {
				check.template operator()<dijkstra_by_radix<Dist>>();
				BENCHMARK(prefix + "by radix") { return dijkstra_by_eager<Dist, dijkstra_by_radix<Dist>>(graph, target_vertex, noop); };
			}
			BENCHMARK(prefix + "by pairing") { return dijkstra_by_eager<Dist, dijkstra_by_pairing<Dist>>(graph, target_vertex, noop); };
			BENCHMARK(prefix + "by std priority_queue, nested pairs") { return dijkstra_by_priority_queue(nested, target_vertex); };
		}
	}
}

TEST_CASE("Dijkstra sparse small", "[dijkstra][benchmark]") { dijkstra_bench::race<int>("sparse", 0); }

TEST_CASE("Dijkstra sparse large", "[dijkstra][benchmark]") { dijkstra_bench::race<long long>("sparse", 1); }

TEST_CASE("Dijkstra sparse double", "[dijkstra][benchmark]") { dijkstra_bench::race<double>("sparse", 2); }

TEST_CASE("Dijkstra dense small", "[dijkstra][benchmark]") { dijkstra_bench::race<int>("dense", 0); }

TEST_CASE("Dijkstra dense large", "[dijkstra][benchmark]") { dijkstra_bench::race<long long>("dense", 1); }

TEST_CASE("Dijkstra dense double", "[dijkstra][benchmark]") { dijkstra_bench::race<double>("dense", 2); }

TEST_CASE("Dijkstra grid small", "[dijkstra][benchmark]") { dijkstra_bench::race<int>("grid", 0); }

TEST_CASE("Dijkstra grid large", "[dijkstra][benchmark]") { dijkstra_bench::race<long long>("grid", 1); }

TEST_CASE("Dijkstra grid double", "[dijkstra][benchmark]") { dijkstra_bench::race<double>("grid", 2); }

TEST_CASE("Dijkstra path small", "[dijkstra][benchmark]") { dijkstra_bench::race<int>("path", 0); }

TEST_CASE("Dijkstra path large", "[dijkstra][benchmark]") { dijkstra_bench::race<long long>("path", 1); }

TEST_CASE("Dijkstra path double", "[dijkstra][benchmark]") { dijkstra_bench::race<double>("path", 2); }
