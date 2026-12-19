/** @file
 * @brief Minimum spanning forest comparisons. Input/native graph preparation and
 * correctness checks are untimed; complete algorithms and their scratch allocate
 * afresh. Every row uses the common peak-allocation census.
 */
#include "external/minimum_spanning_forest.hpp"
#include <atl/graph/boruvka.hpp>
#include <atl/graph/dense_prim.hpp>
#include <atl/graph/kruskal.hpp>
#include <atl/graph/kruskal_reconstruction_forest.hpp>
#include <atl/graph/minimum_spanning_forest_variants.hpp>
#include <algorithm>
#include <bit>
#include <catch2/catch.hpp>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <limits>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <utility>
#include <vector>
#include "../memory.hpp"
#include "workload_inputs.hpp"

namespace g = atl::graph;
namespace native = mst_bench::external;
namespace ex = atl::experimental;
using vertex = g::vertex_id;
using weight = std::int64_t;
using edge = g::arc<weight>;
using total = native::total;

namespace {
	struct dsu {
		std::vector<int> parent;

		explicit dsu(vertex n) : parent(n, -1) {}

		int find(int v) {
			return parent[static_cast<std::size_t>(v)] < 0 ? v : parent[static_cast<std::size_t>(v)] = find(parent[static_cast<std::size_t>(v)]);
		}

		bool unite(vertex u, vertex v) {
			auto a = find(static_cast<int>(u)), b = find(static_cast<int>(v));
			if (a == b) return false;
			if (parent[static_cast<std::size_t>(a)] > parent[static_cast<std::size_t>(b)]) std::swap(a, b);
			parent[static_cast<std::size_t>(a)] += parent[static_cast<std::size_t>(b)];
			parent[static_cast<std::size_t>(b)] = a;
			return true;
		}
	};

	total by_kruskal(vertex n, std::vector<edge> edges) {
		std::sort(edges.begin(), edges.end(), [](auto const &a, auto const &b) { return a.weight < b.weight; });
		dsu sets(n);
		total answer;
		for (auto const &e : edges)
			if (sets.unite(e.from, e.to)) answer += e.weight;
		return answer;
	}

	total library_kruskal(vertex n, std::vector<edge> const &edges, bool wide) {
		if (wide) return g::kruskal<total>(n, edges).total;
		return total(g::kruskal<weight>(n, edges).total);
	}

	void externals(std::string const &name, vertex n, std::vector<edge> const &edges, total expected, bool prim_only = false) {
#if defined(ATL_BENCH_HAS_BGL) || defined(ATL_BENCH_HAS_LEMON) || defined(ATL_BENCH_HAS_ORTOOLS)
		std::vector<native::edge> input;
		input.reserve(edges.size());
		for (auto const &e : edges) input.push_back({e.from, e.to, e.weight});
		auto race = [&](std::string const &method, std::unique_ptr<native::prepared> prepared) {
			REQUIRE(prepared->run() == expected);
			atl_bench::measure(name + " | " + method, [&] { return prepared->run(); }, true);
		};
		for (bool prim : {false, true}) {
			if (prim_only && !prim) continue;
#ifdef ATL_BENCH_HAS_BGL
			race("Boost " + native::bgl_version() + (prim ? " prim_minimum_spanning_tree" : " kruskal_minimum_spanning_tree"), native::prepare_bgl(n, input, prim));
#endif
#ifdef ATL_BENCH_HAS_LEMON
			if (!prim || prim_only) race("LEMON " + native::lemon_version() + " kruskal", native::prepare_lemon(n, input, false));
#endif
#ifdef ATL_BENCH_HAS_ORTOOLS
			race("OR-Tools " + native::ortools_version() + (prim ? " BuildPrimMinimumSpanningTree" : " BuildKruskalMinimumSpanningTree"), native::prepare_ortools(n, input, prim));
#endif
		}
#else
		(void)name;
		(void)n;
		(void)edges;
		(void)expected;
		(void)prim_only;
#endif
	}

	template<ex::mst_order Order>
	void variant_race(std::string const &name, std::string const &variant, vertex n, std::vector<edge> const &edges, bool wide) {
		auto reference = g::kruskal(n, edges);
		auto run = [&] {
			if (wide) return ex::kruskal_by_sorted_endpoints<Order, total>(n, edges).total;
			return total(ex::kruskal_by_sorted_endpoints<Order, weight>(n, edges).total);
		};
		REQUIRE(ex::kruskal_by_sorted_endpoints<Order>(n, edges).edge_ids == reference.edge_ids);
		REQUIRE(run() == library_kruskal(n, edges, wide));
		atl_bench::measure(name + " | by " + variant, run);
	}

	void race(std::string const &name, vertex n, std::vector<edge> const &edges, bool wide = false) {
		auto expected = library_kruskal(n, edges, wide);
		REQUIRE(by_kruskal(n, edges) == expected);
		atl_bench::measure(name + " | library", [&] { return library_kruskal(n, edges, wide); });
		if (name == "random n=1000000 m=4n w<1000000000") {
			REQUIRE(total(g::kruskal<weight>(n, edges, std::ranges::sort).total) == expected);
			atl_bench::measure(name + " | library with std::ranges::sort sorter", [&] { return g::kruskal<weight>(n, edges, std::ranges::sort).total; });
		}
		atl_bench::measure(name + " | by ACL-style Kruskal", [&] { return by_kruskal(n, edges); });
		variant_race<ex::mst_order::pair_radix>(name, "pair radix endpoints", n, edges, wide);
		variant_race<ex::mst_order::planes>(name, "planes endpoints", n, edges, wide);
		variant_race<ex::mst_order::comparison>(name, "comparison endpoints", n, edges, wide);
		variant_race<ex::mst_order::hybrid>(name, "size hybrid endpoints", n, edges, wide);
		variant_race<ex::mst_order::radix11>(name, "11-bit radix endpoints", n, edges, wide);
		externals(name, n, edges, expected);
	}

	std::vector<edge> random_edges(vertex n, std::size_t m, std::uint64_t bound, std::uint64_t seed = 1) {
		std::mt19937_64 rng(seed);
		std::vector<edge> edges;
		edges.reserve(m);
		for (std::size_t i = 0; i < m; ++i) {
			auto u = vertex(rng() % n), v = vertex(rng() % n);
			auto w = bound == 0 ? std::bit_cast<weight>(rng()) : static_cast<weight>(rng() % bound);
			edges.push_back({u, v, w});
		}
		return edges;
	}

	weight cost(vertex u, vertex v) {
		auto [a, b] = (std::minmax)(u, v);
		auto x = std::uint64_t(a) * 0x9e3779b97f4a7c15ULL + std::uint64_t(b) * 0xbf58476d1ce4e5b9ULL;
		x ^= x >> 30;
		return weight(x % 1'000'000'000);
	}

	weight array_prim(vertex n) {
		std::vector<weight> distance(n, (std::numeric_limits<weight>::max)());
		std::vector<unsigned char> used(n);
		distance[0] = 0;
		weight answer = 0;
		for (vertex i = 0; i < n; ++i) {
			vertex best = g::none;
			for (vertex v = 0; v < n; ++v)
				if (!used[v] && (best == g::none || distance[v] < distance[best])) best = v;
			used[best] = 1;
			answer += distance[best];
			for (vertex v = 0; v < n; ++v)
				if (!used[v]) distance[v] = (std::min)(distance[v], cost(best, v));
		}
		return answer;
	}

	struct trie {
		struct node {
			vertex child[2]{g::none, g::none};
			vertex first = g::none, lo = g::none, hi = 0;
		};

		std::vector<node> nodes{1};
		std::span<std::uint32_t const> values;
		int highest;

		explicit trie(std::span<std::uint32_t const> v, int bit = 29) : values(v), highest(bit) {}

		void insert(vertex id) {
			vertex p = 0;
			for (int bit = highest; bit >= 0; --bit) {
				auto b = (values[id] >> bit) & 1U;
				if (nodes[p].child[b] == g::none) {
					nodes[p].child[b] = vertex(nodes.size());
					nodes.emplace_back();
				}
				p = nodes[p].child[b];
			}
			nodes[p].first = id;
		}

		void label(std::span<vertex const> component) {
			for (std::size_t i = nodes.size(); i-- > 0;) {
				auto &p = nodes[i];
				p.lo = g::none;
				p.hi = 0;
				if (p.first != g::none) p.lo = p.hi = component[p.first];
				for (auto c : p.child)
					if (c != g::none) {
						p.lo = (std::min)(p.lo, nodes[c].lo);
						p.hi = (std::max)(p.hi, nodes[c].hi);
					}
			}
		}

		vertex query(std::uint32_t value, vertex excluded = g::none) const {
			auto valid = [&](vertex p) { return p != g::none && (excluded == g::none || nodes[p].lo != excluded || nodes[p].hi != excluded); };
			if (!valid(0)) return g::none;
			vertex p = 0;
			for (int bit = highest; bit >= 0; --bit) {
				auto b = (value >> bit) & 1U;
				p = valid(nodes[p].child[b]) ? nodes[p].child[b] : nodes[p].child[b ^ 1U];
			}
			return nodes[p].first;
		}
	};

	weight xor_boruvka(std::vector<std::uint32_t> const &values) {
		trie tree(values);
		// Adjacent equal values supply every component with a zero-cost cut.
		// After those cuts merge, one trie representative per value suffices.
		std::vector<vertex> order(values.size());
		for (std::size_t i = 0; i < order.size(); ++i) order[i] = vertex(i);
		std::sort(order.begin(), order.end(), [&](vertex a, vertex b) { return values[a] < values[b]; });
		std::size_t node_count = 31;
		for (std::size_t i = 1; i < order.size(); ++i) node_count += std::bit_width(values[order[i - 1]] ^ values[order[i]]);
		tree.nodes.reserve(node_count);
		for (auto id : order) tree.insert(id);
		auto oracle = [&](std::span<vertex const> component, std::span<std::optional<g::cut_edge<weight>>> best, auto const &comp) {
			tree.label(component);
			auto offer = [&](vertex u, vertex v) {
				if (v == g::none || component[u] == component[v]) return;
				weight w = values[u] ^ values[v];
				auto &entry = best[component[u]];
				if (!entry || comp(w, entry->e.weight)) entry = g::cut_edge<weight>{{u, v, w}};
			};
			for (auto u : order) offer(u, tree.query(values[u], component[u]));
			for (std::size_t i = 1; i < order.size(); ++i)
				if (values[order[i - 1]] == values[order[i]]) {
					offer(order[i - 1], order[i]);
					offer(order[i], order[i - 1]);
				}
		};
		return g::boruvka<weight, weight>(vertex(values.size()), oracle).total;
	}

	weight xor_divide(std::vector<std::uint32_t> values) {
		std::sort(values.begin(), values.end());
		auto solve = [&](auto &&self, std::size_t lo, std::size_t hi, int bit) -> weight {
			if (hi - lo <= 1 || bit < 0) return 0;
			auto mid = lo;
			while (mid < hi && ((values[mid] >> bit) & 1U) == 0) ++mid;
			weight answer = self(self, lo, mid, bit - 1) + self(self, mid, hi, bit - 1);
			if (mid == lo || mid == hi) return answer;
			if (bit == 0) return answer + 1;
			auto build_lo = lo, build_hi = mid, query_lo = mid, query_hi = hi;
			if (build_hi - build_lo > query_hi - query_lo) {
				std::swap(build_lo, query_lo);
				std::swap(build_hi, query_hi);
			}
			trie tree(values, bit - 1);
			std::size_t node_count = 1 + static_cast<std::size_t>(bit);
			for (auto i = build_lo + 1; i < build_hi; ++i) node_count += std::bit_width(values[i - 1] ^ values[i]);
			tree.nodes.reserve(node_count);
			for (auto i = build_lo; i < build_hi; ++i) tree.insert(vertex(i));
			weight best = (std::numeric_limits<weight>::max)();
			for (auto i = query_lo; i < query_hi; ++i) best = (std::min)(best, weight(values[i] ^ values[tree.query(values[i])]));
			return answer + best;
		};
		return solve(solve, 0, values.size(), 29);
	}

	struct reconstruction {
		std::vector<vertex> parent;
		std::vector<weight> weights;
	};

	reconstruction by_reconstruction(vertex n, std::vector<edge> edges) {
		std::sort(edges.begin(), edges.end(), [](auto const &a, auto const &b) { return a.weight < b.weight; });
		dsu sets(n);
		std::vector<vertex> top(n);
		for (vertex v = 0; v < n; ++v) top[v] = v;
		reconstruction result{std::vector<vertex>(2 * std::size_t(n) - 1, g::none), {}};
		result.weights.reserve(n - 1);
		for (auto const &e : edges) {
			auto a = vertex(sets.find(static_cast<int>(e.from))), b = vertex(sets.find(static_cast<int>(e.to)));
			if (a == b) continue;
			auto id = n + vertex(result.weights.size());
			result.parent[top[a]] = result.parent[top[b]] = id;
			result.weights.push_back(e.weight);
			sets.unite(a, b);
			top[vertex(sets.find(static_cast<int>(a)))] = id;
		}
		return result;
	}
}

TEST_CASE("Kruskal small contenders", "[minimum_spanning_forest]") {
	for (std::uint64_t bound : {100ULL, 1'000'000'000ULL})
		race("random n=100000 m=4n w<" + std::to_string(bound), 100'000, random_edges(100'000, 400'000, bound));
}

TEST_CASE("Kruskal sparse contenders", "[minimum_spanning_forest]") {
	for (std::uint64_t bound : {100ULL, 1'000'000'000ULL})
		race("random n=1000000 m=4n w<" + std::to_string(bound), 1'000'000, random_edges(1'000'000, 4'000'000, bound));
}

TEST_CASE("Kruskal dense-ish contenders", "[minimum_spanning_forest]") {
	race("dense-ish n=20000 m=2000000", 20'000, random_edges(20'000, 2'000'000, 1'000'000'000));
}

// Long native comparison-sort rows follow the graph benchmarks' opt-in convention.
TEST_CASE("Kruskal ordered contenders", "[minimum_spanning_forest][.large]") {
	for (std::uint64_t bound : {100ULL, 1'000'000'000ULL}) {
		auto edges = random_edges(1'000'000, 4'000'000, bound);
		std::ranges::sort(edges, {}, &edge::weight);
		race("sorted n=1000000 m=4000000 w<" + std::to_string(bound), 1'000'000, edges);
		std::ranges::reverse(edges);
		race("reverse n=1000000 m=4000000 w<" + std::to_string(bound), 1'000'000, edges);
	}
}

TEST_CASE("Kruskal full-range contenders", "[minimum_spanning_forest]") {
	race("full-range int64 n=100000 m=400000", 100'000, random_edges(100'000, 400'000, 0), true);
}

TEST_CASE("Kruskal structured contenders", "[minimum_spanning_forest]") {
	std::mt19937_64 rng(2);
	std::vector<edge> edges;
	for (vertex r = 0; r < 1000; ++r)
		for (vertex c = 0; c < 1000; ++c) {
			auto u = r * 1000 + c;
			if (r + 1 < 1000) edges.push_back({u, u + 1000, weight(rng() % 1'000'000'000)});
			if (c + 1 < 1000) edges.push_back({u, u + 1, weight(rng() % 1'000'000'000)});
		}
	race("grid 1000x1000", 1'000'000, edges);
	edges.clear();
	for (vertex v = 1; v < 1'000'000; ++v) edges.push_back({v - 1, v, weight(rng() % 1'000'000'000)});
	std::ranges::shuffle(edges, rng);
	race("shuffled chain n=1000000", 1'000'000, edges);
}

TEST_CASE("Kruskal isolated vertices", "[minimum_spanning_forest][.large]") {
	for (std::uint64_t bound : {100ULL, 1'000'000'000ULL}) {
		auto edges = random_edges(4'000'000, 1'000'000, bound);
		race("isolated random w<" + std::to_string(bound), 4'000'000, edges);
		std::ranges::sort(edges, {}, &edge::weight);
		race("isolated sorted w<" + std::to_string(bound), 4'000'000, edges);
		std::ranges::reverse(edges);
		race("isolated reverse w<" + std::to_string(bound), 4'000'000, edges);
	}
}

TEST_CASE("Kruskal real road", "[minimum_spanning_forest][real]") {
	auto directory = std::getenv("ATL_BENCH_DATA");
	if (!directory) SKIP("Set ATL_BENCH_DATA for USA-road-t.NY.gr");
	auto input = atl_bench::read_dimacs_gr(std::filesystem::path(directory) / "USA-road-t.NY.gr");
	if (!input) SKIP("USA-road-t.NY.gr unavailable");
	race("USA-road-t.NY", vertex(input->vertex_count), input->arcs);
}

TEST_CASE("Kruskal real SNAP", "[minimum_spanning_forest][real]") {
	auto input = atl_bench::real_graph("web-NotreDame.txt");
	std::vector<edge> edges;
	std::mt19937_64 rng(3);
	for (auto const &e : input.arcs) edges.push_back({e.from, e.to, weight(rng() % 1'000'000'000)});
	race("SNAP web-NotreDame random weights", vertex(input.vertex_count), edges);
}

TEST_CASE("Dense Prim contenders", "[minimum_spanning_forest]") {
	for (vertex n : {2000U, 5000U}) {
		auto name = "complete computed n=" + std::to_string(n);
		auto expected = g::dense_prim<weight>(n, cost).total;
		REQUIRE(array_prim(n) == expected);
		atl_bench::measure(name + " | library", [&] { return g::dense_prim<weight>(n, cost); });
		atl_bench::measure(name + " | by array Prim", [&] { return array_prim(n); });
		auto parent = g::dense_prim(n, cost).parent;
		REQUIRE(ex::dense_prim_by_two_scan<false, weight>(n, cost).parent == parent);
		REQUIRE(ex::dense_prim_by_two_scan<true, weight>(n, cost).parent == parent);
		REQUIRE(ex::dense_prim_by_two_scan<false, weight>(n, cost).total == expected);
		REQUIRE(ex::dense_prim_by_two_scan<true, weight>(n, cost).total == expected);
		atl_bench::measure(name + " | by two-scan Prim", [&] { return ex::dense_prim_by_two_scan<false, weight>(n, cost); });
		atl_bench::measure(name + " | by equal-ties Prim", [&] { return ex::dense_prim_by_two_scan<true, weight>(n, cost); });
		if (n == 2000) {
			std::vector<edge> edges;
			edges.reserve(std::size_t(n) * (n - 1) / 2);
			for (vertex u = 0; u < n; ++u)
				for (vertex v = u + 1; v < n; ++v) edges.push_back({u, v, cost(u, v)});
			externals(name, n, edges, total(expected), true);
		}
	}
}

TEST_CASE("Boruvka contenders", "[minimum_spanning_forest]") {
	for (auto const &sample : std::vector<std::vector<std::uint32_t>>{{}, {0}, {0, 0, 0, 1, 1, 7, 7, (1U << 30) - 1}}) {
		std::vector<edge> complete;
		for (vertex u = 0; u < sample.size(); ++u)
			for (vertex v = u + 1; v < sample.size(); ++v)
				complete.push_back({u, v, weight(sample[u] ^ sample[v])});
		auto reference = g::kruskal<weight>(vertex(sample.size()), complete).total;
		REQUIRE(xor_divide(sample) == reference);
		REQUIRE(xor_boruvka(sample) == reference);
	}
	std::mt19937 rng(4);
	std::vector<std::uint32_t> values(200'000);
	for (auto &v : values) v = static_cast<std::uint32_t>(rng() & ((1U << 30) - 1));
	auto expected = xor_divide(values);
	REQUIRE(xor_boruvka(values) == expected);
	atl_bench::measure("XOR complete n=200000 | library", [&] { return xor_boruvka(values); });
	atl_bench::measure("XOR complete n=200000 | by divide-and-conquer trie", [&] { return xor_divide(values); });
	auto edges = random_edges(100'000, 400'000, 1'000'000'000);
	auto oracle = [&](std::span<vertex const> component, std::span<std::optional<g::cut_edge<weight>>> best, auto const &comp) {
		for (vertex i = 0; i < edges.size(); ++i) {
			auto const &e = edges[i];
			if (component[e.from] == component[e.to]) continue;
			for (auto c : {component[e.from], component[e.to]})
				if (!best[c] || comp(e.weight, best[c]->e.weight)) best[c] = g::cut_edge<weight>{e, i};
		}
	};
	REQUIRE(g::boruvka<weight, weight>(100'000, oracle).total == g::kruskal<weight>(100'000, edges).total);
	atl_bench::measure("plain list oracle n=100000 m=400000 | library", [&] { return g::boruvka<weight, weight>(100'000, oracle); });
	atl_bench::measure("plain list oracle n=100000 m=400000 | by library Kruskal", [&] { return g::kruskal<weight>(100'000, edges); });
}

TEST_CASE("Kruskal reconstruction contenders", "[minimum_spanning_forest]") {
	auto edges = random_edges(1'000'000, 4'000'000, 1'000'000'000);
	auto reference = by_reconstruction(1'000'000, edges);
	auto library = g::kruskal_reconstruction_forest(1'000'000, edges);
	total a, b;
	for (auto const &merge : library.merges) a += merge.weight;
	for (auto w : reference.weights) b += w;
	REQUIRE(a == b);
	REQUIRE(library.merges.size() == reference.weights.size());
	REQUIRE(a == total(g::kruskal<weight>(1'000'000, edges).total));
	atl_bench::measure("reconstruction n=1000000 m=4000000 | library", [&] { return g::kruskal_reconstruction_forest(1'000'000, edges); });
	atl_bench::measure("reconstruction n=1000000 m=4000000 | by sort DSU parent array", [&] { return by_reconstruction(1'000'000, edges); });
	auto contender = [&]<ex::mst_order Order>(std::string const &variant) {
		auto run = [&] { return ex::reconstruction_by_sorted_endpoints<Order>(1'000'000, edges); };
		auto result = run();
		REQUIRE(result.roots == library.roots);
		REQUIRE(result.merges.size() == library.merges.size());
		for (std::size_t i = 0; i < result.merges.size(); ++i) {
			REQUIRE(result.merges[i].left == library.merges[i].left);
			REQUIRE(result.merges[i].right == library.merges[i].right);
			REQUIRE(result.merges[i].id == library.merges[i].id);
			REQUIRE(result.merges[i].weight == library.merges[i].weight);
		}
		atl_bench::measure("reconstruction n=1000000 m=4000000 | by " + variant, run);
	};
	contender.template operator()<ex::mst_order::pair_radix>("pair radix endpoints");
	contender.template operator()<ex::mst_order::planes>("planes endpoints");
	contender.template operator()<ex::mst_order::radix11>("11-bit radix endpoints");
	contender.template operator()<ex::mst_order::hybrid>("size hybrid endpoints");
}

TEST_CASE("MST external adapter edge cases", "[minimum_spanning_forest]") {
	std::vector<edge> edges{{0, 1, (std::numeric_limits<weight>::lowest)()},
							{1, 2, 3},
							{0, 2, 7},
							{0, 1, -1},
							{3, 4, (std::numeric_limits<weight>::max)()},
							{5, 5, (std::numeric_limits<weight>::lowest)()}};
	auto expected = g::kruskal<total>(8, edges).total;
	REQUIRE(by_kruskal(8, edges) == expected);
	externals("disconnected extrema loops parallel isolated n=8", 8, edges, expected);
}
