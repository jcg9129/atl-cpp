/** @file
 * @brief Standalone cachegrind driver. Compile with -O2 -DNDEBUG -Iinclude
 * -Iexperimental; use --instr-at-start=no and the cache sizes in mst6-report.md.
 * Usage: driver FAMILY METHOD [ROAD_FILE]. Families: random100, random1e9,
 * full64, denseish, road, reconstruction, prim2000, prim5000, small.
 * Methods: library, baseline, pair, planes, comparison, hybrid, radix11,
 * two-scan, equal-ties. Setup and verification are outside instrumentation.
 */
#include <atl/graph/minimum_spanning_forest_variants.hpp>
#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <valgrind/cachegrind.h>
#include <vector>
#include "../../benchmarks/graph/external/minimum_spanning_forest.hpp"

namespace g = atl::graph;
namespace ex = atl::experimental;
using id = g::vertex_id;
using weight = std::int64_t;
using edge = g::arc<weight>;
using total = mst_bench::external::total;

namespace {
	struct dsu {
		std::vector<int> parent;

		explicit dsu(id n) : parent(n, -1) {}

		id find(id v) {
			return parent[v] < 0 ? v : id(parent[v] = int(find(id(parent[v]))));
		}

		bool unite(id a, id b) {
			a = find(a);
			b = find(b);
			if (a == b) return false;
			if (parent[a] > parent[b]) std::swap(a, b);
			parent[a] += parent[b];
			parent[b] = int(a);
			return true;
		}
	};

	total baseline(id n, std::vector<edge> edges) {
		std::ranges::sort(edges, {}, &edge::weight);
		dsu sets(n);
		total answer;
		for (auto const &e : edges)
			if (sets.unite(e.from, e.to)) answer += e.weight;
		return answer;
	}

	total baseline_reconstruction(id n, std::vector<edge> edges) {
		std::ranges::sort(edges, {}, &edge::weight);
		dsu sets(n);
		std::vector<id> top(n), parent(2 * std::size_t(n) - 1, g::none);
		std::vector<weight> weights;
		weights.reserve(n - 1);
		for (id v = 0; v < n; ++v) top[v] = v;
		for (auto const &e : edges) {
			auto a = sets.find(e.from), b = sets.find(e.to);
			if (a == b) continue;
			auto node = n + id(weights.size());
			parent[top[a]] = parent[top[b]] = node;
			weights.push_back(e.weight);
			sets.unite(a, b);
			top[sets.find(a)] = node;
		}
		total sum;
		for (auto w : weights) sum += w;
// Keep parent extraction observable as in the benchmark's owning result.
#if defined(__GNUC__) || defined(__clang__)
		asm volatile("" : : "g"(parent.data()) : "memory");
#else
		id volatile sample = parent[0];
		static_cast<void>(sample);
#endif
		return sum;
	}

	weight cost(id u, id v) {
		auto [a, b] = (std::minmax)(u, v);
		auto x = std::uint64_t(a) * 0x9e3779b97f4a7c15ULL + std::uint64_t(b) * 0xbf58476d1ce4e5b9ULL;
		x ^= x >> 30;
		return weight(x % 1'000'000'000);
	}

	weight array_prim(id n) {
		std::vector<weight> distance(n, (std::numeric_limits<weight>::max)());
		std::vector<unsigned char> used(n);
		distance[0] = 0;
		weight answer = 0;
		for (id step = 0; step < n; ++step) {
			id best = g::none;
			for (id v = 0; v < n; ++v)
				if (!used[v] && (best == g::none || distance[v] < distance[best])) best = v;
			used[best] = 1;
			answer += distance[best];
			for (id v = 0; v < n; ++v)
				if (!used[v]) distance[v] = (std::min)(distance[v], cost(best, v));
		}
		return answer;
	}

	template<ex::mst_order Order>
	total candidate(bool reconstruct, id n, std::vector<edge> const &edges, bool wide) {
		if (reconstruct) {
			auto result = ex::reconstruction_by_sorted_endpoints<Order>(n, edges);
			total sum;
			for (auto const &merge : result.merges) sum += merge.weight;
			return sum;
		}
		if (wide) return ex::kruskal_by_sorted_endpoints<Order, total>(n, edges).total;
		return total(ex::kruskal_by_sorted_endpoints<Order, weight>(n, edges).total);
	}
}

int main(int argc, char **argv) {
	if (argc < 3) return 2;
	std::string family = argv[1], method = argv[2];
	bool prim = family.starts_with("prim"), reconstruct = family == "reconstruction", wide = family == "full64";
	id n = prim ? (family == "prim2000" ? 2000U : 5000U) : family == "denseish" ? 4000U
																				: 100000U;
	std::size_t m = family == "random1e9" ? 600000U : 400000U;
	if (family == "small") {
		n = 64;
		m = 128;
	}
	std::vector<edge> edges;
	if (family == "road") {
		if (argc < 4) return 2;
		std::ifstream input(argv[3]);
		std::string line;
		char kind;
		while (input >> kind) {
			if (kind == 'p') {
				std::string type;
				input >> type >> n >> m;
				edges.reserve(m);
			} else if (kind == 'a') {
				id a = 0, b = 0;
				weight w = 0;
				input >> a >> b >> w;
				edges.push_back({a - 1, b - 1, w});
			} else
				std::getline(input, line);
		}
		if (edges.empty()) throw std::runtime_error("road input missing");
	} else if (!prim) {
		std::mt19937_64 rng(1);
		edges.reserve(m);
		for (std::size_t i = 0; i < m; ++i) {
			auto a = id(rng() % n), b = id(rng() % n);
			auto w = wide ? std::bit_cast<weight>(rng()) : weight(rng() % (family == "random100" ? 100ULL : 1'000'000'000ULL));
			edges.push_back({a, b, w});
		}
	}
	auto expected = prim ? total(g::dense_prim<weight>(n, cost).total) : wide ? g::kruskal<total>(n, edges).total
																			  : total(g::kruskal<weight>(n, edges).total);
	auto run = [&]() -> total {
		if (prim) {
			if (method == "library") return total(g::dense_prim<weight>(n, cost).total);
			if (method == "baseline") return total(array_prim(n));
			if (method == "two-scan") return total(ex::dense_prim_by_two_scan<false, weight>(n, cost).total);
			if (method == "equal-ties") return total(ex::dense_prim_by_two_scan<true, weight>(n, cost).total);
		} else {
			if (method == "baseline") return reconstruct ? baseline_reconstruction(n, edges) : baseline(n, edges);
			if (method == "library") {
				if (!reconstruct) return wide ? g::kruskal<total>(n, edges).total : total(g::kruskal<weight>(n, edges).total);
				total sum;
				for (auto const &merge : g::kruskal_reconstruction_forest(n, edges).merges) sum += merge.weight;
				return sum;
			}
			if (method == "pair") return candidate<ex::mst_order::pair_radix>(reconstruct, n, edges, wide);
			if (method == "planes") return candidate<ex::mst_order::planes>(reconstruct, n, edges, wide);
			if (method == "comparison") return candidate<ex::mst_order::comparison>(reconstruct, n, edges, wide);
			if (method == "hybrid") return candidate<ex::mst_order::hybrid>(reconstruct, n, edges, wide);
			if (method == "radix11") return candidate<ex::mst_order::radix11>(reconstruct, n, edges, wide);
		}
		throw std::runtime_error("unknown method");
	};
	CACHEGRIND_START_INSTRUMENTATION;
	auto start = std::chrono::steady_clock::now();
	auto result = run();
	auto stop = std::chrono::steady_clock::now();
	CACHEGRIND_STOP_INSTRUMENTATION;
	if (!(result == expected)) throw std::runtime_error("MST mismatch");
	std::cout << family << ',' << method << ',' << n << ',' << edges.size() << ',' << std::chrono::duration<double, std::milli>(stop - start).count() << '\n';
}
