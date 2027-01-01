/** @file
 * @brief Fixed-root minimum arborescences: library pairing heaps race rank-leftist
 * heaps and repeated-scan Chu-Liu/Edmonds. Complete calls include scratch allocation;
 * generators and structural/total checks are untimed. Shapes include sparse random,
 * dense complete, nested/shared cycles, equal weights, heavy stars and negative weights.
 * Dedicated-server results pending; local sanity numbers are noisy, not a heap decision.
 * Oracle rows are limited to n <= 160 and m <= 4096 (at most 655360 edge-round visits).
 */
#include <atl/experimental/graph/minimum_arborescence_variants.hpp>
#include <atl/graph/minimum_arborescence.hpp>
#include <catch2/catch.hpp>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <random>
#include <string>
#include <utility>
#include <vector>
#include "../memory.hpp"

namespace {
	namespace g = atl::graph;
	using V = g::vertex_id;
	using Weight = std::int64_t;
	using Edges = std::vector<g::arc<Weight>>;
	using Result = g::minimum_arborescence_result<Weight>;

	Edges make_edges(V n, std::size_t m, unsigned shape) {
		std::mt19937_64 random(0x415242 + shape);
		Edges edges;
		if (shape == 1) {
			edges.reserve(std::size_t(n) * (n - 1));
			for (V u = 0; u < n; ++u)
				for (V v = 0; v < n; ++v)
					if (u != v) edges.push_back({u, v, Weight(random() % 100000)});
			return edges;
		}
		edges.reserve(m);
		for (V v = 1; v < n; ++v) {
			if (shape == 2) {
				if (v == 1)
					edges.push_back({0, 1, Weight(n)});
				else {
					edges.push_back({v - 1, v, 0});
					edges.push_back({v, 1, Weight(v) - 2});
				}
			} else if (shape == 3) {
				edges.push_back({0, v, Weight(n)});
				if (v > 1) {
					edges.push_back({1, v, -2});
					edges.push_back({v, 1, -3});
				}
			} else if (shape == 5) {
				edges.push_back({0, v, Weight(n)});
				if (v > 1) {
					edges.push_back({v, v - 1, -1});
					edges.push_back({v - 1, v, 0});
				}
			} else
				edges.push_back({v - 1, v, shape == 6 ? -10 : 0}); // guaranteed root path
		}
		while (edges.size() < m) {
			if (shape == 2 || shape == 3 || shape == 5) {
				auto const e = edges[std::size_t(random() % edges.size())];
				edges.push_back(e); // preserve contraction depth while stressing parallel edges
			} else
				edges.push_back({V(random() % n), V(random() % n), shape == 4 ? 0 : Weight(random() % 200001) - (shape == 6 ? 150000 : 100000)});
		}
		return edges;
	}

	void validate(V n, Edges const &edges, Result const &result) {
		REQUIRE(result.is_feasible);
		REQUIRE(result.parent_edge.size() == n);
		REQUIRE(result.parent_edge[0] == g::none);
		std::vector<V> head(n, g::none), next(n, g::none), queue{0};
		Weight total = 0;
		for (V v = 1; v < n; ++v) {
			V const id = result.parent_edge[v];
			REQUIRE(id < edges.size());
			auto const &e = edges[id];
			REQUIRE(e.to == v);
			REQUIRE(e.from != v);
			next[v] = head[e.from];
			head[e.from] = v;
			total += e.weight;
		}
		std::vector<bool> seen(n);
		seen[0] = true;
		for (std::size_t i = 0; i < queue.size(); ++i)
			for (V v = head[queue[i]]; v != g::none; v = next[v]) {
				REQUIRE_FALSE(seen[v]);
				seen[v] = true;
				queue.push_back(v);
			}
		REQUIRE(queue.size() == n);
		REQUIRE(total == result.total);
	}

	template<typename Call>
		requires std::is_invocable_r_v<Result, Call &, V, Edges const &>
	void row(std::string const &name, V n, Edges const &edges, Weight expected, Call call) {
		auto const result = std::invoke(call, n, edges);
		validate(n, edges, result);
		REQUIRE(result.total == expected);
		atl_bench::measure(name, [&] { return std::invoke(call, n, edges); });
	}

	void workloads(bool is_production) {
		bool const is_tiny = std::getenv("ATL_ARBORESCENCE_TINY") != nullptr;
		char const *const names[]{"random sparse", "complete random", "nested cycles", "shared cycles", "all equal", "heavy star cheap back", "negative weights"};
		for (unsigned shape = 0; shape < 7; ++shape) {
			V const n = shape == 1 ? (is_tiny ? 40u : 3000u) : (is_tiny ? 64u : 100000u);
			auto const edges = make_edges(n, is_tiny ? 512 : 1000000, shape);
			auto const expected = g::minimum_arborescence<Weight>(n, edges, 0);
			validate(n, edges, expected);
			// Check every applicable contender before registering any timed row.
			if (!is_production) {
				auto const leftist = atl::experimental::minimum_arborescence_by_leftist_heap<Weight>(n, edges, 0);
				validate(n, edges, leftist);
				REQUIRE(leftist.total == expected.total);
				if (n <= 160 && edges.size() <= 4096) {
					auto const edmonds = atl::experimental::minimum_arborescence_by_chu_liu_edmonds<Weight>(n, edges, 0);
					validate(n, edges, edmonds);
					REQUIRE(edmonds.total == expected.total);
				}
			}
			std::string const name = std::string(names[shape]) + " n=" + std::to_string(n) + " m=" + std::to_string(edges.size());
			row(name + " | (library)", n, edges, expected.total, [](V count, Edges const &input) { return g::minimum_arborescence<Weight>(count, input, 0); });
			if (is_production) continue;
			row(name + " | by leftist heap", n, edges, expected.total, [](V count, Edges const &input) { return atl::experimental::minimum_arborescence_by_leftist_heap<Weight>(count, input, 0); });
			if (n <= 160 && edges.size() <= 4096)
				row(name + " | by chu liu edmonds", n, edges, expected.total, [](V count, Edges const &input) { return atl::experimental::minimum_arborescence_by_chu_liu_edmonds<Weight>(count, input, 0); });
			// All contenders also race each shape at oracle-sized scale in full runs.
			if (!is_tiny) {
				V const count = shape == 1 ? 60u : 80u;
				auto const input = make_edges(count, 800, shape);
				auto const want = g::minimum_arborescence<Weight>(count, input, 0).total;
				auto const library = g::minimum_arborescence<Weight>(count, input, 0);
				auto const leftist = atl::experimental::minimum_arborescence_by_leftist_heap<Weight>(count, input, 0);
				auto const edmonds = atl::experimental::minimum_arborescence_by_chu_liu_edmonds<Weight>(count, input, 0);
				validate(count, input, library);
				validate(count, input, leftist);
				validate(count, input, edmonds);
				REQUIRE(leftist.total == want);
				REQUIRE(edmonds.total == want);
				std::string const prefix = std::string(names[shape]) + " oracle n=" + std::to_string(count);
				row(prefix + " | (library)", count, input, want, [](V vertices, Edges const &arcs) { return g::minimum_arborescence<Weight>(vertices, arcs, 0); });
				row(prefix + " | by leftist heap", count, input, want, [](V vertices, Edges const &arcs) { return atl::experimental::minimum_arborescence_by_leftist_heap<Weight>(vertices, arcs, 0); });
				row(prefix + " | by chu liu edmonds", count, input, want, [](V vertices, Edges const &arcs) { return atl::experimental::minimum_arborescence_by_chu_liu_edmonds<Weight>(vertices, arcs, 0); });
			}
		}
	}
}

TEST_CASE("minimum arborescence contenders", "[minimum_arborescence]") { workloads(false); }

TEST_CASE("minimum arborescence production", "[.][pr]") { workloads(true); }
