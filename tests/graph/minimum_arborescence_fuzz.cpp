#include <atl/experimental/graph/minimum_arborescence_variants.hpp>
#include <atl/graph/minimum_arborescence.hpp>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <random>
#include <vector>
#include "../fuzz_support.hpp"
#include "../graph_fuzz_support.hpp"

namespace {
	namespace g = atl::graph;
	namespace gf = atl_test::graph_fuzz;
	namespace fuzz = atl_test::fuzz;
	using V = g::vertex_id;

	// Independent certificate: follow incoming edges to root, detecting cycles.
	template<typename Weight>
	double certify(V n, std::vector<g::arc<Weight>> const &edges, V root, std::vector<V> const &parent) {
		REQUIRE(parent.size() == n);
		REQUIRE(parent[root] == g::none);
		double total = 0;
		for (V v = 0; v < n; ++v) {
			if (v == root) continue;
			REQUIRE(parent[v] < edges.size());
			REQUIRE(edges[parent[v]].to == v);
			total += double(edges[parent[v]].weight);
			V u = v, steps = 0;
			while (u != root && steps < n) {
				REQUIRE(parent[u] < edges.size());
				u = edges[parent[u]].from;
				++steps;
			}
			REQUIRE(u == root);
		}
		return total;
	}

	// Enumerate the Cartesian product of original incoming edge choices.
	template<typename Weight>
	std::optional<double> brute(V n, std::vector<g::arc<Weight>> const &edges, V root) {
		std::vector<std::vector<V>> choices(n);
		for (V i = 0; i < edges.size(); ++i)
			if (edges[i].from != edges[i].to && edges[i].to != root) choices[edges[i].to].push_back(i);
		choices[root].push_back(g::none);
		for (auto const &row : choices)
			if (row.empty()) return std::nullopt;
		std::vector<std::size_t> index(n);
		std::optional<double> best;
		for (;;) {
			bool is_tree = true;
			double total = 0;
			for (V v = 0; v < n; ++v) {
				if (v == root) continue;
				total += double(edges[choices[v][index[v]]].weight);
				V u = v, steps = 0;
				while (u != root && steps < n) {
					u = edges[choices[u][index[u]]].from;
					++steps;
				}
				if (u != root) {
					is_tree = false;
					break;
				}
			}
			if (is_tree && (!best || total < *best)) best = total;
			V v = 0;
			while (v < n && ++index[v] == choices[v].size()) {
				index[v] = 0;
				++v;
			}
			if (v == n) return best;
		}
	}

	template<typename Weight>
	void compare(V n, std::vector<g::arc<Weight>> const &edges, V root) {
		auto const reference = atl::experimental::minimum_arborescence_by_chu_liu_edmonds<double>(n, edges, root);
		std::optional<double> expected;
		if (n <= 7)
			expected = brute(n, edges, root);
		else if (reference.is_feasible)
			expected = reference.total;
		auto check = [&](auto const &result) {
			REQUIRE(result.is_feasible == expected.has_value());
			if (expected) {
				REQUIRE(result.total == *expected);
				REQUIRE(certify(n, edges, root, result.parent_edge) == *expected);
			} else {
				REQUIRE(result.total == 0);
				REQUIRE(result.parent_edge.empty());
			}
		};
		check(reference);
		check(g::minimum_arborescence<double>(n, edges, root));
		check(atl::experimental::minimum_arborescence_by_leftist_heap<double>(n, edges, root));
		auto check_ids = [&](auto const &result) {
			REQUIRE(result.is_feasible == expected.has_value());
			if (expected)
				REQUIRE(certify(n, edges, root, result.parent_edge) == *expected);
			else
				REQUIRE(result.parent_edge.empty());
		};
		check_ids(g::minimum_arborescence(n, edges, root));
		check_ids(atl::experimental::minimum_arborescence_by_leftist_heap(n, edges, root));
		check_ids(atl::experimental::minimum_arborescence_by_chu_liu_edmonds(n, edges, root));
		std::vector<V> out;
		out.reserve(std::size_t(n) + 10);
		auto const capacity = out.capacity();
		for (int repeat = 0; repeat < 2; ++repeat) {
			auto const info = g::minimum_arborescence<double>(n, edges, root, out);
			REQUIRE(info.is_feasible == expected.has_value());
			REQUIRE(out.capacity() == capacity);
			if (expected) {
				REQUIRE(info.total == *expected);
				REQUIRE(certify(n, edges, root, out) == *expected);
			} else
				REQUIRE(out.empty());
			REQUIRE(g::minimum_arborescence(n, edges, root, out).is_feasible == expected.has_value());
			if (expected) REQUIRE(certify(n, edges, root, out) == *expected);
		}
	}

	template<typename Weight>
	void random_cases() {
		fuzz::sequence([](std::mt19937_64 &random, std::uint64_t step) {
			V const n = step % 2 == 0 ? V(1 + random() % 7) : V(8 + random() % 30);
			V const root = V(random() % n);
			// Reuse shared graph shapes, limiting incoming choices for exhaustive enumeration.
			auto const rows = gf::shaped_rows(random, step, (std::max)(n, V(2)));
			std::vector<g::arc<Weight>> edges;
			std::vector<unsigned> indegree(n);
			auto add = [&](V from, V to) {
				if (n <= 7 && indegree[to] >= 3) return;
				++indegree[to];
				int const raw = int(random() % 33) - (std::is_unsigned_v<Weight> || std::same_as<Weight, bool> ? 0 : 16);
				Weight value{};
				if constexpr (std::same_as<Weight, bool>)
					value = raw % 2 != 0;
				else if constexpr (std::floating_point<Weight>)
					value = Weight(raw) / Weight(4);
				else
					value = Weight(raw);
				edges.push_back({from, to, value});
			};
			for (V u = 0; u < rows.size(); ++u)
				for (auto v : rows[u]) add(V(u % n), V(v % n));
			for (V i = 0; i < 3 * n; ++i) add(V(random() % n), V(random() % n));
			if (step % 3 == 0)
				for (V v = 1; v < n; ++v) {
					V const from = V((root + v - 1) % n), to = V((root + v) % n);
					edges.push_back({from, to, Weight(1)});
				}
			compare(n, edges, root);
		},
					   220);
	}
}

TEST_CASE("minimum arborescence differential fuzz", "[graph][fuzz][minimum_arborescence]") {
	random_cases<signed char>();
	random_cases<unsigned char>();
	random_cases<short>();
	random_cases<unsigned short>();
	random_cases<int>();
	random_cases<unsigned>();
	random_cases<std::int64_t>();
	random_cases<std::uint64_t>();
	random_cases<bool>();
	random_cases<float>();
	random_cases<double>();
	random_cases<long double>();
}

TEST_CASE("minimum arborescence adversarial contraction fuzz", "[graph][fuzz][minimum_arborescence]") {
	for (V n : {7u, 40u, 160u}) {
		for (unsigned shape = 0; shape < 6; ++shape) {
			std::vector<g::arc<int>> edges;
			for (V v = 1; v < n; ++v) {
				edges.push_back({0, v, int(n)});
				if (v > 1) {
					edges.push_back({v - 1, v, 0});
					edges.push_back({v, 1, int(v) - 2}); // nested cycles, increasing reduced cost
				}
				if (shape == 1) {
					edges.push_back({v, 1, -3});
					edges.push_back({1, v, -2});
				}
				if (shape == 3) edges.push_back({v, v - 1, -1});
			}
			if (shape == 4)
				for (V u = 0; u < n; ++u)
					for (V v = 0; v < n; ++v) edges.push_back({u, v, int((u * 17 + v * 29) % 51) - 25});
			if (shape == 2)
				for (auto &edge : edges) edge.weight = 0;
			if (shape == 5)
				for (auto &edge : edges) edge.weight -= int(2 * n);
			// Avoid an exponential product for the complete seven-vertex graph.
			if (shape == 4 && n == 7) continue;
			compare(n, edges, 0);
		}
	}
	// Depth and parallel-edge stress without the quadratic oracle/certificate.
	V const n = 20000;
	std::vector<g::arc<int>> edges{{0, 1, int(n)}};
	for (V v = 2; v < n; ++v) {
		edges.push_back({v - 1, v, 0});
		edges.push_back({v, 1, int(v) - 2});
	}
	for (V repeat = 0; repeat < n; ++repeat) edges.push_back({2, 1, 0});
	auto const pairing = g::minimum_arborescence<std::int64_t>(n, edges, 0);
	auto const leftist = atl::experimental::minimum_arborescence_by_leftist_heap<std::int64_t>(n, edges, 0);
	REQUIRE(pairing.is_feasible);
	REQUIRE(leftist.is_feasible);
	REQUIRE(pairing.total == n);
	REQUIRE(leftist.total == n);
	// The optimum is unique: the root edge into 1, then the chain edge into every v >= 2.
	for (auto const *r : {&pairing.parent_edge, &leftist.parent_edge}) {
		REQUIRE((*r)[0] == g::none);
		REQUIRE((*r)[1] == 0);
		for (V v = 2; v < n; ++v) REQUIRE((*r)[v] == 2 * v - 3);
	}
}

TEST_CASE("minimum arborescence allocation failures and retries", "[graph][fuzz][allocations]") {
	std::vector<g::arc<int>> const edges{{2, 1, 0}, {1, 2, 0}, {3, 1, 1}, {2, 3, 0}, {0, 2, 8}};
	auto check = [&](auto const &r) {
		REQUIRE(r.is_feasible);
		REQUIRE(r.total == 8);
		REQUIRE(certify(4, edges, 0, r.parent_edge) == 8);
	};
	gf::allocation_retry([&] { return g::minimum_arborescence<int>(4, edges, 0); }, check);
	gf::allocation_retry([&] { return atl::experimental::minimum_arborescence_by_leftist_heap<int>(4, edges, 0); }, check);
	gf::allocation_retry([&] { return atl::experimental::minimum_arborescence_by_chu_liu_edmonds<int>(4, edges, 0); }, check);
	auto const allocations = fuzz::allocation_sweep(
		[] { return std::vector<V>(2, 0); },
		[&](auto &out) { (void)g::minimum_arborescence<int>(4, edges, 0, out); },
		[&](auto &out, bool) {
			auto const info = g::minimum_arborescence<int>(4, edges, 0, out);
			REQUIRE(info.is_feasible);
			REQUIRE(info.total == 8);
			REQUIRE(certify(4, edges, 0, out) == 8);
		});
	REQUIRE(allocations > 0);
}
