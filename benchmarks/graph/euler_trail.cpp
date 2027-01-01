/** @file
 * @brief Complete directed/undirected Euler calls: counting-sort CSR (library)
 * versus separate vector rows (by vector rows). The walk engine is shared; layout,
 * row allocation and construction differ. Measures whole-call latency and peak
 * heap for random cycle unions, million-edge depth, loops, hub cycles, nested
 * cycles and parallel edges. Inputs and all result validation precede timing.
 * A reproducible multi-run verdict is pending; docs/euler-trail.md records this.
 */
#include <atl/experimental/graph/euler_trail_variants.hpp>
#include <atl/graph/euler_trail.hpp>
#include <algorithm>
#include <catch2/catch.hpp>
#include <cstddef>
#include <random>
#include <string>
#include <vector>
#include "../memory.hpp"

namespace euler_bench {
	namespace g = atl::graph;
	using V = g::vertex_id;
	using Edges = std::vector<g::arc<>>;

	struct input {
		atl::graph::vertex_id n{};
		Edges edges{};
		std::string name{};
	};

	input random_cycles(V n) {
		input data{n, {}, "random cycles n=" + std::to_string(n)};
		// Keep even the allocation-heavy contender near the one-second row budget.
		auto const cycles = n == 1'000'000 ? (n + 2) / 3 : n;
		data.edges.reserve(std::size_t(n) + std::size_t(cycles) * 3);
		for (V u = 0; u < n; ++u) data.edges.push_back({u, (u + 1) % n});
		std::mt19937_64 random(0x45554c4552);
		for (V i = 0; i < cycles; ++i) {
			auto const a = V(random() % n), b = V(random() % n), c = V(random() % n);
			data.edges.push_back({a, b});
			data.edges.push_back({b, c});
			data.edges.push_back({c, a});
		}
		std::ranges::shuffle(data.edges.begin(), data.edges.end(), random);
		return data;
	}

	input adversarial(unsigned shape) {
		constexpr V n = 1'000'000;
		input data;
		data.n = shape == 1 ? 1 : shape == 4 ? 2
											 : n;
		data.name = std::vector<std::string>{"deep cycle", "self-loops", "hub cycles", "nested cycles", "parallel edges", "open chain"}[shape];
		// Keep even the allocation-heavy contender near the one-second row budget.
		auto const cycles = n == 1'000'000 ? (n + 2) / 3 : n;
		data.edges.reserve(std::size_t(n) + std::size_t(cycles) * 3);
		for (V u = 0; u < n; ++u) {
			if (shape == 0) data.edges.push_back({u, (u + 1) % n});
			if (shape == 1) {
				data.edges.push_back({0, 0});
				data.edges.push_back({0, 0});
			}
			if (shape == 2) {
				data.edges.push_back({0, u});
				data.edges.push_back({u, 0});
			}
			if (shape == 3 && u + 1 < n) {
				data.edges.push_back({u, u + 1});
				data.edges.push_back({u + 1, u});
			}
			if (shape == 4)
				for (unsigned repeat = 0; repeat < 2; ++repeat) {
					data.edges.push_back({0, 1});
					data.edges.push_back({1, 0});
				}
			if (shape == 5 && u + 1 < n) data.edges.push_back({u, u + 1});
		}
		return data;
	}

	bool valid(input const &data, g::euler_trail_result const &result, bool is_undirected) {
		if (!result.is_feasible || result.edge_ids.size() != data.edges.size()) return false;
		if (data.edges.empty()) return result.start == g::none;
		if (result.start >= data.n) return false;
		std::vector<std::size_t> in(data.n), out(data.n);
		for (auto const &edge : data.edges) {
			++out[edge.from];
			++in[edge.to];
		}
		V start = g::none, end = g::none;
		for (V u = 0; u < data.n; ++u) {
			if (in[u] + out[u] != 0 && start == g::none) start = u;
			if (is_undirected && (in[u] + out[u]) % 2 != 0) {
				if (end == g::none) start = u;
				end = u;
			}
			if (!is_undirected && out[u] > in[u]) start = u;
			if (!is_undirected && in[u] > out[u]) end = u;
		}
		if (start != result.start) return false;
		if (end == g::none) end = start;
		std::vector<bool> used(data.edges.size());
		V at = result.start;
		for (auto id : result.edge_ids) {
			if (id >= used.size() || used[id]) return false;
			used[id] = true;
			auto const &edge = data.edges[id];
			if (is_undirected && edge.to == at)
				at = edge.from;
			else if (edge.from == at)
				at = edge.to;
			else
				return false;
		}
		return at == end;
	}

	template<bool HasContenders>
	void race(input const &data) {
		for (bool is_undirected : {false, true}) {
			auto library = [&] { return is_undirected ? g::euler_trail_undirected(data.n, data.edges) : g::euler_trail(data.n, data.edges); };
			auto vectors = [&] { return is_undirected ? atl::experimental::euler_trail_undirected_by_vector_rows(data.n, data.edges) : atl::experimental::euler_trail_by_vector_rows(data.n, data.edges); };
			REQUIRE(valid(data, library(), is_undirected));
			if constexpr (HasContenders) REQUIRE(valid(data, vectors(), is_undirected));
			auto const name = std::string(is_undirected ? "undirected " : "directed ") + data.name + " m=" + std::to_string(data.edges.size());
			atl_bench::measure(name + " (library)", library);
			if constexpr (HasContenders) atl_bench::measure(name + " by vector rows", vectors);
		}
	}

	template<bool HasContenders>
	void suite() {
		for (V n : {V(1000), V(100'000), V(1'000'000)}) race<HasContenders>(random_cycles(n));
		for (unsigned shape = 0; shape < 6; ++shape) race<HasContenders>(adversarial(shape));
	}
}

TEST_CASE("Euler trails", "[graph][euler_trail]") {
	euler_bench::suite<true>();
}

TEST_CASE("Euler trails production", "[.][pr]") {
	euler_bench::suite<false>();
}
