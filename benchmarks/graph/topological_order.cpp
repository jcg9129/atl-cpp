/** @file
 * @brief Whole topological-order calls on a million-vertex random DAG:
 * library FIFO, plain Kahn, and SCC component-id inversion.
 * Benchmarks pending; correctness is checked outside timing.
 */
#include <atl/graph/csr.hpp>
#include <atl/graph/scc.hpp>
#include <atl/graph/topological_order.hpp>
#include <algorithm>
#include <catch2/catch.hpp>
#include <cstddef>
#include <numeric>
#include <random>
#include <vector>

namespace g = atl::graph;

namespace {
	std::vector<g::vertex_id> kahn(g::csr<g::vertex_id> const &net) {
		std::vector<std::size_t> indegree(net.vertex_count());
		for (g::vertex_id u = 0; u < net.vertex_count(); ++u)
			for (auto v : net.out_edges(u)) ++indegree[v];
		std::vector<g::vertex_id> queue;
		queue.reserve(net.vertex_count());
		for (g::vertex_id v = 0; v < net.vertex_count(); ++v)
			if (indegree[v] == 0) queue.push_back(v);
		for (std::size_t i = 0; i < queue.size(); ++i)
			for (auto v : net.out_edges(queue[i]))
				if (--indegree[v] == 0) queue.push_back(v);
		return queue;
	}

	std::vector<g::vertex_id> by_scc(g::csr<g::vertex_id> const &net) {
		auto const p = g::scc(net);
		std::vector<g::vertex_id> order(net.vertex_count());
		for (g::vertex_id v = 0; v < net.vertex_count(); ++v) order[p.component[v]] = v;
		return order;
	}

	bool valid(g::csr<g::vertex_id> const &net, std::vector<g::vertex_id> const &order) {
		if (order.size() != net.vertex_count()) return false;
		std::vector<std::size_t> position(net.vertex_count(), net.vertex_count());
		for (std::size_t i = 0; i < order.size(); ++i) {
			if (order[i] >= net.vertex_count() || position[order[i]] != net.vertex_count()) return false;
			position[order[i]] = i;
		}
		for (g::vertex_id u = 0; u < net.vertex_count(); ++u)
			for (auto v : net.out_edges(u))
				if (position[u] >= position[v]) return false;
		return true;
	}
}

TEST_CASE("topological order on a random DAG", "[topological_order]") {
	constexpr g::vertex_id n = 1'000'000;
	std::mt19937 rng(51);
	std::vector<g::vertex_id> labels(n);
	std::iota(labels.begin(), labels.end(), 0U);
	std::ranges::shuffle(labels, rng);
	std::vector<g::arc<>> arcs;
	arcs.reserve(4 * n);
	for (std::size_t i = 0; i < 4 * n; ++i) {
		auto u = g::vertex_id(rng() % (n - 1));
		auto v = g::vertex_id(u + 1 + rng() % (n - 1 - u));
		arcs.push_back({labels[u], labels[v]});
	}
	g::csr const net(n, arcs);
	REQUIRE(valid(net, g::topological_order(net).order));
	REQUIRE(valid(net, kahn(net)));
	REQUIRE(valid(net, by_scc(net)));
	BENCHMARK("library FIFO") { return g::topological_order(net); };
	BENCHMARK("plain Kahn") { return kahn(net); };
	BENCHMARK("SCC order") { return by_scc(net); };
}
