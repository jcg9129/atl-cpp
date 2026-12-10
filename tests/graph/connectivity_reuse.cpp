#include <atl/graph/biconnected_components.hpp>
#include <atl/graph/csr.hpp>
#include <atl/graph/scc.hpp>
#include <atl/graph/topological_order.hpp>
#include <atl/graph/two_edge_connected_components.hpp>
#include <catch2/catch.hpp>
#include <functional>
#include <random>
#include <vector>

namespace g = atl::graph;

TEST_CASE("connectivity reuse matches owning calls across sizes and graph shapes", "[graph][reuse]") {
	g::vertex_partition strong, edge;
	g::block_decomposition blocks;
	g::topological_order_result fifo, heap;
	REQUIRE(strong.count() == 0);
	REQUIRE(strong.component.empty());
	std::mt19937 rng(713);
	for (auto n : {64u, 8u, 128u, 0u, 32u, 128u}) {
		for (int shape = 0; shape < 4; ++shape) {
			std::vector<g::arc<>> arcs;
			for (g::vertex_id v = 1; v < n; ++v) {
				arcs.push_back({v - 1, v});
				if (shape == 1) arcs.push_back({v, 0});
				if (shape >= 2) arcs.push_back({g::vertex_id(rng() % n), g::vertex_id(rng() % n)});
				if (shape == 3) arcs.push_back(arcs.back());
			}
			auto const directed = g::csr(n, arcs);
			auto const undirected = g::undirected_csr(n, arcs);
			g::scc(directed, strong);
			auto const expected_scc = g::scc(directed);
			REQUIRE(strong.component == expected_scc.component);
			REQUIRE(strong.count() == expected_scc.count());
			g::two_edge_connected_components(undirected, edge);
			auto const expected_edge = g::two_edge_connected_components(undirected);
			REQUIRE(edge.component == expected_edge.component);
			REQUIRE(edge.count() == expected_edge.count());
			g::biconnected_components(undirected, blocks);
			auto const expected_blocks = g::biconnected_components(undirected);
			REQUIRE(blocks.block == expected_blocks.block);
			REQUIRE(blocks.top_vertices == expected_blocks.top_vertices);
			g::topological_order(directed, fifo);
			auto const expected_fifo = g::topological_order(directed);
			REQUIRE(fifo.order == expected_fifo.order);
			REQUIRE(fifo.cycle == expected_fifo.cycle);
			g::lexicographic_topological_order(directed, std::greater<>{}, heap);
			auto const expected_heap = g::lexicographic_topological_order(directed, std::greater<>{});
			REQUIRE(heap.order == expected_heap.order);
			REQUIRE(heap.cycle == expected_heap.cycle);
		}
	}
}

namespace {
	constexpr bool reuse_is_constexpr() {
		std::vector<std::vector<g::vertex_id>> const path{{1}, {2}, {}}, cycle{{1}, {2}, {0}};
		g::vertex_partition partition;
		g::scc(cycle, partition);
		if (partition.count() != 1) return false;
		g::scc(path, partition);
		if (partition.count() != 3) return false;
		std::vector<std::vector<g::vertex_id>> const undirected{{1}, {0, 2}, {1}};
		g::two_edge_connected_components(undirected, partition);
		if (partition.count() != 3) return false;
		g::block_decomposition blocks;
		g::biconnected_components(undirected, blocks);
		if (blocks.count() != 2) return false;
		g::biconnected_components(std::vector<std::vector<int>>{}, blocks);
		if (!blocks.block.empty() || !blocks.top_vertices.empty()) return false;
		g::topological_order_result order;
		g::topological_order(cycle, order);
		if (order || !order.order.empty()) return false;
		g::topological_order(path, order);
		if (!order || order.order.size() != 3 || !order.cycle.empty()) return false;
		g::lexicographic_topological_order(cycle, std::less<>{}, order);
		if (order || !order.order.empty()) return false;
		g::lexicographic_topological_order(path, std::less<>{}, order);
		return order && order.order.size() == 3 && order.cycle.empty();
	}

	static_assert(reuse_is_constexpr());
}

TEST_CASE("owning topological orders keep no reuse scratch", "[graph][reuse]") {
	std::vector<std::vector<g::vertex_id>> const path{{1}, {2}, {}}, cycle{{1}, {2}, {0}};
	REQUIRE(g::topological_order(path).cycle.capacity() == 0);
	REQUIRE(g::topological_order(cycle).order.capacity() == 0);
	REQUIRE(g::lexicographic_topological_order(path).cycle.capacity() == 0);
	REQUIRE(g::lexicographic_topological_order(cycle).order.capacity() == 0);
}
