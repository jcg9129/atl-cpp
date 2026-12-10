#include <atl/graph/biconnected_components.hpp>
#include <atl/graph/dijkstra.hpp>
#include <atl/graph/scc.hpp>
#include <atl/graph/topological_order.hpp>
#include <atl/graph/traversal.hpp>
#include <atl/graph/two_edge_connected_components.hpp>
#include <array>
#include <catch2/catch.hpp>
#include <cstddef>
#include <vector>
#include "../../benchmarks/memory.hpp"

namespace g = atl::graph;

namespace {
	template<std::ranges::input_range View>
	std::size_t consume(View &view) {
		std::size_t count = 0;
		for ([[maybe_unused]] auto node : view) ++count;
		return count;
	}
}

TEST_CASE("flat vertex groups use two allocations regardless of group count", "[graph][allocations]") {
	constexpr g::vertex_id n = 4096;
	std::vector<atl::uint32> ids(n);
	for (g::vertex_id v = 0; v < n; ++v) ids[v] = 2 * v;
	g::vertex_partition const partition{std::move(ids), 2 * n};
	auto partition_groups = [&] { return partition.groups(); };
	REQUIRE(atl_bench::memory::probe(partition_groups).allocations == 2);

	g::block_decomposition star{std::vector<atl::uint32>(n, g::none), std::vector<g::vertex_id>(n - 1, 0)};
	for (g::vertex_id v = 1; v < n; ++v) star.block[v] = v - 1;
	auto block_groups = [&] { return star.groups(); };
	REQUIRE(atl_bench::memory::probe(block_groups).allocations == 2);
}

TEST_CASE("search views allocate no storage when repeating a warmed run", "[graph][allocations]") {
	std::vector<std::vector<g::vertex_id>> const rows{{1, 2, 1}, {3}, {3}, {}, {5}, {}};
	std::vector<std::vector<g::edge<int>>> const weighted{{{1, 9}, {1, 1}, {2, 8}}, {{2, 1}}, {{3, 1}}, {}, {{5, 2}}, {}};
	std::array<g::vertex_id, 3> const sources{0, 4, 0};
	auto check = [&](auto view) {
		REQUIRE(consume(view) == 6);
		auto repeat = [&] { return consume(view) + consume(view); };
		REQUIRE(atl_bench::memory::probe(repeat).allocations == 0);
		view.restart(0).finish();
		view.restart(sources).finish();
		auto restart = [&] {
			view.restart(0).finish();
			view.restart(sources).finish();
			{
				auto cursor = view.begin();
				++cursor;
			}
			view.finish();
		};
		REQUIRE(atl_bench::memory::probe(restart).allocations == 0);
	};
	check(g::bfs(rows, sources));
	check(g::dfs(rows, sources));
	check(g::dijkstra(weighted, sources));
	check(g::dijkstra(weighted, sources, atl::indexed_d_ary_heap<int>{}));
}

TEST_CASE("epoch traversal restarts reuse frontier storage", "[graph][allocations]") {
	std::vector<std::vector<g::vertex_id>> const rows{{1}, {2}, {3}, {}, {5}, {}};
	std::array<g::vertex_id, 2> const sources{0, 4};
	auto check = [&](auto make) {
		g::epoch_marker marks(rows.size());
		auto view = make(sources, marks);
		view.finish();
		auto restart = [&] {
			marks.next_run();
			view.restart(sources).finish();
		};
		REQUIRE(atl_bench::memory::probe(restart).allocations == 0);
	};
	check([&](auto roots, auto &marks) { return g::bfs(rows, roots, marks); });
	check([&](auto roots, auto &marks) { return g::dfs(rows, roots, marks); });
}

TEST_CASE("BFS external queue grows only with the reached component", "[graph][allocations]") {
	std::vector<std::vector<g::vertex_id>> rows(100000);
	rows[0] = {1};
	g::epoch_marker marks(rows.size());
	auto view = g::bfs(rows, 0, marks);
	auto run = [&] { return consume(view); };
	auto const memory = atl_bench::memory::probe(run);
	REQUIRE(memory.allocations == 2);
	REQUIRE(memory.peak_bytes < 1024);
	REQUIRE(view.reachable(1));
	REQUIRE_FALSE(view.reachable(2));
	marks.next_run();
	REQUIRE(atl_bench::memory::probe(run).allocations == 0);
}

TEST_CASE("connectivity reuse retains result allocations on warmed graphs", "[graph][allocations]") {
	std::vector<std::vector<g::vertex_id>> const isolated(64);
	g::vertex_partition partition;
	auto check_partition = [&](auto algorithm, std::size_t scratch_allocations) {
		algorithm(isolated, partition);
		auto const *storage = partition.component.data();
		auto run = [&] { algorithm(isolated, partition); };
		REQUIRE(atl_bench::memory::probe(run).allocations == scratch_allocations);
		REQUIRE(partition.component.data() == storage);
	};
	check_partition([](auto const &net, auto &out) { g::scc(net, out); }, 0);
	check_partition([](auto const &net, auto &out) { g::two_edge_connected_components(net, out); }, 0);

	// A star exercises both block result vectors with fixed, non-growing DFS scratch.
	std::vector<std::vector<g::vertex_id>> star(64);
	for (g::vertex_id v = 1; v < star.size(); ++v) {
		star[0].push_back(v);
		star[v].push_back(0);
	}
	g::block_decomposition blocks;
	g::biconnected_components(star, blocks);
	auto const *block_storage = blocks.block.data();
	auto const *top_storage = blocks.top_vertices.data();
	auto block_run = [&] { g::biconnected_components(star, blocks); };
	// One allocation for each frame-stack growth (1, 2), one for boundaries.
	REQUIRE(atl_bench::memory::probe(block_run).allocations == 3);
	REQUIRE(blocks.block.data() == block_storage);
	REQUIRE(blocks.top_vertices.data() == top_storage);

	g::topological_order_result order;
	auto check_order = [&](auto const &net, auto algorithm) {
		algorithm(net, order);
		auto const *order_storage = order.order.data();
		auto const *cycle_storage = order.cycle.data();
		auto run = [&] { algorithm(net, order); };
		REQUIRE(atl_bench::memory::probe(run).allocations == 0);
		REQUIRE(order.order.data() == order_storage);
		REQUIRE(order.cycle.data() == cycle_storage);
	};
	for (auto const &net : {isolated, star}) {
		check_order(net, [](auto const &graph, auto &out) { g::topological_order(graph, out); });
		check_order(net, [](auto const &graph, auto &out) { g::lexicographic_topological_order(graph, std::less<>{}, out); });
	}
}

TEST_CASE("bridge reuse allocates scratch but retains bridge result storage", "[graph][allocations]") {
	std::vector<std::vector<g::vertex_id>> const star{{1, 2, 3}, {0}, {0}, {0}};
	std::vector<g::arc<>> out;
	g::bridges(star, out);
	auto const *storage = out.data();
	auto reuse = [&] { g::bridges(star, out); };
	auto owning = [&] { return g::bridges(star); };
	auto const reused = atl_bench::memory::probe(reuse);
	auto const fresh = atl_bench::memory::probe(owning);
	// Three bridges grow the owning result at sizes 1, 2 and 3; DFS scratch is identical.
	REQUIRE(fresh.allocations == reused.allocations + 3);
	REQUIRE(out.data() == storage);
}
