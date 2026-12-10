#include <atl/graph/biconnected_components.hpp>
#include <atl/graph/dijkstra.hpp>
#include <atl/graph/traversal.hpp>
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
