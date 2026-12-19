#include <atl/graph/kruskal.hpp>
#include <atl/graph/kruskal_reconstruction_forest.hpp>
#include <catch2/catch.hpp>
#include <forward_list>
#include <ranges>
#include <vector>
#include "../../benchmarks/memory.hpp"

namespace g = atl::graph;

TEST_CASE("singleton forward forests allocate no materialized records", "[graph][allocations]") {
	std::forward_list<g::arc<int>> loops(4096, g::arc<int>{0, 0, 1});
	auto kruskal = [&] { return g::kruskal(1, loops); };
	auto reconstruction = [&] { return g::kruskal_reconstruction_forest(1, loops); };
	REQUIRE(atl_bench::memory::probe(kruskal).allocations == 0);
	REQUIRE(atl_bench::memory::probe(reconstruction).allocations == 1); // One root.
}

TEST_CASE("ordered identity IDs use one exact allocation", "[graph][allocations]") {
	constexpr unsigned count = 524289;
	auto edges = std::views::iota(0U, count) | std::views::transform([](unsigned i) { return g::arc<unsigned>{0, 0, i}; });
	auto run = [&] { return g::kruskal(2, edges); };
	auto stats = atl_bench::memory::probe(run);
	REQUIRE(stats.allocations == 2); // Identity and compact DSU.
	REQUIRE(stats.peak_bytes < std::size_t(count) * sizeof(g::vertex_id) + 65536);
}

TEST_CASE("cached radix scatters first active byte without a plane", "[graph][allocations]") {
	constexpr unsigned count = 524289;
	std::vector<g::vertex_id> ids(count);
	for (unsigned i = 0; i < count; ++i) ids[i] = i;
	auto key = [](g::vertex_id i) { return (i & 1U) ? 257U : 0U; };
	auto run = [&] { return g::detail::forest_radix<unsigned>(ids, key); };
	auto stats = atl_bench::memory::probe(run);
	REQUIRE(stats.allocations == 2); // One remaining byte plane and one ID buffer.
	REQUIRE(stats.peak_bytes < std::size_t(count) * 5 + 65536);
	for (unsigned i = 0; i <= count / 2; ++i) REQUIRE(ids[i] == i * 2);
	for (unsigned i = count / 2 + 1; i < count; ++i) REQUIRE(ids[i] == (i - count / 2 - 1) * 2 + 1);
}
