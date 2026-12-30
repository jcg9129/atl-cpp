#include <atl/graph/csr.hpp>
#include <atl/graph/partition.hpp>
#include <algorithm>
#include <list>
#include <span>
#include <tuple>
#include <vector>
#include "../graph_fuzz_support.hpp"

namespace {
	namespace g = atl::graph;
	namespace f = atl_test::fuzz;
	namespace gf = atl_test::graph_fuzz;
	using gf::V;
	static_assert(!g::edge_list<gf::InputOnly<g::arc<int>>>);
	using Weighted = std::vector<std::vector<std::pair<V, int>>>;

	template<typename Graph>
	void check_rows(Graph const &graph, Weighted const &expected) {
		REQUIRE(graph.vertex_count() == expected.size());
		std::size_t count = 0;
		for (V u = 0; u < expected.size(); ++u) {
			std::vector<std::pair<V, int>> actual;
			for (auto const &edge : graph.out_edges(u)) {
				if constexpr (g::weighted_adjacency_edge<decltype(edge)>)
					actual.emplace_back(g::target(edge), g::weight(edge));
				else
					actual.emplace_back(g::target(edge), 0);
			}
			REQUIRE(actual == expected[u]);
			REQUIRE(graph.out_degree(u) == actual.size());
			count += actual.size();
		}
		REQUIRE(graph.edge_count() == count);
	}

	void check_groups(g::vertex_partition const &partition) {
		std::vector<std::vector<V>> expected(partition.count());
		for (V v = 0; v < partition.component.size(); ++v) expected[partition.component[v]].push_back(v);
		auto groups = partition.groups();
		REQUIRE(groups.count() == expected.size());
		REQUIRE(groups.size() == expected.size());
		REQUIRE(groups.empty() == expected.empty());
		REQUIRE(groups.members.size() == partition.component.size());
		REQUIRE(groups.offsets.front() == 0);
		REQUIRE(groups.offsets.back() == groups.members.size());
		REQUIRE(groups.end() - groups.begin() == std::ptrdiff_t(expected.size()));
		std::size_t index = 0;
		for (auto row : groups) {
			REQUIRE(std::ranges::equal(row, expected[index]));
			REQUIRE(std::ranges::equal(groups.begin()[std::ptrdiff_t(index)], expected[index]));
			REQUIRE(std::ranges::equal(*(groups.end() - std::ptrdiff_t(groups.size() - index)), expected[index]));
			++index;
		}
		for (V u = 0; u < partition.component.size(); ++u)
			for (V v = 0; v < partition.component.size(); ++v)
				REQUIRE(partition.same(u, v) == (partition.component[u] == partition.component[v]));
		auto copy = groups;
		auto moved = std::move(copy);
		REQUIRE(copy.empty());
		copy = moved;
		REQUIRE(copy.offsets == groups.offsets);
		REQUIRE(copy.members == groups.members);
	}
}

TEST_CASE("CSR fuzz: stable construction, reversal and partitions", "[graph][fuzz][csr]") {
	auto reused = g::csr<g::edge<int>>::adopt({0}, {});
	g::vertex_partition partition;
	f::sequence([&](auto &random, auto step) {
		auto const rows = gf::shaped_rows(random, step);
		auto arcs = gf::numbered_arcs(rows);
		std::ranges::shuffle(arcs, random);
		Weighted directed(rows.size()), both(rows.size()), heads(rows.size()), reverse(rows.size());
		for (auto const &a : arcs) {
			directed[a.from].emplace_back(a.to, a.weight);
			both[a.from].emplace_back(a.to, a.weight);
			both[a.to].emplace_back(a.from, a.weight);
			heads[a.from].emplace_back(a.to, 0);
		}
		for (V u = 0; u < rows.size(); ++u)
			for (auto [v, w] : directed[u]) reverse[v].emplace_back(u, w);
		auto const span = std::span<g::arc<int> const>(arcs);
		auto const view = span | std::views::transform([](auto a) { return a; });
		check_rows(g::csr(rows.size(), arcs), directed);
		check_rows(g::csr(rows.size(), span), directed);
		check_rows(g::csr(rows.size(), view), directed);
		check_rows(g::csr(rows.size(), std::list<g::arc<int>>(arcs.begin(), arcs.end())), directed);
		check_rows(g::undirected_csr(rows.size(), span), both);
		check_rows(g::csr<g::edge<int>>::undirected(rows.size(), view), both);
		auto projection = f::reentrant_callback([&] { return arcs.size(); }, [&](auto const &a) {
			REQUIRE(std::ranges::find(rows[a.from], a.to) != rows[a.from].end());
			return a.to; });
		check_rows(g::csr<V>(rows.size(), arcs, std::ref(projection)), heads);
		reused = g::csr(rows.size(), arcs);
		check_rows(reused, directed);
		auto copied = reused;
		check_rows(copied, directed);
		reused = copied;
		check_rows(reused, directed);
		auto moved = std::move(copied);
		REQUIRE(copied.vertex_count() == 0);
		REQUIRE(copied.edge_count() == 0);
		check_rows(moved, directed);
		check_rows(g::reversed_csr(reused), reverse);
		Weighted reverse_heads(rows.size());
		for (V u = 0; u < rows.size(); ++u)
			for (auto v : rows[u]) reverse_heads[v].emplace_back(u, 0);
		check_rows(g::reversed_csr(rows), reverse_heads);
		auto generated = g::implicit_graph(rows.size(), [&](V u) { return reused.out_edges(u) | std::ranges::to<std::vector>(); });
		check_rows(g::reversed_csr(generated), reverse);
		auto roundtrip = g::reversed_csr(g::reversed_csr(reused));
		auto sorted = directed;
		for (auto &row : sorted) std::ranges::stable_sort(row, {}, &std::pair<V, int>::first);
		check_rows(roundtrip, sorted);
		std::vector<atl::uint32> offsets{0};
		std::vector<g::edge<int>> edges;
		for (auto const &row : directed) {
			for (auto [v, w] : row) edges.push_back({v, w});
			offsets.push_back(atl::uint32(edges.size()));
		}
		check_rows(g::csr<g::edge<int>>::adopt(std::move(offsets), std::move(edges)), directed);
		std::size_t const count = 1 + std::size_t(random() % 16);
		std::vector<atl::uint32> ids(rows.size());
		for (auto &id : ids) id = atl::uint32(random() % count);
		partition = g::vertex_partition(ids, count);
		check_groups(partition);
		auto pcopy = partition;
		partition = pcopy;
		check_groups(partition);
		auto pmoved = std::move(pcopy);
		REQUIRE(pcopy.count() == 0);
		REQUIRE(pcopy.component.empty());
		check_groups(pmoved);
	});
}

TEST_CASE("CSR fuzz: allocation failures preserve reusable storage", "[graph][fuzz][allocation]") {
	std::vector<g::arc<int>> const arcs{{0, 0, 1}, {0, 1, 2}, {0, 1, 3}, {1, 2, 4}};
	Weighted const want{{{0, 1}, {1, 2}, {1, 3}}, {{2, 4}}, {}};
	gf::allocation_retry([&] { return g::csr(3, arcs); }, [&](auto const &out) { check_rows(out, want); });
	Weighted const both{{{0, 1}, {0, 1}, {1, 2}, {1, 3}}, {{0, 2}, {0, 3}, {2, 4}}, {{1, 4}}};
	gf::allocation_retry([&] { return g::undirected_csr(3, arcs); }, [&](auto const &out) { check_rows(out, both); });
	Weighted const heads{{{0, 0}, {1, 0}, {1, 0}}, {{2, 0}}, {}};
	gf::allocation_retry([&] { return g::csr<V>(3, arcs, [](auto a) { return a.to; }); }, [&](auto const &out) { check_rows(out, heads); });
	auto const source = g::csr(3, arcs);
	gf::allocation_retry([&] { return g::reversed_csr(source); }, [&](auto const &out) { check_rows(out, Weighted{{{0, 1}}, {{0, 2}, {0, 3}}, {{1, 4}}}); });
	gf::allocation_retry([&] { return source; }, [&](auto const &out) { check_rows(out, want); });
	g::vertex_partition const partition({1, 0, 1, 3, 0, 3}, 5);
	for (int operation = 0; operation < 4; ++operation) {
		f::allocation_sweep(
			[] { return g::vertex_partition{}; },
			[&](auto &out) {
				if (operation == 0) {
					auto groups = partition.groups();
					(void)groups;
				}
				if (operation == 1) out = partition;
				if (operation == 2) {
					auto copy = partition;
					(void)copy;
				}
				if (operation == 3) {
					auto groups = partition.groups();
					auto copy = groups;
					groups = copy;
				}
			},
			[&](auto &out, bool) { out = partition; check_groups(out); });
	}
	auto const source_groups = partition.groups();
	f::allocation_sweep(
		[] { return g::vertex_groups{}; },
		[&](auto &out) { out = source_groups; },
		[&](auto &out, bool) {
			REQUIRE((out.count() == 0 || out.count() == partition.count()));
			out = partition.groups();
			REQUIRE(out.members == std::vector<V>{1, 4, 0, 2, 3, 5});
		});
}
