#include <atl/graph/csr.hpp>
#include <algorithm>
#include <catch2/catch.hpp>
#include <list>
#include <random>
#include <type_traits>
#include <utility>
#include <vector>
#include "../expect_abort.hpp"
namespace g = atl::graph;

TEST_CASE("reversed_csr: stable weighted and unweighted rows and round trip", "[graph]") {
	std::mt19937 rng(714);
	for (unsigned trial = 0; trial < 200; ++trial) {
		std::size_t const n = rng() % 30;
		std::vector<g::arc<int>> arcs;
		for (std::size_t i = 0; i < 5 * n; ++i) {
			auto u = g::vertex_id(rng() % n), v = g::vertex_id(rng() % n);
			arcs.push_back({u, v, int(i)});
			if (i % 3 == 0) arcs.push_back({u, v, -int(i)});
			arcs.push_back({u, u, 3});
		}
		g::csr const original(n, arcs);
		auto const reversed = g::reversed_csr(original);
		static_assert(std::same_as<std::remove_cv_t<decltype(reversed)>, g::csr<g::edge<int>>>);
		std::vector<std::vector<std::pair<g::vertex_id, int>>> want(n);
		std::vector<std::list<g::vertex_id>> unweighted(n);
		for (g::vertex_id u = 0; u < n; ++u)
			for (auto e : original.out_edges(u)) {
				want[e.to].push_back({u, e.weight});
				unweighted[u].push_back(e.to);
			}
		auto const heads = g::reversed_csr(unweighted);
		static_assert(std::same_as<std::remove_cv_t<decltype(heads)>, g::csr<g::vertex_id>>);
		REQUIRE(reversed.vertex_count() == n);
		REQUIRE(reversed.edge_count() == arcs.size());
		for (g::vertex_id v = 0; v < n; ++v) {
			REQUIRE(reversed.out_edges(v).size() == want[v].size());
			for (std::size_t i = 0; i < want[v].size(); ++i) {
				REQUIRE(reversed.out_edges(v)[i].to == want[v][i].first);
				REQUIRE(reversed.out_edges(v)[i].weight == want[v][i].second);
				REQUIRE(heads.out_edges(v)[i] == want[v][i].first);
			}
		}
		auto const roundtrip = g::reversed_csr(reversed);
		for (g::vertex_id u = 0; u < n; ++u) {
			std::vector<std::pair<g::vertex_id, int>> a, b;
			for (auto e : original.out_edges(u)) a.push_back({e.to, e.weight});
			for (auto e : roundtrip.out_edges(u)) b.push_back({e.to, e.weight});
			std::ranges::sort(a);
			std::ranges::sort(b);
			REQUIRE(a == b);
		}
	}
}

TEST_CASE("reversed_csr: generated adjacency and asserted target range", "[graph]") {
	g::implicit_graph const generated(3, [](g::vertex_id u) { return std::vector<g::edge<int>>{{(u + 1) % 3, int(u)}}; });
	auto const reversed = g::reversed_csr(generated);
	for (g::vertex_id u = 0; u < 3; ++u) {
		REQUIRE(reversed.out_edges(u)[0].to == (u + 2) % 3);
		REQUIRE(reversed.out_edges(u)[0].weight == int((u + 2) % 3));
	}
	REQUIRE(atl_test::aborts([] { (void)g::reversed_csr(std::vector<std::vector<int>>{{1}}); }));
}

TEST_CASE("reversed_csr: copyable weights need no default constructor or assignment", "[graph]") {
	struct weight {
		int value;
		weight() = delete;

		explicit weight(int v) : value(v) {}

		weight(weight const &) = default;
		weight &operator=(weight const &) = delete;
	};

	std::vector<std::vector<g::edge<weight>>> rows(2);
	rows[0].push_back({1, weight(7)});
	auto const reversed = g::reversed_csr(rows);
	REQUIRE(reversed.out_edges(1)[0].to == 0);
	REQUIRE(reversed.out_edges(1)[0].weight.value == 7);
}
