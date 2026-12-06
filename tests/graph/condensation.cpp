#include <atl/graph/condensation.hpp>
#include <atl/graph/scc.hpp>
#include <atl/graph/topological_order.hpp>
#include <algorithm>
#include <catch2/catch.hpp>
#include <map>
#include <random>
#include <utility>
#include <vector>
#include "../expect_abort.hpp"
namespace g = atl::graph;

TEST_CASE("condensation: random arbitrary and SCC partitions against component pairs", "[graph]") {
	std::mt19937 rng(915);
	for (unsigned trial = 0; trial < 300; ++trial) {
		std::size_t const n = rng() % 30, count = n == 0 ? 3 : 1 + rng() % (n + 3);
		std::vector<g::arc<int>> arcs;
		for (std::size_t i = 0; i < 5 * n; ++i) arcs.push_back({g::vertex_id(rng() % n), g::vertex_id(rng() % n), 7});
		std::vector<g::vertex_id> ids(n);
		for (auto &id : ids) id = g::vertex_id(rng() % count);
		g::csr const net(n, arcs);
		auto check = [&](g::vertex_partition const &p) {
			std::map<std::pair<g::vertex_id, g::vertex_id>, unsigned> want, got, unique;
			for (auto const &a : arcs)
				if (p.component[a.from] != p.component[a.to]) ++want[{p.component[a.from], p.component[a.to]}];
			auto const all = g::condensation(net, p, g::keep_parallel_arcs);
			auto const deduped = g::condensation(net, p);
			REQUIRE(all.vertex_count() == p.count());
			REQUIRE(deduped.vertex_count() == p.count());
			for (g::vertex_id c = 0; c < p.count(); ++c) {
				std::vector<g::vertex_id> row, deduped_row;
				for (g::vertex_id u = 0; u < n; ++u)
					if (p.component[u] == c)
						for (auto e : net.out_edges(u))
							if (p.component[e.to] != c) {
								auto t = p.component[e.to];
								row.push_back(t);
								if (std::ranges::find(deduped_row, t) == deduped_row.end()) deduped_row.push_back(t);
							}
				REQUIRE(std::ranges::equal(all.out_edges(c), row));
				REQUIRE(std::ranges::equal(deduped.out_edges(c), deduped_row));
				for (auto t : all.out_edges(c)) ++got[{c, t}];
				for (auto t : deduped.out_edges(c)) ++unique[{c, t}];
			}
			REQUIRE(got == want);
			for (auto &[pair, multiplicity] : want) multiplicity = 1;
			REQUIRE(unique == want);
		};
		check(g::vertex_partition(ids, count));
		auto const p = g::scc(net);
		check(p);
		REQUIRE(bool(g::topological_order(g::condensation(net, p))));
	}
}

TEST_CASE("condensation: arbitrary partitions may cycle and bad inputs assert", "[graph]") {
	std::vector<std::vector<int>> const net{{1, 0, 1}, {0, 1}};
	g::vertex_partition const p({0, 1}, 2);
	REQUIRE(!g::topological_order(g::condensation(net, p)));
	REQUIRE(atl_test::aborts([&] { (void)g::condensation(net, g::vertex_partition({0}, 1)); }));
	REQUIRE(atl_test::aborts([&] { (void)g::condensation(std::vector<std::vector<int>>{{3}, {}}, p); }));
}
