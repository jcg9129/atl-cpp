#include <atl/graph/csr.hpp>
#include <atl/graph/scc.hpp>
#include <forward_list>
#include <limits>
#include <span>
#include "../../experimental/atl/experimental/graph/scc_variants.hpp"
#include "../graph_fuzz_support.hpp"

namespace {
	namespace g = atl::graph;
	namespace ex = atl::experimental;
	namespace f = atl_test::fuzz;
	namespace gf = atl_test::graph_fuzz;
	using gf::Rows;
	using gf::V;

	std::vector<V> strong_labels(Rows const &rows) {
		auto const reach = gf::reachability(rows);
		std::vector<V> labels(rows.size());
		for (V u = 0; u < rows.size(); ++u) {
			labels[u] = u;
			for (V v = 0; v < u; ++v)
				if (reach[u][v] && reach[v][u]) {
					labels[u] = v;
					break;
				}
		}
		return labels;
	}

	void check_strong(Rows const &rows, g::vertex_partition const &out) {
		gf::check_partition(out, strong_labels(rows));
		auto const reach = gf::reachability(rows);
		for (V u = 0; u < rows.size(); ++u) {
			bool ordered = true;
			for (V v = 0; v < rows.size(); ++v)
				if (reach[u][v]) ordered &= out.component[u] <= out.component[v];
			REQUIRE(ordered);
		}
	}
}

TEST_CASE("scc fuzz: every engine matches mutual reachability and topological ids", "[graph][fuzz][scc]") {
	g::vertex_partition reused;
	f::sequence([&](auto &random, auto step) {
		auto rows = gf::shaped_rows(random, step, 8);
		// Keep half the forward-labelled shapes to exercise the singleton suffix;
		// permute the rest to force searches on the same abstract shapes.
		if (step % 2 != 0) {
			std::vector<V> labels(rows.size());
			std::iota(labels.begin(), labels.end(), V(0));
			std::ranges::shuffle(labels, random);
			Rows permuted(rows.size());
			for (V u = 0; u < rows.size(); ++u)
				for (auto v : rows[u]) permuted[labels[u]].push_back(labels[v]);
			rows = std::move(permuted);
		}
		for (auto &row : rows) std::ranges::shuffle(row, random);
		auto const own = g::scc(rows);
		check_strong(rows, own);
		for (int pass = 0; pass < 2; ++pass) {
			g::scc(rows, reused);
			REQUIRE(reused.component == own.component);
			REQUIRE(reused.count() == own.count());
		}
		g::csr<V> const net(rows.size(), gf::numbered_arcs(rows));
		check_strong(rows, ex::scc_by_tarjan(net));
		check_strong(rows, ex::scc_by_gabow(net));
		check_strong(rows, ex::scc_by_kosaraju(net));
		check_strong(rows, ex::scc_by_tarjan_events(net));
		auto exercise = [&](auto const &graph) {
			check_strong(rows, g::scc(graph));
			g::scc(graph, reused);
			check_strong(rows, reused);
			check_strong(rows, ex::scc_by_tarjan_events(graph));
		};
		switch (step % 5) {
		case 0:
			exercise(net);
			break;
		case 1:
			exercise(std::span<Rows::value_type const>(rows));
			break;
		case 2: {
			auto view = rows | std::views::transform([](auto const &row) { return std::span<V const>(row); });
			exercise(view);
			break;
		}
		case 3:
			exercise(g::implicit_graph(rows.size(), [&](V u) { return rows[u]; }));
			break;
		default: {
			std::vector<std::forward_list<V>> forward;
			for (auto const &row : rows) forward.emplace_back(row.begin(), row.end());
			exercise(forward);
		}
		}
	},
				1000);
}

TEST_CASE("scc fuzz: retry allocating engines and groups after every failure", "[graph][fuzz][scc][allocation]") {
	Rows const rows{{1, 4}, {2, 3}, {0}, {3}, {5}, {4, 6}, {}, {}};
	g::csr<V> const net(rows.size(), gf::numbered_arcs(rows));
	auto const generated = g::implicit_graph(rows.size(), [&](V u) { return rows[u]; });
	for (int operation = 0; operation < 6; ++operation) {
		auto run = [&](g::vertex_partition &out) {
			if (operation == 0) out = g::scc(generated);
			if (operation == 1) g::scc(generated, out);
			if (operation == 2) out = ex::scc_by_tarjan_events(generated);
			if (operation == 3) out = ex::scc_by_tarjan(net);
			if (operation == 4) out = ex::scc_by_gabow(net);
			if (operation == 5) out = ex::scc_by_kosaraju(net);
		};
		REQUIRE(f::allocation_sweep(
					[] { return g::scc(Rows{{0}}); }, run,
					[&](auto &out, bool failed) {
						if (!failed) check_strong(rows, out);
						// Failure contents are unspecified: rerun before observing them.
						run(out);
						check_strong(rows, out);
						g::scc(Rows{}, out);
						check_strong({}, out);
					})
				> 0);
	}
	auto const partition = g::scc(rows);
	auto const expected = partition.groups();
	gf::allocation_retry([&] { return partition.groups(); }, [&](auto const &out) {
		REQUIRE(out.offsets == expected.offsets);
		REQUIRE(out.members == expected.members); });
}

TEST_CASE("scc fuzz: cheap partition count limits and shrinking path storage", "[graph][fuzz][scc][limits]") {
	// count()+1 must fit even when size_t is 32 bits; groups at this count
	// would require huge storage, so only constant-space accessors are used.
	std::size_t const count = (std::min)(std::size_t(g::none), (std::numeric_limits<std::size_t>::max)() - 1);
	g::vertex_partition reused({0, V(count - 1)}, count);
	REQUIRE(reused.count() == count);
	REQUIRE_FALSE(reused.same(0, 1));
	Rows path(129);
	for (V v = 1; v < path.size(); ++v) path[v].push_back(v - 1);
	g::scc(path, reused);
	REQUIRE(reused.count() == path.size());
	for (V v = 0; v < path.size(); ++v) REQUIRE(reused.component[v] == path.size() - 1 - v);
	auto const saved = reused.groups();
	g::scc(Rows{{0}}, reused);
	check_strong({{0}}, reused);
	REQUIRE(saved.members.size() == path.size());
	REQUIRE(saved.count() == path.size());
	g::scc(Rows{}, reused);
	check_strong({}, reused);
}
