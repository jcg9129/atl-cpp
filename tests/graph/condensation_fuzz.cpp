#include <atl/graph/condensation.hpp>
#include <atl/graph/scc.hpp>
#include <span>
#include "../graph_fuzz_support.hpp"

namespace {
	namespace g = atl::graph;
	namespace f = atl_test::fuzz;
	namespace gf = atl_test::graph_fuzz;
	using gf::Rows;
	using gf::V;

	/** @brief Smallest mutually reachable representative, densely numbered without a graph algorithm. */
	g::vertex_partition closure_partition(Rows const &rows) {
		auto const reach = gf::reachability(rows);
		std::vector<V> ids(rows.size(), g::none);
		V count = 0;
		for (V u = 0; u < rows.size(); ++u) {
			if (ids[u] != g::none) continue;
			for (V v = u; v < rows.size(); ++v)
				if (reach[u][v] && reach[v][u]) ids[v] = count;
			++count;
		}
		return {std::move(ids), count};
	}

	void check_contracted(Rows const &rows, g::vertex_partition const &partition, g::csr<V> const &out, bool parallel, bool dag) {
		REQUIRE(out.vertex_count() == partition.count());
		Rows expected(partition.count()), actual(partition.count());
		for (V c = 0; c < partition.count(); ++c) {
			for (V u = 0; u < rows.size(); ++u)
				if (partition.component[u] == c)
					for (auto v : rows[u]) {
						auto const to = partition.component[v];
						if (to == c) continue;
						if (parallel || std::ranges::find(expected[c], to) == expected[c].end()) expected[c].push_back(to);
					}
			for (auto to : out.out_edges(c)) {
				REQUIRE(to < partition.count());
				REQUIRE(to != c);
				actual[c].push_back(to);
			}
		}
		// Exact rows also enforce multiplicities, unused ids and first-occurrence order.
		REQUIRE(actual == expected);
		if (dag) {
			auto const reach = gf::reachability(actual);
			for (V u = 0; u < actual.size(); ++u)
				for (V v = u + 1; v < actual.size(); ++v) REQUIRE_FALSE((reach[u][v] && reach[v][u]));
		}
	}
}

TEST_CASE("condensation fuzz: exact ordered arcs and acyclicity from independent SCC classes", "[graph][fuzz][condensation]") {
	f::sequence([](auto &random, auto step) {
		auto const rows = gf::shaped_rows(random, step, 8);
		auto exercise = [&](auto const &graph, g::vertex_partition const &partition, bool dag) {
			for (bool parallel : {false, true}) {
				auto const out = parallel ? g::condensation(graph, partition, g::keep_parallel_arcs) : g::condensation(graph, partition);
				check_contracted(rows, partition, out, parallel, dag);
				auto const again = parallel ? g::condensation(graph, partition, g::keep_parallel_arcs) : g::condensation(graph, partition);
				for (V c = 0; c < partition.count(); ++c) REQUIRE(std::ranges::equal(out.out_edges(c), again.out_edges(c)));
			}
		};
		auto const independent = closure_partition(rows);
		exercise(rows, independent, true);
		// Arbitrary partitions can have holes and cycles. They have no DAG promise.
		std::size_t const count = 1 + std::size_t(random() % (rows.size() + 3));
		std::vector<V> ids(rows.size());
		for (auto &id : ids) id = V(random() % count);
		g::vertex_partition const arbitrary(std::move(ids), count);
		auto view = rows | std::views::transform([](auto const &row) { return std::span<V const>(row); });
		switch ((step / 12) % 4) {
		case 0:
			exercise(std::span<Rows::value_type const>(rows), arbitrary, false);
			break;
		case 1:
			exercise(view, arbitrary, false);
			break;
		case 2:
			exercise(g::implicit_graph(rows.size(), [&](V u) { return rows[u]; }), arbitrary, false);
			break;
		default:
			exercise(g::csr<V>(rows.size(), gf::numbered_arcs(rows)), arbitrary, false);
		}
		exercise(rows, g::scc(rows), true);
	},
				1000);
}

TEST_CASE("condensation fuzz: retry both allocating overloads with stable inputs", "[graph][fuzz][condensation][allocation]") {
	Rows const rows{{1, 1, 2, 0}, {0, 3, 3}, {3, 3}, {4}, {3}, {}};
	for (auto const &partition : {closure_partition(rows), g::vertex_partition({2, 2, 0, 4, 4, 1}, 7)}) {
		auto const generated = g::implicit_graph(rows.size(), [&](V u) { return rows[u]; });
		for (bool parallel : {false, true}) {
			gf::allocation_retry(
				[&] { return parallel ? g::condensation(generated, partition, g::keep_parallel_arcs) : g::condensation(generated, partition); },
				[&](auto const &out) { check_contracted(rows, partition, out, parallel, false); });
			REQUIRE(partition.component.size() == rows.size());
		}
	}
}

TEST_CASE("condensation fuzz: empty unused groups and a path with duplicate arcs", "[graph][fuzz][condensation][limits]") {
	Rows const empty;
	g::vertex_partition const holes({}, 257);
	check_contracted(empty, holes, g::condensation(empty, holes), false, true);
	check_contracted(empty, holes, g::condensation(empty, holes, g::keep_parallel_arcs), true, true);
	Rows path(129);
	std::vector<V> ids(path.size());
	std::iota(ids.begin(), ids.end(), V(0));
	for (V v = 1; v < path.size(); ++v) path[v - 1] = {v, v};
	g::vertex_partition const singles(std::move(ids), path.size());
	check_contracted(path, singles, g::condensation(path, singles), false, true);
	check_contracted(path, singles, g::condensation(path, singles, g::keep_parallel_arcs), true, true);
}
