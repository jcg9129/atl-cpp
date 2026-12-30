#include <atl/graph/csr.hpp>
#include <atl/graph/two_edge_connected_components.hpp>
#include <forward_list>
#include <span>
#include "../graph_fuzz_support.hpp"

namespace {
	namespace g = atl::graph;
	namespace f = atl_test::fuzz;
	namespace gf = atl_test::graph_fuzz;
	using gf::Rows;
	using gf::V;
	using endpoint_pair = std::pair<V, V>;

	std::vector<endpoint_pair> bridge_pairs(std::vector<g::arc<>> const &edges) {
		std::vector<endpoint_pair> result;
		for (auto const &e : edges) result.emplace_back(e.from, e.to);
		return result;
	}

	struct edge_deletion_model {
		std::vector<bool> bridge_mask;
		std::vector<V> labels;
		std::vector<endpoint_pair> ordered;

		explicit edge_deletion_model(gf::undirected_sample const &sample)
			: bridge_mask(gf::deletion_bridges(sample.rows.size(), sample.edges)),
			  labels(gf::undirected_labels(sample.rows.size(), sample.edges, g::none, bridge_mask)) {
			std::vector<std::vector<bool>> is_bridge(sample.rows.size(), std::vector<bool>(sample.rows.size()));
			for (std::size_t i = 0; i < sample.edges.size(); ++i)
				if (bridge_mask[i]) {
					auto const &e = sample.edges[i];
					REQUIRE(e.from != e.to);
					std::size_t copies = 0;
					for (auto const &other : sample.edges)
						copies += (other.from == e.from && other.to == e.to) || (other.from == e.to && other.to == e.from);
					REQUIRE(copies == 1);
					is_bridge[e.from][e.to] = is_bridge[e.to][e.from] = true;
				}
			// Ordinary recursive DFS establishes only parent/child and finish order;
			// bridge decisions come entirely from the edge-deletion oracle above.
			std::vector<bool> seen(sample.rows.size());
			auto visit = [&](auto &&self, V u) -> void {
				seen[u] = true;
				for (auto v : sample.rows[u])
					if (!seen[v]) {
						self(self, v);
						if (is_bridge[u][v]) ordered.emplace_back(u, v);
					}
			};
			for (V u = 0; u < sample.rows.size(); ++u)
				if (!seen[u]) visit(visit, u);
			REQUIRE(ordered.size() == std::size_t(std::ranges::count(bridge_mask, true)));
		}
	};

	void check_edge_partition(gf::undirected_sample const &sample, edge_deletion_model const &model, g::vertex_partition const &out) {
		gf::check_partition(out, model.labels);
		for (std::size_t i = 0; i < sample.edges.size(); ++i) {
			auto const &e = sample.edges[i];
			REQUIRE(out.same(e.from, e.to) == !model.bridge_mask[i]);
		}
		// DFS starts at the lowest vertex of each connected part, exactly the
		// documented rooting of each bridge tree. Every tree edge must increase ids.
		for (auto const &[parent, child] : model.ordered) REQUIRE(out.component[parent] < out.component[child]);
	}
}

TEST_CASE("two-edge fuzz: edge deletion, bridge trees and ordered bridge output", "[graph][fuzz][two-edge][bridges]") {
	g::vertex_partition reused;
	std::vector<g::arc<>> reused_bridges;
	f::sequence([&](auto &random, auto step) {
		auto const sample = gf::shaped_undirected(random, step);
		edge_deletion_model const model(sample);
		auto const own = g::two_edge_connected_components(sample.rows);
		check_edge_partition(sample, model, own);
		REQUIRE(bridge_pairs(g::bridges(sample.rows)) == model.ordered);
		for (int pass = 0; pass < 2; ++pass) {
			g::two_edge_connected_components(sample.rows, reused);
			REQUIRE(reused.component == own.component);
			REQUIRE(reused.count() == own.count());
			g::bridges(sample.rows, reused_bridges);
			REQUIRE(bridge_pairs(reused_bridges) == model.ordered);
		}
		auto exercise = [&](auto const &graph) {
			check_edge_partition(sample, model, g::two_edge_connected_components(graph));
			g::two_edge_connected_components(graph, reused);
			check_edge_partition(sample, model, reused);
			REQUIRE(bridge_pairs(g::bridges(graph)) == model.ordered);
			g::bridges(graph, reused_bridges);
			REQUIRE(bridge_pairs(reused_bridges) == model.ordered);
		};
		switch ((step / 16) % 4) {
		case 0:
			exercise(std::span<Rows::value_type const>(sample.rows));
			break;
		case 1: {
			auto view = sample.rows | std::views::transform([](auto const &row) { return std::span<V const>(row); });
			exercise(view);
			break;
		}
		case 2:
			exercise(g::implicit_graph(sample.rows.size(), [&](V u) { return sample.rows[u]; }));
			break;
		default: {
			std::vector<std::forward_list<V>> forward;
			for (auto const &row : sample.rows) forward.emplace_back(row.begin(), row.end());
			exercise(forward);
		}
		}
		auto const net = g::undirected_csr(sample.rows.size(), sample.edges);
		auto csr_sample = sample;
		for (V u = 0; u < sample.rows.size(); ++u) {
			csr_sample.rows[u].clear();
			for (auto e : net.out_edges(u)) csr_sample.rows[u].push_back(g::target(e));
		}
		edge_deletion_model const csr_model(csr_sample);
		check_edge_partition(csr_sample, csr_model, g::two_edge_connected_components(net));
		REQUIRE(bridge_pairs(g::bridges(net)) == csr_model.ordered);
	},
				1000);
}

TEST_CASE("two-edge fuzz: allocation retries for both decompositions, bridge lists and groups", "[graph][fuzz][two-edge][allocation]") {
	gf::undirected_sample sample{Rows(9), {{0, 1}, {0, 1}, {1, 2}, {2, 3}, {3, 1}, {3, 4}, {4, 5}, {5, 6}, {6, 4}, {6, 7}, {8, 8}}};
	for (auto const &e : sample.edges) {
		sample.rows[e.from].push_back(e.to);
		sample.rows[e.to].push_back(e.from);
	}
	edge_deletion_model const model(sample);
	auto const generated = g::implicit_graph(sample.rows.size(), [&](V u) { return sample.rows[u]; });
	for (bool owning : {false, true}) {
		auto run_partition = [&](auto &out) {
			if (owning)
				out = g::two_edge_connected_components(generated);
			else
				g::two_edge_connected_components(generated, out);
		};
		REQUIRE(f::allocation_sweep(
					[] { return g::two_edge_connected_components(Rows{{0}}); }, run_partition,
					[&](auto &out, bool failed) {
						if (!failed) check_edge_partition(sample, model, out);
						run_partition(out);
						check_edge_partition(sample, model, out);
						g::two_edge_connected_components(Rows{}, out);
						gf::check_partition(out, {});
					})
				> 0);
		auto run_bridges = [&](auto &out) {
			if (owning)
				out = g::bridges(generated);
			else
				g::bridges(generated, out);
		};
		REQUIRE(f::allocation_sweep(
					[] { return std::vector<g::arc<>>{{0, 1}}; }, run_bridges,
					[&](auto &out, bool failed) {
						if (!failed) REQUIRE(bridge_pairs(out) == model.ordered);
						run_bridges(out);
						REQUIRE(bridge_pairs(out) == model.ordered);
						g::bridges(Rows{{0}}, out);
						REQUIRE(out.empty());
					})
				> 0);
	}
	auto const partition = g::two_edge_connected_components(sample.rows);
	auto const expected = partition.groups();
	gf::allocation_retry([&] { return partition.groups(); }, [&](auto const &out) {
		REQUIRE(out.offsets == expected.offsets);
		REQUIRE(out.members == expected.members); });
}

TEST_CASE("two-edge fuzz: paths retain full ids and clear stale bridges on smaller graphs", "[graph][fuzz][two-edge][limits]") {
	Rows path(258);
	for (V v = 1; v < path.size(); ++v) {
		path[v - 1].push_back(v);
		path[v].push_back(v - 1);
	}
	auto partition = g::two_edge_connected_components(path);
	auto edges = g::bridges(path);
	REQUIRE(partition.count() == path.size());
	REQUIRE(edges.size() == path.size() - 1);
	for (V v = 0; v < path.size(); ++v) REQUIRE(partition.component[v] == v);
	for (std::size_t i = 0; i < edges.size(); ++i) {
		REQUIRE(edges[i].from == path.size() - 2 - i);
		REQUIRE(edges[i].to == path.size() - 1 - i);
	}
	Rows const parallel{{1, 1, 0, 0}, {0, 0}};
	g::two_edge_connected_components(parallel, partition);
	gf::check_partition(partition, {0, 0});
	g::bridges(parallel, edges);
	REQUIRE(edges.empty());
	g::two_edge_connected_components(Rows{}, partition);
	gf::check_partition(partition, {});
	g::bridges(Rows{}, edges);
	REQUIRE(edges.empty());
}
