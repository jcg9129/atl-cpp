#include <atl/graph/biconnected_components.hpp>
#include <atl/graph/csr.hpp>
#include <forward_list>
#include <span>
#include "../graph_fuzz_support.hpp"

namespace {
	namespace g = atl::graph;
	namespace f = atl_test::fuzz;
	namespace gf = atl_test::graph_fuzz;
	using gf::Rows;
	using gf::V;

	struct deletion_blocks {
		std::vector<V> edge_labels;
		Rows vertices;
		std::vector<atl::uint8> cuts;

		/** @brief Regard each edge as subdivided by a midpoint. Two distinct
		 * midpoints lie on a common simple cycle iff no original vertex separates
		 * them. After removing v, a midpoint attaches to its surviving endpoint.
		 * Equal connectivity signatures therefore identify exactly the edge blocks;
		 * a bridge gets its own signature, and loop midpoints are excluded.
		 */
		deletion_blocks(std::size_t n, std::vector<g::arc<>> const &edges)
			: edge_labels(edges.size(), g::none), cuts(n) {
			auto const whole = gf::undirected_labels(n, edges);
			std::vector<std::vector<V>> signatures(edges.size()), unique;
			for (std::size_t i = 0; i < edges.size(); ++i)
				if (edges[i].from != edges[i].to) signatures[i].push_back(whole[edges[i].from]);
			for (V v = 0; v < n; ++v) {
				auto const without = gf::undirected_labels(n, edges, v);
				cuts[v] = atl::uint8(gf::label_count(without) > gf::label_count(whole));
				for (std::size_t i = 0; i < edges.size(); ++i) {
					auto const &e = edges[i];
					if (e.from != e.to) signatures[i].push_back(without[e.from == v ? e.to : e.from]);
				}
			}
			for (std::size_t i = 0; i < edges.size(); ++i) {
				if (edges[i].from == edges[i].to) continue;
				auto const found = std::ranges::find(unique, signatures[i]);
				V const id = V(found - unique.begin());
				if (found == unique.end()) {
					unique.push_back(signatures[i]);
					vertices.emplace_back();
				}
				edge_labels[i] = id;
				vertices[id].push_back(edges[i].from);
				vertices[id].push_back(edges[i].to);
			}
			for (auto &part : vertices) {
				std::ranges::sort(part);
				part.erase(std::unique(part.begin(), part.end()), part.end());
			}
		}
	};

	void check_blocks(gf::undirected_sample const &sample, deletion_blocks const &model, g::block_decomposition const &out) {
		auto const &rows = sample.rows;
		REQUIRE(out.block.size() == rows.size());
		REQUIRE(out.count() == model.vertices.size());
		REQUIRE(out.cut_vertex_mask() == model.cuts);
		std::vector<V> forward(model.vertices.size(), g::none), reverse(out.count(), g::none);
		for (std::size_t i = 0; i < sample.edges.size(); ++i) {
			auto const &e = sample.edges[i];
			if (e.from == e.to) continue; // edge_block is only defined on distinct endpoints.
			auto const actual = out.edge_block(e.from, e.to), expected = model.edge_labels[i];
			REQUIRE(actual < out.count());
			REQUIRE(out.edge_block(e.to, e.from) == actual);
			if (forward[expected] == g::none) forward[expected] = actual;
			if (reverse[actual] == g::none) reverse[actual] = expected;
			REQUIRE(forward[expected] == actual);
			REQUIRE(reverse[actual] == expected);
		}
		// Independently walk the given adjacency to interpret the per-tree-edge encoding.
		std::vector<bool> seen(rows.size());
		std::vector<V> depth(rows.size());
		auto visit = [&](auto &&self, V u) -> void {
			seen[u] = true;
			for (auto v : rows[u])
				if (!seen[v]) {
					depth[v] = depth[u] + 1;
					REQUIRE(out.block[v] == out.edge_block(u, v));
					self(self, v);
				}
		};
		for (V u = 0; u < rows.size(); ++u)
			if (!seen[u]) {
				REQUIRE(out.block[u] == g::none);
				visit(visit, u);
			}
		auto const groups = out.groups();
		REQUIRE(groups.count() == out.count());
		REQUIRE(groups.size() == out.count());
		REQUIRE(groups.empty() == (out.count() == 0));
		REQUIRE(groups.offsets.size() == out.count() + 1);
		REQUIRE(groups.offsets.front() == 0);
		REQUIRE(groups.offsets.back() == groups.members.size());
		std::size_t b = 0;
		for (auto group : groups) {
			REQUIRE(reverse[b] != g::none);
			REQUIRE(group.size() >= 2);
			REQUIRE(out.top_vertices[b] < rows.size());
			REQUIRE(group.front() == out.top_vertices[b]);
			std::vector<V> encoded{out.top_vertices[b]};
			for (V v = 0; v < rows.size(); ++v)
				if (out.block[v] == b) {
					REQUIRE(v != out.top_vertices[b]);
					encoded.push_back(v);
					REQUIRE(depth[out.top_vertices[b]] < depth[v]);
				}
			REQUIRE(std::ranges::equal(group, encoded));
			REQUIRE(std::ranges::equal(groups[b], encoded));
			std::ranges::sort(encoded);
			REQUIRE(encoded == model.vertices[reverse[b]]);
			++b;
		}
		REQUIRE(b == out.count());
		for (V v = 0; v < rows.size(); ++v) {
			bool const isolated = std::ranges::all_of(rows[v], [v](V w) { return w == v; });
			if (isolated) {
				REQUIRE(out.block[v] == g::none);
				REQUIRE(std::ranges::find(groups.members, v) == groups.members.end());
			}
		}
	}
}

TEST_CASE("biconnected fuzz: deletion blocks, cuts and tree-edge encoding on multigraphs", "[graph][fuzz][biconnected]") {
	g::block_decomposition reused;
	f::sequence([&](auto &random, auto step) {
		auto const sample = gf::shaped_undirected(random, step);
		deletion_blocks const model(sample.rows.size(), sample.edges);
		auto const own = g::biconnected_components(sample.rows);
		check_blocks(sample, model, own);
		for (int pass = 0; pass < 2; ++pass) {
			g::biconnected_components(sample.rows, reused);
			REQUIRE(reused.block == own.block);
			REQUIRE(reused.top_vertices == own.top_vertices);
		}
		auto exercise = [&](auto const &graph) {
			check_blocks(sample, model, g::biconnected_components(graph));
			g::biconnected_components(graph, reused);
			check_blocks(sample, model, reused);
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
		// CSR may scan in a different order; use that order for the encoding check.
		auto csr_sample = sample;
		auto const net = g::undirected_csr(sample.rows.size(), sample.edges);
		for (V u = 0; u < sample.rows.size(); ++u) {
			csr_sample.rows[u].clear();
			for (auto e : net.out_edges(u)) csr_sample.rows[u].push_back(g::target(e));
		}
		check_blocks(csr_sample, model, g::biconnected_components(net));
	},
				1000);
}

TEST_CASE("biconnected fuzz: allocation retries cover search, groups and cut masks", "[graph][fuzz][biconnected][allocation]") {
	gf::undirected_sample sample{Rows(8), {{0, 1}, {0, 1}, {1, 2}, {2, 3}, {3, 1}, {3, 4}, {4, 5}, {5, 6}, {6, 4}, {7, 7}}};
	for (auto const &e : sample.edges) {
		sample.rows[e.from].push_back(e.to);
		sample.rows[e.to].push_back(e.from);
	}
	deletion_blocks const model(sample.rows.size(), sample.edges);
	auto const generated = g::implicit_graph(sample.rows.size(), [&](V u) { return sample.rows[u]; });
	for (bool owning : {false, true}) {
		auto run = [&](auto &out) {
			if (owning)
				out = g::biconnected_components(generated);
			else
				g::biconnected_components(generated, out);
		};
		REQUIRE(f::allocation_sweep(
					[] { return g::biconnected_components(Rows{{1}, {0}}); }, run,
					[&](auto &out, bool failed) {
						if (!failed) check_blocks(sample, model, out);
						run(out);
						check_blocks(sample, model, out);
						g::biconnected_components(Rows{}, out);
						REQUIRE(out.block.empty());
						REQUIRE(out.count() == 0);
					})
				> 0);
	}
	auto const blocks = g::biconnected_components(sample.rows);
	auto const expected = blocks.groups();
	gf::allocation_retry([&] { return blocks.groups(); }, [&](auto const &out) {
		REQUIRE(out.offsets == expected.offsets);
		REQUIRE(out.members == expected.members); });
	gf::allocation_retry([&] { return blocks.cut_vertex_mask(); }, [&](auto const &out) { REQUIRE(out == model.cuts); });
}

TEST_CASE("biconnected fuzz: flat membership and cut counts exceed a byte, then shrink", "[graph][fuzz][biconnected][limits]") {
	for (bool star : {false, true}) {
		Rows rows(258);
		for (V v = 1; v < rows.size(); ++v) {
			V const p = star ? 0u : v - 1;
			rows[p].push_back(v);
			rows[v].push_back(p);
		}
		auto blocks = g::biconnected_components(rows);
		auto const saved = blocks.groups();
		REQUIRE(blocks.count() == rows.size() - 1);
		REQUIRE(saved.members.size() == 2 * (rows.size() - 1));
		auto const cuts = blocks.cut_vertex_mask();
		for (V v = 0; v < rows.size(); ++v) REQUIRE(bool(cuts[v]) == (star ? v == 0 : v != 0 && v + 1 < rows.size()));
		g::biconnected_components(Rows{{0, 0}}, blocks);
		REQUIRE(blocks.count() == 0);
		REQUIRE(blocks.block == std::vector<V>{g::none});
		REQUIRE(blocks.groups().empty());
		REQUIRE(saved.count() == rows.size() - 1);
		REQUIRE(saved.members.size() == 2 * (rows.size() - 1));
	}
}
