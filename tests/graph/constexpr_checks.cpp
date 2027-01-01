#include <atl/ds/indexed_d_ary_heap.hpp>
#include <atl/ds/radix_heap.hpp>
#include <atl/experimental/graph/biconnected_components_variants.hpp>
#include <atl/experimental/graph/centroid_bisect_variants.hpp>
#include <atl/experimental/graph/centroid_variants.hpp>
#include <atl/experimental/graph/euler_trail_variants.hpp>
#include <atl/experimental/graph/functional_graph_variants.hpp>
#include <atl/experimental/graph/k_shortest_walks.hpp>
#include <atl/experimental/graph/lca_variants.hpp>
#include <atl/experimental/graph/long_path_decomposition_variants.hpp>
#include <atl/experimental/graph/max_flow_variants.hpp>
#include <atl/experimental/graph/minimum_arborescence_variants.hpp>
#include <atl/experimental/graph/offline_bipartiteness.hpp>
#include <atl/experimental/graph/offline_dynamic_connectivity.hpp>
#include <atl/experimental/graph/virtual_tree_variants.hpp>
#include <atl/graph/assignment.hpp>
#include <atl/graph/biconnected_components.hpp>
#include <atl/graph/bipartite_matching.hpp>
#include <atl/graph/centroid_bisect.hpp>
#include <atl/graph/centroid_decomposition.hpp>
#include <atl/graph/concepts.hpp>
#include <atl/graph/condensation.hpp>
#include <atl/graph/csr.hpp>
#include <atl/graph/dijkstra.hpp>
#include <atl/graph/euler_trail.hpp>
#include <atl/graph/functional_graph.hpp>
#include <atl/graph/lca.hpp>
#include <atl/graph/long_path_decomposition.hpp>
#include <atl/graph/max_flow.hpp>
#include <atl/graph/min_cost_flow.hpp>
#include <atl/graph/minimum_arborescence.hpp>
#include <atl/graph/partition.hpp>
#include <atl/graph/scc.hpp>
#include <atl/graph/spanning_tree_count.hpp>
#include <atl/graph/ternarization.hpp>
#include <atl/graph/topological_order.hpp>
#include <atl/graph/traversal.hpp>
#include <atl/graph/two_edge_connected_components.hpp>
#include <atl/graph/two_sat.hpp>
#include <atl/graph/virtual_tree.hpp>
#include <atl/nt/mod_int.hpp>
#include <array>
#include <catch2/catch.hpp>
#include <concepts>
#include <cstddef>
#include <functional>
#include <span>
#include <utility>
#include <vector>

namespace graph_checks {
	constexpr bool vocabulary() {
		using namespace atl::graph;
		std::array<std::array<int, 1>, 3> const rows{{{1}, {2}, {0}}};
		implicit_graph generated(4, [](vertex_id u) { return std::array{(u + 1) % 4}; });
		return target(7) == 7 && target(edge<int>{3, -2}) == 3 && weight(edge<int>{3, -2}) == -2
			&& source(arc<>{4, 1}) == 4 && target(arc<>{4, 1}) == 1
			&& capacity(flow_arc<int, long>{0, 1, 5, 9}) == 5 && cost(flow_arc<int, long>{0, 1, 5, 9}) == 9
			&& lower(bounded_flow_arc<int>{0, 1, 2, 5}) == 2 && vertex_count(rows) == 3
			&& target(out_edges(rows, 1)[0]) == 2 && vertex_count(generated) == 4
			&& target(out_edges(generated, 3)[0]) == 0;
	}

	constexpr bool event_roles() {
		int entered = 0, exited = 0;
		auto bundle = atl::graph::events(
			[&](atl::graph::vertex_id, atl::graph::vertex_id) { ++exited; },
			[&](atl::graph::vertex_id, atl::graph::vertex_id, atl::uint32, atl::uint32) { ++entered; });
		bundle.enter(0, 0, atl::graph::none, 0);
		bundle.exit(0, 0);
		bundle.seen_edge(0, 0, 0);
		return entered == 1 && exited == 1;
	}

	constexpr bool markers() {
		atl::graph::dense_marker dense(65);
		atl::graph::epoch_marker epoch(3);
		bool const is_fresh = dense.try_visit(64) && !dense.try_visit(64) && epoch.try_visit(2);
		epoch.next_run();
		bool const is_reset = is_fresh && dense.visited(64) && !epoch.visited(2) && epoch.try_visit(2);
		dense.reset();
		return is_reset && !dense.visited(64) && !dense.visited(0);
	}

	constexpr bool eager_traversals() {
		std::vector<std::vector<atl::graph::vertex_id>> const rows{{1, 2}, {3}, {}, {}};
		std::vector<atl::graph::vertex_id> order;
		int exits = 0;
		atl::graph::dfs_visit(
			rows, 0, [&](atl::graph::vertex_id v, atl::graph::vertex_id, atl::uint32, atl::uint32) { order.push_back(v); },
			atl::graph::skip, [&](atl::graph::vertex_id, atl::graph::vertex_id) { ++exits; });
		std::array<atl::uint32, 4> depth{};
		for (auto const node : atl::graph::bfs(rows, 0)) depth[node.vertex] = node.depth;
		int const size = atl::graph::dfs_fold(
			rows, 0, [](atl::graph::visit) { return 1; },
			[](int &acc, int child, atl::graph::visit, atl::graph::visit, atl::graph::vertex_id) { acc += child; });
		return order == std::vector<atl::graph::vertex_id>{0, 1, 3, 2} && exits == 4
			&& depth == std::array<atl::uint32, 4>{0, 1, 1, 2} && size == 4;
	}

	constexpr bool compressed_rows() {
		std::array<atl::graph::arc<>, 3> const arcs{{{0, 2}, {1, 0}, {0, 1}}};
		atl::graph::csr rows(3, arcs);
		auto const out = rows.out_edges(0);
		auto const both = atl::graph::undirected_csr(3, arcs);
		std::array<atl::graph::arc<int>, 2> const weighted{{{0, 1, 5}, {1, 2, 7}}};
		atl::graph::csr weights(3, weighted);
		auto const adopted = atl::graph::csr<atl::graph::vertex_id>::adopt({0, 1, 1}, {1});
		return rows.vertex_count() == 3 && rows.edge_count() == 3 && rows.out_degree(0) == 2
			&& out[0] == 2 && out[1] == 1 && both.edge_count() == 6 && both.out_degree(0) == 3
			&& both.out_edges(0)[1] == 1 && weights.out_edges(1)[0].to == 2
			&& weights.out_edges(1)[0].weight == 7 && adopted.out_edges(1).empty();
	}

	constexpr bool partitions() {
		atl::graph::vertex_partition const partition{{0, 1, 0}, 2};
		auto const flat = partition.groups();
		return partition.count() == 2 && partition.same(0, 2) && !partition.same(0, 1)
			&& partition.groups()[0].size() == 2 && flat.count() == 2
			&& flat.end() - flat.begin() == 2 && (*(flat.begin() + 1))[0] == 1
			&& flat[0].size() == 2 && flat[1][0] == 1
			&& atl::graph::vertex_partition{{}, 2}.groups()[0].empty();
	}

	constexpr bool lazy_traversals() {
		std::vector<std::vector<atl::graph::vertex_id>> const rows{{1, 2}, {3}, {}, {}};
		std::vector<atl::graph::vertex_id> breadth, depth;
		for (auto const &node : atl::graph::bfs(rows, 0)) breadth.push_back(node.vertex);
		for (auto const &node : atl::graph::dfs(rows, 0)) depth.push_back(node.vertex);
		return breadth == std::vector<atl::graph::vertex_id>{0, 1, 2, 3}
			&& depth == std::vector<atl::graph::vertex_id>{0, 1, 3, 2};
	}

	constexpr bool traversal_values_and_levels() {
		using namespace atl::graph;
		implicit_graph generated(4, [](vertex_id u) { return std::array{u, u == 3 ? u : u + 1}; });
		auto breadth = bfs(generated, 0);
		auto pending = breadth.begin();
		++pending;
		auto copied = pending;
		auto moved = std::move(pending);
		++copied;
		if ((*copied).vertex != 2 || (*copied).parent != 1 || (*copied).depth != 2
			|| (*moved).vertex != 2 || (*moved).parent != 1 || (*moved).depth != 2)
			return false;
		std::array<arc<>, 5> const arcs{{{0, 1}, {0, 2}, {1, 3}, {2, 4}, {3, 4}}};
		csr const rows(5, arcs);
		std::array<vertex_id, 3> const sources{0, 2, 0};
		std::array<atl::uint32, 5> depths{};
		std::array<vertex_id, 5> parents{};
		for (auto node : bfs(rows, sources)) {
			depths[node.vertex] = node.depth;
			parents[node.vertex] = node.parent;
		}
		auto depth = dfs(rows, 0);
		auto cursor = depth.begin();
		auto const &root = *cursor;
		++cursor;
		auto const child = *cursor;
		return root.vertex == 0 && root.depth == 0 && child.vertex == 1 && child.parent == 0 && child.depth == 1
			&& depths == std::array<atl::uint32, 5>{0, 1, 0, 2, 1}
			&& parents == std::array<vertex_id, 5>{0, 0, 2, 1, 2};
	}

	static_assert(traversal_values_and_levels());

	constexpr bool overloads() {
		using namespace atl::graph;
		std::vector<std::vector<vertex_id>> const rows{{1, 2}, {3}, {}, {}};
		std::array<vertex_id, 2> const sources{0, 1};
		epoch_marker marks(4);
		int count = 0;
		for ([[maybe_unused]] auto const &node : bfs(rows, sources)) ++count;
		for ([[maybe_unused]] auto const &node : bfs(rows, sources, marks)) ++count;
		marks.next_run();
		for ([[maybe_unused]] auto const &node : bfs(rows, 0, marks)) ++count;
		marks.next_run();
		for ([[maybe_unused]] auto const &node : dfs(rows, 0, marks)) ++count;
		auto exit = [&](vertex_id, vertex_id) { ++count; };
		dfs_visit(rows, skip, skip, exit);
		marks.next_run();
		dfs_visit(rows, 0, marks, skip, skip, exit);
		marks.next_run();
		dfs_visit(rows, marks, skip, skip, exit);
		dfs_visit(rows, 0, events(exit));
		dfs_visit(rows, events(exit));
		marks.next_run();
		dfs_visit(rows, 0, marks, events(exit));
		marks.next_run();
		dfs_visit(rows, marks, events(exit));
		auto const folded = dfs_fold(rows, 0, [](visit) { return 1; }, [](int &acc, int child, visit, visit, vertex_id) { acc += child; }, [](int &, visit) {});
		std::array<arc<>, 1> const arcs{{{0, 1}}};
		csr<vertex_id> const projected(2, arcs, [](arc<> const &a) { return a.to; });
		csr<short> const narrow(2, arcs);
		return count == 44 && folded == 4 && projected.out_edges(0)[0] == 1
			&& narrow.out_edges(0)[0] == 1 && vertex_groups{}.count() == 0;
	}

	static_assert(atl::graph::flow_value<atl::int128>);
	static_assert(atl::graph::signed_flow_value<atl::int128>);
	static_assert(atl::graph::flow_value<atl::uint128>);
	static_assert(!atl::graph::signed_flow_value<atl::uint128>);
	static_assert(std::size_t(atl::graph::none) / 64 + 1 == (atl::uint64(atl::graph::none) + 63) / 64);
	static_assert(vocabulary());
	static_assert(event_roles());
	static_assert(markers());
	static_assert(compressed_rows());
	// MSVC rejects constant evaluation of dfs_fold; the runtime TEST_CASE below
	// runs the same checks there
#if !defined(_MSC_VER) || defined(__clang__)
	static_assert(overloads());
	static_assert(eager_traversals());
#endif
	static_assert(partitions());
	static_assert(lazy_traversals());
}

TEST_CASE("graph vocabulary, rows, partitions and traversals constant-evaluate", "[graph][constexpr]") {
	REQUIRE(graph_checks::overloads());
	REQUIRE(graph_checks::vocabulary());
	REQUIRE(graph_checks::event_roles());
	REQUIRE(graph_checks::markers());
	REQUIRE(graph_checks::eager_traversals());
	REQUIRE(graph_checks::compressed_rows());
	REQUIRE(graph_checks::partitions());
	REQUIRE(graph_checks::lazy_traversals());
}

namespace graph_components_checks {
	constexpr bool hand_bowtie() {
		atl::graph::block_decomposition const bowtie{{atl::graph::none, 0, 0, 1, 1}, {0, 2}};
		auto const cut = bowtie.cut_vertex_mask();
		auto const groups = bowtie.groups();
		return bowtie.count() == 2 && cut == std::vector<atl::uint8>{0, 0, 1, 0, 0}
			&& std::ranges::equal(groups[1], std::vector<atl::graph::vertex_id>{2, 3, 4}) && bowtie.groups().count() == 2
			&& bowtie.groups()[1].size() == 3 && bowtie.groups()[1][0] == 2;
	}

	constexpr bool computed_bowtie() {
		std::vector<std::vector<atl::graph::vertex_id>> const g{{1, 2}, {0, 2}, {0, 1, 3, 4}, {2, 4}, {2, 3}};
		auto const r = atl::graph::biconnected_components(g);
		return r.count() == 2 && r.cut_vertex_mask() == std::vector<atl::uint8>{0, 0, 1, 0, 0}
			&& r.edge_block(0, 1) == r.edge_block(1, 2) && r.edge_block(2, 3) == r.edge_block(3, 4)
			&& r.edge_block(0, 2) != r.edge_block(2, 4);
	}

	constexpr bool directed_components() {
		std::vector<std::vector<atl::graph::vertex_id>> const rows{{1}, {0, 2}, {3}, {2}, {}};
		auto const result = atl::graph::scc(rows);
		return result.count() == 3 && result.same(0, 1) && result.same(2, 3)
			&& !result.same(1, 2) && result.component[1] < result.component[2];
	}

	constexpr bool bridge_components() {
		std::vector<std::vector<atl::graph::vertex_id>> const rows{{1, 1}, {0, 0, 2}, {1}, {3}};
		auto const result = atl::graph::two_edge_connected_components(rows);
		return result.count() == 3 && result.same(0, 1) && !result.same(1, 2)
			&& result.component[1] < result.component[2];
	}

	constexpr bool empty_components() {
		std::array<std::array<int, 0>, 0> const rows{};
		auto const blocks = atl::graph::biconnected_components(rows);
		return atl::graph::scc(rows).count() == 0 && atl::graph::two_edge_connected_components(rows).count() == 0
			&& blocks.count() == 0 && blocks.groups().empty() && blocks.groups().count() == 0
			&& blocks.cut_vertex_mask().empty();
	}

	constexpr bool paired_boundaries() {
		std::vector<std::vector<atl::graph::vertex_id>> const rows{{1, 2}, {0, 2}, {0, 1, 3, 4}, {2, 4}, {2, 3}};
		auto const result = atl::experimental::biconnected_components_by_paired_boundaries(rows);
		return result.count() == 2 && result.cut_vertex_mask() == std::vector<atl::uint8>{0, 0, 1, 0, 0}
			&& result.edge_block(0, 1) != result.edge_block(2, 3);
	}

	static_assert(paired_boundaries());
	static_assert(hand_bowtie());
	static_assert(computed_bowtie());
	static_assert(directed_components());
	static_assert(bridge_components());
	static_assert(empty_components());
}

TEST_CASE("graph components and block materialization constant-evaluate", "[graph][constexpr]") {
	REQUIRE(graph_components_checks::paired_boundaries());
	REQUIRE(graph_components_checks::hand_bowtie());
	REQUIRE(graph_components_checks::computed_bowtie());
	REQUIRE(graph_components_checks::directed_components());
	REQUIRE(graph_components_checks::bridge_components());
	REQUIRE(graph_components_checks::empty_components());
}

namespace graph_tree_checks {
	using namespace atl::graph;

	constexpr bool parent_queries() {
		lca anc(std::array<atl::uint32, 6>{none, 0, 0, 1, 1, 2});
		int segments = 0;
		anc.path(3, 5, [&](atl::uint32, atl::uint32, bool) { ++segments; });
		return anc(3, 4) == 1 && anc(3, 5) == 0 && anc.distance(3, 5) == 4 && anc.is_ancestor(0, 5)
			&& !anc.is_ancestor(1, 5) && anc.ancestor(3, 2) == 0 && anc.ancestor(3, 3) == none
			&& anc.path_vertex(3, 5, 2) == 0 && anc.parent(4) == 1 && anc.root(5) == 0 && anc.depth(3) == 2
			&& anc.exit_time(1) - anc.entry_time(1) == 3 && anc.order().size() == anc.size() && segments >= 2;
	}

	constexpr bool virtual_queries() {
		lca const anc(std::array<atl::uint32, 6>{none, 0, 0, 1, 1, 2});
		auto const vt = virtual_tree_of(anc, std::array<atl::uint32, 3>{4, 5, 3});
		std::vector<atl::uint32> many(40, 4);
		many[7] = 3;
		virtual_tree refilled;
		virtual_tree_of(anc, many, refilled);
		return vt.vertices == std::vector<atl::uint32>{0, 1, 3, 4, 5}
			&& vt.parent == std::vector<atl::uint32>{none, 0, 1, 1, 0}
			&& refilled.vertices == std::vector<atl::uint32>{1, 3, 4}
			&& refilled.parent == std::vector<atl::uint32>{none, 0, 0};
	}

	constexpr bool virtual_policies() {
		namespace ex = atl::experimental;
		lca const anc(std::array<atl::uint32, 6>{none, 0, 0, 1, 1, 2});
		ex::lca_by_entry_sparse_table const sparse(anc);
		std::array<atl::uint32, 3> const keys{4, 5, 3};
		ex::virtual_tree_workspace<atl::uint64> wide;
		ex::virtual_tree_workspace<atl::uint32> narrow;
		auto const want = virtual_tree_of(anc, keys);
		virtual_tree out;
		bool ok = true;
		auto const same = [&] { return out.vertices == want.vertices && out.parent == want.parent; };
		ex::virtual_tree_by_policy<ex::virtual_tree_algorithm::stack_sweep>(ex::packed_entry_keys{anc}, std::array<atl::uint32, 3>{4, 5, 3}, wide, out);
		ok = ok && same();
		ex::virtual_tree_by_policy<ex::virtual_tree_algorithm::two_sort>(ex::packed_entry_keys{anc}, keys, wide, out);
		ok = ok && same();
		ex::virtual_tree_by_policy<ex::virtual_tree_algorithm::stack_sweep>(ex::projected_keys{anc}, keys, narrow, out);
		ok = ok && same();
		ex::virtual_tree_by_policy<ex::virtual_tree_algorithm::two_sort>(ex::entry_keys{anc}, keys, narrow, out, true);
		ok = ok && same();
		ex::virtual_tree_by_policy<ex::virtual_tree_algorithm::stack_sweep>(ex::sparse_entry_keys{sparse}, keys, narrow, out);
		ok = ok && same();
		ex::virtual_tree_by_policy<ex::virtual_tree_algorithm::two_sort>(ex::sparse_entry_keys{sparse}, keys, narrow, out);
		ok = ok && same();
		ex::virtual_tree_by_depth(anc, keys, wide, out);
		ok = ok && same();
		ex::virtual_tree_by_raw_array(anc, keys, wide, out);
		return ok && same();
	}

	constexpr bool virtual_sorts() {
		namespace ex = atl::experimental;
		lca const anc(std::array<atl::uint32, 6>{none, 0, 0, 1, 1, 2});
		std::vector<atl::uint32> many(40, 4);
		many[7] = 3;
		many[9] = 5;
		auto const want = virtual_tree_of(anc, many);
		atl::graph::detail::virtual_tree_scratch scratch;
		virtual_tree dispatch, counting;
		ex::virtual_tree_by_sort(anc, many, ex::virtual_tree_sort::counting_dispatch, scratch, dispatch);
		ex::virtual_tree_by_sort(anc, many, ex::virtual_tree_sort::counting, scratch, counting);
		return dispatch.vertices == want.vertices && dispatch.parent == want.parent
			&& counting.vertices == want.vertices && counting.parent == want.parent;
	}

	constexpr bool separators() {
		std::vector<std::vector<vertex_id>> const rows{{1}, {0, 2}, {1, 3}, {2, 4}, {3}};
		auto const parent = centroid_decomposition(rows);
		std::size_t total = 0;
		bool is_parent_first = true;
		centroid_visit(rows, [&](vertex_id, vertex_id, std::span<centroid_vertex const> comp) {
			total += comp.size();
			for (std::size_t i = 1; i < comp.size(); ++i) {
				bool is_seen = false;
				for (std::size_t k = 0; k < i; ++k) is_seen = is_seen || comp[k].vertex == comp[i].parent;
				is_parent_first = is_parent_first && is_seen;
			}
		});
		centroid_visit(rows, [&](vertex_id, vertex_id, std::span<centroid_vertex const> comp, std::span<vertex_id const> edges) {
			is_parent_first = is_parent_first && comp.size() == edges.size();
		});
		int tops = 0;
		for (auto const p : parent) tops += p == none;
		return tops == 1 && total <= 5 * 3 && is_parent_first
			&& parent == atl::experimental::centroid_decomposition_by_component_sweep(rows);
	}

	constexpr bool chain_end_outputs(lca const &anc) {
		auto const ends = anc.chain_ends();
		std::vector<atl::uint32> reused(anc.size() + 3, none);
		auto const capacity = reused.capacity();
		anc.chain_ends(reused);
		if (reused != ends || reused.size() != anc.size() || reused.capacity() != capacity) return false;
		for (vertex_id v = 0; v < anc.size(); ++v) {
			vertex_id bottom = v;
			while (anc.exit_time(bottom) > anc.entry_time(bottom) + 1)
				bottom = anc.order()[anc.entry_time(bottom) + 1];
			if (ends[v] != anc.entry_time(bottom) + 1) return false;
		}
		return true;
	}

	constexpr bool heavy_chains(lca const &anc) {
		// 0 -> {1, 2}, 1 -> {3, 4}, 2 -> {5}: 0's chain runs through 1; 2 heads its own.
		auto const ends = anc.chain_ends();
		return chain_end_outputs(anc) && anc.head(0) == 0 && anc.head(1) == 0 && anc.head(2) == 2 && anc.head(5) == 2
			&& ends[0] == anc.entry_time(0) + 3 && ends[1] == ends[0]
			&& ends[2] == anc.entry_time(2) + 2 && ends[5] == ends[2];
	}

	constexpr bool heavy_chain_queries() {
		std::vector<std::vector<vertex_id>> const rows{{1, 2}, {0, 3, 4}, {0, 5}, {1}, {1}, {2}};
		lca const forest(std::array<atl::uint32, 8>{4, 0, none, 2, none, 0, 4, none});
		lca const singleton(std::array<atl::uint32, 1>{none});
		std::vector<std::vector<vertex_id>> const forest_rows{{4, 1, 5}, {0}, {3}, {2}, {0, 6}, {0}, {4}, {}};
		std::vector<std::vector<vertex_id>> const singleton_rows(1);
		auto const forest_ends = forest.chain_ends();
		return heavy_chains(lca(std::array<atl::uint32, 6>{none, 0, 0, 1, 1, 2})) && heavy_chains(lca(rows, 0))
			&& heavy_chains(lca(rows)) && forest.head(0) == 4 && forest.head(3) == 2
			&& forest_ends[4] == forest.entry_time(4) + 3 && forest_ends[3] == forest.entry_time(2) + 2
			&& singleton.head(0) == 0 && singleton.chain_ends()[0] == 1
			&& chain_end_outputs(forest) && chain_end_outputs(lca(forest_rows)) && chain_end_outputs(lca(forest_rows, 4))
			&& chain_end_outputs(singleton) && chain_end_outputs(lca(singleton_rows)) && chain_end_outputs(lca(singleton_rows, 0));
	}

	constexpr bool graph_queries() {
		std::vector<std::vector<vertex_id>> const rows{{1, 2}, {0, 3, 4}, {0, 5}, {1}, {1}, {2}};
		lca const rooted(rows, 0), rootless(rows);
		std::array<std::pair<vertex_id, vertex_id>, 3> const queries{{{3, 4}, {3, 5}, {5, 5}}};
		auto const offline = offline_lca(rows, 0, queries);
		auto const forest = offline_lca(rows, queries);
		return rooted(3, 4) == 1 && rootless(3, 5) == 0 && offline == std::vector<vertex_id>{1, 0, 5}
			&& forest == offline;
	}

	constexpr bool bounded_degree() {
		std::vector<std::vector<vertex_id>> star(6);
		for (vertex_id v = 1; v < 6; ++v) {
			star[0].push_back(v);
			star[v].push_back(0);
		}
		auto const tree = ternarization_of(star, 0);
		return tree.root == 0 && tree.tree.vertex_count() < 12 && tree.tree.out_degree(0) == 2 && tree.real_count == 6
			&& tree.is_real(3) && !tree.is_real(vertex_id(tree.tree.vertex_count() - 1));
	}

	constexpr bool balanced_pairs() {
		std::vector<std::vector<vertex_id>> const rows{{1}, {0, 2}, {1, 3}, {2, 4}, {3}};
		std::size_t pairs = 0, weighted_pairs = 0, split_pairs = 0;
		centroid_bisect(rows, [&](vertex_id, std::span<visit const> a, std::span<visit const> b) {
			pairs += a.size() * b.size();
		});
		centroid_bisect(rows, [&](vertex_id, std::span<visit const> a, std::span<visit const> b,
								  std::span<vertex_id const> ea, std::span<vertex_id const> eb) {
			weighted_pairs += a.size() * b.size() * (ea.size() == a.size() && eb.size() == b.size());
		});
		atl::experimental::centroid_bisect_by_single_span(rows, [&](vertex_id, std::span<visit const> comp, std::size_t n0) {
			split_pairs += n0 * (comp.size() - 1 - n0);
		});
		return pairs == 6 && weighted_pairs == 6 && split_pairs == 6;
	}

	static_assert(parent_queries());
	static_assert(virtual_queries());
	static_assert(virtual_policies());
	static_assert(virtual_sorts());
	static_assert(separators());
	static_assert(graph_queries());
	static_assert(heavy_chain_queries());
	static_assert(bounded_degree());
	static_assert(balanced_pairs());
}

TEST_CASE("tree algorithms evaluate the same contracts at compile time and runtime", "[graph][constexpr]") {
	REQUIRE(graph_tree_checks::parent_queries());
	REQUIRE(graph_tree_checks::virtual_queries());
	REQUIRE(graph_tree_checks::virtual_policies());
	REQUIRE(graph_tree_checks::virtual_sorts());
	REQUIRE(graph_tree_checks::separators());
	REQUIRE(graph_tree_checks::graph_queries());
	REQUIRE(graph_tree_checks::heavy_chain_queries());
	REQUIRE(graph_tree_checks::bounded_degree());
	REQUIRE(graph_tree_checks::balanced_pairs());
}

namespace graph_tree_checks {
	constexpr bool experimental_queries() {
		namespace ex = atl::experimental;
		std::vector<std::vector<vertex_id>> const rows{{1, 2}, {0, 3, 4}, {0, 5}, {1}, {1}, {2}};
		ex::lca_by_binary_lifting const lifting(rows, 0);
		ex::lca_by_head_jumping const heads(rows, 0);
		ex::lca_by_euler_sparse_table const euler(rows, 0);
		ex::lca_by_euler_direct_rmq const euler_rmq(rows, 0);
		ex::lca_by_preorder_sparse_table const preorder(rows, 0);
		ex::lca_by_preorder_direct_rmq const preorder_rmq(rows, 0);
		ex::lca_by_adjacency_preorder const labels(rows, 0);
		ex::lca_by_farach_colton_bender const blocks(rows, 0);
		std::size_t visits = 0;
		auto const event = [&](vertex_id, vertex_id, std::span<centroid_vertex const>) { ++visits; };
		ex::centroid_visit_by_subtree_sizes(rows, event);
		ex::centroid_visit_by_reused_sizes(rows, event);
		return lifting(3, 4) == 1 && heads(3, 4) == 1 && euler(3, 4) == 1 && euler_rmq(3, 4) == 1
			&& preorder(3, 4) == 1 && preorder_rmq(3, 4) == 1 && labels(3, 4) == 1 && blocks(3, 4) == 1
			&& lifting.depth(5) == 2 && heads.depth(5) == 2 && euler.depth(5) == 2 && euler_rmq.depth(5) == 2
			&& preorder.depth(5) == 2 && preorder_rmq.depth(5) == 2 && labels.depth(5) == 2 && blocks.depth(5) == 2
			&& visits == 12;
	}

	static_assert(experimental_queries());
}

TEST_CASE("experimental tree engines support constant evaluation", "[graph][constexpr]") {
	REQUIRE(graph_tree_checks::experimental_queries());
}

namespace graph_connectivity_checks {
	constexpr bool parity_rollback() {
		atl::experimental::parity_state state{decltype(atl::experimental::parity_state::sides)(3)};
		auto const token = state.sides.time();
		state.sides.unite(0, 1, 1);
		state.sides.unite(1, 2, 1);
		if (state.sides.unite(0, 2, 1) == atl::unite_outcome::contradicts) ++state.odd_cycles;
		if (state.odd_cycles != 1 || state.sides.difference(0, 2) != 0) return false;
		state.sides.rollback(token);
		state.odd_cycles = 0;
		return state.sides.count() == 3 && state.odd_cycles == 0;
	}

	constexpr atl::experimental::graph_event addition{atl::event_kind::add, {1, 2}};
	static_assert(addition.key.first == 1 && addition.key.second == 2);
	static_assert(parity_rollback());
}

TEST_CASE("offline connectivity constexpr event and parity state", "[graph][constexpr]") {
	CHECK(graph_connectivity_checks::parity_rollback());
}

namespace graph_flow_checks {
	constexpr bool maximum_flow() {
		std::array<atl::graph::flow_arc<int>, 5> const net{{{0, 1, 3}, {0, 2, 2}, {1, 2, 1}, {1, 3, 2}, {2, 3, 3}}};
		auto const r = atl::graph::max_flow(4, net, 0, 3);
		return r.value == 5 && atl::graph::max_flow_value(4, net, 0, 3) == 5 && r.source_side[0] == 1
			&& r.source_side[3] == 0 && r.edge_flow[0] + r.edge_flow[1] == 5
			&& atl::experimental::max_flow_by_edmonds_karp(4, net, 0, 3).value == 5
			&& atl::experimental::max_flow_by_dinic(4, net, 0, 3).value == 5
			&& atl::experimental::max_flow_by_isap(4, net, 0, 3).value == 5
			&& atl::experimental::max_flow_by_capacity_scaling_edmonds_karp(4, net, 0, 3).value == 5
			&& atl::experimental::max_flow_by_capacity_scaling_dinic(4, net, 0, 3).value == 5;
	}

	constexpr bool lower_bounds() {
		std::array<atl::graph::bounded_flow_arc<int>, 3> const net{{{0, 1, 1, 4}, {1, 2, 0, 2}, {2, 0, 0, 5}}};
		auto const circulation = atl::graph::feasible_flow(3, net, std::vector<int>(3, 0));
		std::array<atl::graph::bounded_flow_arc<int>, 2> const path{{{0, 1, 1, 4}, {1, 2, 0, 3}}};
		auto const most = atl::graph::bounded_max_flow(3, path, 0, 2);
		auto const least = atl::graph::bounded_min_flow(3, path, 0, 2);
		return circulation && (*circulation)[0] >= 1 && (*circulation)[0] <= 2 && most && most->value == 3 && least
			&& least->value == 1;
	}

	constexpr bool matrix_tree() {
		using mint = atl::mod_int32<998244353>;
		std::array<atl::graph::arc<>, 6> const k4{{{0, 1}, {0, 2}, {0, 3}, {1, 2}, {1, 3}, {2, 3}}};
		std::array<atl::graph::arc<>, 3> const cycle{{{0, 1}, {1, 2}, {2, 0}}};
		return atl::graph::count_spanning_trees<mint>(4, k4) == mint(16)
			&& atl::graph::count_out_arborescences<mint>(3, cycle, 1) == mint(1)
			&& atl::graph::count_in_arborescences<mint>(3, cycle, 2) == mint(1)
			&& atl::graph::count_spanning_trees<atl::mod_int32<12>>(4, k4).value() == 4;
	}

	constexpr bool wide_capacity() {
		atl::int128 const capacity = atl::int128(1) << 80;
		std::array<atl::graph::flow_arc<atl::int128>, 2> const net{{{0, 1, capacity}, {1, 2, capacity}}};
		std::array<atl::graph::bounded_flow_arc<atl::int128>, 1> const bounded{{{0, 1, 1, capacity}}};
		return atl::graph::max_flow(3, net, 0, 2).value == capacity
			&& atl::graph::max_flow_value(3, net, 0, 2) == capacity
			&& atl::experimental::max_flow_by_capacity_scaling_dinic(3, net, 0, 2).value == capacity
			&& atl::experimental::max_flow_by_capacity_scaling_edmonds_karp(3, net, 0, 2).value == capacity
			&& atl::graph::bounded_max_flow(2, bounded, 0, 1)->value == capacity
			&& atl::graph::bounded_min_flow(2, bounded, 0, 1)->value == 1;
	}

	static_assert(maximum_flow());
	static_assert(lower_bounds());
	static_assert(matrix_tree());
	static_assert(wide_capacity());
}

TEST_CASE("maximum flow and matrix-tree APIs support constant evaluation", "[graph][constexpr]") {
	CHECK(graph_flow_checks::maximum_flow());
	CHECK(graph_flow_checks::lower_bounds());
	CHECK(graph_flow_checks::matrix_tree());
	CHECK(graph_flow_checks::wide_capacity());
}

namespace graph_assignment_checks {
	constexpr bool square() {
		auto const r = atl::graph::assignment(std::array<std::array<int, 3>, 3>{{{4, 1, 3}, {2, 0, 5}, {3, 2, 2}}});
		return r.cost == 5 && r.row_to_col[0] == 1 && r.row_to_col[1] == 0 && r.row_to_col[2] == 2;
	}

	constexpr bool wide() {
		auto const r = atl::graph::assignment(std::array<std::array<int, 3>, 2>{{{5, 1, 9}, {2, 8, 3}}});
		return r.cost == 3 && r.row_to_col[0] == 1 && r.row_to_col[1] == 0 && r.col_to_row[2] == atl::graph::none;
	}

	constexpr bool monge() {
		auto const r = atl::graph::assignment(std::array<std::array<int, 3>, 3>{{{0, 1, 2}, {1, 0, 1}, {2, 1, 0}}});
		return r.cost == 0 && r.row_to_col[2] == 2;
	}

	constexpr bool tall() {
		auto const r = atl::graph::assignment(std::array<std::array<int, 2>, 3>{{{5, 2}, {1, 9}, {8, 3}}});
		return r.cost == 3 && r.row_to_col[0] == 1 && r.row_to_col[1] == 0 && r.row_to_col[2] == atl::graph::none;
	}

	constexpr bool portable_wide_sum() {
		std::array<std::array<int, 2>, 2> const costs{{{5, 1}, {2, 8}}};
		return atl::graph::assignment<atl::int128>(costs).cost == 3;
	}

	static_assert(square());
	static_assert(wide());
	static_assert(monge());
	static_assert(tall());
	static_assert(portable_wide_sum());
}

TEST_CASE("assignment supports constant evaluation on each solver path", "[graph][constexpr]") {
	CHECK(graph_assignment_checks::square());
	CHECK(graph_assignment_checks::wide());
	CHECK(graph_assignment_checks::monge());
	CHECK(graph_assignment_checks::tall());
	CHECK(graph_assignment_checks::portable_wide_sum());
}

namespace graph_matching_checks {
	constexpr bool matching_and_certificates() {
		std::array<atl::graph::arc<>, 5> const edges{{{0, 0}, {1, 0}, {1, 1}, {2, 1}, {2, 2}}};
		auto const match = atl::graph::bipartite_matching(3, 3, edges);
		auto const cover = atl::graph::minimum_vertex_cover(3, 3, edges, match);
		auto const independent = atl::graph::maximum_independent_set(3, 3, edges, match);
		auto const roles = atl::graph::matching_edge_roles(3, 3, edges, match);
		return match.size == 3 && match.left_pair[0] == 0 && cover.size == 3 && independent.size == 3
			&& roles[0] == atl::graph::matching_edge::mandatory && roles[1] == atl::graph::matching_edge::forbidden;
	}

	constexpr bool dag_covers() {
		std::array<atl::graph::arc<>, 4> const dag{{{0, 1}, {0, 2}, {1, 3}, {2, 3}}};
		auto const paths = atl::graph::minimum_path_cover(4, dag);
		auto const chains = atl::graph::minimum_chain_cover(4, dag);
		return paths.count == 2 && paths.paths().size() == 2 && chains.count == 2 && chains.chains().size() == 2
			&& chains.antichain[1] == 1 && chains.antichain[2] == 1 && chains.antichain[0] == 0;
	}

	constexpr bool sidetrack_queries() {
		atl::experimental::sidetrack_lists const lists{{0, 0, 1}, {{2, 0}}};
		return lists.of(0).empty() && lists.of(1)[0].extra == 2
			&& atl::experimental::cheaper_sidetrack{}({2, 0}, {1, 1})
			&& atl::experimental::detail::walk_sum(1, 2) == 3;
	}

	static_assert(matching_and_certificates());
	static_assert(dag_covers());
	static_assert(sidetrack_queries());
}

TEST_CASE("bipartite matching DAG covers and sidetrack queries support constant evaluation", "[graph][constexpr]") {
	CHECK(graph_matching_checks::matching_and_certificates());
	CHECK(graph_matching_checks::dag_covers());
	CHECK(graph_matching_checks::sidetrack_queries());
}

namespace functional_graph_constexpr_checks {
	namespace g = atl::graph;
	namespace e = atl::experimental;

	struct affine {
		unsigned a, b;
		constexpr bool operator==(affine const &) const = default;
	};

	struct compose {
		constexpr affine operator()(affine x, affine y) const {
			return {(x.a * y.a) % 7, (x.b * y.a + y.b) % 7};
		}
	};

	/** @brief Independent finite-state repetition oracle for huge constexpr noncommutative walks. */
	template<std::size_t Vertices>
	constexpr g::functional_graph_walk_result<affine> finite_oracle(std::array<unsigned, Vertices> const &successors,
																	std::array<affine, Vertices> const &values, unsigned start, atl::uint64 steps) {
		std::array<atl::uint64, Vertices * 49> seen{};
		std::vector<g::functional_graph_walk_result<affine>> states;
		auto v = start;
		affine fold{1, 0};
		while (true) {
			if (states.size() == steps) return {v, fold};
			auto &first = seen[v * 49 + fold.a * 7 + fold.b];
			if (first) {
				auto const begin = first - 1;
				return states[std::size_t(begin + (steps - begin) % (states.size() - begin))];
			}
			first = states.size() + 1;
			states.push_back({v, fold});
			fold = compose{}(fold, values[v]);
			v = successors[v];
		}
	}

	using functional_successors = std::array<unsigned, 9>;
	using functional_values = std::array<affine, 9>;

	constexpr functional_successors successors_for_proof() { return {1u, 2u, 0u, 2u, 3u, 3u, 5u, 6u, 8u}; }

	constexpr functional_values values_for_proof() {
		return {affine{2, 1}, affine{3, 2}, affine{0, 4}, affine{1, 5}, affine{4, 0},
				affine{2, 3}, affine{1, 1}, affine{5, 2}, affine{3, 1}};
	}

	constexpr bool metadata_checks() {
		auto const successors = successors_for_proof();
		auto const metadata = g::functional_graph_decomposition_of(successors);
		auto const marking = e::functional_graph_decomposition_by_marking(successors);
		return metadata.cycle_id == marking.cycle_id && metadata.cycle_root == marking.cycle_root
			&& metadata.depth_to_cycle == marking.depth_to_cycle && metadata.cycle_position == marking.cycle_position
			&& metadata.cycles.members == marking.cycles.members && metadata.cycles.offsets == marking.cycles.offsets
			&& metadata.cycles.count() == 2 && metadata.cycle_position[7] == g::none
			&& metadata.cycle_root[7] == 2 && metadata.depth_to_cycle[7] == 4;
	}

	template<typename Index>
	concept endpoint_engine = std::constructible_from<Index, functional_successors const &>
						   && requires(Index const &index, unsigned start, atl::uint64 steps) {
								  { index.size() } -> std::same_as<std::size_t>;
								  { index.decomposition() } -> std::same_as<g::functional_graph_decomposition const &>;
								  { index.successor(start, steps) } -> std::same_as<g::vertex_id>;
							  };

	template<endpoint_engine Index>
	constexpr bool endpoint_checks(unsigned start) {
		auto const successors = successors_for_proof();
		auto const values = values_for_proof();
		Index const index(successors);
		if (index.size() != 9 || index.decomposition().cycles.count() != 2) return false;
		auto at = start;
		for (atl::uint64 steps = 0; steps <= 20; ++steps) {
			if (index.successor(start, steps) != at) return false;
			at = successors[at];
		}
		auto const huge = g::maximum_functional_graph_steps;
		for (auto steps : {huge, huge - 1, (atl::uint64(1) << 32) + 1})
			if (index.successor(start, steps) != finite_oracle(successors, values, start, steps).vertex) return false;
		return index.successor(7, huge) == 2;
	}

	template<typename Index>
	concept walk_engine = std::constructible_from<Index, functional_successors const &, functional_values const &, affine, compose>
					   && requires(Index const &index, unsigned start, atl::uint64 steps) {
							  { index.size() } -> std::same_as<std::size_t>;
							  { index.decomposition() } -> std::same_as<g::functional_graph_decomposition const &>;
							  { index.successor(start, steps) } -> std::same_as<g::vertex_id>;
							  { index.walk(start, steps) } -> std::same_as<g::functional_graph_walk_result<affine>>;
						  };

	template<walk_engine Index>
	constexpr bool walk_checks(unsigned start) {
		auto const successors = successors_for_proof();
		auto const values = values_for_proof();
		affine const identity{1, 0};
		Index const index(successors, values, identity, compose{});
		if (index.size() != 9 || index.decomposition().cycles.count() != 2) return false;
		auto at = start;
		affine fold = identity;
		for (atl::uint64 steps = 0; steps <= 20; ++steps) {
			auto const result = index.walk(start, steps);
			if (result.vertex != at || result.fold != fold || index.successor(start, steps) != at) return false;
			fold = compose{}(fold, values[at]);
			at = successors[at];
		}
		auto const huge = g::maximum_functional_graph_steps;
		for (auto steps : {huge, huge - 1, (atl::uint64(1) << 32) + 1}) {
			auto const expected = finite_oracle(successors, values, start, steps);
			auto const result = index.walk(start, steps);
			if (result.vertex != expected.vertex || result.fold != expected.fold
				|| index.successor(start, steps) != expected.vertex) return false;
		}
		return true;
	}

	constexpr bool batch_checks(unsigned start) {
		auto const successors = successors_for_proof();
		auto const values = values_for_proof();
		affine const identity{1, 0};
		std::vector<g::functional_graph_successor_query> queries;
		for (atl::uint64 steps = 0; steps <= 20; ++steps) queries.push_back({start, steps});
		auto const huge = g::maximum_functional_graph_steps;
		for (auto steps : {huge, huge - 1, (atl::uint64(1) << 32) + 1}) queries.push_back({start, steps});
		auto const batch = e::functional_graph_successors_by_reverse_dfs(successors, queries);
		auto const folds = e::functional_graph_walks_by_reverse_dfs(successors, values, queries, identity, compose{});
		for (std::size_t q = 0; q < queries.size(); ++q) {
			g::functional_graph_walk_result<affine> expected{start, identity};
			if (queries[q].steps <= 20) {
				for (atl::uint64 step = 0; step < queries[q].steps; ++step) {
					expected.fold = compose{}(expected.fold, values[expected.vertex]);
					expected.vertex = successors[expected.vertex];
				}
			} else {
				expected = finite_oracle(successors, values, start, queries[q].steps);
			}
			if (batch[q] != expected.vertex || folds[q].vertex != expected.vertex || folds[q].fold != expected.fold) return false;
		}
		return true;
	}

	constexpr bool empty_graph() {
		std::array<unsigned, 0> successors{}, values{};
		std::array<g::functional_graph_successor_query, 0> queries{};
		g::functional_graph_successor_index const endpoint(successors);
		g::functional_graph_walk_index<unsigned, std::bit_xor<unsigned>> const walk(successors, values, 0, {});
		e::functional_graph_successor_index_by_lifting const lift(successors);
		e::functional_graph_walk_index_by_lifting<unsigned, std::bit_xor<unsigned>> const lifting(successors, values, 0, {});
		e::functional_graph_walk_index_by_chain_prefix<unsigned, std::bit_xor<unsigned>> const prefix(successors, values, 0, {});
		auto const decomposition = g::functional_graph_decomposition_of(successors);
		auto const marking = e::functional_graph_decomposition_by_marking(successors);
		return endpoint.size() == 0 && walk.size() == 0 && lift.size() == 0 && lifting.size() == 0 && prefix.size() == 0
			&& decomposition.cycles.offsets == std::vector<unsigned>{0} && marking.cycles.offsets == std::vector<unsigned>{0}
			&& e::functional_graph_successors_by_reverse_dfs(successors, queries).empty()
			&& e::functional_graph_walks_by_reverse_dfs(successors, values, queries, 0u, std::bit_xor<unsigned>{}).empty();
	}

	constexpr bool self_loop() {
		std::array successors{0u};
		std::array values{7u};
		g::functional_graph_walk_index<unsigned, std::bit_xor<unsigned>> const walk(successors, values, 0, {});
		e::functional_graph_walk_index_by_lifting<unsigned, std::bit_xor<unsigned>> const lift(successors, values, 0, {});
		e::functional_graph_walk_index_by_chain_prefix<unsigned, std::bit_xor<unsigned>> const prefix(successors, values, 0, {});
		auto const steps = g::maximum_functional_graph_steps - 1;
		std::array queries{g::functional_graph_successor_query{0, steps}};
		auto const batch = e::functional_graph_walks_by_reverse_dfs(successors, values, queries, 0u, std::bit_xor<unsigned>{});
		return walk.walk(0, steps).fold == 7 && lift.walk(0, steps).fold == 7 && prefix.walk(0, steps).fold == 7
			&& batch[0].fold == 7 && walk.walk(0, 0).fold == 0;
	}

	static_assert(metadata_checks());
	using proof_endpoint = g::functional_graph_successor_index;
	using proof_lifting_endpoint = e::functional_graph_successor_index_by_lifting;
	using proof_walk = g::functional_graph_walk_index<affine, compose>;
	using proof_lifting = e::functional_graph_walk_index_by_lifting<affine, compose>;
	using proof_prefix = e::functional_graph_walk_index_by_chain_prefix<affine, compose>;

	static_assert(endpoint_checks<proof_endpoint>(0));
	static_assert(endpoint_checks<proof_lifting_endpoint>(0));
	static_assert(walk_checks<proof_walk>(0));
	static_assert(walk_checks<proof_lifting>(0));
	static_assert(walk_checks<proof_prefix>(0));
	static_assert(endpoint_checks<proof_endpoint>(1));
	static_assert(endpoint_checks<proof_lifting_endpoint>(1));
	static_assert(walk_checks<proof_walk>(1));
	static_assert(walk_checks<proof_lifting>(1));
	static_assert(walk_checks<proof_prefix>(1));
	static_assert(endpoint_checks<proof_endpoint>(2));
	static_assert(endpoint_checks<proof_lifting_endpoint>(2));
	static_assert(walk_checks<proof_walk>(2));
	static_assert(walk_checks<proof_lifting>(2));
	static_assert(walk_checks<proof_prefix>(2));
	static_assert(endpoint_checks<proof_endpoint>(3));
	static_assert(endpoint_checks<proof_lifting_endpoint>(3));
	static_assert(walk_checks<proof_walk>(3));
	static_assert(walk_checks<proof_lifting>(3));
	static_assert(walk_checks<proof_prefix>(3));
	static_assert(endpoint_checks<proof_endpoint>(4));
	static_assert(endpoint_checks<proof_lifting_endpoint>(4));
	static_assert(walk_checks<proof_walk>(4));
	static_assert(walk_checks<proof_lifting>(4));
	static_assert(walk_checks<proof_prefix>(4));
	static_assert(endpoint_checks<proof_endpoint>(5));
	static_assert(endpoint_checks<proof_lifting_endpoint>(5));
	static_assert(walk_checks<proof_walk>(5));
	static_assert(walk_checks<proof_lifting>(5));
	static_assert(walk_checks<proof_prefix>(5));
	static_assert(endpoint_checks<proof_endpoint>(6));
	static_assert(endpoint_checks<proof_lifting_endpoint>(6));
	static_assert(walk_checks<proof_walk>(6));
	static_assert(walk_checks<proof_lifting>(6));
	static_assert(walk_checks<proof_prefix>(6));
	static_assert(endpoint_checks<proof_endpoint>(7));
	static_assert(endpoint_checks<proof_lifting_endpoint>(7));
	static_assert(walk_checks<proof_walk>(7));
	static_assert(walk_checks<proof_lifting>(7));
	static_assert(walk_checks<proof_prefix>(7));
	static_assert(endpoint_checks<proof_endpoint>(8));
	static_assert(endpoint_checks<proof_lifting_endpoint>(8));
	static_assert(walk_checks<proof_walk>(8));
	static_assert(walk_checks<proof_lifting>(8));
	static_assert(walk_checks<proof_prefix>(8));
	static_assert(batch_checks(0));
	static_assert(batch_checks(1));
	static_assert(batch_checks(2));
	static_assert(batch_checks(3));
	static_assert(batch_checks(4));
	static_assert(batch_checks(5));
	static_assert(batch_checks(6));
	static_assert(batch_checks(7));
	static_assert(batch_checks(8));
	static_assert(empty_graph());
	static_assert(self_loop());
}

TEST_CASE("functional graph ordered, empty and self-loop walks constant-evaluate", "[graph][constexpr][functional_graph]") {
	using namespace functional_graph_constexpr_checks;
	CHECK(metadata_checks());
	for (unsigned start = 0; start < 9; ++start) {
		CHECK(endpoint_checks<proof_endpoint>(start));
		CHECK(endpoint_checks<proof_lifting_endpoint>(start));
		CHECK(walk_checks<proof_walk>(start));
		CHECK(walk_checks<proof_lifting>(start));
		CHECK(walk_checks<proof_prefix>(start));
		CHECK(batch_checks(start));
	}
	CHECK(functional_graph_constexpr_checks::empty_graph());
	CHECK(functional_graph_constexpr_checks::self_loop());
}

namespace graph_order_checks {
	constexpr bool orders() {
		using namespace atl::graph;
		std::vector<std::vector<vertex_id>> const rows{{2, 2}, {2}, {}};
		auto const reversed = reversed_csr(rows);
		auto const p = scc(rows);
		auto const dag = condensation(rows, p);
		auto const parallel = condensation(rows, p, keep_parallel_arcs);
		auto const fifo = topological_order(rows);
		auto const heap = lexicographic_topological_order(rows, std::greater<>{});
		auto const cycle = topological_order(std::vector<std::vector<int>>{{0}});
		return reversed.out_edges(2).size() == 3 && reversed.out_edges(2)[0] == 0
			&& dag.edge_count() == 2 && parallel.edge_count() == 3
			&& fifo && fifo.order == std::vector<vertex_id>{0, 1, 2}
			&& heap.order == std::vector<vertex_id>{1, 0, 2}
			&& !cycle && cycle.cycle == std::vector<vertex_id>{0};
	}

	constexpr bool clauses() {
		using namespace atl::graph;
		two_sat solver(3);
		solver.at_most_one(std::array{two_sat::literal{0, true}, two_sat::literal{1, true}, two_sat::literal{2, true}});
		solver.force({1, true});
		auto const answer = solver.solve();
		if (!answer || *answer != two_sat::assignment{0, 1, 0}) return false;
		solver.force({2, true});
		if (solver.solve()) return false;
		two_sat forced(1);
		forced.force({0, true});
		return forced.solve()->at(0) == 1;
	}

	static_assert(orders());
	static_assert(clauses());
}

TEST_CASE("graph orders, condensation and 2-SAT constant-evaluate", "[graph][constexpr]") {
	REQUIRE(graph_order_checks::orders());
	REQUIRE(graph_order_checks::clauses());
}

namespace dijkstra_constexpr_checks {
	template<typename Dist>
	constexpr bool settled_paths() {
		using namespace atl::graph;
		std::array<arc<Dist>, 4> const arcs{{{0, 1, 8}, {0, 1, 2}, {1, 2, 0}, {2, 3, 1}}};
		csr const graph(5, arcs);
		auto search = dijkstra(graph, std::array{0, 0});
		auto cursor = search.begin();
		if ((*cursor).vertex != 0 || search.reachable(1)) return false;
		++cursor;
		if ((*cursor).vertex != 1 || search.distance(1) != 2 || search.parent(1) != 0) return false;
		if (&search.edge_to(1) != &graph.out_edges(0)[1]) return false;
		if (search.distance(2) != (std::numeric_limits<Dist>::max)()) return false;
		auto resumed = search.rest().begin();
		++resumed;
		if ((*resumed).vertex != 2 || (*resumed).distance != 2) return false;
		search.finish();
		if (search.path_to(3) != std::vector<vertex_id>{0, 1, 2, 3} || search.parent(4) != none) return false;
		if (dijkstra(graph, 0).finish().distance(3) != 3) return false;
		auto moved = dijkstra(graph, std::array{0}).finish();
		if (moved.path_to(3) != std::vector<vertex_id>{0, 1, 2, 3}) return false;
		Dist total = 0;
		for (auto const &e : search.edges_to(3)) total = Dist(total + e.weight);
		return total == 3 && search.edges_to(0).empty() && search.path_to(4).empty() && search.rest().begin() == search.end();
	}

	constexpr bool copied_paths() {
		using namespace atl::graph;
		implicit_graph const graph(3, [](vertex_id v) {
			atl::static_vector<edge<int>, 1> row;
			if (v < 2) row.push_back({v + 1, 3});
			return row;
		});
		auto search = dijkstra<long long>(graph, 0);
		search.finish();
		if (search.edge_to(2).weight != 3 || search.distance(2) != 6) return false;
		auto roots = dijkstra(graph, std::array{0, 1, 0});
		roots.finish();
		if (roots.parent(1) != 1 || roots.distance(2) != 3) return false;
		std::vector<std::vector<edge<int>>> const empty;
		auto no_search = dijkstra(empty, std::array<vertex_id, 0>{});
		return no_search.finish().begin() == no_search.end();
	}

	static_assert(settled_paths<int>());
	static_assert(settled_paths<unsigned>());
	static_assert(settled_paths<short>());
	static_assert(settled_paths<double>());
	static_assert(copied_paths());
}

TEST_CASE("Dijkstra settlements, resume and borrowed/copied paths constant-evaluate", "[graph][constexpr][dijkstra]") {
	CHECK(dijkstra_constexpr_checks::settled_paths<int>());
	CHECK(dijkstra_constexpr_checks::settled_paths<double>());
	CHECK(dijkstra_constexpr_checks::copied_paths());
}

namespace dijkstra_heap_constexpr_checks {
	constexpr bool queues() {
		std::vector<std::vector<atl::graph::edge<int>>> graph{{{1, 3}}, {{2, 2}}, {}};
		atl::indexed_d_ary_heap<long long> heap;
		auto single = atl::graph::dijkstra(graph, 0, heap);
		if (single.reachable(0) || single.reachable(2)) return false;
		auto cursor = single.begin();
		if ((*cursor).vertex != 0 || !single.reachable(0) || single.reachable(1)) return false;
		++cursor;
		if ((*cursor).vertex != 1 || single.distance(1) != 3 || single.reachable(2)) return false;
		single.finish();
		if (single.distance(2) != 5 || !heap.empty()) return false;
		auto multi = atl::graph::dijkstra<long long>(graph, std::array{0, 1}, heap);
		multi.finish();
		if (multi.distance(2) != 2) return false;
		auto owned = atl::graph::dijkstra(graph, std::array{0}, atl::radix_heap<int, atl::graph::vertex_id>{});
		owned.finish();
		return owned.distance(2) == 5;
	}

	static_assert(queues());
}

TEST_CASE("Dijkstra supplied heaps constant-evaluate", "[graph][constexpr][dijkstra]") {
	CHECK(dijkstra_heap_constexpr_checks::queues());
}

namespace search_iteration_checks {
	constexpr bool run() {
		using namespace atl::graph;
		std::vector<std::vector<vertex_id>> const rows{{1}, {2}, {}, {}};
		auto check = [&](auto view) {
			int count = 0;
			for ([[maybe_unused]] auto node : view) ++count;
			for ([[maybe_unused]] auto node : view) ++count;
			if (count != 6) return false;
			{
				auto cursor = view.begin();
				++cursor;
			}
			if ((*view.rest().begin()).vertex != 1) return false;
			if (&view.finish() != &view || !view.rest().empty()) return false;
			view.restart(3).finish();
			if (!view.reachable(3) || view.reachable(0)) return false;
			view.restart(std::array{vertex_id(0), vertex_id(3)}).finish();
			return view.reachable(2) && view.reachable(3);
		};
		if (!check(bfs(rows, 0)) || !check(dfs(rows, 0))) return false;
		if (!bfs(rows, 0).finish().reachable(2) || !dfs(rows, 0).finish().reachable(2)) return false;
		epoch_marker marks(rows.size());
		auto external = dfs(rows, 0, marks);
		external.finish();
		marks.next_run();
		external.restart(3).finish();
		if (external.reachable(0) || !external.reachable(3)) return false;
		std::vector<std::vector<edge<int>>> const weighted{{{1, 2}}, {{2, 3}}, {}, {}};
		auto search = dijkstra(weighted, 0);
		if (!check(search.clone())) return false;
		search.restart(1).finish();
		if (search.distance(2) != 3 || search.parent(2) != 1 || search.edge_to(2).weight != 3) return false;
		search.restart(std::array{0, 3}).finish();
		return search.distance(2) == 5 && search.reachable(3) && dijkstra(weighted, 0).finish().distance(2) == 5;
	}

	static_assert(run());
}

TEST_CASE("search iteration members constant-evaluate", "[graph][constexpr]") {
	REQUIRE(search_iteration_checks::run());
}

namespace bfs_cursor_checks {
	constexpr bool roundtrip() {
		using namespace atl::graph;
		std::vector<std::vector<vertex_id>> const rows{{1, 2}, {3}, {3}, {}, {5}, {}};
		auto collect = [](auto &&range) {
			std::vector<std::array<vertex_id, 3>> result;
			for (auto node : range) result.push_back({node.vertex, node.parent, node.depth});
			return result;
		};
		auto view = bfs(rows, 0);
		auto const expected = collect(view);
		for (auto node : view)
			if (node.vertex == 2) break;
		if (collect(view.rest()) != std::vector(expected.begin() + 2, expected.end())) return false;
		for (auto node : view)
			if (node.vertex == 1) break;
		if (collect(view) != expected) return false;
		{
			auto owner = view.begin();
			++owner;
			auto const copied = owner;
			++owner;
			if ((*copied).vertex != 2) return false;
			view.finish();
			if (owner != view.end() || copied != view.end()) return false;
		}
		{
			auto owner = view.begin();
			++owner;
			auto moved = std::move(owner);
			if (owner != view.end() || (*moved).vertex != 1) return false;
		}
		if ((*view.rest().begin()).vertex != 1) return false;
		view.finish();
		if (!view.reachable(3) || view.reachable(4)) return false;
		epoch_marker marks(rows.size());
		marks.try_visit(5);
		auto multi = bfs(rows, std::array<vertex_id, 5>{0, 0, 4, 2, 4}, marks);
		for ([[maybe_unused]] auto node : multi) break;
		if (marks.visited(4)) return false;
		auto const remaining = collect(multi.rest());
		return remaining == std::vector<std::array<vertex_id, 3>>{{0, 0, 0}, {4, 4, 0}, {2, 2, 0}, {1, 0, 1}, {3, 2, 1}}
			&& marks.visited(5);
	}

	static_assert(roundtrip());
}

TEST_CASE("BFS cursor destruction, sharing and pending seeds constant-evaluate", "[graph][constexpr]") {
	CHECK(bfs_cursor_checks::roundtrip());
}

namespace long_path_checks {
	template<typename Index>
	constexpr bool queries(Index const &index) {
		if (index.size() != 6 || index.order().size() != 6) return false;
		auto const post = index.postorder();
		std::vector<atl::uint32> reused{99};
		index.postorder(reused);
		if (post != reused) return false;
		for (atl::uint32 v = 0; v < index.size(); ++v) {
			if (index.root(v) != 0 || index.order()[index.slot(v)] != v || index.exit_slot(v) <= index.slot(v)) return false;
			if (index.ancestor(v, 0) != v || index.ancestor(v, index.depth(v)) != 0
				|| index.ancestor(v, index.depth(v) + 1) != atl::graph::none || index.ancestor(v, atl::graph::none) != atl::graph::none) return false;
			auto const child = index.long_child(v);
			if (child != atl::graph::none && (index.height(child) + 1 != index.height(v) || index.slot(child) != index.slot(v) + 1 || index.parent(child) != v || index.top(child) != index.top(v))) return false;
		}
		return index.height(0) == 4 && index.ancestor(5, 2) == 1 && post.back() == 0;
	}

	template<typename Index>
	constexpr bool builders() {
		std::array<int, 6> const parents{-1, 0, 0, 1, 1, 3};
		std::vector<std::vector<atl::uint32>> const rows{{1, 2}, {0, 3, 4}, {0}, {1, 5}, {1}, {3}};
		Index from_parents(parents), rooted(rows, 0), rootless(rows);
		if (!queries(from_parents) || !queries(rooted) || !queries(rootless)) return false;
		Index copy(from_parents);
		rooted = copy;
		Index moved(std::move(copy));
		rootless = std::move(moved);
		if (copy.size() != 0 || moved.size() != 0 || !copy.order().empty() || !moved.postorder().empty()) return false;
		return queries(rooted) && queries(rootless);
	}

	constexpr bool lifting_ancestors() {
		std::vector<std::vector<atl::uint32>> const rows{{1}, {0, 2}, {1}};
		atl::experimental::lca_by_binary_lifting const index(rows, 0);
		return index.ancestor(2, 0) == 2 && index.ancestor(2, 1) == 1 && index.ancestor(2, 2) == 0
			&& index.ancestor(2, 3) == atl::graph::none && index.ancestor(2, atl::graph::none) == atl::graph::none;
	}

	static_assert(lifting_ancestors());
	static_assert(builders<atl::graph::long_path_decomposition>());
	static_assert(builders<atl::experimental::long_path_decomposition_by_leaf_jumps>());
	static_assert(builders<atl::experimental::long_path_decomposition_by_macro_micro>());
}

TEST_CASE("long path engines and both builders support constant evaluation", "[graph][constexpr]") {
	REQUIRE(long_path_checks::builders<atl::graph::long_path_decomposition>());
	REQUIRE(long_path_checks::builders<atl::experimental::long_path_decomposition_by_leaf_jumps>());
	REQUIRE(long_path_checks::builders<atl::experimental::long_path_decomposition_by_macro_micro>());
}

namespace depth_dp_checks {
	constexpr bool histogram() {
		using atl::graph::vertex_id;
		std::array<int, 7> const parents{-1, 0, 0, 1, 1, -1, 5};
		atl::graph::long_path_decomposition const tree(parents);
		std::array<int, 7> buffer{};
		std::array<int, 7> level_one{}, level_two{};
		int inits = 0, merges = 0, finishes = 0;
		bool has_inherited_values = true;
		tree.depth_dp(std::span<int>(buffer), [&](vertex_id v, vertex_id child, std::span<int> a) {
				++inits;
				has_inherited_values = has_inherited_values && child == tree.long_child(v);
				if (child != atl::graph::none) has_inherited_values = has_inherited_values && a[1] == 1;
				a[0] = 1; }, [&](vertex_id, vertex_id, std::span<int> a, std::span<int const> c) {
				++merges;
				for (std::size_t d = 0; d < c.size(); ++d) a[d + 1] += c[d]; }, [&](vertex_id v, std::span<int> a) {
				++finishes;
				level_one[v] = a.size() > 1 ? a[1] : 0;
				level_two[v] = a.size() > 2 ? a[2] : 0; });
		return has_inherited_values && inits == 7 && finishes == 7 && merges == 2
			&& level_one == std::array{2, 2, 0, 0, 0, 1, 0}
			&& level_two == std::array{2, 0, 0, 0, 0, 0, 0};
	}

	static_assert(histogram());
}

TEST_CASE("library depth DP supports constant evaluation", "[graph][constexpr][long_path_decomposition_depth_dp]") {
	REQUIRE(depth_dp_checks::histogram());
}

namespace arborescence_constexpr_checks {
	constexpr bool check() {
		using namespace atl::graph;
		std::array const edges{arc<int>{2, 1, 0}, arc<int>{1, 2, 0}, arc<int>{3, 1, 1}, arc<int>{2, 3, 0}, arc<int>{0, 2, 8}};
		auto const result = minimum_arborescence<int>(4, edges, 0);
		if (!result.is_feasible || result.total != 8 || result.parent_edge != std::vector<vertex_id>{none, 0, 4, 3}) return false;
		std::vector<vertex_id> out;
		auto const info = minimum_arborescence(4, edges, 0, out);
		if (!info.is_feasible || out != result.parent_edge) return false;
		auto const leftist = atl::experimental::minimum_arborescence_by_leftist_heap<int>(4, edges, 0);
		auto const edmonds = atl::experimental::minimum_arborescence_by_chu_liu_edmonds<int>(4, edges, 0);
		if (!leftist.is_feasible || leftist.total != 8 || !edmonds.is_feasible || edmonds.total != 8) return false;
		std::array<arc<int>, 0> const empty{};
		auto const absent = minimum_arborescence<int>(2, empty, 0, out);
		return !absent.is_feasible && absent.total == 0 && out.empty()
			&& minimum_arborescence(1, empty, 0).parent_edge == std::vector<vertex_id>{none};
	}

	static_assert(check());
}

TEST_CASE("minimum arborescence supports constant evaluation", "[graph][constexpr][minimum_arborescence]") {
	REQUIRE(arborescence_constexpr_checks::check());
}

namespace euler_checks {
	constexpr bool trails() {
		using namespace atl::graph;
		std::array<arc<>, 4> const edges{{{2, 1}, {1, 2}, {2, 2}, {2, 0}}};
		auto const directed = atl::graph::euler_trail(4, edges);
		auto const undirected = atl::graph::euler_trail_undirected(4, edges);
		std::vector<vertex_id> ids;
		auto const info = atl::graph::euler_trail(4, edges, ids);

		struct indexed {
			vertex_id to{};
			vertex_id id{};
		};

		std::array<std::vector<indexed>, 3> rows{{{{1, 0}}, {{0, 0}, {2, 1}}, {{1, 1}}}};
		auto const adjacency = atl::graph::euler_trail_undirected(rows);
		auto const direct_rows = std::array<std::vector<indexed>, 2>{{{{1, 0}}, {}}};
		auto const adjacent_directed = atl::graph::euler_trail(direct_rows, ids);
		auto const owned_directed = atl::graph::euler_trail(direct_rows);
		auto const vector_directed = atl::experimental::euler_trail_by_vector_rows(direct_rows);
		auto const vector_undirected = atl::experimental::euler_trail_undirected_by_vector_rows(rows);
		auto const adjacent_undirected = atl::graph::euler_trail_undirected(rows, ids);
		std::array<arc<>, 2> const disconnected{{{0, 0}, {1, 1}}};
		auto const failure = atl::graph::euler_trail(2, disconnected);
		auto const empty = atl::graph::euler_trail_undirected(0, std::array<arc<>, 0>{});
		auto const variant = atl::experimental::euler_trail_by_vector_rows(4, edges);
		auto const other = atl::experimental::euler_trail_undirected_by_vector_rows(4, edges);
		return directed.is_feasible && directed.start == 2 && directed.edge_ids.size() == 4
			&& undirected.is_feasible && undirected.start == 0 && info.is_feasible
			&& adjacency.is_feasible && adjacency.start == 0 && adjacency.edge_ids == std::vector<vertex_id>{0, 1}
			&& adjacent_directed.is_feasible && adjacent_undirected.is_feasible && ids.size() == 2
			&& owned_directed.is_feasible && vector_directed.is_feasible && vector_undirected.is_feasible
			&& !failure.is_feasible && failure.start == none && failure.edge_ids.empty()
			&& empty.is_feasible && empty.start == none && empty.edge_ids.empty()
			&& variant.edge_ids == directed.edge_ids && other.edge_ids == undirected.edge_ids;
	}

	static_assert(trails());
}

TEST_CASE("Euler trails constant-evaluate", "[graph][constexpr]") {
	REQUIRE(euler_checks::trails());
}
