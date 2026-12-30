#include <atl/graph/virtual_tree.hpp>
#include <array>
#include <span>
#include <vector>
#include "../graph_fuzz_support.hpp"

namespace {
	namespace g = atl::graph;
	namespace f = atl_test::fuzz;
	namespace gf = atl_test::graph_fuzz;
	using gf::V;

	/** @brief Keep the input set and all pairwise parent-walk LCAs, then find nearest kept parents. */
	g::virtual_tree reference_tree(gf::tree_model const &model, g::lca const &index, std::vector<V> const &keys) {
		std::vector<bool> kept(model.parent.size());
		for (auto u : keys) {
			kept[u] = true;
			for (auto v : keys) {
				auto const top = model.common(u, v);
				if (top != g::none) kept[top] = true;
			}
		}
		g::virtual_tree result;
		for (V v = 0; v < kept.size(); ++v)
			if (kept[v]) result.vertices.push_back(v);
		// Only sibling order comes from the library: heavy-child ties are unspecified.
		std::ranges::sort(result.vertices, {}, [&](V v) { return index.entry_time(v); });
		for (auto v : result.vertices) {
			auto p = model.parent[v];
			while (p != g::none && !kept[p]) p = model.parent[p];
			result.parent.push_back(p == g::none ? g::none : V(std::ranges::find(result.vertices, p) - result.vertices.begin()));
		}
		return result;
	}

	void check_tree(g::virtual_tree const &out, g::virtual_tree const &expected, gf::tree_model const &model) {
		REQUIRE(out.vertices == expected.vertices);
		REQUIRE(out.parent == expected.parent);
		for (V i = 0; i < out.vertices.size(); ++i) {
			auto const p = out.parent[i];
			if (p == g::none) continue;
			REQUIRE(p < i);
			auto const path = model.path(out.vertices[p], out.vertices[i]);
			REQUIRE(path.size() >= 2);
			REQUIRE(model.depth[out.vertices[i]] - model.depth[out.vertices[p]] == path.size() - 1);
			for (std::size_t j = 1; j + 1 < path.size(); ++j)
				REQUIRE(std::ranges::find(out.vertices, path[j]) == out.vertices.end());
		}
		// Each virtual subtree is contiguous, including forests with several local roots.
		for (V i = 0; i < out.vertices.size(); ++i) {
			bool ended = false;
			for (V j = i; j < out.vertices.size(); ++j) {
				V a = j;
				while (a != g::none && a != i) a = out.parent[a];
				if (a == i)
					REQUIRE_FALSE(ended);
				else
					ended = true;
			}
		}
	}
}

TEST_CASE("virtual tree fuzz: pairwise LCA closure, duplicate keys and reused output", "[graph][fuzz][virtual-tree]") {
	g::virtual_tree reused;
	f::sequence([&](auto &random, auto step) {
		auto rows = gf::shaped_tree(random, step);
		if (step % 4 == 0) rows = gf::tree_forest(std::move(rows), random);
		V const root = V(random() % rows.size());
		gf::tree_model const model(rows, root);
		g::lca const index(rows, root);
		std::vector<V> keys(std::size_t(random() % (2 * rows.size() + 1)));
		for (auto &v : keys) v = V(random() % rows.size());
		if (step % 5 == 0) { // Dense, descending and deliberately duplicated.
			keys.clear();
			for (V v = V(rows.size()); v-- > 0;) {
				keys.push_back(v);
				keys.push_back(v);
			}
		}
		auto const expected = reference_tree(model, index, keys);
		check_tree(g::virtual_tree_of(index, keys), expected, model);
		g::virtual_tree_of(index, std::span<V const>(keys), reused);
		check_tree(reused, expected, model);
		// An unsized, non-const input view also uses the heap workspace for small key sets.
		auto view = keys | std::views::filter([](V) { return true; });
		g::virtual_tree_of(index, view, reused);
		check_tree(reused, expected, model);
		auto observed = keys | std::views::transform([&](V v) {
							REQUIRE(index.depth(v) == model.depth[v]); // Read-only observation is allowed; nested builders are not.
							return v;
						});
		check_tree(g::virtual_tree_of(index, observed), expected, model);
		std::vector<V> const singleton{root, root};
		g::virtual_tree_of(index, singleton, reused);
		check_tree(reused, reference_tree(model, index, singleton), model);
		g::virtual_tree_of(index, std::array<V, 0>{}, reused);
		REQUIRE(reused.vertices.empty());
		REQUIRE(reused.parent.empty());
		if (step % 17 == 0) g::virtual_tree_clear();
	},
				1000);
	g::virtual_tree_clear();
}

TEST_CASE("virtual tree fuzz: bitmap words and dispatch thresholds", "[graph][fuzz][virtual-tree][limits]") {
	g::virtual_tree reused;
	for (std::size_t n : {4353u, 129u, 128u, 127u, 65u, 64u, 63u, 2u, 1u}) {
		gf::Rows rows(n);
		for (V v = 1; v < n; ++v) {
			V const p = (v - 1) / 2;
			rows[v].push_back(p);
			rows[p].push_back(v);
		}
		gf::tree_model const model(rows);
		g::lca const index(rows);
		// At n=4353: comparison through 34, bitmap at 35, depth-ranked frames at 69.
		for (std::size_t k : {0u, 1u, 31u, 32u, 33u, 34u, 35u, 68u, 69u}) {
			CAPTURE(n, k);
			std::vector<V> keys;
			for (std::size_t i = 0; i < k; ++i) keys.push_back(V((n - 1 - i % n)));
			auto const expected = reference_tree(model, index, keys);
			g::virtual_tree_of(index, keys, reused);
			check_tree(reused, expected, model);
			check_tree(g::virtual_tree_of(index, gf::InputOnly<V>{{keys}}), expected, model);
		}
	}
	g::virtual_tree_clear();
	g::virtual_tree_clear();
}

TEST_CASE("virtual tree fuzz: every allocating path recovers from bad_alloc", "[graph][fuzz][virtual-tree][allocation]") {
	for (std::size_t n : {65u, 4353u}) {
		gf::Rows rows(n);
		for (V v = 1; v < n; ++v) {
			rows[0].push_back(v);
			rows[v].push_back(0);
		}
		g::lca const index(rows);
		gf::tree_model const model(rows);
		for (std::size_t k : {2u, 33u, 35u, 69u}) {
			std::vector<V> keys;
			for (std::size_t i = 0; i < k; ++i) keys.push_back(V(n - 1 - i % n));
			auto const expected = reference_tree(model, index, keys);
			for (unsigned mode : {0u, 1u, 2u}) {
				REQUIRE(f::allocation_sweep(
							[&] {
								g::virtual_tree out = g::virtual_tree_of(index, std::array<V, 1>{0});
								g::virtual_tree_clear(); // Every sweep starts with cold TLS, even after a failed call.
								return out;
							},
							[&](auto &out) {
								if (mode == 0)
									out = g::virtual_tree_of(index, keys);
								else if (mode == 1)
									g::virtual_tree_of(index, keys, out);
								else
									g::virtual_tree_of(index, gf::InputOnly<V>{{keys}}, out);
							},
							[&](auto &out, bool failed) {
								if (!failed) check_tree(out, expected, model);
								// There is no rollback promise for scratch or output; retry without clearing either.
								g::virtual_tree_of(index, keys, out);
								check_tree(out, expected, model);
								g::virtual_tree_of(index, std::array<V, 0>{}, out);
								REQUIRE(out.vertices.empty());
								REQUIRE(out.parent.empty());
							})
						> 0);
			}
		}
	}
	g::virtual_tree_clear();
}

TEST_CASE("virtual tree fuzz: long paths in both rootings and both frame rankings", "[graph][fuzz][virtual-tree]") {
	gf::Rows rows(257);
	for (V v = 1; v < rows.size(); ++v) {
		rows[v - 1].push_back(v);
		rows[v].push_back(v - 1);
	}
	g::virtual_tree reused;
	std::vector<V> const keys{256, 64, 128, 0, 64};
	for (V root : {0u, 256u}) {
		g::lca const index(rows, root);
		gf::tree_model const model(rows, root);
		auto const expected = reference_tree(model, index, keys);
		g::virtual_tree_of(index, keys, reused); // Sized small input: entry-ranked stack path.
		check_tree(reused, expected, model);
		g::virtual_tree_of(index, gf::InputOnly<V>{{keys}}, reused); // Unsized input: bitmap and depth-ranked frames.
		check_tree(reused, expected, model);
	}
	g::virtual_tree_clear();
}
