#include <atl/experimental/graph/lca_variants.hpp>
#include <atl/experimental/graph/long_path_decomposition_variants.hpp>
#include <atl/graph/long_path_decomposition.hpp>
#include <algorithm>
#include <cstddef>
#include <ranges>
#include <utility>
#include <vector>
#include "../graph_fuzz_support.hpp"

namespace {
	namespace g = atl::graph;
	namespace ex = atl::experimental;
	namespace f = atl_test::fuzz;
	namespace gf = atl_test::graph_fuzz;
	using gf::V;

	template<typename Index>
	void check_index(Index const &index, gf::tree_model const &model) {
		auto const n = model.parent.size();
		REQUIRE(index.size() == n);
		REQUIRE(index.order().size() == n);
		auto const post = index.postorder();
		std::vector<V> reused(n + 3, g::none), post_slot(n);
		index.postorder(reused);
		REQUIRE(reused == post);
		REQUIRE(post.size() == n);
		for (V i = 0; i < n; ++i) {
			REQUIRE(post[i] < n);
			post_slot[post[i]] = i;
		}
		for (V v = 0; v < n; ++v) {
			CAPTURE(v);
			REQUIRE(index.parent(v) == model.parent[v]);
			REQUIRE(index.depth(v) == model.depth[v]);
			REQUIRE(index.root(v) == model.root[v]);
			REQUIRE(index.slot(v) < n);
			REQUIRE(index.exit_slot(v) <= n);
			REQUIRE(index.slot(v) < index.exit_slot(v));
			REQUIRE(index.order()[index.slot(v)] == v);
			REQUIRE(post[post_slot[v]] == v);
			V height = 1, children = 0, subtree_vertices = 0, first_post = post_slot[v];
			for (V u = 0; u < n; ++u) {
				bool const is_below = model.depth[u] >= model.depth[v]
								   && model.ancestor(u, model.depth[u] - model.depth[v]) == v;
				REQUIRE((index.slot(v) <= index.slot(u) && index.slot(u) < index.exit_slot(v)) == is_below);
				if (is_below) {
					height = (std::max)(height, model.depth[u] - model.depth[v] + 1);
					++subtree_vertices;
					first_post = (std::min)(first_post, post_slot[u]);
				}
				if (model.parent[u] == v) {
					++children;
					REQUIRE(post_slot[u] < post_slot[v]);
				}
			}
			REQUIRE(first_post + subtree_vertices == post_slot[v] + 1);
			REQUIRE(index.height(v) == height);
			V const child = index.long_child(v);
			REQUIRE((child == g::none) == (children == 0));
			if (child != g::none) {
				REQUIRE(model.parent[child] == v);
				REQUIRE(index.height(child) + 1 == height);
				REQUIRE(index.slot(child) == index.slot(v) + 1);
				REQUIRE(index.top(child) == index.top(v));
				// The entire long subtree finishes before any short subtree starts.
				for (V u = 0; u < n; ++u)
					if (model.parent[u] == v && u != child) {
						V first = post_slot[u];
						for (V w = 0; w < n; ++w)
							if (model.depth[w] >= model.depth[u] && model.ancestor(w, model.depth[w] - model.depth[u]) == u)
								first = (std::min)(first, post_slot[w]);
						REQUIRE(post_slot[child] < first);
					}
			}
			V head = v;
			while (model.parent[head] != g::none && index.long_child(model.parent[head]) == head) head = model.parent[head];
			REQUIRE(index.top(v) == head);
			V u = v;
			for (V distance = 0; distance < height; ++distance) {
				REQUIRE(index.order()[index.slot(v) + distance] == u);
				REQUIRE(model.depth[u] == model.depth[v] + distance);
				u = index.long_child(u);
			}
			REQUIRE(u == g::none);
			for (V k = 0; k <= model.depth[v] + 1; ++k) REQUIRE(index.ancestor(v, k) == model.ancestor(v, k));
			REQUIRE(index.ancestor(v, g::none) == g::none);
		}
	}

	template<typename Index>
	void exercise(gf::Rows const &rows, V chosen) {
		gf::tree_model const rooted(rows, chosen), rootless(rows);
		check_index(Index(rows, chosen), rooted);
		check_index(Index(rows), rootless);
		std::vector<int> parents(rows.size());
		for (V v = 0; v < rows.size(); ++v) parents[v] = rooted.parent[v] == g::none ? (v % 2 ? -1 : int(v)) : int(rooted.parent[v]);
		Index index(parents | std::views::transform([](int v) { return v; }));
		check_index(index, rooted);
		Index copy(index);
		check_index(copy, rooted);
		Index reused(std::vector<V>{g::none});
		reused = index;
		check_index(reused, rooted);
		Index moved(std::move(index));
		check_index(moved, rooted);
		REQUIRE(index.size() == 0);
		REQUIRE(index.order().empty());
		REQUIRE(index.postorder().empty());
		index = std::move(moved);
		check_index(index, rooted);
		REQUIRE(moved.size() == 0);
		REQUIRE(moved.order().empty());
		// Force a self-assignment through an alias without compiler diagnostics.
		auto *alias = &index;
		index = *alias;
		index = std::move(*alias);
		check_index(index, rooted);
		reused = Index(std::vector<V>{g::none});
		check_index(reused, gf::tree_model(gf::Rows(1)));
	}

	template<typename Index>
	void failures() {
		gf::Rows const rows{{1, 2}, {0, 3}, {0}, {1}, {5}, {4}, {}};
		gf::tree_model const rooted(rows, 3), rootless(rows);
		gf::allocation_retry([&] { return Index(rows, 3); }, [&](auto const &out) { check_index(out, rooted); });
		gf::allocation_retry([&] { return Index(rows); }, [&](auto const &out) { check_index(out, rootless); });
		gf::allocation_retry([&] { return Index(rooted.parent); }, [&](auto const &out) { check_index(out, rooted); });
		Index const source(rows, 3);
		gf::allocation_retry([&] { return Index(source); }, [&](auto const &out) { check_index(out, rooted); });
		REQUIRE(f::allocation_sweep(
					[&] { return Index(std::vector<V>{g::none}); },
					[&](auto &out) { out = source; },
					[&](auto &out, bool failed) {
						check_index(out, failed ? gf::tree_model(gf::Rows(1)) : rooted);
						out = source;
						check_index(out, rooted);
					})
				> 0);
		gf::allocation_retry([&] { return source.postorder(); }, [&](auto const &out) { REQUIRE(out == source.postorder()); });
		// Already reserved output and all moves must be allocation-free.
		std::vector<V> post;
		post.reserve(source.size());
		Index moving(source), target(std::vector<V>{g::none});
		REQUIRE_FALSE(audit_allocations::fails_after(0, [&] {
			source.postorder(post);
			Index moved(std::move(moving));
			target = std::move(moved);
		}));
		check_index(target, rooted);
		REQUIRE(moving.size() == 0);
		REQUIRE(post == source.postorder());
	}
}

TEST_CASE("long paths fuzz: every layout query, constructor and engine", "[graph][fuzz][long_path_decomposition]") {
	f::sequence([](auto &random, auto step) {
		auto rows = gf::shaped_tree(random, step, 15);
		if (step % 4 == 0) rows = gf::tree_forest(std::move(rows), random);
		V const chosen = V(random() % rows.size());
		exercise<g::long_path_decomposition>(rows, chosen);
		exercise<ex::long_path_decomposition_by_leaf_jumps>(rows, chosen);
		exercise<ex::long_path_decomposition_by_macro_micro>(rows, chosen);
	},
				300);
}

TEST_CASE("long paths fuzz: allocation failures and strong copy assignment", "[graph][fuzz][long_path_decomposition][allocation]") {
	failures<g::long_path_decomposition>();
	failures<ex::long_path_decomposition_by_leaf_jumps>();
	failures<ex::long_path_decomposition_by_macro_micro>();
}

TEST_CASE("long paths fuzz: jump and ladder boundaries on larger adversarial trees", "[graph][fuzz][long_path_decomposition]") {
	f::sequence([](auto &random, auto step) {
		V const n = 65 + V(random() % 450);
		gf::Rows rows(n);
		V chain_start = 0, chain_length = 1, remaining = 0;
		for (V v = 1; v < n; ++v) {
			V p = V(random() % v);
			switch (step % 7) {
			case 0:
				p = v - 1;
				break;
			case 1:
				p = 0;
				break;
			case 2:
				p = (v - 1) / 2;
				break;
			case 3:
				p = v < n / 2 ? v - 1 : n / 2 - 1;
				break;
			case 4:
				p = v % 3 == 0 ? v - 1 : v - v % 3;
				break;
			case 5:
				if (remaining == 0) {
					chain_start = 0;
					remaining = chain_length++;
				}
				p = chain_start;
				chain_start = v;
				--remaining;
				break;
			default:
				break;
			}
			rows[p].push_back(v);
			rows[v].push_back(p);
		}
		V const chosen = step % 2 ? n - 1 : 0;
		gf::tree_model const model(rows, chosen);
		g::long_path_decomposition const full(rows, chosen);
		ex::long_path_decomposition_by_leaf_jumps const leaves(rows, chosen);
		ex::long_path_decomposition_by_macro_micro const linear(rows, chosen);
		ex::lca_by_binary_lifting const lifting(rows, chosen);
		ex::detail::long_path_macro_micro storage;
		storage.build(full);
		REQUIRE(storage.jumps.vertices.size() <= 4 * rows.size());
		REQUIRE(storage.ladders.vertices.size() <= 2 * rows.size());
		for (V v = 0; v < n; ++v)
			for (V k = 0; k <= model.depth[v] + 1; ++k) {
				V const expected = model.ancestor(v, k);
				REQUIRE(full.ancestor(v, k) == expected);
				REQUIRE(leaves.ancestor(v, k) == expected);
				REQUIRE(linear.ancestor(v, k) == expected);
				REQUIRE(lifting.ancestor(v, k) == expected);
			}
	},
				70);
}

TEST_CASE("long paths fuzz: deep heap traversal and high micro mask bits", "[graph][fuzz][long_path_decomposition]") {
	constexpr V n = 65537;
	gf::Rows rows(n);
	for (V v = 1; v < n; ++v) {
		rows[v - 1].push_back(v);
		rows[v].push_back(v - 1);
	}
	for (V root : {0u, n - 1}) {
		g::long_path_decomposition const full(rows, root);
		ex::long_path_decomposition_by_leaf_jumps const leaves(rows, root);
		ex::long_path_decomposition_by_macro_micro const linear(rows, root);
		for (V v = 0; v < n; ++v) {
			V const depth = root == 0 ? v : n - 1 - v;
			for (V k : {0u, 1u, 2u, 15u, 16u, 17u, depth / 2, depth, depth + 1, g::none}) {
				V const expected = k > depth ? g::none : root == 0 ? v - k
																   : v + k;
				REQUIRE(full.ancestor(v, k) == expected);
				REQUIRE(leaves.ancestor(v, k) == expected);
				REQUIRE(linear.ancestor(v, k) == expected);
			}
		}
	}
	// 2^17 vertices give 17-bit micro masks; a 17-vertex star sets bit 16 at its last child.
	std::vector<V> star(std::size_t(1) << 17, g::none);
	for (V v = 1; v <= 16; ++v) star[v] = 0;
	g::long_path_decomposition const full(star);
	ex::long_path_decomposition_by_leaf_jumps const leaves(star);
	ex::long_path_decomposition_by_macro_micro const linear(star);
	for (V v = 0; v <= 17; ++v)
		for (V k = 0; k <= 2; ++k) {
			V const expected = k == 0 ? v : k == 1 && v >= 1 && v <= 16 ? 0
																		: g::none;
			REQUIRE(full.ancestor(v, k) == expected);
			REQUIRE(leaves.ancestor(v, k) == expected);
			REQUIRE(linear.ancestor(v, k) == expected);
		}
}
