#include <atl/graph/lca.hpp>
#include <algorithm>
#include <array>
#include <limits>
#include <span>
#include <vector>
#include "../graph_fuzz_support.hpp"

namespace {
	namespace g = atl::graph;
	namespace f = atl_test::fuzz;
	namespace gf = atl_test::graph_fuzz;
	using gf::V;

	void check_index(g::lca const &index, gf::tree_model const &model) {
		auto const n = model.parent.size();
		REQUIRE(index.size() == n);
		REQUIRE(index.order().size() == n);
		auto const ends = index.chain_ends();
		std::vector<V> reused;
		index.chain_ends(reused);
		REQUIRE(ends.size() == n);
		REQUIRE(reused == ends);
		for (V u = 0; u < n; ++u) {
			CAPTURE(u);
			REQUIRE(index.parent(u) == model.parent[u]);
			REQUIRE(index.depth(u) == model.depth[u]);
			REQUIRE(index.root(u) == model.root[u]);
			REQUIRE(index.entry_time(u) < n);
			REQUIRE(index.exit_time(u) <= n);
			REQUIRE(index.entry_time(u) < index.exit_time(u));
			REQUIRE(index.order()[index.entry_time(u)] == u);
			// Heavy chains: contiguous, depth-ordered, the top is a root or a light child,
			// the next preorder vertex of a non-leaf is its heavy (a largest) child.
			V const chain_top = index.head(u), chain_stop = ends[u], first = index.entry_time(chain_top);
			CAPTURE(chain_top, chain_stop);
			REQUIRE(index.head(chain_top) == chain_top);
			REQUIRE(ends[chain_top] == chain_stop);
			REQUIRE((index.parent(chain_top) == g::none || index.head(index.parent(chain_top)) != chain_top));
			REQUIRE(first <= index.entry_time(u));
			REQUIRE(index.entry_time(u) < chain_stop);
			REQUIRE(chain_stop <= index.exit_time(chain_top));
			REQUIRE(index.entry_time(u) - first == model.depth[u] - model.depth[chain_top]);
			REQUIRE(index.ancestor(u, model.depth[u] - model.depth[chain_top]) == chain_top);
			V const bottom = index.order()[chain_stop - 1];
			REQUIRE(index.exit_time(bottom) == index.entry_time(bottom) + 1);
			REQUIRE(index.head(bottom) == chain_top);
			if (index.exit_time(u) > index.entry_time(u) + 1) {
				V const heavy = index.order()[index.entry_time(u) + 1];
				REQUIRE(index.parent(heavy) == u);
				REQUIRE(index.head(heavy) == chain_top);
				for (V w = 0; w < n; ++w)
					if (w != heavy && index.parent(w) == u) {
						REQUIRE(index.head(w) == w);
						REQUIRE(index.exit_time(w) - index.entry_time(w) <= index.exit_time(heavy) - index.entry_time(heavy));
					}
			}
			for (V k = 0; k <= model.depth[u] + 1; ++k) REQUIRE(index.ancestor(u, k) == model.ancestor(u, k));
			REQUIRE(index.ancestor(u, g::none) == g::none);
			for (V v = 0; v < n; ++v) {
				CAPTURE(v);
				auto const top = model.common(u, v);
				auto const expected = model.path(u, v);
				bool const above = top == u;
				REQUIRE(index(u, v) == top);
				REQUIRE(index.is_ancestor(u, v) == above);
				REQUIRE((index.entry_time(u) <= index.entry_time(v) && index.entry_time(v) < index.exit_time(u)) == above);
				REQUIRE(index.distance(u, v) == (expected.empty() ? g::none : V(expected.size() - 1)));
				for (V k = 0; k <= expected.size(); ++k)
					REQUIRE(index.path_vertex(u, v, k) == (k < expected.size() ? expected[k] : g::none));
				REQUIRE(index.path_vertex(u, v, g::none) == g::none);
				if (top == g::none) continue; // path() requires connected endpoints.
				for (bool include_top : {false, true}) {
					std::vector<V> actual;
					auto visitor = f::reentrant_callback(
						[&] { return std::array{index(u, v), index.depth(u), index.entry_time(v)}; },
						[&](V lo, V hi, bool reverse) {
							REQUIRE(lo < hi);
							REQUIRE(hi <= n);
							if (reverse)
								for (V i = hi; i-- > lo;) actual.push_back(index.order()[i]);
							else
								for (V i = lo; i < hi; ++i) actual.push_back(index.order()[i]);
						});
					index.path(u, v, std::ref(visitor), include_top);
					auto wanted = expected;
					if (!include_top) std::erase(wanted, top);
					REQUIRE(actual == wanted);
				}
			}
		}
	}
}

TEST_CASE("lca fuzz: BFS forests, every query and all construction forms", "[graph][fuzz][lca]") {
	g::lca reused(std::vector<V>{g::none});
	f::sequence([&](auto &random, auto step) {
		auto rows = gf::shaped_tree(random, step, 9);
		if (step % 4 == 0) rows = gf::tree_forest(std::move(rows), random);
		V const chosen = V(random() % rows.size());
		gf::tree_model const rooted(rows, chosen), rootless(rows);
		auto const &model = step % 3 == 0 ? rootless : rooted;
		g::lca index = [&] {
			if (step % 3 == 0) return g::lca(rows);
			if (step % 3 == 1) return g::lca(std::span<gf::Rows::value_type const>(rows), chosen);
			// Signed -1 and self roots are both documented parent representations.
			std::vector<int> parents(model.parent.size());
			for (V v = 0; v < parents.size(); ++v) parents[v] = model.parent[v] == g::none ? (step % 2 ? -1 : int(v)) : int(model.parent[v]);
			return g::lca(parents | std::views::transform([](int v) { return v; }));
		}();
		check_index(index, model);
		// The other builder chains the same forest independently.
		if (step % 3 != 2)
			check_index(g::lca(model.parent), model);
		else
			check_index(g::lca(rows, model.root[chosen]), model);
		auto const same_chains = [&](g::lca const &other) {
			REQUIRE(other.order() == index.order());
			REQUIRE(other.chain_ends() == index.chain_ends());
			for (V v = 0; v < rows.size(); ++v) {
				REQUIRE(other.head(v) == index.head(v));
			}
		};
		g::lca const copied(index);
		same_chains(copied);
		reused = index;
		same_chains(reused);
		for (V v = 0; v < rows.size(); ++v) REQUIRE(reused.ancestor(v, model.depth[v]) == model.root[v]);
		auto moved = std::move(index);
		auto const same_as_copy = [&](g::lca const &other) {
			REQUIRE(other.order() == copied.order());
			REQUIRE(other.chain_ends() == copied.chain_ends());
			for (V v = 0; v < rows.size(); ++v) {
				REQUIRE(other.head(v) == copied.head(v));
			}
		};
		same_as_copy(moved);
		REQUIRE(index.size() == 0);
		REQUIRE(index.order().empty());
		REQUIRE(index.chain_ends().empty());
		std::vector<V> empty_ends(rows.size(), g::none);
		index.chain_ends(empty_ends);
		REQUIRE(empty_ends.empty());
		g::lca assigned(std::vector<V>{g::none});
		assigned = std::move(moved);
		same_as_copy(assigned);
		index = std::move(assigned);
		same_as_copy(index);
		REQUIRE(moved.size() == 0);
		REQUIRE(moved.order().empty());
		REQUIRE(moved.chain_ends().empty());
		std::vector<std::pair<V, V>> queries;
		std::vector<V> want_rooted, want_rootless;
		for (V u = 0; u < rows.size(); ++u)
			for (V v = 0; v < rows.size(); ++v) {
				queries.emplace_back(u, v);
				want_rooted.push_back(rooted.root[u] == chosen && rooted.root[v] == chosen ? rooted.common(u, v) : g::none);
				want_rootless.push_back(rootless.common(u, v));
			}
		REQUIRE(g::offline_lca(rows, chosen, queries) == want_rooted);
		REQUIRE(g::offline_lca(rows, std::span<std::pair<V, V> const>(queries)) == want_rootless);
		auto view = queries | std::views::transform([](auto q) { return q; });
		REQUIRE(g::offline_lca(rows, chosen, view) == want_rooted);
		REQUIRE(g::offline_lca(rows, view) == want_rootless);
	},
				1000);
}

TEST_CASE("lca fuzz: long paths in both rootings and shrinking assignment", "[graph][fuzz][lca]") {
	gf::Rows rows(513);
	for (V v = 1; v < rows.size(); ++v) {
		rows[v - 1].push_back(v);
		rows[v].push_back(v - 1);
	}
	g::lca reused(rows);
	for (V root : {0u, 512u}) {
		g::lca const index(rows, root);
		gf::tree_model const model(rows, root);
		for (V u = 0; u < rows.size(); ++u) {
			REQUIRE(index.ancestor(u, model.depth[u]) == root);
			REQUIRE(index.ancestor(u, model.depth[u] + 1) == g::none);
			for (V v : {0u, 255u, 256u, 511u, 512u}) {
				REQUIRE(index(u, v) == model.common(u, v));
				REQUIRE(index.distance(u, v) == model.path(u, v).size() - 1);
			}
		}
		reused = index;
	}
	gf::Rows const small{{1}, {0}, {}};
	reused = g::lca(small, 1);
	check_index(reused, gf::tree_model(small, 1));
	reused = g::lca(std::vector<V>{g::none});
	check_index(reused, gf::tree_model(gf::Rows(1)));
}

TEST_CASE("lca fuzz: allocation failures preserve reusable indexes and allow retries", "[graph][fuzz][lca][allocation]") {
	gf::Rows const rows{{1, 2}, {0, 3}, {0}, {1}, {5}, {4}, {}};
	gf::tree_model const rooted(rows, 3), rootless(rows);
	gf::allocation_retry([&] { return g::lca(rows, 3); }, [&](auto const &out) { check_index(out, rooted); });
	gf::allocation_retry([&] { return g::lca(rows); }, [&](auto const &out) { check_index(out, rootless); });
	gf::allocation_retry([&] { return g::lca(rooted.parent); }, [&](auto const &out) { check_index(out, rooted); });
	g::lca const source(rows, 3);
	gf::allocation_retry([&] { return g::lca(source); }, [&](auto const &out) { check_index(out, rooted); });
	REQUIRE(f::allocation_sweep(
				[&] { return g::lca(std::vector<V>{g::none}); },
				[&](auto &out) { out = source; },
				[&](auto &out, bool failed) {
					if (failed)
						check_index(out, gf::tree_model(gf::Rows(1)));
					else
						check_index(out, rooted);
					out = source;
					check_index(out, rooted);
				})
			> 0);
	std::vector<std::pair<V, V>> const queries{{3, 2}, {5, 4}, {6, 6}, {0, 5}, {3, 3}};
	gf::allocation_retry([&] { return g::offline_lca(rows, 3, queries); }, [](auto const &out) { REQUIRE(out == std::vector<V>{3, g::none, g::none, g::none, 3}); });
	gf::allocation_retry([&] { return g::offline_lca(rows, queries); }, [](auto const &out) { REQUIRE(out == std::vector<V>{0, 4, 6, g::none, 3}); });
}

TEST_CASE("lca fuzz: empty offline batches at cheap 32-bit vertex-count limits", "[graph][fuzz][lca][limits]") {
	struct empty_observed_forest {
		std::size_t count;

		std::size_t vertex_count() const { return count; }

		std::span<V const> out_edges(V) const {
			FAIL("empty batch must not read adjacency");
			return {};
		}
	};

	std::array<std::pair<V, V>, 0> const queries{};
	for (std::size_t count : {std::size_t(0), std::size_t(1), std::size_t(g::none) - 1}) {
		empty_observed_forest const rows{count}; // n + 1 fits even a 32-bit size_t.
		REQUIRE(g::offline_lca(rows, queries).empty());
		if (count != 0) REQUIRE(g::offline_lca(rows, V(count - 1), queries).empty());
	}
}
