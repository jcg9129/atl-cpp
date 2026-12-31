#include <atl/experimental/graph/long_path_decomposition_variants.hpp>
#include <atl/graph/long_path_decomposition.hpp>
#include <array>
#include <catch2/catch.hpp>
#include <cstddef>
#include <type_traits>
#include <utility>
#include <vector>
#include "../expect_abort.hpp"

namespace {
	using V = atl::graph::vertex_id;
	namespace g = atl::graph;
	using Index = g::long_path_decomposition;
	using Rows = std::vector<std::vector<V>>;

	static_assert(std::is_nothrow_move_constructible_v<Index> && std::is_nothrow_move_assignable_v<Index>);
	static_assert(!std::is_default_constructible_v<Index>);
	static_assert(!std::is_convertible_v<std::vector<int>, Index>);
	static_assert(!std::is_convertible_v<Rows, Index>);
}

TEST_CASE("long paths: singleton, paths in both rootings and star", "[graph][long_path_decomposition]") {
	Index const singleton(std::array{g::none});
	REQUIRE(singleton.size() == 1);
	REQUIRE(singleton.height(0) == 1);
	REQUIRE(singleton.long_child(0) == g::none);
	REQUIRE(singleton.parent(0) == g::none);
	REQUIRE(singleton.top(0) == 0);
	REQUIRE(singleton.slot(0) == 0);
	REQUIRE(singleton.exit_slot(0) == 1);
	REQUIRE(singleton.ancestor(0, 0) == 0);
	REQUIRE(singleton.ancestor(0, 1) == g::none);
	REQUIRE(singleton.postorder() == std::vector<V>{0});
	Rows path(33);
	for (V v = 1; v < path.size(); ++v) {
		path[v - 1].push_back(v);
		path[v].push_back(v - 1);
	}
	for (V root : {0u, 32u}) {
		Index const index(path, root);
		for (V v = 0; v < path.size(); ++v) {
			V const distance = root == 0 ? v : 32 - v;
			REQUIRE(index.depth(v) == distance);
			REQUIRE(index.height(v) == 33 - distance);
			REQUIRE(index.top(v) == root);
			REQUIRE(index.slot(v) == distance);
			REQUIRE(index.exit_slot(v) == 33);
			for (V k = 0; k <= distance; ++k) REQUIRE(index.ancestor(v, k) == (root == 0 ? v - k : v + k));
			REQUIRE(index.ancestor(v, distance + 1) == g::none);
		}
	}
	Index const star(Rows{{1, 2, 3, 4}, {0}, {0}, {0}, {0}});
	REQUIRE(star.height(0) == 2);
	REQUIRE(star.slot(star.long_child(0)) == 1);
	REQUIRE(star.postorder().front() == star.long_child(0));
	for (V v = 1; v < star.size(); ++v) {
		REQUIRE(star.height(v) == 1);
		REQUIRE(star.ancestor(v, 1) == 0);
	}
}

TEST_CASE("long paths: binary, broom, forests and signed parent roots", "[graph][long_path_decomposition]") {
	Index const binary(std::array{-1, 0, 0, 1, 1, 2, 2});
	REQUIRE(binary.height(0) == 3);
	REQUIRE(binary.height(1) == 2);
	REQUIRE(binary.ancestor(6, 2) == 0);
	Index const broom(std::array{-1, 0, 1, 2, 3, 3, 3, 3});
	REQUIRE(broom.height(0) == 5);
	REQUIRE(broom.height(3) == 2);
	REQUIRE(broom.ancestor(7, 4) == 0);
	Rows const forest{{2}, {3}, {0}, {1}, {}};
	Index const rootless(forest), rooted(forest, 3);
	REQUIRE(rootless.root(2) == 0);
	REQUIRE(rootless.root(3) == 1);
	REQUIRE(rooted.root(2) == 0);
	REQUIRE(rooted.root(1) == 3);
	REQUIRE(rooted.root(4) == 4);
	Index const parents(std::array{-1, 3, 0, 3, 4});
	for (V v = 0; v < forest.size(); ++v) {
		REQUIRE(parents.parent(v) == rooted.parent(v));
		REQUIRE(parents.root(v) == rooted.root(v));
	}
}

TEST_CASE("long paths: asserted parent and query contracts", "[graph][long_path_decomposition]") {
	REQUIRE(atl_test::aborts([] { Index index(std::vector<int>{}); }));
	REQUIRE(atl_test::aborts([] { Index index(std::array{-1, 2}); }));
	REQUIRE(atl_test::aborts([] { Index index(std::array{-2}); }));
	REQUIRE(atl_test::aborts([] { Index index(std::array{1, 0}); }));
	REQUIRE(atl_test::aborts([] { Index index(std::array{-1, 2, 1}); }));
	REQUIRE(atl_test::aborts([] { Index index(Rows(1), g::none); }));
	REQUIRE(atl_test::aborts([] { Index index(Rows(1), 1); }));
	REQUIRE(atl_test::aborts([] { Index const index(std::array{-1}); (void)index.ancestor(1, 0); }));
}

TEST_CASE("long paths: vertex count assertion precedes allocation", "[graph][long_path_decomposition]") {
	struct count_only_forest {
		std::size_t count;

		std::size_t vertex_count() const { return count; }

		std::array<V, 0> out_edges(V) const { return {}; }
	};

	REQUIRE(atl_test::aborts([] { Index index(count_only_forest{0}); }));
	REQUIRE(atl_test::aborts([] { Index index(count_only_forest{std::size_t(1) << 31}); }));
}
