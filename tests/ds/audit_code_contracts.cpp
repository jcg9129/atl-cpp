#include <atl/ds/binary_indexed_tree.hpp>
#include <atl/ds/detail/hashed_child_pool.hpp>
#include <atl/ds/detail/key_value_entry.hpp>
#include <atl/ds/difference_fenwick.hpp>
#include <atl/ds/euler_tour_tree.hpp>
#include <atl/ds/flat_hash_map.hpp>
#include <atl/ds/link_cut_tree.hpp>
#include <atl/ds/persistent_adapters.hpp>
#include <atl/ds/persistent_vector.hpp>
#include <atl/ds/radix_heap.hpp>
#include <atl/ds/segment_tree_beats.hpp>
#include <atl/ds/subtree_link_cut_tree.hpp>
#include <atl/ds/top_tree.hpp>
#include <array>
#include <catch2/catch.hpp>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <tuple>
#include <utility>
#include "../expect_abort.hpp"

namespace {
	/** @brief Detect the forbidden scalar Fenwick specialization. */
	template<typename T>
	concept zero_dimension_tree = requires { typename atl::binary_indexed_tree<T, 0>; };

	/** @brief Detect an extent factory call without any dimensions. */
	template<typename T>
	concept zero_dimension_factory = requires(T value) { atl::make_binary_indexed_tree(value); };

	static_assert(!zero_dimension_tree<int>);
	static_assert(!zero_dimension_factory<int>);
	static_assert(atl::detail::radix_key<int> && atl::detail::radix_key<double>);
	static_assert(!atl::detail::radix_key<bool>);
	static_assert(!atl::detail::radix_key<bool const>);
	static_assert(!atl::detail::radix_key<bool volatile>);
	static_assert(!atl::detail::radix_key<bool const volatile>);
	static_assert(!atl::detail::radix_key<int const>);
	static_assert(!atl::detail::radix_key<int volatile>);
	static_assert(!atl::detail::radix_key<double const>);
	static_assert(!atl::detail::is_parent_id(atl::uint128(0x1ffffffffULL), 1));
	static_assert(!atl::detail::is_parent_id(atl::int128(0x1ffffffffULL), 1));
	static_assert(atl::detail::is_parent_id(atl::int128(-1), 1));

	/** @brief Ordinary addressable child-pool fields. */
	struct full_width_node {
		atl::uint32 symbol{}; ///< The incoming symbol.
		atl::uint32 left{};	  ///< The left sibling link.
		atl::uint32 right{};  ///< The right sibling link.
	};

	/** @brief A truncated left link cannot hold the pool's nil sentinel. */
	struct bit_field_left {
		atl::uint32 symbol{};  ///< The incoming symbol.
		atl::uint32 left : 31; ///< An unsupported packed link.
		atl::uint32 right{};   ///< The right sibling link.
	};

	/** @brief Even a full-width bit-field lacks an addressable member reference. */
	struct bit_field_right {
		atl::uint32 symbol{};	///< The incoming symbol.
		atl::uint32 left{};		///< The left sibling link.
		atl::uint32 right : 32; ///< An unsupported packed link.
	};

	/** @brief The key must be addressable as well as both links. */
	struct bit_field_symbol {
		atl::uint32 symbol : 31; ///< An unsupported packed symbol.
		atl::uint32 left{};		 ///< The left sibling link.
		atl::uint32 right{};	 ///< The right sibling link.
	};

	static_assert(atl::detail::sibling_node<full_width_node>);
	static_assert(!atl::detail::sibling_node<bit_field_left>);
	static_assert(!atl::detail::sibling_node<bit_field_right>);
	static_assert(!atl::detail::sibling_node<bit_field_symbol>);

	/** @brief get-compatible pair derivative without its own tuple_size specialization. */
	struct derived_entry : std::pair<int, int> {
		using std::pair<int, int>::pair;
	};

	static_assert(requires(derived_entry const &entry) {
		{ std::get<0>(entry) } -> std::convertible_to<int>;
		{ std::get<1>(entry) } -> std::convertible_to<int>;
	});
	static_assert(!atl::detail::key_value_entry<derived_entry, int, int>);
	static_assert(!atl::detail::key_value_entry<std::tuple<>, int, int>);
	static_assert(!atl::detail::key_value_entry<std::tuple<int>, int, int>);
	static_assert(!atl::detail::key_value_entry<std::array<int, 1>, int, int>);
	static_assert(atl::detail::key_value_entry<std::pair<int, int>, int, int>);
	static_assert(atl::detail::key_value_entry<std::tuple<int, int>, int, int>);
	static_assert(atl::detail::key_value_entry<std::array<int, 2>, int, int>);

	/** @brief Detect the promised const untagged value reference. */
	template<typename Tree>
	concept const_readable = requires(Tree const &tree) {
		{ tree.at(0) } -> std::same_as<int const &>;
	};

	using vertex_links = atl::link_cut_tree<int, std::plus<int>>;
	using edge_links = atl::edge_link_cut_tree<int, std::plus<int>>;
	using subtree_links = atl::subtree_link_cut_tree<int, std::plus<int>, std::negate<int>>;
	static_assert(const_readable<vertex_links>);
	static_assert(const_readable<edge_links>);
	static_assert(const_readable<subtree_links>);

	/** @brief Convert a path cluster to a hanging cluster in a simple untagged algebra. */
	struct add_edge {
		/** @brief Preserve the sum. */
		constexpr int operator()(int value) const { return value; }
	};

	using untagged_top = atl::top_tree<int, int, int, std::plus<int>, std::plus<int>, std::plus<int>, add_edge>;

	/** @brief Detect the vertex-tier write spelling. */
	template<typename Tree>
	concept has_set_vertex = requires(Tree &tree) { tree.set_vertex(0, 1); };

	static_assert(has_set_vertex<untagged_top>);
	static_assert(has_set_vertex<atl::sum_top_tree<int>>);
	static_assert(requires(untagged_top const &tree) {
		{ tree.at_vertex(0) } -> std::same_as<int const &>;
	});
	static_assert(requires(atl::sum_top_tree<int> &tree) {
		{ tree.at_vertex(0) } -> std::same_as<int>;
	});
	static_assert(std::constructible_from<atl::marked_distance_top_tree<int>, std::array<atl::top_clusters::marked_value<int>, 2> &>);
	static_assert(std::constructible_from<atl::diameter_top_tree<int>, std::array<atl::top_clusters::diameter_value<int>, 2> &>);

	/** @brief Detect the already-present consuming deque emplacement overloads. */
	template<typename Deque>
	concept consuming_emplace = requires {
		static_cast<Deque (Deque::*)(int &&) &&>(&Deque::template emplace_back<int>);
		static_cast<Deque (Deque::*)(int &&) &&>(&Deque::template emplace_front<int>);
	};
	static_assert(consuming_emplace<atl::persistent_deque<int>>);

	/** @brief Construct a forest with the identity argument required by its tier. */
	template<typename Tree>
	Tree parent_forest(std::size_t n) {
		if constexpr (std::constructible_from<Tree, std::size_t>)
			return Tree(n);
		else
			return Tree(n, 0);
	}

	/** @brief Keep checked operations and the new accessors usable during constant evaluation. */
	constexpr bool ordinary_constexpr_contracts() {
		atl::difference_fenwick<signed char> differences(3, 10, 0);
		differences.apply(1, 3, 2);
		auto fenwick = atl::make_binary_indexed_tree(0, 2);
		fenwick.update(3, 1);
		untagged_top top(1, 0, 0, 0);
		top.set_vertex(0, 7);
		vertex_links links(1, 0);
		links.set(0, 9);
		return differences.at(0) == 10 && differences.at(2) == 12 && fenwick.prefix_fold(2) == 3
			&& std::as_const(top).at_vertex(0) == 7 && std::as_const(links).at(0) == 9;
	}

	static_assert(ordinary_constexpr_contracts());
}

TEST_CASE("audit code contracts: difference Fenwick checks every operation result", "[ds][audit]") {
	using value = signed char;
	REQUIRE(atl_test::aborts([] {
		atl::difference_fenwick<value> tree(1, value{120}, value{0});
		tree.apply(0, 1, value{10});
	}));
	REQUIRE(atl_test::aborts([] {
		atl::difference_fenwick<value> tree(std::array<value, 2>{-100, 100}, value{0});
	}));
	REQUIRE(atl_test::aborts([] {
		atl::difference_fenwick<value> tree(std::array<value, 4>{100, 100, 0, 100}, value{0});
	}));
	REQUIRE(atl_test::aborts([] {
		atl::difference_fenwick<value> tree(std::array<value, 7>{-100, -100, -100, -100, 0, 0, 100}, value{0});
		(void)tree.at(6);
	}));
	REQUIRE(atl_test::aborts([] {
		atl::difference_fenwick<value> tree(2, value{0}, value{0});
		tree.apply(0, 1, (std::numeric_limits<value>::lowest)());
	}));
}

TEST_CASE("audit code contracts: ordinary constrained containers", "[ds][audit]") {
	atl::detail::hashed_child_pool<full_width_node> pool;
	auto const inserted = pool.emplace(decltype(pool)::nil, 7);
	CHECK(pool[inserted.node].symbol == 7);
	CHECK(pool[inserted.node].left == decltype(pool)::nil);
	CHECK(pool[inserted.node].right == decltype(pool)::nil);
	std::array<std::pair<int, int>, 2> entries{{{1, 2}, {3, 4}}};
	atl::flat_hash_map<int, int> map(entries);
	CHECK(map.at(3) == 4);
	atl::radix_heap<int, int> heap;
	heap.push(1, 2);
	CHECK(heap.top().second == 2);
}

TEST_CASE("audit code contracts: beats validates shortcuts and sentinel clamps", "[ds][audit]") {
	using extremes = atl::beats::extremes<int>;
	using clamp = atl::beats::clamp_add<int>;
	REQUIRE(atl_test::aborts([] {
		atl::segment_tree_beats<atl::beats::sqrt_add_sum<int>, atl::beats::add<int>> tree(1);
		tree.divide(0, 2, 1);
	}));
	REQUIRE(atl_test::aborts([] {
		atl::segment_tree_beats<extremes, clamp> tree(1);
		tree.apply(0, 0, clamp{0, 1, 0});
	}));
	for (int const sentinel : {(std::numeric_limits<int>::lowest)(), (std::numeric_limits<int>::max)()}) {
		REQUIRE(atl_test::aborts([sentinel] {
			atl::segment_tree_beats<extremes, clamp> tree(1);
			tree.apply(0, 1, clamp{0, sentinel, sentinel});
		}));
	}
	atl::segment_tree_beats<extremes, clamp> tree(2);
	tree.apply(0, 0, clamp{0, 0, 1});
	tree.apply(0, 2, clamp{0, 3, 3});
	CHECK(tree.sum(0, 2) == 6);
}

TEMPLATE_TEST_CASE("audit code contracts: parent integers are checked before narrowing", "[ds][audit]",
				   atl::link_cut_tree<>, atl::euler_tour_tree<>, atl::sum_top_tree<int>, subtree_links) {
	REQUIRE(atl_test::aborts([] {
		auto tree = parent_forest<TestType>(1);
		tree.assign_parents(std::array<std::uint64_t, 1>{0x1ffffffffULL});
	}));
	REQUIRE(atl_test::aborts([] {
		auto tree = parent_forest<TestType>(1);
		tree.assign_parents(std::array<std::uint64_t, 1>{0x100000000ULL});
	}));
	REQUIRE(atl_test::aborts([] {
		auto tree = parent_forest<TestType>(1);
		tree.assign_parents(std::array<int, 1>{-2});
	}));
	auto signed_roots = parent_forest<TestType>(2);
	signed_roots.assign_parents(std::array<std::int64_t, 2>{-1, 0});
	CHECK(signed_roots.connected(0, 1));
	auto wide_roots = parent_forest<TestType>(2);
	wide_roots.assign_parents(std::array<std::uint64_t, 2>{atl::graph::none, 0});
	CHECK(wide_roots.connected(0, 1));
}

TEST_CASE("audit code contracts: const untagged link-cut reads", "[ds][audit]") {
	vertex_links vertices(2, 0);
	vertices.set(0, 3);
	vertices.link(0, 1);
	CHECK(std::as_const(vertices).at(0) == 3);
	edge_links edges(2, 0);
	auto const edge = edges.link(0, 1, 5);
	CHECK(std::as_const(edges).at(edge) == 5);
	subtree_links subtrees(2, 0);
	subtrees.set(1, 7);
	subtrees.link(0, 1);
	CHECK(std::as_const(subtrees).at(1) == 7);
}

TEST_CASE("audit code contracts: top-tree vertex accessors", "[ds][audit]") {
	atl::sum_top_tree<int> tagged(2);
	tagged.link(0, 1);
	tagged.path_add(0, 1, 5);
	tagged.set_vertex(0, 3);
	CHECK(tagged.at_vertex(0) == 3);
	CHECK(tagged.at_vertex(1) == 5);
	CHECK(tagged.path_sum(0, 1) == 8);
	untagged_top untagged(2, 0, 0, 0);
	untagged.set_vertex(0, 4);
	untagged.update_vertex(0, [](int old) { return old + 1; });
	CHECK(std::as_const(untagged).at_vertex(0) == 5);
	REQUIRE(atl_test::aborts([] {
		atl::sum_top_tree<int> empty;
		(void)empty.at(0);
	}));
	REQUIRE(atl_test::aborts([] {
		atl::sum_top_tree<int> empty(0);
		(void)empty.at(0);
	}));
}

TEST_CASE("audit code contracts: ready-made edge-tier values initialize vertices", "[ds][audit]") {
	std::array<atl::top_clusters::marked_value<int>, 2> marks{};
	marks[1].is_marked = true;
	atl::marked_distance_top_tree<int> marked(marks);
	CHECK(marked.is_marked(1));
	marked.link(0, 1, 7);
	CHECK(marked.marked_distance_sum(0) == 7);
	CHECK(marked.marked_distance_sum(1) == 0);
	using value = atl::top_clusters::diameter_value<int>;
	atl::diameter_top_tree<int> diameter(std::array{value::of_vertex(0), value::of_vertex(1)});
	diameter.link(0, 1, 9);
	CHECK(diameter.diameter(0) == 9);
	CHECK(diameter.farthest(0).vertex == 1);
}

TEST_CASE("audit code contracts: deque emplacement consumes rvalues", "[ds][audit]") {
	atl::persistent_deque<int> original(4);
	auto one = original.emplace_back(1);
	CHECK(original.empty());
	auto two = std::move(one).emplace_front(2);
	CHECK(one.empty());
	CHECK(two.front() == 2);
	CHECK(two.back() == 1);
	auto three = std::move(two).emplace_back(3);
	CHECK(two.empty());
	CHECK(three.back() == 3);
}

TEMPLATE_TEST_CASE("audit code contracts: fill sizes are checked before allocation", "[ds][audit]",
				   atl::persistent_vector<int>, atl::semi_persistent_vector<int>) {
	TestType ordinary(3, 7);
	CHECK(ordinary.size() == 3);
	CHECK(ordinary[2] == 7);
	if constexpr (sizeof(std::size_t) > sizeof(atl::uint32)) {
		REQUIRE(atl_test::aborts([] {
			try {
				TestType oversized((std::numeric_limits<std::size_t>::max)());
			} catch (...) {
				// An allocation exception before the assertion must fail the death test.
			}
		}));
	}
}

namespace audit_adl {
	/** @brief An application parent enum that brings this namespace into lookup. */
	enum parent : int { root = -1,
						first = 0 };

	/** @brief A stricter application predicate the library must not pick up. */
	[[maybe_unused]] constexpr bool is_parent_id(parent x, std::size_t n) { return x >= 0 && std::size_t(x) < n; }
}

TEST_CASE("audit code contracts: parent validation ignores same-named user functions", "[ds][audit]") {
	std::array parents{audit_adl::root, audit_adl::first};
	CHECK(atl::detail::has_parent_ids(parents, 2));
}
