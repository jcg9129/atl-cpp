#include <atl/ds/detail/algebra.hpp>
#include <atl/ds/difference_fenwick.hpp>
#include <atl/ds/euler_tour_tree_core.hpp>
#include <atl/ds/lazy_segment_tree.hpp>
#include <atl/ds/link_cut_tree.hpp>
#include <atl/ds/persistent_segment_tree.hpp>
#include <atl/ds/radix_heap.hpp>
#include <atl/ds/segment_tree.hpp>
#include <atl/ds/splay_sequence.hpp>
#include <atl/ds/treap_sequence.hpp>
#include <array>
#include <catch2/catch.hpp>
#include <cstddef>
#include <functional>
#include <limits>
#include <utility>
#include "../audit_allocation_failure.hpp"
#include "../expect_abort.hpp"

// These compatibility checks intentionally put braces around scalar counts.
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wbraced-scalar-init"
#endif

namespace {
	/** @brief Detect the historical non-const getter member-pointer type. */
	template<typename Tree>
	concept mutable_getter = requires { static_cast<int const & (Tree::*)(atl::uint32)>(&Tree::at); };

	/** @brief A converted operand whose subobject may be returned by reference. */
	struct box {
		int value; ///< The stored integer.

		constexpr box(int v) : value(v) {}
	};

	/** @brief Return an exact stored-type reference into a converted operand. */
	struct box_max {
		constexpr int const &operator()(box const &a, box const &b) const {
			return a.value < b.value ? b.value : a.value;
		}
	};

	static_assert(atl::detail::invoke_algebra<int>(box_max{}, 3, 7) == 7);
	static_assert(atl::detail::is_parent_id(atl::int128(-1), 2));
	static_assert(atl::detail::is_parent_id(atl::uint128(atl::graph::none), 2));
	static_assert(!atl::detail::is_parent_id(atl::int128(1) << 80, 2));
	static_assert(!atl::detail::is_parent_id(atl::uint128(1) << 80, 2));
	static_assert([] {
		atl::uint128 wide = atl::uint128(1) << 80;
		return !atl::detail::is_parent_id(std::cref(wide), 2);
	}());

	/** @brief Count observable payload transfers in nested algebra calls. */
	struct counted {
		static inline int copies = 0; ///< Copies since reset.
		static inline int moves = 0;  ///< Moves since reset.
		int value = 0;				  ///< The logical sum.
		counted() = default;

		explicit counted(int v) : value(v) {}

		counted(counted const &other) : value(other.value) { ++copies; }

		counted(counted &&other) noexcept : value(other.value) { ++moves; }

		counted &operator=(counted const &other) {
			value = other.value;
			++copies;
			return *this;
		}

		counted &operator=(counted &&other) noexcept {
			value = other.value;
			++moves;
			return *this;
		}

		bool operator==(counted const &) const = default;
	};

	/** @brief Combine by value to expose lost mandatory elision. */
	struct by_value_sum {
		counted operator()(counted a, counted b) const { return counted(a.value + b.value); }
	};

	/** @brief A sized range also usable as a count. */
	struct wide_range {
		long long data[1] = {1LL << 35}; ///< Values intentionally wider than int.

		auto begin() const { return data; }

		auto end() const { return data + 1; }

		operator std::size_t() const { return 1; }
	};

	/** @brief A reference-like wrapper exposing the original integer through get. */
	struct parent_reference {
		atl::uint64 const &value; ///< The integer being borrowed.

		constexpr atl::uint64 const &get() const { return value; }

		constexpr operator atl::uint64() const { return value; }
	};

#if ATL_HAS_INT128
	/** @brief A conversion temporary holding a native extended integer. */
	struct wide_box {
		atl::int128 value; ///< The integer subobject that can be borrowed.

		constexpr wide_box(atl::int128 v) : value(v) {}
	};

	/** @brief Return a reference into an implicitly converted wide operand. */
	struct wide_box_max {
		constexpr atl::int128 const &operator()(wide_box const &a, wide_box const &b) const {
			return a.value < b.value ? b.value : a.value;
		}
	};

	static_assert(atl::detail::invoke_algebra<atl::int128>(wide_box_max{}, atl::int128(3), atl::int128(7)) == 7);

	/** @brief Produce wide arithmetic results without overflowing the operands. */
	struct wide_plus {
		constexpr atl::int128 operator()(int a, int b) const { return atl::int128(a) + atl::int128(b); }
	};
#endif
}

TEST_CASE("audit follow-ups: check fill and updates before conversion", "[ds][audit]") {
	using tree = atl::difference_fenwick<signed char>;
	REQUIRE(atl_test::aborts([] { tree t(1, 257, 0); }));
	REQUIRE(atl_test::aborts([] { tree t(0, 257, 0); }));
	REQUIRE(atl_test::aborts([] { tree t(1, 0, 0); t.apply(0, 1, 257); }));
	REQUIRE(atl_test::aborts([] { tree t(1, 0, 0); t.apply(0, 257); }));
#if ATL_HAS_INT128
	REQUIRE(atl_test::aborts([] { atl::difference_fenwick<int> t(1, atl::int128(1) << 80, 0); }));
	REQUIRE(atl_test::aborts([] {
		atl::difference_fenwick<int, wide_plus> t(1, (std::numeric_limits<int>::max)(), 0);
		t.apply(0, 1);
	}));
#endif
	tree ordinary({4}, {0}, 0);
	ordinary.apply(0, {3});
	ordinary.apply(1, 4, 2);
	CHECK(ordinary.at(0) == 3);
	CHECK(ordinary.at(3) == 2);
}

TEST_CASE("audit follow-ups: parent wrappers retain integer width", "[ds][audit]") {
	atl::uint64 wide = 0x100000000ULL;
	CHECK_FALSE(atl::detail::is_parent_id(std::cref(wide), 1));
	CHECK_FALSE(atl::detail::is_parent_id(parent_reference{wide}, 1));
	int root = -1;
	CHECK(atl::detail::is_parent_id(std::ref(root), 1));
	CHECK_FALSE(atl::detail::has_parent_ids(std::array{std::ref(wide)}, 1));
	REQUIRE(atl_test::aborts([] {
		atl::uint64 parent = 0x100000000ULL;
		atl::link_cut_tree<> tree(1);
		tree.assign_parents(std::array{std::cref(parent)});
	}));
#if ATL_HAS_INT128
	std::array<atl::int128, 2> parents{-1, 0};
	atl::link_cut_tree<> tree(2);
	tree.assign_parents(parents);
	CHECK(tree.connected(0, 1));
	std::array<atl::uint128, 2> unsigned_parents{atl::uint128(atl::graph::none), 0};
	atl::link_cut_tree<> unsigned_tree(2);
	unsigned_tree.assign_parents(unsigned_parents);
	CHECK(unsigned_tree.connected(0, 1));
#endif
}

TEST_CASE("audit follow-ups: link-cut getter pointers remain unambiguous", "[ds][audit]") {
	using tree = atl::link_cut_tree<int, std::plus<int>>;
	static_assert(!mutable_getter<tree>);
	auto const inferred_getter = &tree::at;
	int const &(tree::*const_getter)(atl::uint32) const = &tree::at;
	tree values(1, 0);
	values.set(0, 7);
	CHECK((std::as_const(values).*inferred_getter)(0) == 7);
	CHECK((std::as_const(values).*const_getter)(0) == 7);
}

TEST_CASE("audit follow-ups: converted operand references are materialized", "[ds][audit]") {
	atl::segment_tree<int, box_max> tree(std::array{3, 7}, 0);
	CHECK(tree.fold(0, 2) == 7);
	CHECK(tree.fold(0, 1) == 3);
#if ATL_HAS_INT128
	CHECK(static_cast<int>(atl::detail::invoke_algebra<atl::int128>(wide_box_max{}, atl::int128(3), atl::int128(7))) == 7);
#endif
}

TEST_CASE("audit follow-ups: nested folds preserve mandatory elision", "[ds][audit]") {
	std::array input{counted(1), counted(2), counted(3), counted(4)};
	atl::persistent_segment_tree<counted, by_value_sum> tree(input, counted{}, {});
	counted::copies = counted::moves = 0;
	auto result = tree.fold(1, 3);
	CHECK(result.value == 5);
	CHECK(counted::copies == 4);
	CHECK(counted::moves == 0);
}

TEST_CASE("audit follow-ups: nested pulls preserve mandatory elision", "[ds][audit]") {
	atl::detail::euler_tour_store<counted, by_value_sum, void, void, void> store;
	store.nodes.resize(4);
	store.nodes[1].child[0] = 2;
	store.nodes[1].child[1] = 3;
	store.nodes[1].value = counted(2);
	store.nodes[2].aggregate = counted(1);
	store.nodes[3].aggregate = counted(3);
	counted::copies = counted::moves = 0;
	store.pull(1);
	CHECK(store.nodes[1].aggregate.value == 6);
	CHECK(counted::copies == 3);
	CHECK(counted::moves == 1);
}

TEST_CASE("audit follow-ups: search predicates receive const summaries", "[ds][audit]") {
	auto op = [](counted const &a, counted const &b) { return counted(a.value + b.value); };
	auto mapping = [](int, counted const &v) { return counted(v.value); };
	atl::lazy_segment_tree<counted, int, decltype(op), decltype(mapping), std::plus<int>> tree(1, counted{}, 0, op, mapping, {});
	auto predicate = [](counted v) { return v.value == 0; };
	counted::copies = counted::moves = 0;
	CHECK(tree.max_right(0, predicate) == 1);
	CHECK(counted::copies == 3);
	CHECK(counted::moves == 1);
	counted::copies = counted::moves = 0;
	CHECK(tree.min_left(1, predicate) == 0);
	CHECK(counted::copies == 3);
	CHECK(counted::moves == 1);
}

TEST_CASE("audit follow-ups: size-convertible ranges and braced counts", "[ds][audit]") {
	atl::segment_tree deduced(wide_range{}, 0, std::plus<>{});
	CHECK(deduced.size() == 1);
	// Count deduction permits the explicitly documented range conversion here.
	CHECK(deduced.at(0) == static_cast<int>(1LL << 35));
	atl::treap_sequence deduced_treap(wide_range{}, 0, std::plus<>{});
	atl::splay_sequence deduced_splay(wide_range{}, 0, std::plus<>{});
	CHECK(deduced_treap.size() == 1);
	CHECK(deduced_splay.size() == 1);
	CHECK(deduced_treap.at(0) == static_cast<int>(1LL << 35));
	CHECK(deduced_splay.at(0) == static_cast<int>(1LL << 35));
	atl::segment_tree a({4}, 0, std::plus<>{});
	atl::treap_sequence b({4}, 0, std::plus<>{});
	atl::splay_sequence c({4}, 0, std::plus<>{});
	std::size_t const count = 4;
	atl::segment_tree d(count, 0, std::plus<>{});
	CHECK(a.size() == count);
	CHECK(b.size() == count);
	CHECK(c.size() == count);
	CHECK(d.size() == count);
}

TEST_CASE("audit follow-ups: drained radix heaps retain their insertion bound", "[ds][audit]") {
	atl::radix_heap<int, int> heap;
	for (int i = 0; i < 128; ++i) heap.push(i, static_cast<int>(i));
	for (int i = 0; i < 128; ++i) CHECK(heap.pop().first == i);
	CHECK(heap.empty());
	heap.clear();
	// Reuse a bucket populated before draining; no growth is needed.
	CHECK_FALSE(audit_allocations::fails_after(0, [&] { heap.push(64, 9); }));
	CHECK(heap.pop().second == 9);
}

#if defined(__clang__)
#pragma clang diagnostic pop
#endif
