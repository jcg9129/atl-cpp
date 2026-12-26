#include <atl/ds/detail/algebra.hpp>
#include <atl/ds/difference_fenwick.hpp>
#include <atl/ds/lazy_segment_tree.hpp>
#include <atl/ds/link_cut_tree.hpp>
#include <atl/ds/radix_heap.hpp>
#include <atl/ds/segment_tree.hpp>
#include <atl/ds/splay_sequence.hpp>
#include <atl/ds/treap_sequence.hpp>
#include <array>
#include <catch2/catch.hpp>
#include <concepts>
#include <cstddef>
#include <functional>
#include <ranges>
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

	/** @brief A sized range also usable as a count. */
	struct wide_range {
		long long data[1] = {1LL << 35}; ///< Values intentionally wider than int.

		auto begin() const { return data; }

		auto end() const { return data + 1; }

		operator std::size_t() const { return 1; }
	};

	/** @brief A valid parent conversion with an unrelated accessor. */
	struct parent_record {
		atl::uint32 parent; ///< The parent id.
		double weight;		///< Unrelated data exposed by get().

		constexpr operator atl::uint32() const { return parent; }

		constexpr double get() const { return weight; }
	};

	static_assert(atl::detail::is_parent_id(parent_record{0, 19.5}, 1));
	static_assert(atl::detail::is_parent_id(parent_record{0, 1e100}, 1));

	/** @brief Reference-returning maximum rejecting unsafe mixed categories. */
	struct maximum {
		int const &operator()(int const &a, int const &b) const { return a < b ? b : a; }

		int operator()(int &&a, int &&b) const { return a < b ? b : a; }

		int operator()(int &&, int const &) const = delete;
	};

	/** @brief Check the operand category of a nested exact-type reference. */
	template<typename T>
	concept can_pull = requires(T const &x) {
		atl::detail::invoke_algebra<T>(maximum{}, atl::detail::invoke_algebra<T>(maximum{}, x, x), x);
	};

	static_assert(can_pull<int>);

	/** @brief A volatile bit-field that converts at the Fenwick call boundary. */
	struct register_value {
		unsigned delta : 5; ///< The update value.
	};

	/** @brief Verify all original Fenwick fill and update signatures accept bit-fields. */
	template<typename R>
	concept accepts_register = requires(atl::difference_fenwick<int> &t, R volatile &r) {
		atl::difference_fenwick<int>(4, r.delta, 0);
		t.apply(0, r.delta);
		t.apply(0, 1, r.delta);
	};

	static_assert(accepts_register<register_value>);

	/** @brief A copyable view whose count conversion survives views::all. */
	struct count_view : std::ranges::view_base {
		long long value = 42; ///< The sole range element.

		auto begin() { return &value; }

		auto end() { return &value + 1; }

		operator std::size_t() const { return 1; }
	};

	static_assert(std::convertible_to<decltype(std::views::all(std::declval<count_view &>())), std::size_t>);
	static_assert(!std::convertible_to<decltype(std::ranges::ref_view{std::declval<count_view &>()}), std::size_t>);
}

TEST_CASE("audit follow-ups: parent wrappers retain integer width", "[ds][audit]") {
	atl::uint64 wide = 0x100000000ULL;
	CHECK_FALSE(atl::detail::is_parent_id(std::cref(wide), 1));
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

TEST_CASE("audit follow-ups: unrelated get preserves parent conversion", "[ds][audit]") {
	parent_record parent{0, 19.5};
	CHECK(atl::detail::is_parent_id(parent, 1));
	CHECK(atl::detail::is_parent_id(std::cref(parent), 1));
	atl::link_cut_tree<> tree(1);
	tree.assign_parents(std::array{parent});
	CHECK(tree.connected(0, 0));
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
	using bit_or = std::bit_or<>;
	atl::lazy_segment_tree<int, int, bit_or, bit_or, bit_or> lazy({4}, 0, 0);
	CHECK(lazy.size() == count);
	CHECK(lazy.fold(0, count) == 0);
	count_view values;
	atl::segment_tree from_view(std::ranges::ref_view{values}, 0LL, std::plus<>{});
	CHECK(from_view.size() == 1);
	CHECK(from_view.at(0) == 42);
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
