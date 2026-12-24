#include <atl/ds/aggregate_deque.hpp>
#include <atl/ds/aggregate_queue.hpp>
#include <atl/ds/binary_indexed_tree.hpp>
#include <atl/ds/btree_map.hpp>
#include <atl/ds/coordinate_compression.hpp>
#include <atl/ds/detail/hashed_child_pool.hpp>
#include <atl/ds/detail/treap_base.hpp>
#include <atl/ds/difference_fenwick.hpp>
#include <atl/ds/direct_rmq.hpp>
#include <atl/ds/dual_segment_tree.hpp>
#include <atl/ds/dynamic_lazy_segment_tree.hpp>
#include <atl/ds/dynamic_li_chao_tree.hpp>
#include <atl/ds/dynamic_segment_tree.hpp>
#include <atl/ds/euler_tour_tree.hpp>
#include <atl/ds/flat_hash_set.hpp>
#include <atl/ds/indexed_d_ary_heap.hpp>
#include <atl/ds/lazy_segment_tree.hpp>
#include <atl/ds/li_chao_tree.hpp>
#include <atl/ds/link_cut_tree.hpp>
#include <atl/ds/meldable_heap_forest.hpp>
#include <atl/ds/persistent_dsu.hpp>
#include <atl/ds/persistent_heap.hpp>
#include <atl/ds/persistent_lazy_segment_tree.hpp>
#include <atl/ds/persistent_segment_tree.hpp>
#include <atl/ds/persistent_sequence.hpp>
#include <atl/ds/segment_tree.hpp>
#include <atl/ds/segment_tree_beats.hpp>
#include <atl/ds/sparse_table.hpp>
#include <atl/ds/splay_map.hpp>
#include <atl/ds/time_divide_and_conquer.hpp>
#include <atl/ds/top_tree.hpp>
#include <atl/ds/treap_map.hpp>
#include <array>
#include <catch2/catch.hpp>
#include <compare>
#include <cstdint>
#include <functional>
#include <memory>
#include <new>
#include <optional>
#include <ranges>
#include <type_traits>
#include <utility>
#include <vector>

namespace {
	/** @brief Different object categories deliberately order in opposite directions. */
	struct object_order {
		constexpr bool operator()(int a, int b) const & { return a < b; }

		constexpr bool operator()(int a, int b) & { return a > b; }
	};

	/** @brief Mutable operands deliberately select a different order. */
	struct operand_order {
		bool operator()(int const &a, int const &b) const { return a < b; }

		bool operator()(int &a, int &b) const { return a > b; }
	};

	/** @brief OR is the advertised algebra; mutable operands must never select XOR. */
	struct const_or {
		unsigned operator()(unsigned const &a, unsigned const &b) const { return a | b; }

		unsigned operator()(unsigned &a, unsigned &b) const { return a ^ b; }
	};

	/** @brief Copyable operations may explicitly delete moving. */
	struct copy_add {
		copy_add() = default;
		copy_add(copy_add const &) = default;
		copy_add(copy_add &&) = delete;

		int operator()(int const &a, int const &b) const { return a + b; }
	};

	/** @brief Copy fallback must use the same const source as its construction trait. */
	struct const_copy_add {
		const_copy_add() = default;
		const_copy_add(const_copy_add const &) = default;
		const_copy_add(const_copy_add &) = delete;
		const_copy_add(const_copy_add &&) = delete;

		int operator()(int const &a, int const &b) const { return a + b; }
	};

	/** @brief Copyable comparators may explicitly delete moving. */
	struct copy_order {
		copy_order() = default;
		copy_order(copy_order const &) = default;
		copy_order(copy_order &&) = delete;

		bool operator()(int const &a, int const &b) const { return a < b; }
	};

	/** @brief Assignment must not use a throwing operation move when its const copy is nonthrowing. */
	struct throwing_move_add {
		static inline bool fail = false; ///< Arm the throwing move-assignment overload.
		throwing_move_add() = default;
		throwing_move_add(throwing_move_add const &) = default;
		throwing_move_add(throwing_move_add &&) = default;
		throwing_move_add &operator=(throwing_move_add const &) = default;

		throwing_move_add &operator=(throwing_move_add &&) {
			if (fail) throw std::bad_alloc{};
			return *this;
		}

		int operator()(int a, int b) const noexcept { return a + b; }
	};

	/** @brief A stored value whose assignment from an operation result has different semantics. */
	struct converted_value {
		unsigned x = 0; ///< Stored payload.

		converted_value(unsigned n = 0) : x(n) {}

		converted_value &operator=(unsigned n) {
			x = n % 10;
			return *this;
		}
	};

	/** @brief Produce a convertible result, not the stored value type. */
	struct converted_or {
		unsigned operator()(converted_value const &a, converted_value const &b) const { return a.x | b.x; }
	};

	/** @brief Member functions exercise standard INVOKE semantics. */
	struct alignas(void *) number {
		int x = 0; ///< Numeric payload.

		bool before(number const &b) const { return x < b.x; }

		number combine(number const &b) const { return {x + b.x}; }

		number minimum(number const &b) const { return x < b.x ? *this : b; }

		number inverse() const { return {-x}; }

		bool small() const { return x <= 3; }

		static inline int total = 0; ///< Visitor accumulation.

		void visit() const { total += x; }
	};

	/** @brief A coordinate whose data member is an envelope function. */
	struct point {
		int x = 0; ///< Coordinate and evaluation.
		auto operator<=>(point const &) const = default;
	};

	/** @brief Insertion must evaluate the same overload as querying. */
	struct envelope {
		int x = 0; ///< Constant evaluation.

		int operator()(int const &) const { return x; }

		int operator()(int const &) { return 0; }
	};

	/** @brief Leaf conversion available only when the constructor owns the leaf. */
	struct rvalue_leaf {
		operator int() && { return 7; }
	};

	/** @brief Persistent storage with a deliberately unavailable mutable read interface. */
	struct const_backing {
		atl::persistent_array<atl::int32> a; ///< Persistent parent array.
		const_backing() = default;

		const_backing(std::size_t n, atl::int32 x) : a(n, x) {}

		std::size_t size() const noexcept { return a.size(); }

		atl::int32 operator[](std::size_t &&i) const & { return a[i]; }

		atl::int32 operator[](std::size_t) & = delete;

		const_backing set(std::size_t i, atl::int32 x) && {
			a = std::move(a).set(i, atl::int32(x));
			return std::move(*this);
		}
	};

	/** @brief A heterogeneous query need not be const-comparable. */
	struct query {
		int x; ///< Query payload.
	};

	/** @brief Preserve mutable query references while keeping the comparator const. */
	struct query_order {
		bool operator()(int a, int b) const { return a < b; }

		bool operator()(int a, query &b) const { return a < b.x; }

		bool operator()(query &a, int b) const { return a.x < b; }

		bool operator()(query &a, query &b) const { return a.x < b.x; }
	};

	/** @brief A repeatedly invoked callback is an lvalue. */
	struct lvalue_visit {
		bool *seen; ///< Observable invocation.

		void operator()(int const &) & { *seen = true; }

		void operator()(int const &) && = delete;
	};

	/** @brief An rvalue-only callback is rejected by named-callback APIs. */
	struct rvalue_visit {
		void operator()(int const &) && {}
	};

	/** @brief Detect callback availability without instantiating a function body. */
	template<typename F>
	concept segment_visitor = requires(atl::segment_tree<int, std::plus<>> const &t, F f) { t.for_each_segment(0, 1, std::move(f)); };

	/** @brief Rules must read const summaries. */
	struct derived_rule {
		std::optional<atl::beats::assign<int>> operator()(atl::beats::mod_sum<int> const &) const { return atl::beats::assign<int>{7, true}; }

		std::optional<atl::beats::assign<int>> operator()(atl::beats::mod_sum<int> &) const { return atl::beats::assign<int>{9, true}; }
	};

	/** @brief Save returns a reference, but rollback frames own the token. */
	struct save_ref {
		int &operator()(int &s) const { return s; }
	};

	/** @brief Valid restoration consumes the stored token. */
	struct restore_moved {
		void operator()(int &s, int &&token) const { s = token; }
	};

	/** @brief This cannot restore from a moved stored token. */
	struct restore_lvalue {
		void operator()(int &s, int &token) const { s = token; }
	};

	/** @brief Dense and sparse visits must choose the same prvalue overload. */
	struct time_visitor {
		int *result; ///< Selected overload.

		void operator()(int &, atl::uint32 &&t) const {
			if (t == 3) *result = 1;
		}

		void operator()(int &, atl::uint32 const &t) const {
			if (t == 3) *result = 2;
		}
	};

	/** @brief Const equality remains constexpr during insertion. */
	struct equality {
		constexpr bool operator()(int a, int b) const { return a == b; }

		bool operator()(int, int) = delete;
	};

	/** @brief A constexpr nonthrowing test hasher. */
	struct hash_int {
		constexpr std::size_t operator()(int x) const noexcept { return static_cast<std::size_t>(x); }
	};

	/** @brief Check insertion during constant evaluation. */
	constexpr bool hash_const_calls() {
		atl::flat_hash_set<int, hash_int, equality> s;
		return s.insert(1) && !s.insert(1);
	}

	static_assert(hash_const_calls());

	/** @brief Move-only aggregate operations can exist without advertising copying fold queries. */
	struct pointer_add {
		std::unique_ptr<int> operator()(std::unique_ptr<int> const &a, std::unique_ptr<int> const &b) const {
			return std::make_unique<int>((a ? *a : 0) + (b ? *b : 0));
		}
	};

	/** @brief Detect both public copying fold queries. */
	template<typename T>
	concept copying_fold = requires(T const &t) { t.fold(); t.fold(0, 10); };

	/** @brief Child pool node record. */
	struct child_node {
		atl::uint32 symbol = 0; ///< Child symbol.
		atl::uint32 left = 0;	///< Left child.
		atl::uint32 right = 0;	///< Right child.
	};

	/** @brief Child-pool callbacks receive const ID references. */
	struct const_id_visit {
		void operator()(atl::uint32 const &) const {}

		void operator()(atl::uint32 &&) const = delete;
	};

	/** @brief A child-pool callback requiring an rvalue is rejected. */
	struct rvalue_id_visit {
		void operator()(atl::uint32 &&) const {}
	};

	/** @brief Detect the child-pool callback contract. */
	template<typename F>
	concept child_visitor = requires(atl::detail::hashed_child_pool<child_node> const &p, F f) { p.for_each(0, f); };

	/** @brief Const store accessors must be used by treap structural operations. */
	struct treap_store {
		atl::uint32 l[3]{};		   ///< Left links.
		atl::uint32 r[3]{};		   ///< Right links.
		atl::uint32 z[3]{0, 1, 1}; ///< Subtree sizes.

		atl::uint32 left(atl::uint32 t) const { return l[t]; }

		atl::uint32 right(atl::uint32 t) const { return r[t]; }

		atl::uint32 size(atl::uint32 t) const { return z[t]; }

		atl::uint32 size(atl::uint32) = delete;

		atl::uint32 priority(atl::uint32 t) const { return t; }

		atl::uint32 push(atl::uint32 t) { return t; }

		atl::uint32 rebind(atl::uint32 t, atl::uint32 a, atl::uint32 b) {
			l[t] = a;
			r[t] = b;
			z[t] = 1 + z[a] + z[b];
			return t;
		}
	};

	/** @brief Boolean side and const store overloads define the splay contract. */
	struct splay_store : atl::sized_splay_links {
		atl::uint32 child(atl::uint32 x, bool side) const { return links[x].child[side]; }

		atl::uint32 child(atl::uint32, int) const { return 0; }

		atl::uint32 child(atl::uint32, bool) = delete;

		void pull(atl::uint32 x) { pull_size(x); }
	};

	/** @brief Prvalue range IDs have only rvalue conversions. */
	struct id_value {
		atl::uint32 n; ///< Node ID.

		explicit operator atl::uint32() && { return n; }
	};

	/** @brief Mutable-copy overloads must not bypass a const-copy noexcept check. */
	struct tricky_key {
		int x = 0;						  ///< Ordered payload.
		static inline bool armed = false; ///< Enable throwing mutable copies.
		tricky_key() = default;
		tricky_key(tricky_key const &) noexcept = default;

		tricky_key(tricky_key &other) : x(other.x) {
			if (armed) throw 1;
		}

		tricky_key &operator=(tricky_key const &) = default;
	};

	/** @brief Nonthrowing comparison enables treap union's fast path. */
	struct tricky_less {
		bool operator()(tricky_key const &a, tricky_key const &b) const noexcept { return a.x < b.x; }
	};

	/** @brief Member reversal of a top-tree path cluster. */
	struct path {
		int sum = 0; ///< Path sum.

		path reversed() const { return *this; }
	};
}

TEST_CASE("RMQ and compression use the const comparator: 1-F6, 1-F12") {
	std::array<int, 65> a;
	a.fill(1);
	a[0] = 9;
	a[64] = 5;
	atl::direct_rmq<int, object_order> q(a, object_order{});
	CHECK(q.position(0, 65) == 1);
	atl::coordinate_compression<int, object_order> c(std::array{3, 1, 2, 1}, std::identity{}, object_order{});
	CHECK(c.size() == 3);
	CHECK(c.rank(2) == 1);
	auto compressed = atl::compress(std::array{3, 1, 2, 1}, std::identity{}, object_order{});
	CHECK(compressed.universe.size() == 3);
	std::array<number, 3> n{{{3}, {1}, {2}}};
	atl::direct_rmq<number, decltype(&number::before)> members(n, &number::before);
	CHECK(members.position(0, 3) == 1);
	atl::coordinate_compression projected(n, &number::x);
	CHECK(projected.rank(2) == 1);
}

TEST_CASE("Fenwick and sparse operations accept members: 1-F12") {
	std::array<number, 2> a{{{1}, {2}}};
	atl::binary_indexed_tree<number, 1, decltype(&number::combine)> b(a, number{}, &number::combine);
	CHECK(b.prefix_fold(2).x == 3);
	CHECK(b.max_right(&number::small) == 2);
	b.update(number{1}, 0);
	CHECK(b.prefix_fold(2).x == 4);
	atl::disjoint_sparse_table<number, decltype(&number::combine)> d(a, &number::combine);
	CHECK(d.fold(0, 2).x == 3);
	atl::sparse_table<number, decltype(&number::minimum)> s(a, &number::minimum);
	CHECK(s.fold(0, 1).x == 1);
	atl::difference_fenwick<number, decltype(&number::combine), decltype(&number::inverse)> f(a, number{}, &number::combine, &number::inverse);
	f.apply(0, 2, number{1});
	CHECK(f.at(1).x == 3);
}

TEST_CASE("Nested Fenwick checks forwarded leaf expressions: 1-F13") {
	using B = atl::binary_indexed_tree<int>;
	static_assert(!std::constructible_from<B, std::vector<rvalue_leaf> &>);
	static_assert(std::constructible_from<B, std::vector<rvalue_leaf>>);
	B b(std::vector<rvalue_leaf>(2));
	CHECK(b.prefix_fold(2) == 14);
	using Grid = atl::binary_indexed_tree<int, 2>;
	static_assert(!std::constructible_from<Grid, std::vector<std::vector<rvalue_leaf>> &>);
	static_assert(std::constructible_from<Grid, std::vector<std::vector<rvalue_leaf>>>);
	Grid g(std::vector<std::vector<rvalue_leaf>>(2, std::vector<rvalue_leaf>(2)));
	CHECK(g.prefix_fold(2, 2) == 28);
	B proxy(std::vector<bool>{true, false, true});
	CHECK(proxy.prefix_fold(3) == 2);
}

TEST_CASE("Persistent DSU reads its const backing: 1-F14") {
	static_assert(atl::detail::persistent_signed_array<const_backing>);
	atl::persistent_dsu<const_backing> d(2);
	auto e = d.unite(0, 1);
	CHECK(e.same(0, 1));
	CHECK_FALSE(d.same(0, 1));
}

TEST_CASE("Comparator access supports move-only objects: 1-F15") {
	auto comp = [p = std::make_unique<int>(0)](int a, int b) { return a + *p < b + *p; };
	atl::indexed_d_ary_heap<int, 4, decltype(comp)> h(2, std::move(comp));
	static_assert(std::is_lvalue_reference_v<decltype(h.key_comp())>);
	CHECK(h.key_comp()(1, 2));
}

TEST_CASE("Bulk ranks preserve query references: 1-F24") {
	atl::coordinate_compression<int, query_order> c(std::vector{1, 2, 3});
	std::vector<query> q{{2}, {3}, {1}, {2}};
	CHECK(c.ranks(q) == std::vector<atl::uint32>{1, 2, 0, 1});
	std::vector<int> large(1024);
	for (std::size_t i = 0; i < large.size(); ++i) large[i] = static_cast<int>(i);
	atl::coordinate_compression<int, query_order> big(large);
	CHECK(big.ranks(q) == std::vector<atl::uint32>{2, 3, 1, 2});
}

TEST_CASE("Searches test converted folds: 2-F4, 3-F3") {
	auto op = [](unsigned a, unsigned b) { return static_cast<double>(a | b) + 0.5; };
	auto pred = [](auto x) { return x <= 1u; };
	atl::segment_tree a(1, 0u, op);
	atl::lazy_segment_tree b(1, 0u, 0u, op, std::bit_or<unsigned>{}, std::bit_or<unsigned>{});
	a.set(0, 1u);
	b.set(0, 1u);
	CHECK(a.fold() == 1u);
	CHECK(a.max_right(0, pred) == 1);
	CHECK(a.min_left(1, pred) == 0);
	CHECK(b.fold() == 1u);
	CHECK(b.max_right(0, pred) == 1);
	CHECK(b.min_left(1, pred) == 0);
	using V = std::uint8_t;
	auto mapping = [](unsigned, V &) { return true; };
	atl::segment_tree_beats beats(std::array<V, 4>{0, 200, 50, 6}, V{0}, 0u, std::plus<>{}, mapping, std::plus<>{});
	auto bounded = [](auto x) { return x <= 250; };
	CHECK(beats.fold(1, 4) == 0);
	CHECK(beats.max_right(1, bounded) == 4);
	atl::segment_tree_beats reverse(std::array<V, 4>{6, 50, 200, 0}, V{0}, 0u, std::plus<>{}, mapping, std::plus<>{});
	CHECK(reverse.min_left(3, bounded) == 0);
}

TEST_CASE("Segment algebra uses const operands and converted storage: 2-F5, 2-F13") {
	atl::segment_tree a(std::array{1u, 1u}, 0u, const_or{});
	CHECK(a.fold() == 1);
	a.set(1, 1);
	CHECK(a.fold() == 1);
	atl::lazy_segment_tree b(std::array{1u, 1u}, 0u, 0u, const_or{}, const_or{}, const_or{});
	b.apply(0, 2, 1u);
	CHECK(b.fold() == 1);
	atl::dual_segment_tree c(std::array{1u, 1u}, 0u, const_or{}, const_or{});
	c.apply(0, 2, 1u);
	CHECK(c.at(0) == 1);
	atl::dynamic_segment_tree d(2, 0u, const_or{});
	d.set(0, 1);
	d.set(1, 1);
	CHECK(d.fold() == 1);
	auto fill = [](std::size_t) { return 0u; };
	atl::dynamic_lazy_segment_tree e(2, 0u, 0u, const_or{}, const_or{}, const_or{}, fill);
	e.set(0, 1);
	e.set(1, 1);
	e.apply(0, 2, 1u);
	CHECK(e.fold() == 1);
	atl::segment_tree converted(2, converted_value{}, converted_or{});
	converted.set(0, converted_value{20});
	CHECK(converted.fold().x == 20);
	CHECK(converted.fold(0, 2).x == 20);
}

TEST_CASE("Li Chao uses const INVOKE calls: 2-F8, 2-F15") {
	atl::li_chao_tree<int, std::less<>, envelope> a(0, 4);
	atl::dynamic_li_chao_tree<int, std::less<>, envelope> b(0, 4);
	a.insert(envelope{2});
	a.insert(envelope{1});
	b.insert(envelope{2});
	b.insert(envelope{1});
	CHECK(a.query(2) == 1);
	CHECK(b.query(2) == 1);
	atl::li_chao_tree<point, std::less<>, int point::*> members(std::vector<point>{{1}, {2}});
	members.insert(&point::x);
	CHECK(members.query(point{2}) == 2);
}

TEST_CASE("Deleted-move callables transfer by copy: 2-F16, 8-F13") {
	const_copy_add only_const_copy;
	atl::segment_tree const_copy(1, 0, std::as_const(only_const_copy));
	const_copy.set(0, 5);
	CHECK(const_copy.fold() == 5);
	copy_add add;
	atl::segment_tree a(2, 0, add);
	a.set(0, 3);
	a.set(1, 4);
	CHECK(a.fold() == 7);
	atl::aggregate_queue q(0, add);
	q.push_back(7);
	CHECK(q.fold() == 7);
	atl::aggregate_deque d(0, add);
	d.push_back(7);
	CHECK(d.fold() == 7);
	copy_order order;
	atl::li_chao_tree<int, copy_order> lines(0, 4, order);
	lines.insert(0, 7);
	CHECK(lines.query(2) == 7);
	atl::persistent_heap<int, copy_order> p(order);
	auto v = p.push(3);
	CHECK(v.top() == 3);
	atl::persistent_heap_forest<int, copy_order> f(order);
	auto id = f.push(0, 4);
	CHECK(f.top(id) == 4);
	atl::meldable_heap_forest<int, copy_order> h(1, order);
	h.push(0, 5);
	CHECK(h.top(0) == 5);
}

TEST_CASE("Repeated visitors are constrained as lvalues: 2-F17") {
	static_assert(segment_visitor<lvalue_visit>);
	static_assert(!segment_visitor<rvalue_visit>);
	atl::segment_tree t(1, 0, std::plus<>{});
	bool seen = false;
	t.for_each_segment(0, 1, lvalue_visit{&seen});
	CHECK(seen);
	auto pred = [](int const &x) { return x <= 0; };
	CHECK(t.max_right(0, pred) == 1);
}

TEST_CASE("Derived beats rule reads const summary: 3-F9") {
	atl::segment_tree_beats<atl::beats::mod_sum<int>, atl::beats::assign<int>> t(1);
	t.apply_derived(0, 1, derived_rule{});
	CHECK(t.element(0) == 7);
}

TEST_CASE("Rollback checks the stored token: 3-F10") {
	using Good = atl::by_rollback<save_ref, restore_moved>;
	using Bad = atl::by_rollback<save_ref, restore_lvalue>;
	static_assert(atl::restore_mode<Good, int>);
	static_assert(!atl::restore_mode<Bad, int>);
	int state = 5;
	Good mode{};
	atl::detail::rollback_frames<int, save_ref, restore_moved> frames(state, mode, 1);
	frames.push();
	++state;
	frames.pop();
	CHECK(state == 5);
}

TEST_CASE("Time callbacks receive fresh ID values: 3-F12") {
	std::array<atl::item_lifetime, 0> life{};
	int state = 0, dense = 0, sparse = 0;
	auto insert = [](int &, atl::uint32 &&) {};
	atl::time_divide_and_conquer(state, 10, life, insert, time_visitor{&dense});
	atl::time_divide_and_conquer(state, 10, life, insert, time_visitor{&sparse}, [](atl::uint32 &&t) { return t == 3; });
	CHECK(dense == 1);
	CHECK(sparse == 1);
}

TEST_CASE("Hash equality is const during insertion: 4-F8") { CHECK(hash_const_calls()); }

TEST_CASE("Exact move-only keys remain lookup keys: 4-F10") {
	using K = std::unique_ptr<int>;
	atl::btree_set<K, std::less<K>> s;
	auto key = std::make_unique<int>(42);
	auto *raw = key.get();
	s.insert(std::move(key));
	K const missing;
	CHECK_FALSE(s.contains(missing));
	CHECK(s.rank(missing) == 0);
	CHECK(s.next(missing)->key.get() == raw);
}

TEST_CASE("Fold query and child callback constraints match their bodies: 4-F12, 4-F13") {
	using M = atl::btree_map<int, std::unique_ptr<int>, std::less<>, pointer_add>;
	static_assert(!copying_fold<M>);
	static_assert(child_visitor<const_id_visit>);
	static_assert(!child_visitor<rvalue_id_visit>);
	atl::detail::hashed_child_pool<child_node> p;
	p.for_each(decltype(p)::nil, const_id_visit{});
}

TEST_CASE("Map updates materialize the mapped type: 5-F2, 6-F15") {
	atl::treap_map<int, converted_value> a;
	auto update = [](converted_value const &) { return 42u; };
	CHECK(a.update(1, update).x == 42);
	CHECK(a.update(1, update).x == 42);
	atl::splay_map<int, converted_value> b;
	b.insert(1, converted_value{2});
	CHECK(b.update(1, update).x == 42);
}

TEST_CASE("Treap union copies const keys: 5-F3") {
	atl::treap_set<tricky_key, tricky_less> a;
	auto b = a.sibling();
	a.insert(tricky_key{});
	b.insert(tricky_key{});
	tricky_key::armed = true;
	a.merge_union(std::move(b));
	tricky_key::armed = false;
	CHECK(a.size() == 1);
	CHECK(b.empty());
}

TEST_CASE("Treap split and store categories agree: 5-F13, 5-F14") {
	static_assert(atl::detail::treap_store<treap_store>);
	treap_store s;
	auto root = atl::detail::treap_base::merge(s, 1, 2);
	CHECK(std::as_const(s).size(root) == 2);
	auto [l, r] = atl::detail::treap_base::split(s, root, [](treap_store &, atl::uint32 &&) { return true; });
	CHECK(std::as_const(s).size(l) == 2);
	CHECK(r == 0);
}

TEST_CASE("Splay callbacks cannot change traversal IDs: 6-F4") {
	atl::splay_links s;
	auto a = s.add_node();
	auto b = s.add_node();
	s.set_child(b, false, a);
	s.set_parent(a, b);
	int count = 0;
	atl::splay_engine::for_each(s, b, [&](auto &&id) {++count; id=b; });
	CHECK(count == 2);
	auto root = atl::splay_engine::descend(s, b, [](atl::uint32 &&) { return atl::splay_step::left; });
	CHECK(root == a);
}

TEST_CASE("Splay uses bool sides and const accessors: 6-F10, 6-F11") {
	splay_store s;
	auto a = s.add_node();
	auto b = s.add_node();
	s.set_child(b, false, a);
	s.set_parent(a, b);
	s.pull(b);
	CHECK(atl::splay_engine::splay_at(s, b, 0) == a);
	auto ids = std::views::iota(1, 2) | std::views::transform([](int n) { return id_value{static_cast<atl::uint32>(n)}; });
	atl::splay_links links;
	links.add_node();
	CHECK(atl::splay_engine::build_balanced(links, ids) == 1);
}

TEST_CASE("Heaps compare const elements and accept member orders: 8-F8, 8-F12") {
	atl::persistent_heap<int, operand_order> p;
	auto q = p.push(1).push(9);
	CHECK(q.top() == 9);
	atl::meldable_heap_forest<int, operand_order> h(1);
	h.push(0, 1);
	h.push(0, 9);
	CHECK(h.top(0) == 9);
	atl::persistent_heap<number, decltype(&number::before)> mp(&number::before);
	CHECK(mp.push(number{1}).push(number{9}).top().x == 9);
	atl::meldable_heap_forest<number, decltype(&number::before)> mh(1, &number::before);
	mh.push(0, number{1});
	mh.push(0, number{9});
	CHECK(mh.top(0).x == 9);
	std::array<number, 2> values{{{3}, {4}}};
	atl::persistent_sequence<number> seq(values);
	number::total = 0;
	seq.for_each(&number::visit);
	CHECK(number::total == 7);
	atl::persistent_segment_tree<number, decltype(&number::combine)> tree(values, number{}, &number::combine);
	CHECK(decltype(tree)::descend(tree, tree, &number::before) == 1);
}

TEST_CASE("Persistent sequence converts promoted composition results: 8-F11") {
	using F = std::uint8_t;
	auto mapping = [](F f, int x) { return f ? -x : x; };
	atl::persistent_sequence seq(std::array{1, 2, 3}, 0, F{0}, std::plus<int>{}, mapping, std::bit_xor<>{});
	auto changed = seq.apply(0, 3, F{1});
	CHECK(changed.fold(0, 2) == -3);
}

TEST_CASE("Disabled lazy heap slots do not instantiate callables: 8-F14") {
	atl::meldable_heap_forest<int, std::less<>, void, void, void> h(1);
	h.push(0, 8);
	CHECK(h.top(0) == 8);
}

TEST_CASE("Top reversal accepts member functions: 10-F9") {
	atl::top_tree t(1, 7, path{}, 0, [](path a, path b) { return path{a.sum + b.sum}; }, std::plus<int>{}, [](int light, int value) { return path{light + value}; }, [](path p) { return p.sum; }, &path::reversed);
	t.make_root(0);
	CHECK(t.fold(0, 0).sum == 7);
}

TEST_CASE("Shared algebra preserves exact result references and const overloads") {
	converted_value left{20}, right{0};
	auto reference = [](converted_value const &a, converted_value const &) -> converted_value const & { return a; };
	static_assert(std::same_as<decltype(atl::detail::invoke_algebra<converted_value>(reference, left, right)), converted_value const &>);
	CHECK(std::addressof(atl::detail::invoke_algebra<converted_value>(reference, left, right)) == std::addressof(left));
	atl::coordinate_compression<int, operand_order> c(std::array{3, 1, 2, 1}, std::identity{}, operand_order{});
	CHECK(c.rank(2) == 1);
	atl::persistent_heap<int, copy_order> default_order;
	CHECK(default_order.push(7).top() == 7);
}

TEST_CASE("Move-only operations and const predicates remain usable") {
	auto operation = [owned = std::make_unique<unsigned>(0)](unsigned const &a, unsigned const &b) { return a | b | *owned; };
	atl::segment_tree t(std::array{1u, 1u}, 0u, std::move(operation));
	CHECK(t.fold() == 1);

	/** @brief Search predicates run on const summaries as named lvalues. */
	struct predicate {
		bool operator()(unsigned const &x) & { return x <= 1; }

		bool operator()(unsigned &) & = delete;
		bool operator()(unsigned const &) && = delete;
	};

	CHECK(t.max_right(0, predicate{}) == 2);
	CHECK(t.min_left(2, predicate{}) == 0);
}

TEST_CASE("Convertible summaries reach every tree's storage") {
	auto mapping = [](unsigned const &f, converted_value const &v) { return f | v.x; };
	atl::lazy_segment_tree lazy(2, converted_value{}, 0u, converted_or{}, mapping, std::bit_or<>{});
	lazy.apply(0, 2, 20u);
	CHECK(lazy.fold().x == 20);
	atl::dual_segment_tree dual(2, converted_value{}, 0u, mapping, std::bit_or<>{});
	dual.apply(0, 2, 20u);
	CHECK(dual.at(0).x == 20);
	atl::dynamic_segment_tree dynamic(2, converted_value{}, converted_or{});
	dynamic.set(0, converted_value{20});
	CHECK(dynamic.fold().x == 20);
	atl::persistent_segment_tree persistent(std::array{converted_value{20}, converted_value{0}}, converted_value{}, converted_or{});
	CHECK(persistent.fold().x == 20);
	atl::persistent_lazy_segment_tree tagged(std::array{converted_value{0}, converted_value{0}}, converted_value{}, 0u, converted_or{}, mapping, std::bit_or<>{});
	CHECK(tagged.apply(0, 2, 20u).fold().x == 20);
}

TEST_CASE("Forest algebra uses the same const operand contract") {
	atl::link_cut_tree links(2, 0u, const_or{});
	links.set(0, 1u);
	links.set(1, 1u);
	links.link(0, 1);
	CHECK(links.fold(0, 1) == 1u);
	atl::euler_tour_tree tours(2, 0u, const_or{});
	tours.set(0, 1u);
	tours.set(1, 1u);
	tours.link(0, 1);
	CHECK(tours.component_fold(0) == 1u);
}

TEST_CASE("Aggregate assignment already handles throwing operation moves: 2-F10") {
	atl::aggregate_queue source(0, throwing_move_add{}), queue(0, throwing_move_add{});
	atl::aggregate_deque other(0, throwing_move_add{}), deque(0, throwing_move_add{});
	source.push_back(99);
	queue.push_back(7);
	other.push_back(99);
	deque.push_back(7);
	throwing_move_add::fail = true;
	CHECK_NOTHROW(queue = source);
	CHECK_NOTHROW(deque = other);
	throwing_move_add::fail = false;
	CHECK(queue.fold() == 99);
	CHECK(deque.fold() == 99);
	auto move_only = [p = std::make_unique<int>(0)](int a, int b) { return a + b + *p; };
	using Q = atl::aggregate_queue<int, decltype(move_only)>;
	using D = atl::aggregate_deque<int, decltype(move_only)>;
	static_assert(!std::is_copy_assignable_v<Q>);
	static_assert(!std::is_copy_assignable_v<D>);
}

TEST_CASE("Position fills receive the value categories checked by their concept") {
	auto fill = [](std::size_t &&lo, std::size_t &&hi) { return static_cast<unsigned>(hi - lo); };
	auto mapping = [](unsigned, unsigned value) { return value; };
	atl::dynamic_lazy_segment_tree tree(4, 0u, 0u, std::plus<unsigned>{}, mapping, std::plus<unsigned>{}, fill);
	CHECK(tree.fold() == 4u);
	CHECK(tree.fold(1, 3) == 2u);
}

namespace review_regressions {
	/** @brief A max returning a reference into operands converted from the stored `int`. */
	struct long_max {
		constexpr long const &operator()(long const &a, long const &b) const { return (std::max)(a, b); }
	};

	constexpr bool converted_reference_build() {
		std::array values{3, 7, 5};
		atl::sparse_table<int, long_max> table(values, long_max{});
		return table.fold(0, 3) == 7;
	}

	static_assert(converted_reference_build());

	/** @brief An element that counts copies, for a by-value heap shift. */
	struct counted {
		int n = 0;					  ///< Payload.
		static inline int copies = 0; ///< Copy constructions and assignments.

		constexpr counted(int x = 0) : n(x) {}

		counted(counted const &o) : n(o.n) { ++copies; }

		counted(counted &&o) noexcept : n(o.n) {}

		counted &operator=(counted const &o) {
			n = o.n;
			++copies;
			return *this;
		}

		counted &operator=(counted &&o) noexcept {
			n = o.n;
			return *this;
		}
	};
}

TEST_CASE("Queries are not moved from between comparisons") {
	using key = std::shared_ptr<int>;
	auto make_key = [](int n) { return std::make_shared<int>(n); };
	auto less = [](key a, key b) { return (a ? *a : -1) < (b ? *b : -1); };
	std::vector<key> universe{make_key(1), make_key(2), make_key(3)};
	std::array input{4};
	auto queries = input | std::views::transform(make_key);
	std::vector<atl::uint32> search, merge;
	atl::detail::ranks_by_search(universe, less, queries, search);
	atl::detail::ranks_by_merge(universe, less, queries, merge);
	CHECK(search == std::vector<atl::uint32>{3});
	CHECK(merge == std::vector<atl::uint32>{3});
}

TEST_CASE("A by-value heap shift moves the stored element") {
	using review_regressions::counted;
	auto order = [](counted const &a, counted const &b) { return a.n < b.n; };
	auto shift_by = [](int s, counted v) { return counted(v.n + s); };
	atl::meldable_heap_forest<counted, decltype(order), int, decltype(shift_by), std::plus<int>> heaps(1, order, 0, shift_by, std::plus<int>{});
	heaps.push(0, counted(5));
	heaps.push(0, counted(9));
	counted::copies = 0;
	heaps.add_to_all(0, 7);
	CHECK(heaps.pop(0).n == 16);
	CHECK(heaps.top(0).n == 12);
	CHECK(counted::copies == 0);
}

TEST_CASE("An expiring heap hands its comparator out by value") {
	using heap = atl::indexed_d_ary_heap<int>;
	static_assert(std::is_reference_v<decltype(std::declval<heap const &>().key_comp())>);
	static_assert(!std::is_reference_v<decltype(heap{}.key_comp())>);
}
