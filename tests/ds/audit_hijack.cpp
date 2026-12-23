#include <atl/ds/aggregate_deque.hpp>
#include <atl/ds/aggregate_queue.hpp>
#include <atl/ds/btree_map.hpp>
#include <atl/ds/coordinate_compression.hpp>
#include <atl/ds/detail/edge_id_table.hpp>
#include <atl/ds/direct_rmq.hpp>
#include <atl/ds/dynamic_lazy_segment_tree.hpp>
#include <atl/ds/dynamic_li_chao_tree.hpp>
#include <atl/ds/dynamic_segment_tree.hpp>
#include <atl/ds/flat_hash_map.hpp>
#include <atl/ds/flat_hash_set.hpp>
#include <atl/ds/lazy_segment_tree.hpp>
#include <atl/ds/li_chao_tree.hpp>
#include <atl/ds/link_cut_tree.hpp>
#include <atl/ds/meldable_heap_forest.hpp>
#include <atl/ds/persistent_array.hpp>
#include <atl/ds/persistent_heap.hpp>
#include <atl/ds/persistent_list.hpp>
#include <atl/ds/persistent_vector.hpp>
#include <atl/ds/radix_heap.hpp>
#include <atl/ds/rollback_weighted_dsu.hpp>
#include <atl/ds/segment_tree.hpp>
#include <atl/ds/segment_tree_beats.hpp>
#include <atl/ds/splay_map.hpp>
#include <atl/ds/splay_sequence.hpp>
#include <atl/ds/subtree_link_cut_tree.hpp>
#include <atl/ds/time_divide_and_conquer.hpp>
#include <atl/ds/top_tree.hpp>
#include <atl/ds/treap_map.hpp>
#include <atl/ds/treap_sequence.hpp>
#include <array>
#include <catch2/catch.hpp>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <ranges>
#include <utility>
#include <vector>

namespace hijack {
	struct value {
		std::int64_t data = 0; ///< Payload, wide enough to select split DSU storage.

		constexpr auto operator<=>(value const &) const = default;
		value *operator&() = delete;
		value const *operator&() const = delete;

		friend constexpr value operator+(value a, value b) { return {a.data + b.data}; }

		friend constexpr value operator-(value a, value b) { return {a.data - b.data}; }

		friend constexpr value operator*(value a, value b) { return {a.data * b.data}; }
	};

	template<typename T>
	void operator&(T &) = delete;
	template<typename T>
	void operator&(std::pair<value, T> &) = delete;
	template<typename T>
	void operator&(std::pair<value, T> const &) = delete;
	template<typename T>
	void operator,(T &&, value const &) = delete;
	template<typename T>
	void operator,(value const &, T &&) = delete;

	inline int negations = 0;

	struct boolean {
		bool data; ///< The contextual Boolean value.

		constexpr operator bool() const { return data; }

		bool operator!() const {
			++negations;
			return !data;
		}
	};

	template<typename T>
	void operator&&(T &&, boolean) = delete;
	template<typename T>
	void operator&&(boolean, T &&) = delete;
	template<typename T>
	void operator||(T &&, boolean) = delete;
	template<typename T>
	void operator||(boolean, T &&) = delete;

	// Comparator results reach standard sorts, which may combine them with && themselves, so
	// they get a plain Boolean type; boolean (with poisoned && and ||) checks atl's own code.
	struct ordering {
		bool data; ///< The contextual Boolean value.

		constexpr operator bool() const { return data; }
	};

	struct less {
		template<typename T>
		constexpr ordering operator()(T const &a, T const &b) const { return {a < b}; }
	};

	struct equal {
		constexpr boolean operator()(value a, value b) const { return {a == b}; }
	};

	struct coordinate {
		int data = 0; ///< Position on a sparse Li Chao domain.

		friend constexpr boolean operator==(coordinate a, coordinate b) { return {a.data == b.data}; }

		friend constexpr boolean operator!=(coordinate a, coordinate b) { return {a.data != b.data}; }

		friend constexpr ordering operator<(coordinate a, coordinate b) { return {a.data < b.data}; }

		friend constexpr ordering operator>(coordinate a, coordinate b) { return {a.data > b.data}; }

		friend constexpr ordering operator<=(coordinate a, coordinate b) { return {a.data <= b.data}; }

		friend constexpr ordering operator>=(coordinate a, coordinate b) { return {a.data >= b.data}; }
	};

	struct line {
		int slope = 0;	   ///< Slope of a sparse-domain line.
		int intercept = 0; ///< Value at coordinate zero.

		constexpr int operator()(coordinate x) const { return slope * x.data + intercept; }
	};

	struct hash {
		constexpr std::size_t operator()(value a) const noexcept { return std::size_t(a.data); }
	};

	struct plus {
		constexpr value operator()(value a, value b) const { return a + b; }
	};

	struct negate {
		constexpr value operator()(value a) const { return {-a.data}; }
	};

	struct limit {
		constexpr boolean operator()(value a) const { return {a.data <= 3}; }
	};

	struct mapping {
		constexpr value operator()(int, value a) const { return a; }
	};

	struct tag {
		int data = 0; ///< Identity-only lazy tag.

		friend constexpr boolean operator==(tag a, tag b) { return {a.data == b.data}; }

		friend constexpr boolean operator!=(tag a, tag b) { return {a.data != b.data}; }
	};

	struct tag_mapping {
		constexpr value operator()(tag, value a) const { return a; }
	};

	struct tag_path {
		constexpr value operator()(tag, tag, value a) const { return a; }
	};

	struct tag_compose {
		constexpr tag operator()(tag, tag) const { return {}; }
	};

	struct fill {
		constexpr value operator()(std::size_t) const { return {}; }
	};

	struct fallible_mapping {
		constexpr bool operator()(int, value &) const { return true; }
	};

	struct add_vertex {
		constexpr value operator()(value a, value b) const { return a + b; }
	};

	struct add_edge {
		constexpr value operator()(value a) const { return a; }
	};

	struct compose {
		constexpr int operator()(int, int) const { return 0; }
	};

	// Fixed element parameters make these better matches than the internal templates.
	template<typename R>
	void forward_element(value &) = delete;
	template<typename R>
	void forward_element(value const &) = delete;
	template<typename R>
	void forward_element(value &&) = delete;
	template<typename R, typename T>
	void forward_element(std::pair<value, T> &) = delete;
	template<typename R, typename T>
	void forward_element(std::pair<value, T> &&) = delete;
	template<typename Op>
	void aggregate_combine(Op const &, value const &, value const &) = delete;
	template<typename C, typename R>
	void ranks_by_sorted_merge_suffix(std::vector<value> const &, C &, R &&, std::vector<atl::uint32> &) = delete;
	void fits_on(atl::linear_function<value> const &, value const &, value const &) = delete;
	template<typename... A>
	void lifetime_bounds(A &&...) = delete;
	template<typename... A>
	void walk_time_tree(A &&...) = delete;
	template<typename... A>
	void for_each_cover_node(A &&...) = delete;
	template<typename... A>
	void time_divide_and_conquer(A &&...) = delete;
	template<typename... A>
	void add_overflows(A &&...) = delete;
	template<typename... A>
	void sub_overflows(A &&...) = delete;
	template<typename... A>
	void mul_overflows(A &&...) = delete;
	template<typename... A>
	void beats_add(A &&...) = delete;

	struct iterator {
		value const *current = nullptr; ///< Position in a hostile input range.
		using value_type = value;
		using difference_type = std::ptrdiff_t;
		using iterator_concept = std::forward_iterator_tag;

		value const &operator*() const { return *current; }

		iterator &operator++() {
			++current;
			return *this;
		}

		iterator operator++(int) {
			auto old = *this;
			++*this;
			return old;
		}

		boolean operator==(iterator const &other) const { return {current == other.current}; }

		boolean operator!=(iterator const &other) const { return {current != other.current}; }
	};

	template<typename T>
	void operator,(T &&, iterator const &) = delete;
	template<typename T>
	void operator,(iterator const &, T &&) = delete;

	struct lifetime {
		std::size_t begin; ///< First active time.
		std::size_t end;   ///< First inactive time.
	};

	void lifetime_bounds(lifetime const &) = delete;

	struct insert {
		void operator()(int &s, atl::uint32) const { ++s; }
	};

	struct visit {
		std::vector<int> *seen; ///< Values observed at each time.

		void operator()(int &s, atl::uint32 t) const { (*seen)[t] = s; }
	};

	template<typename Frames>
	void walk_time_tree(Frames &, atl::uint32, std::vector<atl::uint32> const &, std::vector<atl::uint32> const &, std::vector<atl::uint8> const &, insert &, visit &) = delete;

	template<typename Lifetimes, typename Mode>
	void time_divide_and_conquer(int &, std::size_t, Lifetimes const &, insert, visit, atl::every_time, Mode) = delete;

	struct store {
		std::array<std::array<atl::uint32, 2>, 5> children{}; ///< Child links.
		std::array<atl::uint32, 5> parents{};				  ///< Parent links.
		std::array<atl::uint32, 5> sizes{};					  ///< Subtree sizes.
		bool fail = false;									  ///< Throw on the next aggregate pull.

		atl::uint32 child(atl::uint32 x, bool d) const { return children[x][d]; }

		atl::uint32 parent(atl::uint32 x) const { return parents[x]; }

		atl::uint32 size(atl::uint32 x) const { return sizes[x]; }

		void set_child(atl::uint32 x, bool d, atl::uint32 c) { children[x][d] = c; }

		void set_parent(atl::uint32 x, atl::uint32 p) { parents[x] = p; }

		void push(atl::uint32) {}

		void recover_pull(atl::uint32 x) { sizes[x] = 1 + sizes[children[x][0]] + sizes[children[x][1]]; }

		void pull(atl::uint32 x) {
			if (std::exchange(fail, false)) throw 7;
			recover_pull(x);
		}
	};

	void splay_is_root(store &, atl::uint32) = delete;
	void splay_pull(store &, atl::uint32) = delete;
	void splay_rotate_up(store &, atl::uint32) = delete;
	void splay_recover_root(store &, atl::uint32) = delete;
	void splay_recover_tree(store &, atl::uint32) = delete;
	void splay_push_path_with(store &, atl::uint32, std::vector<atl::uint32> &) = delete;
}

TEST_CASE("audit hijack: aggregates and coordinates", "[audit][hijack]") {
	using namespace hijack;
	std::array input{value{3}, value{1}, value{2}, value{1}};
	atl::coordinate_compression<value, less> c(input, std::identity{}, less{});
	CHECK(c.size() == 3);
	CHECK(c.contains(value{2}));
	CHECK(c.ranks(input) == std::vector<atl::uint32>{2, 0, 1, 0});
	std::vector<atl::uint32> ranks;
	std::vector<value> universe(c.begin(), c.end());
	less order;
	atl::detail::ranks_by_sorted_merge(universe, order, input, ranks);
	CHECK(ranks == std::vector<atl::uint32>{2, 0, 1, 0});
	auto compressed = atl::compress(input, std::identity{}, less{});
	CHECK(compressed.ranks.size() == input.size());
	auto moved_coordinates = std::move(c);
	CHECK(moved_coordinates.rank(value{2}) == 1);
	atl::aggregate_queue<value, plus> q(value{}, plus{});
	atl::aggregate_deque<value, plus> d(value{}, plus{});
	for (auto x : input) {
		q.push_back(x);
		d.push_back(x);
	}
	CHECK(q.fold().data == 7);
	CHECK(d.fold().data == 7);
	q.pop_front();
	d.pop_front();
	d.push_front(value{4});
	CHECK(q.fold().data == 4);
	auto moved_queue = std::move(q);
	CHECK(moved_queue.fold().data == 4);
	CHECK(d.fold().data == 8);
	auto moved = std::move(d);
	CHECK(moved.fold().data == 8);
	CHECK(atl::detail::evaluates_on(atl::linear_function<value>{{1}, {2}}, value{0}, value{3}));
}

TEMPLATE_TEST_CASE("audit hijack: mapped addresses and ordered folds", "[audit][hijack]",
				   (atl::btree_map<hijack::value, hijack::value, hijack::less, hijack::plus>),
				   (atl::treap_map<hijack::value, hijack::value, hijack::less, hijack::plus>),
				   (atl::splay_map<hijack::value, hijack::value, hijack::less, hijack::plus>)) {
	using hijack::value;
	TestType m(value{}, hijack::plus{}, hijack::less{});
	m.insert(value{1}, value{2});
	m.insert(value{2}, value{3});
	REQUIRE(m.find(value{1}) != nullptr);
	CHECK(m.find(value{1})->data == 2);
	CHECK(m.fold().data == 5);
	int count = 0;
	m.for_each([&](auto const &...) { ++count; });
	CHECK(count == 2);
	auto moved = std::move(m);
	CHECK(moved.find(value{2})->data == 3);
}

TEST_CASE("audit hijack: hash equality and iterator addresses", "[audit][hijack]") {
	using namespace hijack;
	atl::flat_hash_map<value, value, hash, equal> m;
	m.insert(value{1}, value{2});
	CHECK(m.contains(value{1}));
	CHECK(m.find(value{1})->second.data == 2);
	CHECK(m.begin()->second.data == 2);
	auto const &cm = m;
	CHECK(cm.begin()->first.data == 1);
	atl::flat_hash_set<value, hash, equal> s;
	s.insert(value{3});
	CHECK(s.contains(value{3}));
	CHECK(s.begin()->data == 3);
	auto moved = std::move(s);
	CHECK(moved.contains(value{3}));
	atl::detail::integer_key_table<value> table;
	table.insert_entry(1, value{7});
	CHECK(table.entry_value(1)->data == 7);
	CHECK(std::as_const(table).entry_value(1)->data == 7);
	auto moved_map = std::move(m);
	CHECK(moved_map.find(value{1})->second.data == 2);
	auto moved_table = std::move(table);
	CHECK(moved_table.entry_value(1)->data == 7);
}

TEMPLATE_TEST_CASE("audit hijack: persistent range comma and element addresses", "[audit][hijack]",
				   (atl::persistent_array<hijack::value, 2>), (atl::semi_persistent_array<hijack::value, 2>),
				   (atl::persistent_list<hijack::value>), (atl::persistent_vector<hijack::value, 2>),
				   (atl::semi_persistent_vector<hijack::value, 2>)) {
	std::array input{hijack::value{1}, hijack::value{2}, hijack::value{3}, hijack::value{4}, hijack::value{5}};
	auto range = std::ranges::subrange(hijack::iterator{input.data()}, hijack::iterator{input.data() + input.size()}, input.size());
	TestType original(range);
	CHECK(original[3].data == 4);
	auto changed = original.set(3, hijack::value{7});
	CHECK(changed[3].data == 7);
	CHECK(original[3].data == 4);
	if constexpr (requires { original.begin(); }) {
		CHECK(original.begin()->data == 1);
		int total = 0;
		for (auto x : original) total += int(x.data);
		CHECK(total == 15);
	}

	if constexpr (requires { original.concat(original); }) {
		auto joined = original.concat(original);
		CHECK(joined[7].data == 3);
		auto cut = joined.slice(1, 8).insert(2, hijack::value{9});
		CHECK(cut[2].data == 9);
	}
	auto moved = std::move(changed);
	CHECK(moved[3].data == 7);
}

TEST_CASE("audit hijack: sequence and forest range forwarding", "[audit][hijack]") {
	using namespace hijack;
	std::array input{value{1}, value{2}, value{3}};
	atl::splay_sequence<value, plus> s(input, value{}, plus{});
	s.insert(1, value{4});
	CHECK(s.fold().data == 10);
	CHECK(s.max_right(0, limit{}) == 1);
	auto moved = std::move(s);
	CHECK(moved.at(1).data == 4);
	std::vector<std::pair<value, value>> entries{{{1}, {2}}, {{3}, {4}}};
	atl::splay_map<value, value, less> map(atl::sorted_unique, entries, less{});
	CHECK(map.find(value{3})->data == 4);
	atl::link_cut_tree<value, plus> tree(input, value{}, plus{});
	tree.link(0, 1);
	tree.link(1, 2);
	CHECK(tree.fold(0, 2).data == 6);
	auto moved_tree = std::move(tree);
	CHECK(moved_tree.fold(0, 2).data == 6);
	atl::subtree_link_cut_tree<value, plus, negate> subtree(input, value{}, plus{}, negate{});
	subtree.link(0, 1);
	CHECK(subtree.fold(0, 1).data == 3);
	auto moved_subtree = std::move(subtree);
	CHECK(moved_subtree.fold(0, 1).data == 3);
	atl::top_tree<value, value, value, plus, plus, add_vertex, add_edge, atl::commutative_fold_t> top(input, value{}, value{});
	top.link(0, 1);
	top.link(1, 2);
	CHECK(top.fold(0, 2).data == 6);
	auto moved_top = std::move(top);
	CHECK(moved_top.fold(0, 2).data == 6);
}

TEST_CASE("audit hijack: heap construction, predicates, and rollback comma", "[audit][hijack]") {
	using namespace hijack;
	std::array input{value{1}, value{3}, value{2}};
	atl::persistent_heap<value, less> heap(input, less{});
	CHECK(heap.top().data == 3);
	CHECK(heap.push(value{4}).pop().top().data == 3);
	auto moved_heap = std::move(heap);
	CHECK(moved_heap.top().data == 3);
	atl::addressable_meldable_heap_forest<value, less> forest(1, less{});
	auto handle = forest.push(0, value{1});
	forest.promote(0, handle, value{4});
	CHECK(forest.pop(0).data == 4);
	auto moved_forest = std::move(forest);
	moved_forest.push(0, value{5});
	CHECK(moved_forest.top(0).data == 5);
	atl::rollback_weighted_dsu<value, plus, negate> dsu(3, value{}, plus{}, negate{});
	dsu.unite(0, 1, value{4});
	CHECK(dsu.difference(0, 1)->data == 4);
	dsu.undo();
	CHECK_FALSE(dsu.same(0, 1));
	auto moved_dsu = std::move(dsu);
	moved_dsu.unite(0, 1, value{6});
	CHECK(moved_dsu.difference(0, 1)->data == 6);
	atl::radix_heap<unsigned, value> radix;
	radix.push(1, value{2});
	radix.push(2, value{3});
	auto accepts = [](auto const &entry) -> boolean { return {entry.second.data == 3}; };
	auto moved_radix = std::move(radix);
	CHECK(moved_radix.pop_valid(accepts)->second.data == 3);
}

TEST_CASE("audit hijack: time tree and splay recovery", "[audit][hijack]") {
	std::array lifetimes{hijack::lifetime{0, 2}, hijack::lifetime{1, 3}};
	int state = 0;
	std::vector<int> seen(3);
	atl::time_divide_and_conquer(state, 3, lifetimes, hijack::insert{}, hijack::visit{&seen}, atl::by_copy);
	CHECK(seen == std::vector<int>{1, 2, 1});

	CHECK(state == 0);
	// Call the primary overload too: a poisoned forwarding call must not mask the time-tree checks.
	atl::time_divide_and_conquer(state, 3, lifetimes, hijack::insert{}, hijack::visit{&seen}, atl::every_time{}, atl::by_copy);
	CHECK(seen == std::vector<int>{1, 2, 1});
	// A temporary: MSVC reports an aggregate of empty lambdas held in a local as uninitialized (C4700).
	atl::time_divide_and_conquer(state, 3, lifetimes, hijack::insert{}, hijack::visit{&seen}, atl::every_time{},
								 atl::by_rollback{[](int s) { return s; }, [](int &s, int saved) { s = saved; }});
	CHECK(seen == std::vector<int>{1, 2, 1});
	CHECK(state == 0);
	hijack::store store;
	std::array<atl::uint32, 3> ids{1, 2, 3};
	auto root = atl::splay_engine::build_balanced(store, ids);
	atl::splay_engine::splay(store, 1);
	CHECK(store.parent(1) == 0);
	store.sizes[4] = 1;
	root = atl::splay_engine::join(store, 1, 4);
	CHECK(store.size(root) == 4);
	store.fail = true;
	CHECK_THROWS_AS(atl::splay_engine::splay(store, 3), int);
	CHECK(store.size(root) == 4);
}

TEMPLATE_TEST_CASE("audit hijack: range search Boolean operators", "[audit][hijack]",
				   (atl::segment_tree<hijack::value, hijack::plus>),
				   (atl::lazy_segment_tree<hijack::value, int, hijack::plus, hijack::mapping, hijack::compose>),
				   (atl::segment_tree_beats<hijack::value, int, hijack::plus, hijack::fallible_mapping, hijack::compose>),
				   (atl::treap_sequence<hijack::value, hijack::plus>)) {
	using namespace hijack;
	std::array input{value{1}, value{2}, value{3}};
	auto tree = [&] {
		if constexpr (std::constructible_from<TestType, decltype(input) &, value, plus>)
			return TestType(input, value{}, plus{});
		else
			return TestType(input, value{}, 0, plus{}, typename std::conditional_t<std::same_as<TestType, atl::segment_tree_beats<value, int, plus, fallible_mapping, compose>>, fallible_mapping, mapping>{}, compose{});
	}();
	negations = 0;
	CHECK(tree.max_right(0, limit{}) == 2);
	if constexpr (requires { tree.min_left(3, limit{}); }) CHECK(tree.min_left(3, limit{}) == 2);
	CHECK(negations == 0);
	CHECK(tree.fold(0, 3).data == 6);
	auto moved = std::move(tree);
	CHECK(moved.fold(0, 3).data == 6);
}

TEST_CASE("audit hijack: sparse searches and RMQ", "[audit][hijack]") {
	using namespace hijack;
	atl::dynamic_segment_tree<value, plus> tree(3, value{}, plus{});
	tree.set(0, value{1});
	tree.set(1, value{2});
	tree.set(2, value{3});
	negations = 0;
	CHECK(tree.max_right(0, limit{}) == 2);
	if constexpr (requires { tree.min_left(3, limit{}); }) CHECK(tree.min_left(3, limit{}) == 2);
	CHECK(negations == 0);
	atl::dynamic_lazy_segment_tree<value, int, plus, mapping, compose, fill> lazy(3, value{}, 0, plus{}, mapping{}, compose{}, fill{});
	lazy.set(0, value{1});
	lazy.set(1, value{2});
	lazy.set(2, value{3});
	CHECK(lazy.max_right(0, limit{}) == 2);
	CHECK(negations == 0);
	std::array input{value{3}, value{1}, value{2}};
	atl::direct_rmq<value, less> rmq(input, less{});
	CHECK(rmq.position(0, 3) == 1);
	auto moved_rmq = std::move(rmq);
	CHECK(moved_rmq.position(1, 3) == 1);
	auto moved_sparse = std::move(tree);
	CHECK(moved_sparse.fold(0, 3).data == 6);
	auto moved = std::move(lazy);
	CHECK(moved.fold(0, 3).data == 6);
	atl::beats_segment_tree<int> beats(std::array{1, 2, 3});
	auto predicate = [](auto const &v) -> boolean { return {v.sum <= 3}; };
	negations = 0;
	CHECK(beats.max_right(0, predicate) == 2);
	CHECK(beats.min_left(3, predicate) == 2);
	auto moved_beats = std::move(beats);
	CHECK(moved_beats.sum(0, 3) == 6);
	CHECK(negations == 0);
}

TEMPLATE_TEST_CASE("audit hijack: Li Chao comparator logical operators", "[audit][hijack]",
				   (atl::li_chao_tree<int, hijack::less>), (atl::dynamic_li_chao_tree<int, hijack::less>)) {
	TestType tree(0, 8, hijack::less{});
	tree.insert(1, 2);
	tree.insert(-1, 9);
	tree.insert(2, 0, 1, 7);
	CHECK(tree.query(0) == 2);
	CHECK(tree.query(4) == 5);
	auto moved = std::move(tree);
	CHECK(moved.query(7) == 2);
}

TEST_CASE("audit hijack: top tree tag equality results", "[audit][hijack]") {
	using namespace hijack;
	std::array input{value{1}, value{2}, value{3}};
	atl::top_tree<value, value, value, plus, plus, add_vertex, add_edge, atl::commutative_fold_t,
				  tag, tag_mapping, tag_path, tag_mapping, tag_compose>
		tree(input, value{}, value{}, plus{}, plus{}, add_vertex{}, add_edge{}, tag{});
	tree.link(0, 1);
	tree.link(1, 2);
	tree.apply(0, 2, tag{});
	CHECK(tree.fold(0, 2).data == 6);
}

TEST_CASE("audit hijack: sparse Li Chao coordinate comparison results", "[audit][hijack]") {
	using namespace hijack;
	atl::li_chao_tree<coordinate, less, line> tree(std::vector<coordinate>{{0}, {4}, {7}}, less{});
	tree.insert(line{1, 2});
	tree.insert(line{-1, 9});
	negations = 0;
	CHECK(tree.query(coordinate{4}) == 5);
	CHECK(negations == 0);
}

namespace hijack {
	struct integer {
		int data; ///< Small registered integer used to test checked helper lookup.

		constexpr integer(int x = 0) : data(x) {}

		constexpr operator int() const { return data; }
	};
}

namespace atl::traits::detail {
	template<>
	struct extended_integer<hijack::integer> {
		static constexpr bool is_signed = true;	   ///< Register a signed class integer.
		static constexpr bool is_unsigned = false; ///< Not an unsigned integer.
		using signed_type = hijack::integer;	   ///< Signed representation.
		using unsigned_type = unsigned;			   ///< Unsigned representation for checked arithmetic.
	};
}

namespace std {
	template<>
	struct numeric_limits<hijack::integer> : numeric_limits<int> {
		static constexpr hijack::integer lowest() noexcept { return {(numeric_limits<int>::lowest)()}; }

		static constexpr hijack::integer(max)() noexcept { return {(numeric_limits<int>::max)()}; }
	};
}

namespace hijack {
	void add_overflows(integer, integer, integer &) = delete;
	void sub_overflows(integer, integer, integer &) = delete;
	void mul_overflows(integer, integer, integer &) = delete;
	void beats_add(integer, integer) = delete;
	void fits_on(atl::linear_function<integer> const &, integer const &, integer const &) = delete;
	template<typename T>
	void operator,(T &&, integer const &) = delete;
	template<typename T>
	void operator,(integer const &, T &&) = delete;
}

TEST_CASE("audit hijack: registered integers protect checked helper lookup", "[audit][hijack]") {
	using hijack::integer;
	STATIC_REQUIRE(atl::integral<integer>);
	STATIC_REQUIRE(atl::detail::evaluates_on(atl::linear_function<integer>{integer{1}, integer{2}}, integer{0}, integer{3}));
	STATIC_REQUIRE(atl::detail::li_chao_width(integer{1}, integer{5}) == 4);
	STATIC_REQUIRE(atl::detail::beats_add(integer{2}, integer{3}).data == 5);
	STATIC_REQUIRE(atl::detail::beats_sub(integer{3}, integer{2}).data == 1);
	STATIC_REQUIRE(atl::detail::beats_mul(integer{2}, integer{3}).data == 6);
	STATIC_REQUIRE(atl::detail::beats_shift_value(integer{2}, integer{3}).data == 5);
	STATIC_REQUIRE(atl::detail::beats_shift_bound(integer{2}, integer{3}).data == 5);
	using summary = atl::beats::extremes<integer, integer>;
	auto merged = atl::beats::merge{}(summary::of(integer{2}), summary::of(integer{3}));
	CHECK(merged.sum.data == 5);
}
