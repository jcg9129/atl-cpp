#include <atl/ds/binary_indexed_tree.hpp>
#include <atl/ds/coordinate_compression.hpp>
#include <atl/ds/difference_fenwick.hpp>
#include <atl/ds/euler_tour_tree.hpp>
#include <atl/ds/flat_hash_map.hpp>
#include <atl/ds/flat_hash_set.hpp>
#include <atl/ds/lazy_segment_tree.hpp>
#include <atl/ds/link_cut_tree.hpp>
#include <atl/ds/persistent_array.hpp>
#include <atl/ds/persistent_lazy_segment_tree.hpp>
#include <atl/ds/persistent_list.hpp>
#include <atl/ds/persistent_segment_tree.hpp>
#include <atl/ds/persistent_sequence.hpp>
#include <atl/ds/persistent_vector.hpp>
#include <atl/ds/rollback_weighted_dsu.hpp>
#include <atl/ds/segment_tree.hpp>
#include <atl/ds/segment_tree_beats.hpp>
#include <atl/ds/splay_sequence.hpp>
#include <atl/ds/subtree_link_cut_tree.hpp>
#include <atl/ds/top_tree.hpp>
#include <atl/ds/treap_sequence.hpp>
#include <atl/ds/weighted_dsu.hpp>
#include <array>
#include <catch2/catch.hpp>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <memory>
#include <ranges>
#include <sstream>
#include <utility>
#include <vector>

namespace {
	/** @brief Equality state changes only for newly constructed policies. */
	struct equality {
		static inline int default_modulus = 100; ///< Default for subsequent objects.
		int modulus = default_modulus;			 ///< This object's stable equivalence relation.

		bool operator()(int a, int b) const { return a % modulus == b % modulus; }
	};

	/** @brief Count hash calls to distinguish a copy from a rebuild. */
	struct hash {
		static inline int calls = 0; ///< Number of policy invocations.

		std::size_t operator()(int) const noexcept {
			++calls;
			return 0;
		}
	};

	/** @brief Stateful coordinate ordering. */
	struct order {
		bool descending = false; ///< Whether larger values sort first.

		bool operator()(int a, int b) const { return descending ? a > b : a < b; }
	};

	/** @brief Sized single-pass source whose size expires at begin(). */
	struct input_values {
		mutable std::istringstream stream{"4 5 99"}; ///< Tokens, including one unused token.
		std::size_t count = 2;						 ///< Number of values supplied to a constructor.
		mutable bool started = false;				 ///< Whether iteration has started.

		auto begin() const {
			started = true;
			return std::istream_iterator<int>(stream);
		}

		auto end() const { return std::istream_iterator<int>{}; }

		std::size_t size() const { return started ? 0 : count; }
	};

	/** @brief A scalar row readable from a stream. */
	struct row : std::array<int, 1> {
		friend std::istream &operator>>(std::istream &stream, row &value) { return stream >> value[0]; }
	};

	/** @brief Input-only outer layer must be rejected by nested shape discovery. */
	struct input_rows {
		mutable std::istringstream stream{"4 5"}; ///< Single-pass rows.

		std::size_t size() const { return 2; }

		auto begin() const { return std::istream_iterator<row>(stream); }

		auto end() const { return std::istream_iterator<row>{}; }
	};

	static_assert(std::ranges::input_range<input_values> && !std::ranges::forward_range<input_values>);
	static_assert(!std::constructible_from<atl::binary_indexed_tree<int, 2>, input_rows &>);

	/** @brief Forward iterator whose difference type cannot represent the query count. */
	struct narrow_iterator {
		using value_type = int;
		using difference_type = std::int8_t;
		using iterator_concept = std::forward_iterator_tag;
		using iterator_category = std::forward_iterator_tag;
		int const *pointer{}; ///< Current query.

		int const &operator*() const { return *pointer; }

		narrow_iterator &operator++() {
			++pointer;
			return *this;
		}

		narrow_iterator operator++(int) {
			auto old = *this;
			++*this;
			return old;
		}

		bool operator==(narrow_iterator const &) const = default;
	};

	/** @brief A range that can also take the count deduction path. */
	template<typename T>
	struct size_convertible_range : std::array<T, 1> {
		operator std::size_t() const { return 1; }
	};

	/** @brief Simple lazy action for deduction checks. */
	struct mapping {
		int operator()(int tag, int value) const { return tag + value; }
	};

	/** @brief Top-tree path mapping takes two tag arguments. */
	struct path_mapping {
		int operator()(int spine, int light, int value) const { return spine + light + value; }
	};

	/** @brief A deleted move must not hide a valid copy. */
	struct copy_add {
		copy_add() = default;
		copy_add(copy_add const &) = default;
		copy_add(copy_add &&) = delete;

		int operator()(int a, int b) const { return a + b; }
	};

	/** @brief Segment-tree deduction must use the narrowing-guarded range guide. */
	template<typename R>
	concept segment_deducible = requires(R &r) { atl::segment_tree(r, 0, std::plus<>{}); };
	/** @brief Lazy-tree deduction must use the narrowing-guarded range guide. */
	template<typename R>
	concept lazy_deducible = requires(R &r) { atl::lazy_segment_tree(r, 0, 0, std::plus<>{}, mapping{}, std::plus<>{}); };
	/** @brief Both treap count guides must exclude ranges. */
	template<typename R>
	concept treap_deducible = requires(R &r) { atl::treap_sequence(r, 0, std::plus<>{}); };
	/** @brief Tagged treap deduction must also reject narrowing. */
	template<typename R>
	concept tagged_treap_deducible = requires(R &r) { atl::treap_sequence(r, 0, 0, std::plus<>{}, mapping{}, std::plus<>{}); };
	/** @brief Splay count guides must not bypass the range guide. */
	template<typename R>
	concept splay_deducible = requires(R &r) { atl::splay_sequence(r, 0, std::plus<>{}); };
	/** @brief Persistent segment-tree deduction preserves the same guard. */
	template<typename R>
	concept persistent_deducible = requires(R &r) { atl::persistent_segment_tree(r, 0, std::plus<>{}); };
	/** @brief Persistent lazy-tree deduction preserves the same guard. */
	template<typename R>
	concept persistent_lazy_deducible = requires(R &r) { atl::persistent_lazy_segment_tree(r, 0, 0, std::plus<>{}, mapping{}, std::plus<>{}); };
	/** @brief Link-cut guides must also exclude range counts. */
	template<typename R>
	concept link_deducible = requires(R &r) { atl::link_cut_tree(r, 0, std::plus<>{}); };
	/** @brief Euler-tour guides must also exclude range counts. */
	template<typename R>
	concept tour_deducible = requires(R &r) { atl::euler_tour_tree(r, 0, std::plus<>{}); };
	/** @brief Generic beats constructors obey the narrowing guard too. */
	template<typename R>
	concept beats_deducible = requires(R &r) { atl::segment_tree_beats(r, 0, 0, std::plus<>{}, mapping{}, std::plus<>{}); };
	/** @brief Subtree link-cut guides cannot use range arguments as counts. */
	template<typename R>
	concept subtree_deducible = requires(R &r) { atl::subtree_link_cut_tree(r, 0, std::plus<>{}, std::negate<>{}); };
	using wide_range = size_convertible_range<long long>;
	static_assert(!segment_deducible<wide_range> && !lazy_deducible<wide_range>);
	static_assert(!treap_deducible<wide_range> && !tagged_treap_deducible<wide_range>);
	static_assert(!splay_deducible<wide_range> && !persistent_deducible<wide_range> && !persistent_lazy_deducible<wide_range>);
	static_assert(!link_deducible<wide_range> && !tour_deducible<wide_range>);
	static_assert(!beats_deducible<wide_range> && !subtree_deducible<wide_range>);
	static_assert(segment_deducible<size_convertible_range<int>> && lazy_deducible<size_convertible_range<int>>);
	static_assert(std::same_as<decltype(atl::segment_tree(std::size_t(2), 0, std::plus<>{})), atl::segment_tree<int, std::plus<>>>);
}

TEST_CASE("range constructors preserve non-const lvalue copies", "[ds][audit]") {
	equality::default_modulus = 100;
	atl::flat_hash_set<int, hash, equality> source;
	source.insert(1);
	source.insert(2);
	atl::flat_hash_map<int, int, hash, equality> map;
	map[1] = 10;
	map[2] = 20;
	equality::default_modulus = 1;
	hash::calls = 0;
	auto const copied = decltype(source)(source);
	auto const copied_map = decltype(map)(map);
	CHECK(hash::calls == 0);
	CHECK(copied.size() == 2);
	CHECK(copied_map.size() == 2);
	CHECK(copied.contains(101));
	CHECK_FALSE(copied.contains(3));
	CHECK(copied_map.at(1) == 10);
	CHECK(copied_map.at(2) == 20);
	equality::default_modulus = 100;
	atl::coordinate_compression<int, order> coordinates(std::vector{1, 2, 3}, std::identity{}, order{true});
	decltype(coordinates) other(coordinates);
	CHECK(other[0] == 3);
	CHECK(other.rank(3) == coordinates.rank(3));
	atl::persistent_array<int> array(32, 7);
	atl::persistent_list<int> list(32, 7);
	atl::persistent_vector<int> vector(32, 7);
	decltype(array) array_copy(array);
	decltype(list) list_copy(list);
	decltype(vector) vector_copy(vector);
	CHECK(std::addressof(array[0]) == std::addressof(array_copy[0]));
	CHECK(std::addressof(list[0]) == std::addressof(list_copy[0]));
	CHECK(std::addressof(vector[0]) == std::addressof(vector_copy[0]));
}

TEST_CASE("bulk ranks support narrow iterator differences", "[ds][audit]") {
	std::array<int, 128> values{};
	auto queries = std::ranges::subrange(narrow_iterator{values.data()}, narrow_iterator{values.data() + values.size()});
	static_assert(!std::ranges::sized_range<decltype(queries)>);
	atl::coordinate_compression<int> coordinates;
	CHECK(coordinates.ranks(queries).size() == 128);
}

TEST_CASE("sized input constructors consume only their elements", "[ds][audit]") {
	SECTION("move-only stream iterator") {
		std::istringstream stream("4 5 99");
		auto input = std::views::istream<int>(stream);
		auto values = std::ranges::subrange(std::counted_iterator(input.begin(), std::ptrdiff_t(2)), std::default_sentinel);
		atl::sum_top_tree<int> tree(values);
		CHECK(tree.size() == 2);
		CHECK(tree.at(1) == 5);
		int next = 0;
		stream >> next;
		CHECK(next == 99);
	}
	SECTION("nested Fenwick scalar rows remain single-pass") {
		std::array<input_values, 2> rows;
		atl::binary_indexed_tree<int, 2> tree(rows);
		CHECK(tree.prefix_fold(2, 2) == 18);
		for (auto &values : rows) {
			int next = 0;
			values.stream >> next;
			CHECK(next == 99);
		}
	}
	SECTION("top tree size precedes begin") {
		input_values values;
		atl::sum_top_tree<int> tree(values);
		CHECK(tree.size() == 2);
		CHECK(tree.at(0) == 4);
		CHECK(tree.at(1) == 5);
		int next = 0;
		values.stream >> next;
		CHECK(next == 99);
	}
	SECTION("all generic top tree algebras read size first") {
		auto check = [](auto &&...extra) {
			input_values values;
			atl::top_tree tree(values, 0, 0, std::plus<int>{}, std::plus<int>{}, std::plus<int>{}, std::identity{}, std::forward<decltype(extra)>(extra)...);
			CHECK(tree.size() == 2);
			CHECK(tree.at(1) == 5);
			int next = 0;
			values.stream >> next;
			CHECK(next == 99);
		};
		auto reverse = [](int value) { return value; };
		check();
		check(reverse);
		check(0, mapping{}, path_mapping{}, mapping{}, std::plus<int>{});
		check(reverse, 0, mapping{}, path_mapping{}, mapping{}, std::plus<int>{});
	}
	SECTION("persistent sequence reads exactly its count") {
		input_values values;
		atl::persistent_sequence<int> sequence(values);
		CHECK(sequence.size() == 2);
		CHECK(sequence.at(1) == 5);
		int next = 0;
		values.stream >> next;
		CHECK(next == 99);
	}
	SECTION("shared sized input traversal") {
		input_values values;
		atl::segment_tree<int, std::plus<int>> tree(values, 0);
		CHECK(tree.fold(0, 2) == 9);
		int next = 0;
		values.stream >> next;
		CHECK(next == 99);
	}
	SECTION("treap") {
		input_values values;
		atl::treap_sequence<int> tree(values);
		CHECK(tree.size() == 2);
		CHECK(tree.at(1) == 5);
		int next = 0;
		values.stream >> next;
		CHECK(next == 99);
	}
	SECTION("splay") {
		input_values values;
		atl::splay_sequence<int> tree(values);
		CHECK(tree.size() == 2);
		CHECK(tree.at(1) == 5);
		int next = 0;
		values.stream >> next;
		CHECK(next == 99);
	}
	SECTION("persistent array") {
		input_values values;
		atl::persistent_array<int> tree(values);
		CHECK(tree.size() == 2);
		CHECK(tree[1] == 5);
		int next = 0;
		values.stream >> next;
		CHECK(next == 99);
	}
	SECTION("semi persistent vector") {
		input_values values;
		atl::semi_persistent_vector<int> tree(values);
		CHECK(tree.size() == 2);
		CHECK(tree[1] == 5);
		int next = 0;
		values.stream >> next;
		CHECK(next == 99);
	}
	SECTION("difference fenwick") {
		input_values values;
		atl::difference_fenwick<int> tree(values, 0);
		CHECK(tree.at(1) == 5);
		int next = 0;
		values.stream >> next;
		CHECK(next == 99);
	}
	SECTION("zero count does not begin") {
		input_values values;
		values.count = 0;
		atl::sum_top_tree<int> top(values);
		atl::persistent_sequence<int> sequence(values);
		atl::segment_tree<int, std::plus<int>> segment(values, 0);
		CHECK_FALSE(values.started);
	}
}

TEST_CASE("weighted parent ranges leave unused stream tokens", "[ds][audit]") {
	std::array<atl::uint32, 2> parents{0, 0};
	std::istringstream link_input("10 20 30");
	atl::edge_link_cut_tree<int, std::plus<int>> link(2, 0);
	link.assign_parents(parents, std::views::istream<int>(link_input));
	int next = 0;
	link_input >> next;
	CHECK(link.at(0) == 20);
	CHECK(next == 30);
	std::istringstream top_input("99 7 42 81");
	atl::diameter_top_tree<int> top(2);
	top.assign_parents(parents, std::views::istream<int>(top_input));
	top_input >> next;
	CHECK(top.path_length(0, 1) == 7);
	CHECK(next == 42);
	std::array<atl::uint32, 0> empty{};
	atl::edge_link_cut_tree<int, std::plus<int>> empty_link(0, 0);
	atl::diameter_top_tree<int> empty_top(0);
	empty_link.assign_parents(empty, std::views::istream<int>(link_input));
	empty_top.assign_parents(empty, std::views::istream<int>(top_input));
	top_input >> next;
	CHECK(next == 81);
}

TEST_CASE("edge range deduction covers reversal and lazy forms", "[ds][audit]") {
	std::array values{4, 5};
	auto add = std::plus<int>{};
	auto edge = std::identity{};
	auto reverse = [](int value) { return value; };
	atl::top_tree plain(atl::edge_values, values, 0, 0, add, add, add, edge);
	atl::top_tree callable(atl::edge_values, values, 0, 0, add, add, add, edge, reverse);
	atl::top_tree commutative(atl::edge_values, atl::commutative_fold, values, 0, 0, add, add, add, edge);
	atl::top_tree lazy(atl::edge_values, values, 0, 0, add, add, add, edge, 0, mapping{}, path_mapping{}, mapping{}, add);
	atl::top_tree lazy_callable(atl::edge_values, values, 0, 0, add, add, add, edge, reverse, 0, mapping{}, path_mapping{}, mapping{}, add);
	atl::top_tree lazy_commutative(atl::edge_values, atl::commutative_fold, values, 0, 0, add, add, add, edge, 0, mapping{}, path_mapping{}, mapping{}, add);
	static_assert(std::same_as<decltype(plain), atl::top_tree<int, int, int, std::plus<int>, std::plus<int>, std::plus<int>, std::identity, void, void, void, void, void, void, atl::edge_values_t>>);
	static_assert(std::same_as<decltype(commutative), atl::top_tree<int, int, int, std::plus<int>, std::plus<int>, std::plus<int>, std::identity, atl::commutative_fold_t, void, void, void, void, void, atl::edge_values_t>>);
	static_assert(std::same_as<decltype(callable), atl::top_tree<int, int, int, std::plus<int>, std::plus<int>, std::plus<int>, std::identity, decltype(reverse), void, void, void, void, void, atl::edge_values_t>>);
	static_assert(std::same_as<decltype(lazy), atl::top_tree<int, int, int, std::plus<int>, std::plus<int>, std::plus<int>, std::identity, void, int, mapping, path_mapping, mapping, std::plus<int>, atl::edge_values_t>>);
	static_assert(std::same_as<decltype(lazy_callable), atl::top_tree<int, int, int, std::plus<int>, std::plus<int>, std::plus<int>, std::identity, decltype(reverse), int, mapping, path_mapping, mapping, std::plus<int>, atl::edge_values_t>>);
	static_assert(std::same_as<decltype(lazy_commutative), atl::top_tree<int, int, int, std::plus<int>, std::plus<int>, std::plus<int>, std::identity, atl::commutative_fold_t, int, mapping, path_mapping, mapping, std::plus<int>, atl::edge_values_t>>);
	CHECK(plain.size() == 2);
	CHECK(callable.size() == 2);
	CHECK(commutative.size() == 2);
	CHECK(lazy.size() == 2);
	CHECK(lazy_callable.size() == 2);
	CHECK(lazy_commutative.size() == 2);
}

TEST_CASE("weighted DSUs accept copyable deleted-move operations", "[ds][audit]") {
	copy_add const add;
	atl::weighted_dsu<int, copy_add, std::negate<int>> weighted(2, 0, add, std::negate<int>{});
	atl::rollback_weighted_dsu<int, copy_add, std::negate<int>> rollback(2, 0, add, std::negate<int>{});
	CHECK(weighted.unite(0, 1, 7) == atl::unite_outcome::merged);
	CHECK(weighted.difference(0, 1) == 7);
	CHECK(rollback.unite(0, 1, 7) == atl::unite_outcome::merged);
	CHECK(rollback.difference(0, 1) == 7);
	atl::weighted_dsu<int, copy_add> default_weighted(2);
	atl::rollback_weighted_dsu<int, copy_add> default_rollback(2, 0);
	atl::weighted_dsu<int, copy_add> identity_weighted(2, 0);
	atl::weighted_dsu<int, copy_add> supplied_weighted(2, 0, add);
	atl::rollback_weighted_dsu<int, copy_add> default_only_rollback(2);
	atl::rollback_weighted_dsu<int, copy_add> supplied_rollback(2, 0, add);
	CHECK(identity_weighted.count() == 2);
	CHECK(supplied_weighted.count() == 2);
	CHECK(default_only_rollback.count() == 2);
	CHECK(supplied_rollback.count() == 2);
	CHECK(default_weighted.count() == 2);
	CHECK(default_rollback.count() == 2);
}
