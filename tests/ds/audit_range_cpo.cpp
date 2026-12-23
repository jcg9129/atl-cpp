#include <atl/ds/binary_indexed_tree.hpp>
#include <atl/ds/btree_map.hpp>
#include <atl/ds/coordinate_compression.hpp>
#include <atl/ds/dual_segment_tree.hpp>
#include <atl/ds/euler_tour_tree.hpp>
#include <atl/ds/flat_hash_map.hpp>
#include <atl/ds/flat_hash_set.hpp>
#include <atl/ds/hierarchical_bitset.hpp>
#include <atl/ds/lazy_segment_tree.hpp>
#include <atl/ds/link_cut_tree.hpp>
#include <atl/ds/persistent_heap.hpp>
#include <atl/ds/persistent_lazy_segment_tree.hpp>
#include <atl/ds/persistent_list.hpp>
#include <atl/ds/persistent_segment_tree.hpp>
#include <atl/ds/persistent_vector.hpp>
#include <atl/ds/rollback_dsu.hpp>
#include <atl/ds/segment_tree.hpp>
#include <atl/ds/segment_tree_beats.hpp>
#include <atl/ds/sparse_table.hpp>
#include <atl/ds/splay_map.hpp>
#include <atl/ds/splay_sequence.hpp>
#include <atl/ds/static_vector.hpp>
#include <atl/ds/subtree_link_cut_tree.hpp>
#include <atl/ds/time_divide_and_conquer.hpp>
#include <atl/ds/top_tree.hpp>
#include <atl/ds/treap_map.hpp>
#include <atl/ds/wavelet_matrix.hpp>
#include <algorithm>
#include <array>
#include <catch2/catch.hpp>
#include <cstddef>
#include <functional>
#include <ranges>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>
#include "move_probe.hpp"

namespace {
	/** @brief A sized sentinel with a type distinct from its pointer iterator. */
	template<typename T>
	struct pointer_sentinel {
		T *last; ///< The one-past-the-end pointer.

		/** @brief Test whether the iterator has reached the sentinel. */
		friend constexpr bool operator==(T *it, pointer_sentinel s) { return it == s.last; }

		/** @brief Count the elements remaining before the sentinel. */
		friend constexpr std::ptrdiff_t operator-(pointer_sentinel s, T *it) { return s.last - it; }

		/** @brief Return the signed distance from the sentinel to an iterator. */
		friend constexpr std::ptrdiff_t operator-(T *it, pointer_sentinel s) { return it - s.last; }
	};

	/** @brief An owning array range whose deleted members poison language range-for lookup. */
	template<typename T, std::size_t N, bool Common>
	struct adl_range {
		std::array<T, N> storage; ///< Elements exposed only by the ADL range interface.

		/** @brief Deliberately unusable member; ranges::begin falls back to ADL. */
		void begin() const = delete;
		/** @brief Deliberately unusable member; ranges::end falls back to ADL. */
		void end() const = delete;

		/** @brief Find the first mutable element through ADL. */
		friend constexpr T *begin(adl_range &r) { return r.storage.data(); }

		/** @brief Find the first const element through ADL. */
		friend constexpr T const *begin(adl_range const &r) { return r.storage.data(); }

		/** @brief Find the mutable end, optionally as a distinct sentinel. */
		friend constexpr auto end(adl_range &r) {
			if constexpr (Common)
				return r.storage.data() + N;
			else
				return pointer_sentinel<T>{r.storage.data() + N};
		}

		/** @brief Find the const end, optionally as a distinct sentinel. */
		friend constexpr auto end(adl_range const &r) {
			if constexpr (Common)
				return r.storage.data() + N;
			else
				return pointer_sentinel<T const>{r.storage.data() + N};
		}

		/** @brief Obtain the element count through ADL. */
		friend constexpr std::size_t size(adl_range const &) { return N; }
	};

	/** @brief Create a common or non-common ADL-only range from an array. */
	template<bool Common, typename T, std::size_t N>
	constexpr auto user_range(std::array<T, N> values) {
		return adl_range<T, N, Common>{std::move(values)};
	}

	/** @brief Whether language member lookup could call begin/end. */
	template<typename R>
	concept member_iterable = requires(R &r) { r.begin(); r.end(); };

	static_assert(std::ranges::sized_range<adl_range<int, 3, true>>);
	static_assert(std::ranges::forward_range<adl_range<int, 3, true>>);
	static_assert(std::ranges::random_access_range<adl_range<int, 3, true>>);
	static_assert(std::ranges::common_range<adl_range<int, 3, true>>);
	static_assert(!member_iterable<adl_range<int, 3, true>>);
	static_assert(std::ranges::sized_range<adl_range<int, 3, false> const>);
	static_assert(std::ranges::forward_range<adl_range<int, 3, false> const>);
	static_assert(std::ranges::random_access_range<adl_range<int, 3, false> const>);
	static_assert(!std::ranges::common_range<adl_range<int, 3, false>>);
	static_assert(!member_iterable<adl_range<int, 3, false>>);

	/** @brief A prvalue that must be materialized without an intervening move or copy. */
	struct immovable_value {
		int value; ///< The payload observed by the visitor.

		/** @brief Construct the payload directly. */
		constexpr explicit immovable_value(int number) : value(number) {}

		/** @brief Copying is forbidden so lost copy elision is a compile error. */
		immovable_value(immovable_value const &) = delete;
		/** @brief Moving is forbidden so forwarding a materialized temporary is a compile error. */
		immovable_value(immovable_value &&) = delete;
	};

	/** @brief A by-value visitor receives yielded prvalues with guaranteed copy elision. */
	constexpr bool prvalue_materialization() {
		auto generated = std::views::iota(1, 4) | std::views::transform([](int value) { return immovable_value(value); });
		static_assert(std::ranges::input_range<decltype(generated)>);
		int sum = 0;
		atl::detail::for_each_range(generated, [&](auto const value) { sum += value.value; });
		return sum == 6;
	}

	static_assert(prvalue_materialization());

	/** @brief An idempotent fold usable by sparse tables and additive lazy actions. */
	constexpr auto maximum = [](int a, int b) { return (std::max)(a, b); };

	/** @brief Check CPO traversal during constant evaluation, including nested ranges. */
	constexpr bool constexpr_ranges() {
		auto source = user_range<false>(std::array{1, 2, 3});
		atl::segment_tree tree(source, 0, std::plus<int>{});
		atl::hierarchical_bitset bits(4, source);
		atl::coordinate_compression coordinates(source);
		auto row = user_range<false>(std::array{1, 2});
		auto rows = user_range<false>(std::array{row, row});
		atl::binary_indexed_tree nested(rows);
		return tree.fold() == 6 && bits.contains(2) && coordinates.rank(3) == 2 && nested.prefix_fold(2, 2) == 6;
	}

	static_assert(constexpr_ranges());
}

TEMPLATE_TEST_CASE("audit: constructors traverse ADL-only ranges", "[audit][range_cpo]", std::true_type, std::false_type) {
	constexpr bool common = TestType::value;
	auto values = user_range<common>(std::array{1, 2, 3});
	atl::binary_indexed_tree fenwick(values);
	CHECK(fenwick.prefix_fold(3) == 6);
	atl::binary_indexed_tree<int> flat(std::array<std::size_t, 1>{3}, values);
	CHECK(flat.prefix_fold(3) == 6);
	auto row = user_range<common>(std::array{1, 2, 3});
	auto rows = user_range<common>(std::array{row, row});
	atl::binary_indexed_tree nested(rows);
	CHECK(nested.prefix_fold(2, 3) == 12);

	atl::sparse_table sparse(values, maximum);
	CHECK(sparse.fold(0, 3) == 3);
	atl::disjoint_sparse_table disjoint(values, std::plus<int>{});
	CHECK(disjoint.fold(0, 3) == 6);
	atl::hierarchical_bitset bits(4, values);
	CHECK(bits.contains(1));
	CHECK(bits.contains(3));
	CHECK_FALSE(bits.contains(0));
	atl::wavelet_matrix<unsigned> wavelet(values);
	CHECK(wavelet.kth(0, 3, 1) == 2);

	atl::segment_tree segment(values, 0, std::plus<int>{});
	CHECK(segment.fold() == 6);
	atl::lazy_segment_tree lazy(values, 0, 0, maximum, std::plus<int>{}, std::plus<int>{});
	CHECK(lazy.fold() == 3);
	CHECK(lazy.at(1) == 2);
	atl::dual_segment_tree dual(values, 0, std::plus<int>{}, std::plus<int>{});
	CHECK(dual.at(2) == 3);
	atl::beats_segment_tree<int> beats(values);
	CHECK(beats.sum(0, 3) == 6);
	using summary = atl::beats::extremes<int>;
	using tag = atl::beats::clamp_add<int>;
	atl::segment_tree_beats<summary, tag> generic(values);
	CHECK(generic.fold(0, 3).sum == 6);
	auto summaries = user_range<common>(std::array{summary::of(1), summary::of(2), summary::of(3)});
	atl::segment_tree_beats<summary, tag> explicit_summaries(summaries, summary::identity(), tag::identity());
	CHECK(explicit_summaries.fold(0, 3).sum == 6);

	atl::static_vector<int, 4> fixed(values);
	CHECK(std::ranges::equal(fixed, values));
	atl::persistent_segment_tree persistent(values, 0, std::plus<int>{});
	CHECK(persistent.fold(0, 3) == 6);
	atl::persistent_lazy_segment_tree persistent_lazy(values, 0, 0, maximum, std::plus<int>{}, std::plus<int>{});
	CHECK(persistent_lazy.fold(0, 3) == 3);
	CHECK(persistent_lazy.at(1) == 2);
	atl::persistent_heap heap(values);
	CHECK(heap.top() == 3);
	CHECK(heap.pop().top() == 2);
	atl::persistent_list list(values);
	CHECK(list[0] == 1);
	CHECK(list[2] == 3);
	atl::persistent_vector<int, 4> vector(values);
	CHECK(vector[0] == 1);
	CHECK(vector[2] == 3);
	atl::semi_persistent_vector<int, 4> semi(values);
	CHECK(semi[0] == 1);
	CHECK(semi[2] == 3);
	// This builder already uses explicit CPO iterators; guard its distinct-sentinel path too.
	atl::splay_sequence<int> sequence(values);
	CHECK(sequence.at(0) == 1);
	CHECK(sequence.at(2) == 3);
}

TEMPLATE_TEST_CASE("audit: compression and hash/tree maps accept ADL-only ranges", "[audit][range_cpo]", std::true_type, std::false_type) {
	constexpr bool common = TestType::value;
	auto values = user_range<common>(std::array{3, 1, 2});
	atl::coordinate_compression coordinates(values);
	CHECK(coordinates.rank(2) == 1);
	CHECK(coordinates.ranks(values) == std::vector<atl::uint32>{2, 0, 1});
	CHECK(atl::compress(values).ranks == std::vector<atl::uint32>{2, 0, 1});
	CHECK(atl::compress(values, std::identity{}, std::greater<int>{}).ranks == std::vector<atl::uint32>{0, 2, 1});
	std::vector<int> const universe{1, 2, 3};
	auto compare = std::less<int>{};
	std::vector<atl::uint32> ranks;
	atl::detail::ranks_by_search(universe, compare, values, ranks);
	CHECK(ranks == std::vector<atl::uint32>{2, 0, 1});
	ranks.clear();
	auto sorted = user_range<common>(std::array{1, 2, 3});
	atl::detail::ranks_by_merge(universe, compare, sorted, ranks);
	CHECK(ranks == std::vector<atl::uint32>{0, 1, 2});
	ranks.clear();
	atl::detail::ranks_by_sorted_merge_suffix(universe, compare, values, ranks);
	CHECK(ranks == std::vector<atl::uint32>{2, 0, 1});

	atl::flat_hash_set<int> set(values);
	CHECK(set.contains(2));
	set.clear();
	set.insert(values);
	CHECK(set.size() == 3);
	auto entries = user_range<common>(std::array{std::pair{1, 10}, std::pair{2, 20}, std::pair{3, 30}});
	atl::flat_hash_map<int, int> hash(entries);
	CHECK(hash.at(2) == 20);
	hash.clear();
	hash.insert(entries);
	CHECK(hash.at(3) == 30);
	atl::btree_map<int, int> btree(atl::sorted_unique, entries);
	CHECK(btree.at(2) == 20);
	atl::treap_map<int, int> treap(atl::sorted_unique, entries);
	CHECK(treap.at(2) == 20);
	atl::splay_map<int, int> splay(atl::sorted_unique, entries);
	CHECK(splay.at(2) == 20);
}

TEMPLATE_TEST_CASE("audit: dynamic forests accept ADL-only values and parents", "[audit][range_cpo]", std::true_type, std::false_type) {
	constexpr bool common = TestType::value;
	auto values = user_range<common>(std::array{1, 2, 3});
	auto parents = user_range<common>(std::array<atl::uint32, 3>{atl::graph::none, 0, 1});
	atl::link_cut_tree link_cut(values, 0, std::plus<int>{});
	CHECK(link_cut.at(1) == 2);
	link_cut.assign_parents(parents);
	CHECK(link_cut.fold(0, 2) == 6);
	atl::edge_link_cut_tree<int, std::plus<int>> edges(3, 0, std::plus<int>{});
	edges.assign_parents(parents, values);
	CHECK(edges.fold(0, 2) == 5);
	atl::euler_tour_tree tour(values, 0, std::plus<int>{});
	tour.assign_parents(parents);
	CHECK(tour.component_fold(0) == 6);
	atl::subtree_link_cut_tree subtree(values, 0, std::plus<int>{}, std::negate<int>{});
	subtree.assign_parents(parents);
	CHECK(subtree.subtree_fold(0) == 6);
	auto add_vertex = [](int light, int vertex) { return light + vertex; };
	auto add_edge = [](int child) { return child; };
	atl::top_tree top(values, 0, 0, std::plus<int>{}, std::plus<int>{}, add_vertex, add_edge);
	top.assign_parents(parents);
	CHECK(top.fold(0, 2) == 6);
	atl::top_tree edge_top(atl::edge_values, 3, 0, 0, 0, std::plus<int>{}, std::plus<int>{}, add_vertex, add_edge);
	edge_top.assign_parents(parents, values);
	CHECK(edge_top.fold(0, 2) == 5);
	// A const reference to a move-only view must also remain a valid parent range.
	auto owned_parents = std::views::all(std::vector<atl::uint32>{atl::graph::none, 0, 1});
	atl::link_cut_tree<> structure(3);
	structure.assign_parents(owned_parents);
	CHECK(structure.connected(0, 2));
}

TEMPLATE_TEST_CASE("audit: time traversal accepts ADL-only lifetimes and events", "[audit][range_cpo]", std::true_type, std::false_type) {
	constexpr bool common = TestType::value;
	auto lifetimes = user_range<common>(std::array{atl::item_lifetime{0, 3}, atl::item_lifetime{1, 1}, atl::item_lifetime{1, 2}});
	atl::rollback_dsu state(3);
	std::array<std::size_t, 3> counts{};
	atl::time_divide_and_conquer(state, 3, lifetimes, [](atl::rollback_dsu &s, atl::uint32 item) { s.unite(item == 0 ? 0 : 1, item == 0 ? 1 : 2); }, [&](atl::rollback_dsu &s, atl::uint32 time) { counts[time] = s.count(); });
	CHECK(counts == std::array<std::size_t, 3>{2, 1, 2});
	using event = atl::item_event<int>;
	auto events = user_range<common>(std::array{event{atl::event_kind::add, 7}, event{atl::event_kind::query, 0}, event{atl::event_kind::remove, 7}});
	auto result = atl::lifetimes_of(events);
	REQUIRE(result.size() == 1);
	CHECK(result[0].begin == 0);
	CHECK(result[0].end == 2);
}

TEST_CASE("audit: CPO iteration preserves element forwarding", "[audit][range_cpo]") {
	CHECK(prvalue_materialization());
	using atl_test::move_probe;
	auto values = user_range<false>(std::array{move_probe{move_probe::sentinel}});
	move_probe::reset();
	atl::static_vector<move_probe, 1> copied(values);
	CHECK(copied[0].v == move_probe::sentinel);
	CHECK(move_probe::sentinel_copy_constructions == 1);
	CHECK(values.storage[0].v == move_probe::sentinel);
	move_probe::reset();
	atl::static_vector<move_probe, 1> moved(std::move(values));
	CHECK(moved[0].v == move_probe::sentinel);
	CHECK(move_probe::sentinel_copies == 0);
	CHECK(values.storage[0].v == -1);

	auto generated = std::views::iota(1, 4);
	atl::static_vector<int, 3> prvalues(generated);
	CHECK(prvalues[0] == 1);
	CHECK(prvalues[2] == 3);
	std::array source{move_probe{move_probe::sentinel}};
	move_probe::reset();
	atl::static_vector<move_probe, 1> borrowed(std::span{source});
	CHECK(borrowed[0].v == move_probe::sentinel);
	CHECK(source[0].v == move_probe::sentinel);
	CHECK(move_probe::sentinel_copy_constructions == 1);
}
