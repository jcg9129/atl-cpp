#include <atl/ds/aggregate_deque.hpp>
#include <atl/ds/aggregate_queue.hpp>
#include <atl/ds/binary_indexed_tree.hpp>
#include <atl/ds/btree_map.hpp>
#include <atl/ds/coordinate_compression.hpp>
#include <atl/ds/detail/persistent_arena.hpp>
#include <atl/ds/difference_fenwick.hpp>
#include <atl/ds/direct_rmq.hpp>
#include <atl/ds/dual_segment_tree.hpp>
#include <atl/ds/flat_hash_map.hpp>
#include <atl/ds/flat_hash_set.hpp>
#include <atl/ds/lazy_segment_tree.hpp>
#include <atl/ds/li_chao_tree.hpp>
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
#include <atl/ds/sparse_table.hpp>
#include <atl/ds/splay_sequence.hpp>
#include <atl/ds/static_vector.hpp>
#include <atl/ds/subtree_link_cut_tree.hpp>
#include <atl/ds/time_divide_and_conquer.hpp>
#include <atl/ds/treap_sequence.hpp>
#include <atl/ds/weighted_dsu.hpp>
#include <array>
#include <catch2/catch.hpp>
#include <concepts>
#include <functional>
#include <type_traits>
#include <vector>

namespace {
	/** @brief A fallible action accepting any ordinary mutable value reference. */
	struct absorb {
		template<typename Tag, typename Value>
		constexpr bool operator()(Tag const &, Value &) const { return true; }
	};

	/** @brief Number of set bits and elements in a range. */
	struct bit_count {
		int ones;  ///< Number of true elements.
		int width; ///< Number of elements.
	};

	/** @brief Combine disjoint bit counts. */
	struct merge_counts {
		constexpr bit_count operator()(bit_count a, bit_count b) const { return {a.ones + b.ones, a.width + b.width}; }
	};

	/** @brief Toggle every bit when the Boolean tag is set. */
	struct toggle_count {
		constexpr bit_count operator()(bool tag, bit_count value) const { return {tag ? value.width - value.ones : value.ones, value.width}; }
	};

	/** @brief Stand-in for the CRTP derived sequence in constraint checks. */
	struct sequence_client {};

	/** @brief Whether the sequence implementation accepts its stored element. */
	template<typename T>
	concept splay_impl = requires { typename atl::detail::splay_sequence_impl<sequence_client, atl::splay_engine, atl::splay_layout_interleaved, T, void, void, void, void, false>; };
	/** @brief Whether the segment tree's class constraints accept T. */
	template<typename T>
	concept segment = requires { typename atl::segment_tree<T, std::logical_or<>>; };
	/** @brief Whether the lazy tree's value constraints accept T. */
	template<typename T>
	concept lazy = requires { typename atl::lazy_segment_tree<T, int, std::logical_or<>, std::logical_or<>, std::logical_or<>>; };
	/** @brief Whether the beats engine's value constraints accept T. */
	template<typename T>
	concept beats = requires { typename atl::segment_tree_beats<T, int, std::logical_or<>, absorb, std::logical_or<>>; };
	/** @brief Whether the sparse table's class constraints accept T. */
	template<typename T>
	concept sparse = requires { typename atl::sparse_table<T, std::logical_or<>>; };
	/** @brief Whether the disjoint sparse table's class constraints accept T. */
	template<typename T>
	concept disjoint = requires { typename atl::disjoint_sparse_table<T, std::logical_or<>>; };
	/** @brief Whether the flat set's key constraints accept T. */
	template<typename T>
	concept flat_set = requires { typename atl::flat_hash_set<T>; };
	/** @brief Whether the B-tree set's key constraints accept T. */
	template<typename T>
	concept btree_set = requires { typename atl::btree_set<T>; typename atl::btree_map<T, void>; };
	/** @brief Whether both public splay sequence layouts and the reversible alias accept T. */
	template<typename T>
	concept splay = requires { typename atl::splay_sequence<T>; };
	/** @brief Whether the split splay sequence accepts T. */
	template<typename T>
	concept split_splay = requires { typename atl::splay_sequence<T, void, void, void, void, false, atl::splay_layout_split>; };
	/** @brief Whether the reversible splay sequence accepts T. */
	template<typename T>
	concept reversible_splay = requires { typename atl::reversible_splay_sequence<T>; };
	/** @brief Whether the persistent vector's element constraints accept T. */
	template<typename T>
	concept vector = requires { typename atl::persistent_vector<T>; };
	/** @brief Whether the internal arena accepts T as its entire node payload. */
	template<typename T>
	concept arena = requires { typename atl::detail::persistent_arena<T>; };
	/** @brief Whether the shared segment tree storage accepts T. */
	template<typename T>
	concept tree_base = requires { typename atl::detail::segment_tree_base<T>; };
	/** @brief Whether the flat table accepts T as its entire slot. */
	template<typename T>
	concept table = requires { typename atl::detail::hash_table<T, T, atl::detail::set_key_of, atl::identity_hash, std::equal_to<>>; };
	/** @brief Whether copy frames accept T as their structure. */
	template<typename T>
	concept frames = requires { typename atl::detail::copy_frames<T>; };
	/** @brief Whether the RRB helper accepts T as its element. */
	template<typename T>
	concept rrb_pool = requires { typename atl::detail::rrb_tree_pool<T, 16>; };
	/** @brief Whether columnar splay storage accepts the element and tag types. */
	template<typename T, typename F>
	concept columns = requires { typename atl::detail::splay_sequence_pool<atl::detail::splay_layout_columnar, T, std::logical_or<>, F, std::logical_or<>, std::logical_or<>, false>; };

	/** @brief Whether the internal columnar link-cut layout accepts values and tags. */
	template<typename T, typename F>
	concept link_columns = requires { typename atl::detail::link_cut_store<atl::detail::splay_layout_columnar, false, T, std::logical_or<>, F, std::logical_or<>, std::logical_or<>, void>; };

	/** @brief Whether the short public overload accepts copy restoration of T. */
	template<typename T>
	concept copy_time = requires(T &state, std::array<atl::item_lifetime, 1> lifetimes) {
		atl::time_divide_and_conquer(state, 1, lifetimes, [](T &, atl::uint32) {}, [](T &, atl::uint32) {}, atl::by_copy);
	};
	/** @brief Whether the predicate-taking public overload accepts copy restoration of T. */
	template<typename T>
	concept selected_copy_time = requires(T &state, std::array<atl::item_lifetime, 1> lifetimes) {
		atl::time_divide_and_conquer(state, 1, lifetimes, [](T &, atl::uint32) {}, [](T &, atl::uint32) {}, atl::every_time{}, atl::by_copy);
	};

	/** @brief Whether the array pool accepts its entire leaf node type. */
	template<typename T>
	concept trie_leaf = requires { typename atl::detail::trie_node_pool<int, 16, T, atl::uint32>; };
	/** @brief Whether the array pool accepts its entire branch node type. */
	template<typename T>
	concept trie_branch = requires { typename atl::detail::trie_node_pool<int, 16, atl::uint32, T>; };
	/** @brief Whether the sequence implementation accepts a columnar tag type. */
	template<typename T>
	concept splay_impl_tag = requires { typename atl::detail::splay_sequence_impl<sequence_client, atl::splay_engine, atl::detail::splay_layout_columnar, int, std::logical_or<>, T, std::logical_or<>, std::logical_or<>, false>; };
	/** @brief Whether the link-cut implementation accepts columnar values and tags. */
	template<typename T, typename F>
	concept link_impl_columns = requires { typename atl::detail::link_cut_tree_impl<atl::splay_engine, atl::detail::splay_layout_columnar, false, false, T, std::logical_or<>, F, std::logical_or<>, std::logical_or<>, void, void>; };
	/** @brief Whether the subtree link-cut implementation accepts a columnar value. */
	template<typename T>
	concept subtree_columns = requires { typename atl::detail::subtree_link_cut_tree_impl<atl::detail::splay_layout_columnar, T, std::bit_xor<>, std::identity>; };

	/** @brief Whether every affected storage constraint rejects T, including the public copy policy. */
	template<typename T>
	constexpr bool rejects_storage() {
		return !segment<T> && !lazy<T> && !beats<T> && !sparse<T> && !disjoint<T> && !flat_set<T> && !btree_set<T>
			&& !splay_impl<T> && !splay<T> && !split_splay<T> && !reversible_splay<T> && !vector<T> && !arena<T> && !table<T>
			&& !trie_leaf<T> && !trie_branch<T> && !splay_impl_tag<T> && !link_impl_columns<T, int> && !link_impl_columns<int, T> && !subtree_columns<T> && !copy_time<T> && !selected_copy_time<T> && !link_columns<T, int> && !link_columns<int, T> && !frames<T> && !rrb_pool<T> && !columns<T, int> && !columns<int, T> && !atl::restore_mode<atl::by_copy_t, T>;
	}

	static_assert(rejects_storage<bool>());
	static_assert(rejects_storage<bool const>());
	static_assert(rejects_storage<bool volatile>());
	static_assert(rejects_storage<bool const volatile>());
	static_assert(segment<atl::uint8> && lazy<atl::uint8> && beats<atl::uint8> && sparse<atl::uint8> && disjoint<atl::uint8>);
	static_assert(splay_impl<atl::uint8> && copy_time<atl::uint8> && selected_copy_time<atl::uint8>);
	static_assert(trie_leaf<atl::uint8> && trie_branch<atl::uint8> && splay_impl_tag<atl::uint8>);
	static_assert(link_impl_columns<atl::uint8, int> && link_impl_columns<int, atl::uint8> && subtree_columns<atl::uint8>);
	static_assert(std::constructible_from<atl::link_cut_tree<bool, std::logical_or<>>, std::size_t, bool, std::logical_or<>>);
	static_assert(std::constructible_from<atl::subtree_link_cut_tree<bool, std::bit_xor<>, std::identity>, std::size_t, bool, std::bit_xor<>, std::identity>);

	static_assert(tree_base<bool>);
	static_assert(flat_set<atl::uint8> && btree_set<atl::uint8> && splay<atl::uint8> && split_splay<atl::uint8> && reversible_splay<atl::uint8>);
	static_assert(vector<atl::uint8> && arena<atl::uint8> && tree_base<atl::uint8> && table<atl::uint8> && frames<atl::uint8> && rrb_pool<atl::uint8>);
	static_assert(link_columns<atl::uint8, int> && link_columns<int, atl::uint8>);
	static_assert(columns<atl::uint8, int> && columns<int, atl::uint8> && atl::restore_mode<atl::by_copy_t, atl::uint8>);
	static_assert(!atl::detail::not_bool_storage<bool const volatile> && atl::detail::not_bool_storage<atl::uint8 const>);
	static_assert(std::constructible_from<atl::coordinate_compression<bool>, atl::sorted_unique_t, std::vector<bool>>);
}

TEST_CASE("bool remains supported when storage materializes values or wraps fields", "[bool_storage]") {
	std::array const values{true, false, true, false};
	atl::coordinate_compression<bool> compression(atl::sorted_unique, std::vector<bool>{false, true});
	REQUIRE_FALSE(compression[0]);
	REQUIRE(compression[1]);
	REQUIRE(compression.rank(true) == 1);

	atl::binary_indexed_tree<bool, 1, std::bit_xor<>> fenwick(values, false);
	fenwick.update(true, 1);
	REQUIRE(fenwick.prefix_fold(4));
	atl::difference_fenwick<bool, std::bit_xor<>, std::identity> differences(values, false);
	differences.apply(0, 4, true);
	REQUIRE_FALSE(differences.at(0));
	REQUIRE(differences.at(1));

	atl::aggregate_deque<bool, std::logical_or<>> deque(false);
	deque.push_back(true);
	deque.push_back(false);
	deque.pop_front(); // Redistribute through vector<bool> scratch storage.
	REQUIRE_FALSE(deque.front());
	atl::aggregate_queue<bool, std::logical_or<>> queue(false);
	queue.push_back(true);
	queue.push_back(false);
	queue.pop_front();
	REQUIRE_FALSE(queue.front());

	atl::persistent_array<bool> array(40, false);
	auto changed_array = array.set(20, true);
	REQUIRE_FALSE(array[20]);
	REQUIRE(changed_array[20]);
	atl::semi_persistent_array<bool> semi_array(40, false);
	auto changed_semi_array = semi_array.set(20, true);
	REQUIRE_FALSE(semi_array[20]);
	REQUIRE(changed_semi_array[20]);
	atl::persistent_list<bool> list(40, false);
	auto changed_list = list.set(20, true);
	REQUIRE_FALSE(list[20]);
	REQUIRE(changed_list[20]);
	atl::semi_persistent_vector<bool> semi_vector(40, false);
	auto changed_semi_vector = semi_vector.set(20, true);
	REQUIRE_FALSE(semi_vector[20]);
	REQUIRE(changed_semi_vector[20]);

	atl::treap_sequence<bool> treap(values);
	auto copied_treap = treap;
	REQUIRE(copied_treap.at(0));
	atl::persistent_sequence<bool> sequence(values);
	auto compacted = sequence.compacted();
	REQUIRE(compacted.at(0));
	atl::persistent_segment_tree<bool, std::logical_or<>> persistent_tree(values, false);
	REQUIRE(persistent_tree.fold(0, 4));
	atl::persistent_lazy_segment_tree<bool, bool, std::logical_or<>, std::logical_or<>, std::logical_or<>> persistent_lazy(values, false, false);
	auto changed_lazy = persistent_lazy.apply(0, 4, true);
	REQUIRE(changed_lazy.at(1));

	std::array const counts{bit_count{0, 1}, bit_count{0, 1}, bit_count{0, 1}, bit_count{0, 1}};
	atl::lazy_segment_tree<bit_count, bool, merge_counts, toggle_count, std::bit_xor<>> lazy_tags(counts, bit_count{0, 0}, false);
	lazy_tags.apply(0, 4, true);
	lazy_tags.apply(0, 2, true);
	REQUIRE(lazy_tags.fold(0, 4).ones == 2);
	REQUIRE(lazy_tags.at(1).ones == 0);
	REQUIRE(lazy_tags.at(2).ones == 1);
	atl::dual_segment_tree<bool, bool, std::bit_xor<>, std::bit_xor<>> dual(4, false, false);
	dual.apply(0, 3, true);
	REQUIRE(dual.at(2));
	REQUIRE(dual.values()[2]);
	atl::segment_tree_beats<int, bool, std::bit_or<>, absorb, std::bit_xor<>> beats_tags(4, 0, false);
	beats_tags.apply(0, 4, true);
	REQUIRE(beats_tags.at(1) == 0);

	atl::splay_sequence<bit_count, merge_counts, bool, toggle_count, std::bit_xor<>> splay_tags(counts, bit_count{0, 0}, false, {}, {}, {});
	splay_tags.apply(0, 4, true);
	auto copied_splay = splay_tags;
	copied_splay.apply(0, 2, true);
	REQUIRE(copied_splay.fold().ones == 2);
	REQUIRE(copied_splay.at(1).ones == 0);
	REQUIRE(splay_tags.at(1).ones == 1);

	atl::flat_hash_map<bool, bool> map;
	map.insert_or_assign(true, false);
	REQUIRE_FALSE(map.at(true));
	atl::btree_map<bool, bool> btree;
	btree.insert(true, false);
	auto copied_btree = btree;
	REQUIRE_FALSE(copied_btree.at(true));
	atl::weighted_dsu<bool, std::bit_xor<>, std::identity> weighted(3, false);
	weighted.unite(0, 1, true);
	REQUIRE(*weighted.difference(0, 1));
	atl::rollback_weighted_dsu<bool, std::bit_xor<>, std::identity> rollback_weighted(3, false);
	rollback_weighted.unite(0, 1, true);
	REQUIRE(*rollback_weighted.difference(0, 1));
	rollback_weighted.rollback(0);
	REQUIRE_FALSE(rollback_weighted.difference(0, 1).has_value());
	atl::li_chao_tree<bool> envelope(std::vector<bool>{false, true});
	envelope.insert(atl::linear_function<bool>{true, false});
	REQUIRE(envelope.query(true).value());
	atl::direct_rmq<bool> rmq(values);
	REQUIRE_FALSE(rmq.fold(0, 4));
	atl::static_vector<bool, 4> fixed;
	fixed.push_back(true);
	REQUIRE(fixed[0]);
}

TEST_CASE("time divide and conquer keeps bool rollback tokens and rejects bool copies", "[bool_storage]") {
	int state = 0;
	auto save = [](int &value) { return value != 0; };
	auto restore = [](int &value, bool token) { value = token ? 1 : 0; };
	atl::by_rollback mode{save, restore};
	STATIC_REQUIRE(atl::restore_mode<decltype(mode), int>);
	atl::detail::rollback_frames rollback(state, mode, 4);
	rollback.push();
	state = 1;
	rollback.pop();
	REQUIRE(state == 0);
	atl::uint8 byte_state = 0;
	atl::detail::copy_frames copies(byte_state, 4);
	copies.push();
	copies.top() = 1;
	copies.pop();
	REQUIRE(byte_state == 0);
	std::array const lifetimes{atl::item_lifetime{0, 2}};
	int visits = 0;
	atl::time_divide_and_conquer(byte_state, 2, lifetimes, [](atl::uint8 &value, atl::uint32) { value = 1; }, [&](atl::uint8 &value, atl::uint32) { REQUIRE(value == 1); ++visits; }, atl::by_copy);
	REQUIRE(visits == 2);
	REQUIRE(byte_state == 0);
}

TEST_CASE("uint8 exercises the storage paths that reject bool", "[bool_storage]") {
	std::array const values{atl::uint8(0), atl::uint8(1), atl::uint8(0)};
	atl::segment_tree<atl::uint8, std::logical_or<>> byte_tree(values, 0);
	REQUIRE(byte_tree.at(1) == 1);
	atl::sparse_table<atl::uint8, std::logical_or<>> sparse_values(values);
	atl::disjoint_sparse_table<atl::uint8, std::logical_or<>> disjoint_values(values);
	REQUIRE(sparse_values.fold(0, 3) == 1);
	REQUIRE(disjoint_values.fold(0, 3) == 1);
	atl::persistent_vector<atl::uint8> persistent_values(values);
	REQUIRE(persistent_values[1] == 1);
	atl::splay_sequence<atl::uint8> sequence(values);
	auto copied = sequence;
	REQUIRE(copied.at(1) == 1);
	atl::flat_hash_set<atl::uint8> set;
	set.insert(1);
	REQUIRE(*set.begin() == 1);
	std::array const keys{atl::uint8(0), atl::uint8(1)};
	atl::btree_set<atl::uint8> btree(atl::sorted_unique, keys);
	auto copied_btree = btree;
	REQUIRE(copied_btree.contains(1));
}
