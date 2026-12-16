#include <atl/ds/btree_map.hpp>
#include <algorithm>
#include <array>
#include <catch2/catch.hpp>
#include <compare>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include "../expect_abort.hpp"
#include "move_probe.hpp"

namespace {
	struct large_key {
		int value;
		std::array<std::byte, 60> padding{};
		large_key() = delete;

		explicit large_key(int v) : value(v) {}

		auto operator<=>(large_key const &other) const { return value <=> other.value; }

		bool operator==(large_key const &other) const { return value == other.value; }
	};

	static_assert(sizeof(large_key) == 64);

	int number(int k) { return k; }

	int number(large_key const &k) { return k.value; }

	template<typename Key>
	void oracle(unsigned seed) {
		atl::btree_map<Key, int> tree;
		std::map<Key, int> reference;
		std::mt19937 rng(seed);
		for (int step = 0; step < 14000; ++step) {
			Key const key(int(rng() % 1600));
			int const value = int(rng() % 10000);
			switch (rng() % 9) {
			case 0:
				REQUIRE(tree.insert(key, value) == reference.emplace(key, value).second);
				break;
			case 1:
			case 2:
				REQUIRE(tree.insert_or_assign(key, value) == reference.insert_or_assign(key, value).second);
				break;
			case 3:
				REQUIRE(tree.erase(key) == (reference.erase(key) != 0));
				break;
			case 4:
				REQUIRE(tree.update(key, [value](int v) { return v + value; }) == (reference[key] += value));
				break;
			case 5: {
				Key const hi(int(rng() % 1600));
				std::vector<std::pair<int, int>> got, want;
				tree.for_each(key, hi, [&](Key const &k, int v) { got.emplace_back(number(k), v); });
				for (auto it = reference.lower_bound(key); it != reference.end() && it->first < hi; ++it) want.emplace_back(number(it->first), it->second);
				REQUIRE(got == want);
				break;
			}
			case 6:
				if (step % 97 == 0) {
					Key const hi(number(key) + int(rng() % 25));
					auto first = reference.lower_bound(key), last = reference.lower_bound(hi);
					auto const count = std::size_t(std::distance(first, last));
					REQUIRE(tree.erase(key, hi) == count);
					reference.erase(first, last);
				}
				break;
			default: {
				auto const it = reference.find(key);
				auto const *got = tree.find(key);
				REQUIRE(tree.contains(key) == (it != reference.end()));
				REQUIRE((got != nullptr) == (it != reference.end()));
				if (got) {
					REQUIRE(*got == it->second);
					REQUIRE(tree.at(key) == it->second);
				}
			}
			}
			REQUIRE(tree.size() == reference.size());
			REQUIRE(tree.empty() == reference.empty());
			REQUIRE(tree.rank(key) == std::size_t(std::distance(reference.begin(), reference.lower_bound(key))));
			auto const nx = tree.next(key), pv = tree.prev(key);
			auto const lower = reference.lower_bound(key), upper = reference.upper_bound(key);
			REQUIRE(nx.has_value() == (lower != reference.end()));
			if (nx) {
				REQUIRE(nx->key == lower->first);
				REQUIRE(nx->value == lower->second);
			}
			REQUIRE(pv.has_value() == (upper != reference.begin()));
			if (pv) {
				REQUIRE(pv->key == std::prev(upper)->first);
				REQUIRE(pv->value == std::prev(upper)->second);
			}
			if (!reference.empty()) {
				auto const index = std::size_t(rng() % reference.size());
				auto const it = std::next(reference.begin(), std::ptrdiff_t(index));
				auto const got = tree.kth(index);
				REQUIRE(got.key == it->first);
				REQUIRE(got.value == it->second);
			}
			if (step % 127 == 0) {
				auto it = reference.begin();
				tree.for_each([&](Key const &k, int v) { REQUIRE(it != reference.end()); REQUIRE(k == it->first); REQUIRE(v == it->second); ++it; });
				REQUIRE(it == reference.end());
				auto copy = tree;
				REQUIRE(copy.size() == tree.size());
				copy.insert_or_assign(Key(-1), 7);
				REQUIRE_FALSE(tree.contains(Key(-1)));
				tree = copy;
				REQUIRE(tree.erase(Key(-1)));
			}
		}
		while (!reference.empty()) {
			auto it = std::next(reference.begin(), std::ptrdiff_t(rng() % reference.size()));
			REQUIRE(tree.erase(it->first));
			reference.erase(it);
			REQUIRE(tree.size() == reference.size());
		}
		REQUIRE(tree.empty());
		for (int i = 0; i < 2000; ++i) tree.insert(Key(i), i);
		REQUIRE(tree.erase(Key(100), Key(1900)) == 1800);
		REQUIRE(tree.erase(Key(7), Key(2)) == 0);
		tree.clear();
		REQUIRE(tree.empty());
	}

	struct decade_order {
		bool operator()(int a, int b) const { return a / 10 < b / 10; }
	};

	struct transparent_order {
		using is_transparent = void;

		bool operator()(std::string_view a, std::string_view b) const { return a < b; }
	};
}

TEST_CASE("btree_map: randomized integer and four-slot node oracles", "[btree_map]") {
	for (unsigned seed : {1U, 71U, 2026U}) {
		oracle<int>(seed);
		oracle<large_key>(seed);
	}
}

TEST_CASE("btree_map: sorted build, set, independent copies and moves", "[btree_map]") {
	for (int size : {0, 1, 4, 5, 16, 32, 33, 63, 100, 1088, 1089, 8000}) {
		std::vector<std::pair<int, int>> input;
		std::vector<large_key> keys;
		for (int i = 0; i < size; ++i) {
			input.emplace_back(i * 2, i);
			keys.emplace_back(i * 2);
		}
		atl::btree_map<int, int> tree(atl::sorted_unique, input);
		atl::btree_set<large_key> set(atl::sorted_unique, keys);
		REQUIRE(tree.size() == input.size());
		REQUIRE(set.size() == keys.size());
		for (int i = 0; i < size; ++i) {
			REQUIRE(tree.kth(std::size_t(i)).value == i);
			REQUIRE(set.kth(std::size_t(i)).key.value == i * 2);
		}
		auto copy = tree;
		copy.insert(-1, 3);
		REQUIRE_FALSE(tree.contains(-1));
		auto moved = std::move(copy);
		REQUIRE(copy.empty());
		copy = tree;
		REQUIRE(copy.size() == tree.size());
		for (int i = 0; i < size; ++i) {
			REQUIRE(moved.erase(i * 2));
			REQUIRE(set.erase(large_key(i * 2)));
		}
		REQUIRE(moved.size() == 1);
		REQUIRE(set.empty());
	}
	atl::btree_set<int, std::ranges::greater> desc(atl::sorted_unique, std::vector{9, 5, 2});
	REQUIRE(desc.kth(0).key == 9);
	REQUIRE(desc.rank(4) == 2);
	REQUIRE(desc.prev(5)->key == 5);
	atl::btree_set<int> reserved;
	reserved.reserve(3000);
	for (int i = 0; i < 3000; ++i) REQUIRE(reserved.insert(i));
	std::vector<int> visited;
	reserved.for_each(100, 200, [&](int k) { visited.push_back(k); });
	REQUIRE(visited.size() == 100);
}

TEST_CASE("btree_map: heterogeneous and comparator-equivalent keys", "[btree_map]") {
	atl::btree_map<std::string, int, transparent_order> strings;
	strings.insert("apple", 1);
	strings.insert("pear", 2);
	strings.insert("plum", 3);
	REQUIRE(strings.contains(std::string_view("pear")));
	REQUIRE(strings.at(std::string_view("pear")) == 2);
	REQUIRE(strings.rank(std::string_view("peach")) == 1);
	REQUIRE(strings.next(std::string_view("peach"))->key == "pear");
	REQUIRE(strings.prev(std::string_view("pear"))->key == "pear");
	REQUIRE(strings.erase(std::string_view("a"), std::string_view("pf")) == 2);
	atl::btree_map<int, int, decade_order> tree;
	std::map<int, int, decade_order> ref;
	std::mt19937 rng(71);
	for (int i = 0; i < 7000; ++i) {
		int const k = int(rng() % 900), v = int(rng() % 1000);
		if (i % 3 == 0)
			REQUIRE(tree.erase(k) == (ref.erase(k) != 0));
		else if (i % 3 == 1)
			REQUIRE(tree.insert(k, v) == ref.emplace(k, v).second);
		else
			REQUIRE(tree.insert_or_assign(k, v) == ref.insert_or_assign(k, v).second);
		REQUIRE(tree.size() == ref.size());
		auto it = ref.begin();
		tree.for_each([&](int key, int value) { REQUIRE(key == it->first); REQUIRE(value == it->second); ++it; });
	}
}

TEST_CASE("btree_map: move-only mapped values and uninitialized slots", "[btree_map]") {
	atl::btree_map<int, std::unique_ptr<int>> tree;
	for (int i = 0; i < 4000; ++i) tree.insert(i, std::make_unique<int>(i));
	REQUIRE(*tree.at(70) == 70);
	REQUIRE(*tree.update(70, [](auto const &v) { return std::make_unique<int>(*v + 1); }) == 71);
	for (int i = 0; i < 4000; i += 2) REQUIRE(tree.erase(i));
	std::vector<std::pair<int, std::unique_ptr<int>>> input;
	input.emplace_back(1, std::make_unique<int>(3));
	atl::btree_map<int, std::unique_ptr<int>> built(atl::sorted_unique, std::move(input));
	REQUIRE(*built.at(1) == 3);
	static_assert(!std::copy_constructible<decltype(tree)>);
}

TEST_CASE("btree_map: sorted ranges follow the library forwarding rule", "[btree_map]") {
	using atl_test::move_probe;
	std::vector<std::pair<int, move_probe>> input;
	input.emplace_back(1, move_probe(move_probe::sentinel));
	move_probe::reset();
	atl::btree_map<int, move_probe> copied(atl::sorted_unique, input);
	REQUIRE(move_probe::sentinel_copies == 1);
	REQUIRE(input[0].second.v == move_probe::sentinel);
	move_probe::reset();
	auto view = input | std::views::all;
	atl::btree_map<int, move_probe> borrowed(atl::sorted_unique, std::move(view));
	REQUIRE(move_probe::sentinel_copies == 1);
	REQUIRE(input[0].second.v == move_probe::sentinel);
	move_probe::reset();
	atl::btree_map<int, move_probe> moved(atl::sorted_unique, std::move(input));
	REQUIRE(move_probe::sentinel_copies == 0);
	REQUIRE(moved.at(1).v == move_probe::sentinel);
}

TEST_CASE("btree_map: preconditions are asserted", "[btree_map]") {
	CHECK(atl_test::aborts([] { atl::btree_set<int> tree(atl::sorted_unique, std::vector{1, 3, 3}); }));
	CHECK(atl_test::aborts([] { atl::btree_set<int> tree(atl::sorted_unique, std::vector{3, 1}); }));
	CHECK(atl_test::aborts([] { atl::btree_set<int> tree; (void)tree.kth(0); }));
	CHECK(atl_test::aborts([] { atl::btree_map<int, int> tree; (void)tree.at(0); }));
	CHECK(atl_test::aborts([] { atl::btree_set<int> tree; tree.reserve((std::numeric_limits<std::size_t>::max)()); }));
}

TEST_CASE("btree_map: maximum node capacity and descending rebalancing", "[btree_map]") {
	atl::btree_set<std::uint8_t> compact;
	for (unsigned i = 0; i < 256; ++i) REQUIRE(compact.insert(std::uint8_t(i)));
	for (unsigned i = 0; i < 256; i += 2) REQUIRE(compact.erase(std::uint8_t(i)));
	for (unsigned i = 0; i < 128; ++i) REQUIRE(compact.kth(i).key == i * 2 + 1);
	atl::btree_map<int, int, std::ranges::greater> descending;
	for (int i = 0; i < 3000; ++i) descending.insert(i, i);
	REQUIRE(descending.erase(2500, 500) == 2000);
	REQUIRE(descending.size() == 1000);
	for (std::size_t i = 0; i < 499; ++i) REQUIRE(descending.kth(i).key == 2999 - int(i));
	for (int i = 0; i <= 500; ++i) REQUIRE(descending.erase(i));
	REQUIRE(descending.size() == 499);
}

namespace {
	using matrix = std::array<std::uint32_t, 4>;

	struct product {
		matrix operator()(matrix const &a, matrix const &b) const {
			return {(a[0] * b[0] + a[1] * b[2]) % 1009, (a[0] * b[1] + a[1] * b[3]) % 1009,
					(a[2] * b[0] + a[3] * b[2]) % 1009, (a[2] * b[1] + a[3] * b[3]) % 1009};
		}
	};

	template<typename Key, typename Value, typename Op, typename Generate>
	void fold_oracle(Value identity, Op op, Generate generate) {
		using tree_type = atl::btree_map<Key, Value, std::ranges::less, Op>;
		std::mt19937 rng(91);
		std::map<Key, Value> model;
		for (int i = 0; i < 1600; ++i) model.emplace(Key(2 * i), generate(rng));
		tree_type tree(atl::sorted_unique, model, identity, op);
		auto verify = [&](Key const &lo, Key const &hi) {
			Value whole = identity, range = identity;
			for (auto const &[k, v] : model) {
				whole = op(whole, v);
				if (!(k < lo) && k < hi) range = op(range, v);
			}
			REQUIRE(tree.size() == model.size());
			REQUIRE(tree.fold() == whole);
			REQUIRE(tree.fold(lo, hi) == range);
		};
		verify(Key(-1), Key(4000));
		for (int step = 0; step < 6000; ++step) {
			Key const key(int(rng() % 3200));
			Value const value = generate(rng);
			switch (rng() % 8) {
			case 0:
			case 1:
				REQUIRE(tree.insert(key, value) == model.emplace(key, value).second);
				break;
			case 2:
			case 3:
				REQUIRE(tree.insert_or_assign(key, value) == model.insert_or_assign(key, value).second);
				break;
			case 4: {
				auto update = [&](Value const &v) { return v == Value{} ? value : op(v, value); };
				model[key] = update(model[key]);
				REQUIRE(tree.update(key, update) == model.at(key));
				break;
			}
			case 5:
			case 6:
				REQUIRE(tree.erase(key) == (model.erase(key) != 0));
				break;
			default: {
				Key const hi(number(key) + int(rng() % 16));
				auto first = model.lower_bound(key), last = model.lower_bound(hi);
				REQUIRE(tree.erase(key, hi) == std::size_t(std::distance(first, last)));
				model.erase(first, last);
				break;
			}
			}
			verify(key, Key(int(rng() % 3200)));
			if (step % 307 == 0) {
				auto copy = tree;
				REQUIRE(copy.fold() == tree.fold());
				copy.clear();
				REQUIRE(copy.fold() == identity);
				copy = tree;
				tree = std::move(copy);
			}
		}
		REQUIRE(tree.erase(Key(-1), Key(4000)) == model.size());
		model.clear();
		verify(Key(10), Key(10));
		for (int i = 0; i < 400; ++i) {
			auto const next = generate(rng);
			tree.insert(Key(i), next);
			model.emplace(Key(i), next);
		}
		verify(Key(50), Key(300));
		while (!model.empty()) {
			auto const it = std::next(model.begin(), std::ptrdiff_t(rng() % model.size()));
			REQUIRE(tree.erase(it->first));
			model.erase(it);
			verify(Key(12), Key(215));
		}
	}
}

TEST_CASE("btree_map: ordered folds match naive sums and matrix products", "[btree_map]") {
	auto scalar = [](std::mt19937 &rng) { return int(rng() % 100); };
	auto matrices = [](std::mt19937 &rng) {
		// Determinant one keeps long products from collapsing to zero.
		auto const a = std::uint32_t(rng() % 1009), b = std::uint32_t(rng() % 1009);
		return matrix{(1 + a * b) % 1009, a, b, 1};
	};
	fold_oracle<int>(0, std::plus<>{}, scalar);
	fold_oracle<large_key>(0, std::plus<>{}, scalar);
	fold_oracle<int>(matrix{1, 0, 0, 1}, product{}, matrices);
	fold_oracle<large_key>(matrix{1, 0, 0, 1}, product{}, matrices);
}

TEST_CASE("btree_map: set folds, descending order and mixed lookup types", "[btree_map]") {
	atl::btree_set<int, std::ranges::greater, std::plus<>> set(0, {});
	for (int i = 0; i < 3000; ++i) set.insert(i);
	REQUIRE(set.fold(22, 10) == 198);
	REQUIRE(set.fold(10, 22) == 0);
	REQUIRE(set.erase(2999, 10) == 2989);
	REQUIRE(set.fold() == 55);

	atl::btree_map<std::string, std::string, transparent_order, std::plus<>> tree("", {});
	for (int i = 0; i < 100; ++i) tree.insert(std::to_string(100 + i), std::to_string(i));
	REQUIRE(tree.fold("109", std::string_view("115")) == "91011121314");
	REQUIRE(tree.fold(std::string_view("115"), "109").empty());
}

TEST_CASE("btree_map: folds and bulk cuts only recompute boundary paths", "[btree_map]") {
	int calls = 0;
	auto add = [&](int a, int b) {
		++calls;
		return a + b;
	};
	std::vector<std::pair<large_key, int>> input;
	for (int i = 0; i < 20000; ++i) input.emplace_back(large_key(i), 1);
	atl::btree_map<large_key, int, std::ranges::less, decltype(add)> tree(atl::sorted_unique, input, 0, add);
	REQUIRE(calls < 40000);
	calls = 0;
	REQUIRE(tree.fold() == 20000);
	REQUIRE(calls == 0);
	REQUIRE(tree.fold(large_key(2), large_key(19998)) == 19996);
	REQUIRE(calls < 512);
	calls = 0;
	REQUIRE(tree.erase(large_key(413), large_key(18711)) == 18298);
	REQUIRE(calls < 512);
	REQUIRE(tree.fold() == 1702);
	REQUIRE(tree.kth(412).key.value == 412);
	REQUIRE(tree.kth(413).key.value == 18711);
	REQUIRE(tree.rank(large_key(18711)) == 413);
	REQUIRE(tree.erase(large_key(1), large_key(19999)) == 1700);
	REQUIRE(tree.fold() == 2);
	REQUIRE(tree.erase(large_key(19999)));
	REQUIRE(tree.fold() == 1);
	REQUIRE(tree.erase(large_key(0)));
	REQUIRE(tree.fold() == 0);
}
