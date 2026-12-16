#include <atl/ds/btree_map.hpp>
#include <array>
#include <catch2/catch.hpp>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <map>
#include <new>
#include <utility>
#include <vector>

namespace {
	std::size_t allocation_budget = (std::numeric_limits<std::size_t>::max)();

	void *allocate_or_fail(std::size_t bytes) {
		if (allocation_budget != (std::numeric_limits<std::size_t>::max)()) {
			if (allocation_budget == 0) throw std::bad_alloc();
			--allocation_budget;
		}
		if (auto *p = std::malloc(bytes == 0 ? 1 : bytes)) return p;
		throw std::bad_alloc();
	}
}

void *operator new(std::size_t bytes) { return allocate_or_fail(bytes); }

void *operator new[](std::size_t bytes) { return allocate_or_fail(bytes); }

void operator delete(void *p) noexcept { std::free(p); }

void operator delete[](void *p) noexcept { std::free(p); }

void operator delete(void *p, std::size_t) noexcept { std::free(p); }

void operator delete[](void *p, std::size_t) noexcept { std::free(p); }

namespace {
	struct throwing_order {
		static inline int budget = -1;

		bool operator()(int a, int b) const {
			if (budget == 0) throw 17;
			if (budget > 0) --budget;
			return a < b;
		}
	};

	struct wide_key {
		int value;
		std::array<std::byte, 60> padding{};

		explicit wide_key(int v) : value(v) {}
	};

	struct wide_order {
		bool operator()(wide_key const &a, wide_key const &b) const { return throwing_order{}(a.value, b.value); }
	};

	int number(int key) { return key; }

	int number(wide_key const &key) { return key.value; }

	template<typename Tree>
	void check(Tree const &tree, std::map<int, int> const &model) {
		REQUIRE(tree.size() == model.size());
		auto it = model.begin();
		tree.for_each([&](auto const &key, int value) {
			REQUIRE(it != model.end());
			REQUIRE(number(key) == it->first);
			REQUIRE(value == it->second);
			++it;
		});
		REQUIRE(it == model.end());
		std::size_t index = 0;
		for (auto const &[k, v] : model) {
			REQUIRE(number(tree.kth(index).key) == k);
			REQUIRE(tree.kth(index).value == v);
			REQUIRE(tree.rank(typename Tree::key_type(k)) == index);
			++index;
		}
	}

	template<typename Key, typename Order>
	void sweep() {
		using tree_type = atl::btree_map<Key, int, Order>;
		for (int size : {0, 4, 5, 16, 32, 33, 127, 191, 255, 1024, 1087, 1103, 2048, 4096}) {
			std::map<int, int> original;
			for (int i = 0; i < size; ++i) original.emplace(i * 2, i);
			for (int operation = 0; operation < 7; ++operation) {
				auto mutate = [&](tree_type &tree) {
					switch (operation) {
					case 0:
						tree.insert(Key(size * 2), 99);
						break;
					case 1:
						tree.insert_or_assign(Key(size), 99);
						break;
					case 2:
						tree.erase(Key(size));
						break;
					case 3:
						tree.erase(Key(size / 2), Key(size + size / 2));
						break;
					case 4:
						tree.update(Key(size * 2), [](int v) { return v + 99; });
						break;
					case 5:
						tree.insert(Key(-1), 99);
						break;
					default:
						tree.update(Key(size), [](int v) { return v + 99; });
					}
				};
				auto expected = original;
				switch (operation) {
				case 0:
					expected.emplace(size * 2, 99);
					break;
				case 1:
					expected.insert_or_assign(size, 99);
					break;
				case 2:
					expected.erase(size);
					break;
				case 3:
					expected.erase(expected.lower_bound(size / 2), expected.lower_bound(size + size / 2));
					break;
				case 4:
					expected[size * 2] += 99;
					break;
				case 5:
					expected.emplace(-1, 99);
					break;
				default:
					expected[size] += 99;
				}
				for (bool allocation : {false, true}) {
					bool succeeded = false;
					for (int budget = 0; budget < 256; ++budget) {
						tree_type tree;
						for (auto const &[k, v] : original) tree.insert(Key(k), v);
						bool failed = false;
						if (allocation)
							allocation_budget = std::size_t(budget);
						else
							throwing_order::budget = budget;
						try {
							mutate(tree);
						} catch (std::bad_alloc const &) {
							failed = true;
						} catch (int) {
							failed = true;
						}
						allocation_budget = (std::numeric_limits<std::size_t>::max)();
						throwing_order::budget = -1;
						check(tree, failed ? original : expected);
						// Exercise ownership and free lists after every failure.
						tree.insert_or_assign(Key(-5), 7);
						REQUIRE(tree.erase(Key(-5)));
						if (!failed) {
							succeeded = true;
							break;
						}
					}
					REQUIRE(succeeded);
				}
			}
		}
	}

	struct copy_bomb {
		static inline int live = 0, budget = -1;
		int value;

		explicit copy_bomb(int v = 0) : value(v) { ++live; }

		copy_bomb(copy_bomb const &other) : value(other.value) {
			if (budget == 0) throw 1;
			if (budget > 0) --budget;
			++live;
		}

		copy_bomb(copy_bomb &&other) noexcept : value(other.value) { ++live; }

		copy_bomb &operator=(copy_bomb &&) noexcept = default;
		copy_bomb &operator=(copy_bomb const &) = default;

		~copy_bomb() { --live; }
	};
}

TEST_CASE("btree_map: all comparison and allocation failure points preserve contents", "[btree_map][exceptions]") {
	sweep<int, throwing_order>();
	sweep<wide_key, wide_order>();
}

TEST_CASE("btree_map: failed construction, update and copy preserve entries and lifetimes", "[btree_map][exceptions]") {
	{
		atl::btree_map<int, copy_bomb> tree;
		for (int i = 0; i < 200; ++i) tree.insert(i, copy_bomb(i));
		copy_bomb value(99);
		copy_bomb::budget = 0;
		REQUIRE_THROWS(tree.insert(300, value));
		REQUIRE_THROWS(tree.insert_or_assign(30, value));
		copy_bomb::budget = -1;
		REQUIRE(tree.size() == 200);
		REQUIRE(tree.at(30).value == 30);
		for (int key : {30, 300}) {
			int calls = 0;
			REQUIRE_THROWS(tree.update(key, [&](copy_bomb const &) -> copy_bomb { ++calls; throw 1; }));
			REQUIRE(calls == 1);
			REQUIRE(tree.size() == 200);
			REQUIRE(tree.at(30).value == 30);
		}
		atl::btree_map<int, copy_bomb> destination;
		destination.insert(-1, copy_bomb(7));
		for (int budget : {0, 1, 30, 199}) {
			copy_bomb::budget = budget;
			REQUIRE_THROWS(destination = tree);
			copy_bomb::budget = -1;
			REQUIRE(destination.size() == 1);
			REQUIRE(destination.at(-1).value == 7);
			REQUIRE(tree.size() == 200);
		}
	}
	REQUIRE(copy_bomb::live == 0);
}

namespace {
	struct key_bomb {
		static inline bool fail_copy = false;
		int value;

		explicit key_bomb(int v) : value(v) {}

		key_bomb(key_bomb const &other) : value(other.value) {
			if (fail_copy) throw 1;
		}

		key_bomb &operator=(key_bomb const &) = default;
		key_bomb(key_bomb &&) noexcept = default;
		key_bomb &operator=(key_bomb &&) noexcept = default;
	};

	struct key_order {
		bool operator()(key_bomb const &a, key_bomb const &b) const { return a.value < b.value; }
	};
}

TEST_CASE("btree_map: throwing key construction leaves the map unchanged", "[btree_map][exceptions]") {
	atl::btree_map<key_bomb, int, key_order> tree;
	for (int i = 0; i < 100; ++i) tree.insert(key_bomb(i), i);
	key_bomb const key(200);
	key_bomb::fail_copy = true;
	REQUIRE_THROWS(tree.insert(key, 7));
	key_bomb::fail_copy = false;
	REQUIRE(tree.size() == 100);
	for (int i = 0; i < 100; ++i) REQUIRE(tree.at(key_bomb(i)) == i);
}
