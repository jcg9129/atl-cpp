#include <atl/ds/persistent_treap_sequence.hpp>
#include <atl/ds/splay_map.hpp>
#include <atl/ds/splay_sequence.hpp>
#include <atl/ds/treap_map.hpp>
#include <atl/ds/treap_sequence.hpp>
#include <atl/utils/hash.hpp>
#include <algorithm>
#include <catch2/catch.hpp>
#include <compare>
#include <functional>
#include <map>
#include <memory>
#include <numeric>
#include <tuple>
#include <utility>
#include <vector>

namespace {
	struct copy_bomb {
		static inline int remaining = -1;
		std::shared_ptr<int> resource;
		int value = 0;
		copy_bomb() = default;

		explicit copy_bomb(int x) : value(x) {
			if (x == -1) throw 6;
		}

		explicit copy_bomb(std::shared_ptr<int> p) : resource(std::move(p)) {}

		copy_bomb(copy_bomb const &other) : resource(other.resource), value(other.value) { tick(); }

		copy_bomb &operator=(copy_bomb const &other) {
			tick();
			resource = other.resource;
			value = other.value;
			return *this;
		}

		copy_bomb(copy_bomb &&) noexcept = default;
		copy_bomb &operator=(copy_bomb &&) noexcept = default;

		static void tick() {
			if (remaining == 0) throw 1;
			if (remaining > 0) --remaining;
		}
	};

	struct throwing_sum {
		static inline int remaining = -1;

		int operator()(int a, int b) const {
			if (remaining == 0) throw 2;
			if (remaining > 0) --remaining;
			return a + b;
		}
	};

	struct throwing_mapping {
		static inline int remaining = -1;

		int operator()(int f, int value) const {
			if (remaining == 0) throw 3;
			if (remaining > 0) --remaining;
			return f * value;
		}
	};

	struct throwing_compose {
		static inline int remaining = -1;

		int operator()(int f, int g) const {
			if (remaining == 0) throw 4;
			if (remaining > 0) --remaining;
			return f * g;
		}
	};

	using copy_sequences = std::tuple<atl::treap_sequence<copy_bomb>, atl::splay_sequence<copy_bomb>>;
	using copy_maps = std::tuple<atl::treap_map<int, copy_bomb>, atl::splay_map<int, copy_bomb>>;

	template<typename Sequence>
	std::vector<int> values(Sequence const &sequence) {
		std::vector<int> result;
		sequence.for_each([&](auto const &value) {
			if constexpr (std::same_as<std::remove_cvref_t<decltype(value)>, copy_bomb>)
				result.push_back(value.value);
			else
				result.push_back(value);
		});
		return result;
	}

	template<typename Map>
	std::vector<int> mapped_values(Map const &map) {
		std::vector<int> result;
		map.for_each([&](int key, copy_bomb const &value) {
			REQUIRE(key == value.value);
			result.push_back(value.value);
		});
		return result;
	}
}

TEMPLATE_LIST_TEST_CASE("sequence: failed copy assignment preserves both pools", "[treap_sequence][splay_sequence][exceptions]", copy_sequences) {
	for (bool same_pool : {false, true}) {
		for (int budget = 0; budget < 24; ++budget) {
			copy_bomb::remaining = -1;
			TestType source;
			for (int i = 0; i < 8; ++i) source.emplace_back(i);
			TestType destination = same_pool ? source.sibling() : TestType{};
			destination.emplace_back(91);
			auto bystander = destination.sibling();
			bystander.emplace_back(92);
			bool threw = false;
			copy_bomb::remaining = budget;
			try {
				destination = source;
			} catch (int) {
				threw = true;
			}
			copy_bomb::remaining = -1;
			REQUIRE(values(source) == std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7});
			REQUIRE(values(destination) == (threw ? std::vector<int>{91} : values(source)));
			REQUIRE(destination.size() == values(destination).size());
			destination.clear();
			for (int i = 0; i < 16; ++i) destination.emplace_back(i);
			REQUIRE(values(bystander) == std::vector<int>{92});
			REQUIRE(destination.size() == 16);
		}
	}
}

TEMPLATE_LIST_TEST_CASE("map: failed copy assignment preserves both pools", "[treap_map][splay_map][exceptions]", copy_maps) {
	for (bool same_pool : {false, true}) {
		for (int budget = 0; budget < 24; ++budget) {
			copy_bomb::remaining = -1;
			TestType source;
			for (int i = 0; i < 8; ++i) source.insert(i, copy_bomb(i));
			TestType destination = same_pool ? source.sibling() : TestType{};
			destination.insert(91, copy_bomb(91));
			auto bystander = destination.sibling();
			bystander.insert(92, copy_bomb(92));
			bool threw = false;
			copy_bomb::remaining = budget;
			try {
				destination = source;
			} catch (int) {
				threw = true;
			}
			copy_bomb::remaining = -1;
			REQUIRE(mapped_values(source) == std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7});
			REQUIRE(mapped_values(destination) == (threw ? std::vector<int>{91} : mapped_values(source)));
			destination.clear();
			for (int i = 0; i < 16; ++i) destination.insert(i, copy_bomb(i));
			REQUIRE(mapped_values(bystander) == std::vector<int>{92});
			REQUIRE(destination.size() == 16);
		}
	}
}

TEST_CASE("treap_sequence: throwing construction precedes splitting", "[treap_sequence][exceptions]") {
	auto owner = std::make_shared<int>(42);
	atl::treap_sequence<copy_bomb> sequence;
	sequence.emplace_back(owner);
	sequence.emplace_back(owner);
	copy_bomb::remaining = 0;
	REQUIRE_THROWS_AS(sequence.emplace(1, sequence.at(0)), int);
	copy_bomb::remaining = -1;
	REQUIRE_THROWS_AS(sequence.emplace(1, -1), int);
	REQUIRE(sequence.size() == 2);
	sequence.clear();
	REQUIRE(owner.use_count() == 1);
}

TEST_CASE("treap_sequence: throwing algebra preserves ownership through surgery", "[treap_sequence][exceptions]") {
	using sequence_type = atl::reversible_treap_sequence<int, throwing_sum, int, throwing_mapping, throwing_compose>;
	atl::set_hash_seed(1);
	std::vector<int> model(32);
	std::iota(model.begin(), model.end(), 1);
	for (int callable = 0; callable < 3; ++callable) {
		for (int operation = 0; operation < 10; ++operation) {
			for (int budget = 0; budget < 50; ++budget) {
				throwing_sum::remaining = throwing_mapping::remaining = throwing_compose::remaining = -1;
				sequence_type sequence(model, 0, 1, throwing_sum{}, throwing_mapping{}, throwing_compose{});
				auto bystander = sequence.sibling();
				bystander.push_back(101);
				auto tail = sequence.sibling();
				tail.push_back(102);
				sequence.apply(0, sequence.size(), 2);
				if (callable == 0) throwing_sum::remaining = budget;
				if (callable == 1) throwing_mapping::remaining = budget;
				if (callable == 2) throwing_compose::remaining = budget;
				bool threw = false;
				try {
					switch (operation) {
					case 0:
						sequence.insert(12, 41);
						break;
					case 1:
						sequence.erase(10, 20);
						break;
					case 2:
						sequence.set(12, 41);
						break;
					case 3:
						sequence.apply(10, 20, 3);
						break;
					case 4:
						sequence.reverse(10, 20);
						break;
					case 5:
						tail = sequence.split(12);
						break;
					case 6:
						sequence.concat(std::move(tail));
						break;
					case 7:
						(void)sequence.max_right(12, [](int x) { return x < 500; });
						break;
					case 8:
						sequence.emplace_back(41);
						break;
					case 9:
						sequence.emplace_front(41);
						break;
					}
				} catch (int) {
					threw = true;
				}
				throwing_sum::remaining = throwing_mapping::remaining = throwing_compose::remaining = -1;
				CAPTURE(callable, operation, budget, threw);
				REQUIRE(values(bystander) == std::vector<int>{101});
				// Algebra failures permit only clear, destruction or assignment.
				sequence.clear();
				tail.clear();
				for (int i : model) sequence.push_back(i);
				REQUIRE(sequence.size() == model.size());
				REQUIRE(values(sequence) == model);
				REQUIRE(sequence.fold() == 528);
				REQUIRE(values(bystander) == std::vector<int>{101});
			}
		}
	}
}

TEST_CASE("treap_sequence: throwing predicate and read algebra leave contents intact", "[treap_sequence][exceptions]") {
	std::vector<int> model(64);
	std::iota(model.begin(), model.end(), 1);
	atl::reversible_treap_sequence<int, throwing_sum> sequence(model, 0, throwing_sum{});
	sequence.reverse(7, 31);
	std::reverse(model.begin() + 7, model.begin() + 31);
	for (int budget = 0; budget < 20; ++budget) {
		int remaining = budget;
		try {
			(void)sequence.max_right(7, [&](int x) { if (remaining-- == 0) throw 5; return x < 500; });
		} catch (int) {
		}
		REQUIRE(sequence.size() == model.size());
		REQUIRE(values(sequence) == model);
		throwing_sum::remaining = budget;
		try {
			(void)sequence.max_right(7, [](int x) { return x < 500; });
		} catch (int) {
		}
		throwing_sum::remaining = -1;
		REQUIRE(sequence.size() == model.size());
		REQUIRE(values(sequence) == model);
	}
}

namespace {
	struct owned_value {
		int sum = 0;
		std::shared_ptr<int> owner;
	};

	struct owned_sum {
		owned_value operator()(owned_value const &a, owned_value const &b) const {
			return {throwing_sum{}(a.sum, b.sum), a.owner ? a.owner : b.owner};
		}
	};
}

TEST_CASE("treap_sequence: exceptions do not retain detached resource owning nodes", "[treap_sequence][exceptions]") {
	using sequence_type = atl::treap_sequence<owned_value, owned_sum>;
	for (int operation = 0; operation < 4; ++operation) {
		for (int budget = 0; budget < 100; ++budget) {
			throwing_sum::remaining = -1;
			auto owner = std::make_shared<int>(42);
			sequence_type sequence(std::vector<owned_value>(32, {1, owner}), owned_value{}, owned_sum{});
			auto bystander = sequence.sibling();
			bystander.push_back({101, {}});
			throwing_sum::remaining = budget;
			try {
				switch (operation) {
				case 0:
					sequence.insert(12, {7, owner});
					break;
				case 1:
					sequence.erase(10, 20);
					break;
				case 2:
					sequence.set(12, {7, owner});
					break;
				case 3: {
					auto copy = sequence;
					break;
				}
				}
			} catch (int) {
			}
			throwing_sum::remaining = -1;
			sequence.clear();
			CAPTURE(operation, budget);
			REQUIRE(owner.use_count() == 1);
			REQUIRE(bystander.size() == 1);
			REQUIRE(bystander.fold().sum == 101);
		}
	}
}

namespace {
	struct bomb_add {
		copy_bomb operator()(copy_bomb const &a, copy_bomb const &b) const { return copy_bomb(a.value + b.value); }
	};

	using folded_copy_sequences = std::tuple<atl::treap_sequence<copy_bomb, bomb_add>, atl::splay_sequence<copy_bomb, bomb_add>,
											 atl::splay_sequence<copy_bomb, bomb_add, void, void, void, false, atl::detail::splay_layout_split>>;
	using folded_copy_maps = std::tuple<atl::treap_map<int, copy_bomb, std::less<>, bomb_add>,
										atl::splay_map<int, copy_bomb, std::less<>, bomb_add>>;
}

TEMPLATE_LIST_TEST_CASE("sequence: failed aggregate initialization during copying preserves ownership", "[treap_sequence][splay_sequence][exceptions]", folded_copy_sequences) {
	for (int budget = 0; budget < 64; ++budget) {
		copy_bomb::remaining = -1;
		TestType source(std::size_t(0), copy_bomb{}, bomb_add{});
		for (int i = 0; i < 8; ++i) source.emplace_back(i);
		auto destination = source.sibling();
		for (int i = 0; i < 16; ++i) destination.emplace_back(i);
		destination.clear(); // exercise recycled slots as well as fresh ones
		destination.emplace_back(91);
		bool threw = false;
		copy_bomb::remaining = budget;
		try {
			destination = source;
		} catch (int) {
			threw = true;
		}
		copy_bomb::remaining = -1;
		REQUIRE(values(source) == std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7});
		REQUIRE(values(destination) == (threw ? std::vector<int>{91} : values(source)));
		destination.clear();
		for (int i = 0; i < 32; ++i) destination.emplace_back(i);
		REQUIRE(destination.size() == 32);
		REQUIRE(destination.fold().value == 496);
		REQUIRE(source.fold().value == 28);
	}
}

TEMPLATE_LIST_TEST_CASE("map: failed aggregate initialization during copying preserves ownership", "[treap_map][splay_map][exceptions]", folded_copy_maps) {
	for (int budget = 0; budget < 64; ++budget) {
		copy_bomb::remaining = -1;
		TestType source(copy_bomb{}, bomb_add{});
		for (int i = 0; i < 8; ++i) source.insert(i, copy_bomb(i));
		auto destination = source.sibling();
		for (int i = 0; i < 16; ++i) destination.insert(i, copy_bomb(i));
		destination.clear();
		destination.insert(91, copy_bomb(91));
		bool threw = false;
		copy_bomb::remaining = budget;
		try {
			destination = source;
		} catch (int) {
			threw = true;
		}
		copy_bomb::remaining = -1;
		REQUIRE(mapped_values(source) == std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7});
		REQUIRE(mapped_values(destination) == (threw ? std::vector<int>{91} : mapped_values(source)));
		destination.clear();
		for (int i = 0; i < 32; ++i) destination.insert(i, copy_bomb(i));
		REQUIRE(destination.size() == 32);
		REQUIRE(destination.fold().value == 496);
		REQUIRE(source.fold().value == 28);
	}
}

namespace {
	struct related_depth_compose {
		static inline std::size_t calls = 0;

		int operator()(int f, int g) const {
			++calls;
			return f * g;
		}
	};
}

TEST_CASE("related trees: copying follows each tree's balance design", "[treap_map][splay_sequence][persistent_treap_sequence]") {
	atl::set_hash_seed(1);
	std::vector<int> keys(2048);
	std::iota(keys.begin(), keys.end(), 0);
	atl::treap_map<int> map(atl::sorted_unique, keys);
	for (int i = 0; i < 16; ++i) map.merge_union(atl::treap_map<int>(map));
	REQUIRE(map.size() == keys.size());
	REQUIRE(values(map) == keys);

	atl::splay_sequence<int, std::plus<>> atom(std::vector{1}, 0, std::plus<>{});
	auto repeated = atom.sibling();
	for (int i = 0; i < 4096; ++i) repeated.concat(decltype(atom)(atom));
	for (int i = 0; i < 10; ++i) atom.concat(decltype(atom)(atom));
	REQUIRE(repeated.size() == 4096);
	REQUIRE(repeated.fold() == 4096);
	REQUIRE(repeated.at(4095) == 1);
	REQUIRE(atom.size() == 1024);
	REQUIRE(atom.fold() == 1024);

	using persistent = atl::persistent_treap_sequence<int, std::plus<>, int, throwing_mapping, related_depth_compose>;
	persistent version(std::vector{1}, 0, 1, std::plus<>{}, throwing_mapping{}, related_depth_compose{});
	auto original = version;
	for (int i = 0; i < 16; ++i) version = version.concat(version);
	REQUIRE(original.size() == 1);
	REQUIRE(original.at(0) == 1);
	REQUIRE(version.size() == 65536);
	REQUIRE(version.fold() == 65536);
	for (std::size_t i = 0; i < version.size(); i += 997) {
		related_depth_compose::calls = 0;
		REQUIRE(version.at(i) == 1);
		REQUIRE(related_depth_compose::calls < 128);
	}
}

namespace {
	struct default_bomb {
		static inline bool fail = false;
		int value = 0;

		default_bomb() {
			if (fail) throw 7;
		}

		explicit default_bomb(int x) : value(x) {}
	};

	using default_copy_sequences = std::tuple<atl::treap_sequence<default_bomb>, atl::splay_sequence<default_bomb>,
											  atl::splay_sequence<default_bomb, void, void, void, void, false, atl::detail::splay_layout_split>>;
}

TEMPLATE_LIST_TEST_CASE("sequence: failed slot construction leaves shared arrays aligned", "[treap_sequence][splay_sequence][exceptions]", default_copy_sequences) {
	TestType source;
	for (int i = 0; i < 8; ++i) source.emplace_back(i);
	TestType destination;
	destination.emplace_back(91);
	default_bomb::fail = true;
	bool threw = false;
	try {
		destination = source;
	} catch (int) {
		threw = true;
	}
	default_bomb::fail = false;
	REQUIRE(threw);
	REQUIRE(destination.size() == 1);
	REQUIRE(destination.at(0).value == 91);
	for (int i = 8; i < 32; ++i) source.emplace_back(i);
	std::vector<int> result;
	source.for_each([&](default_bomb const &value) { result.push_back(value.value); });
	std::vector<int> model(32);
	std::iota(model.begin(), model.end(), 0);
	REQUIRE(source.size() == model.size());
	REQUIRE(result == model);
}

TEST_CASE("persistent sequence: failed edits preserve existing versions", "[persistent_treap_sequence][exceptions]") {
	using sequence_type = atl::persistent_treap_sequence<int, throwing_sum, int, throwing_mapping, throwing_compose>;
	std::vector<int> model{1, 2, 3, 4, 5, 6, 7, 8};
	for (int callable = 0; callable < 3; ++callable) {
		for (int budget = 0; budget < 40; ++budget) {
			throwing_sum::remaining = throwing_mapping::remaining = throwing_compose::remaining = -1;
			sequence_type sequence(model, 0, 1, throwing_sum{}, throwing_mapping{}, throwing_compose{});
			auto bystander = sequence;
			if (callable == 0) throwing_sum::remaining = budget;
			if (callable == 1) throwing_mapping::remaining = budget;
			if (callable == 2) throwing_compose::remaining = budget;
			try {
				auto changed = sequence.apply(1, 7, 2);
				changed = changed.insert(3, 41);
			} catch (int) {
			}
			throwing_sum::remaining = throwing_mapping::remaining = throwing_compose::remaining = -1;
			REQUIRE(sequence.size() == model.size());
			REQUIRE(values(sequence) == model);
			REQUIRE(values(bystander) == model);
			REQUIRE(sequence.fold() == 36);
		}
	}
}

namespace {
	struct reset_bomb {
		static inline bool fail = false;
		static inline bool fail_assignment = false;
		std::shared_ptr<int> owner;

		reset_bomb() {
			if (fail) throw 8;
		}

		explicit reset_bomb(std::shared_ptr<int> resource) : owner(std::move(resource)) {}

		reset_bomb(reset_bomb const &) = default;
		reset_bomb(reset_bomb &&) noexcept = default;
		reset_bomb &operator=(reset_bomb const &) = default;

		reset_bomb &operator=(reset_bomb &&other) {
			if (fail_assignment) throw 9;
			owner = std::move(other.owner);
			return *this;
		}

		bool operator==(reset_bomb const &) const = default;
	};

	struct reset_mapping {
		int operator()(reset_bomb const &, int value) const { return value; }
	};

	struct reset_compose {
		reset_bomb operator()(reset_bomb const &newer, reset_bomb const &older) const { return newer.owner ? newer : older; }
	};
}

TEST_CASE("treap_sequence: throwing optional resets cannot break cleanup", "[treap_sequence][exceptions]") {
	auto owner = std::make_shared<int>(42);
	{
		atl::treap_sequence<reset_bomb> sequence;
		sequence.emplace_back(owner);
		reset_bomb::fail = true;
		sequence.clear();
		// Reuse succeeds even though an optional reset could not release its value.
		sequence.emplace_back(owner);
		// Destruction also recycles safely with throwing default construction.
	}
	reset_bomb::fail = false;
	REQUIRE(owner.use_count() == 1);
	{
		atl::treap_sequence<int, std::plus<>, reset_bomb, reset_mapping, reset_compose> sequence(
			std::vector{1, 2, 3}, 0, reset_bomb{}, std::plus<>{}, reset_mapping{}, reset_compose{});
		sequence.apply(0, 3, reset_bomb(owner));
		reset_bomb::fail_assignment = true;
		sequence.clear();
	}
	reset_bomb::fail_assignment = false;
	REQUIRE(owner.use_count() == 1);
}

TEST_CASE("treap_map: throwing Op while erasing leaves no node reachable twice", "[treap_map][exceptions]") {
	using map_type = atl::treap_map<int, int, std::less<>, throwing_sum>;
	for (int budget = 0; budget < 48; ++budget) {
		for (int victim = 0; victim < 64; victim += 7) {
			throwing_sum::remaining = -1;
			map_type map(0, throwing_sum{});
			for (int k = 0; k < 64; ++k) map.insert_or_assign(k, k);
			auto other = map.sibling();
			throwing_sum::remaining = budget;
			try {
				map.erase(victim);
			} catch (int) {
			}
			throwing_sum::remaining = -1;
			// After a failed erase the handle may only be cleared; the pool must still hand out distinct slots.
			map.clear();
			for (int k = 0; k < 96; ++k) {
				map.insert_or_assign(k, k);
				other.insert_or_assign(k, 1000 + k);
			}
			REQUIRE(map.size() == 96);
			REQUIRE(other.size() == 96);
			for (int k = 0; k < 96; ++k) {
				REQUIRE(map.find(k) != nullptr);
				REQUIRE(*map.find(k) == k);
				REQUIRE(*other.find(k) == 1000 + k);
			}
			REQUIRE(map.fold(0, 96) == 95 * 96 / 2);
		}
	}
}

namespace {
	struct throwing_less {
		static inline int remaining = -1;

		bool operator()(int a, int b) const {
			if (remaining == 0) throw 10;
			if (remaining > 0) --remaining;
			return a < b;
		}
	};

	void disable_failures() {
		throwing_sum::remaining = throwing_mapping::remaining = throwing_compose::remaining = throwing_less::remaining = -1;
	}

	template<typename Tree>
	std::vector<int> bounded_values(Tree const &tree, std::size_t limit) {
		std::vector<int> result;
		tree.for_each([&](int value) {
			REQUIRE(result.size() < limit);
			result.push_back(value);
		});
		REQUIRE(result.size() == tree.size());
		return result;
	}

	using exception_sets = std::tuple<atl::treap_map<int, void, throwing_less, throwing_sum>,
									  atl::splay_map<int, void, throwing_less, throwing_sum>>;
}

namespace {
	using plain_splay_maps = std::tuple<atl::splay_map<int, int, throwing_less>,
										atl::splay_map<int, int, throwing_less, void, atl::splay_layout_interleaved>>;
}

TEMPLATE_LIST_TEST_CASE("splay_map: plain descent repairs every interrupted search", "[splay_map][exceptions]", plain_splay_maps) {
	std::vector<std::pair<int, int>> entries;
	for (int i = 0; i < 32; ++i) entries.emplace_back(2 * i, 100 + i);
	for (bool const balanced : {false, true}) {
		for (int const key : {-1, 1, 17, 32, 63, 65}) {
			for (int operation = 0; operation < 5; ++operation) {
				for (int budget = 0;; ++budget) {
					throwing_less::remaining = -1;
					TestType tree = balanced ? TestType(atl::sorted_unique, entries, throwing_less{}) : TestType{};
					if (!balanced)
						for (auto const &[stored, value] : entries) tree.insert(stored, value);
					auto sibling = tree.sibling();
					sibling.insert(101, 999);
					throwing_less::remaining = budget;
					bool threw = false;
					try {
						switch (operation) {
						case 0:
							(void)tree.find(key);
							break;
						case 1:
							(void)tree.contains(key);
							break;
						case 2:
							(void)tree.rank(key);
							break;
						case 3:
							(void)tree.next(key);
							break;
						case 4:
							(void)tree.prev(key);
							break;
						}
					} catch (int) {
						threw = true;
					}
					throwing_less::remaining = -1;
					CAPTURE(balanced, key, operation, budget);
					std::vector<std::pair<int, int>> actual;
					tree.for_each([&](int stored, int value) { actual.emplace_back(stored, value); });
					REQUIRE(actual == entries);
					REQUIRE(tree.size() == entries.size());
					for (std::size_t i = 0; i < entries.size(); ++i) {
						REQUIRE(tree.rank(entries[i].first) == i);
						REQUIRE(tree.kth(i).key == entries[i].first);
					}
					REQUIRE(sibling.size() == 1);
					REQUIRE(*sibling.find(101) == 999);
					if (!threw) break;
					REQUIRE(budget < 128);
				}
			}
		}
	}
}

TEMPLATE_LIST_TEST_CASE("maps: every throwing comparison and fold preserves ownership", "[treap_map][splay_map][exceptions]", exception_sets) {
	atl::set_hash_seed(1);
	for (int const n : {0, 1, 2, 3, 8, 17, 32}) {
		for (int position = 0; position <= n; ++position) {
			for (int operation = 0; operation < 11; ++operation) {
				for (int callable = 0; callable < 2; ++callable) {
					for (int budget = 0;; ++budget) {
						disable_failures();
						TestType tree(0, throwing_sum{}, throwing_less{});
						std::vector<int> model;
						for (int k = 0; k < n; ++k) {
							tree.insert(2 * k);
							model.push_back(2 * k);
						}
						auto sibling = tree.sibling();
						sibling.insert(101);
						auto tail = tree.sibling();
						tail.insert(103);
						if (callable == 0)
							throwing_sum::remaining = budget;
						else
							throwing_less::remaining = budget;
						bool threw = false;
						try {
							switch (operation) {
							case 0:
								tree.insert(2 * position - 1);
								model.insert(model.begin() + position, 2 * position - 1);
								break;
							case 1:
								tree.erase(2 * position);
								if (position < n) model.erase(model.begin() + position);
								break;
							case 2:
								tree.erase(2 * position, 2 * n);
								model.erase(model.begin() + position, model.end());
								break;
							case 3:
								tail = tree.split(2 * position);
								model.resize(std::size_t(position));
								break;
							case 4:
								(void)tree.contains(2 * position);
								break;
							case 5:
								(void)tree.rank(2 * position);
								break;
							case 6:
								if (position < n) (void)tree.kth(std::size_t(position));
								break;
							case 7:
								(void)tree.next(2 * position);
								break;
							case 8:
								(void)tree.fold(2 * position, 2 * n);
								break;
							case 9:
								(void)tree.prev(2 * position);
								break;
							case 10:
								tree.for_each(2 * position, 2 * n, [](int) {});
								break;
							}
						} catch (int) {
							threw = true;
						}
						disable_failures();
						CAPTURE(n, position, operation, callable, budget, threw);
						REQUIRE(bounded_values(sibling, 2) == std::vector<int>{101});
						auto const actual = bounded_values(tree, std::size_t(n + 2));
						(void)bounded_values(tail, std::size_t(n + 2));
						if (!threw) REQUIRE(actual == model);
						tree.clear();
						tail.clear();
						model.clear();
						for (int k = 0; k < n + 4; ++k) {
							tree.insert(k);
							tail.insert(200 + k);
							model.push_back(k);
						}
						REQUIRE(bounded_values(tree, model.size() + 1) == model);
						REQUIRE(tail.size() == model.size());
						REQUIRE(bounded_values(sibling, 2) == std::vector<int>{101});
						if (!threw) break; // budgets cover every call, including the first successful execution
						REQUIRE(budget < 1000);
					}
				}
			}
		}
	}
}

TEST_CASE("splay_sequence: every throwing algebra call preserves ownership", "[splay_sequence][exceptions]") {
	using sequence_type = atl::reversible_splay_sequence<int, throwing_sum, int, throwing_mapping, throwing_compose>;
	for (int const n : {0, 1, 2, 3, 8, 17, 32}) {
		for (int position = 0; position <= n; ++position) {
			for (int operation = 0; operation < 13; ++operation) {
				for (int callable = 0; callable < 4; ++callable) {
					for (int budget = 0;; ++budget) {
						disable_failures();
						std::vector<int> model(std::size_t(n), 2);
						sequence_type sequence(std::vector<int>(std::size_t(n), 1), 0, 1, throwing_sum{}, throwing_mapping{}, throwing_compose{});
						auto sibling = sequence.sibling();
						sibling.push_back(101);
						auto tail = sequence.sibling();
						tail.push_back(103);
						sequence.apply(0, sequence.size(), 2);
						sequence.reverse(0, sequence.size());
						if (callable == 0) throwing_sum::remaining = budget;
						if (callable == 1) throwing_mapping::remaining = budget;
						if (callable == 2) throwing_compose::remaining = budget;
						if (callable == 3) throwing_less::remaining = budget;
						std::size_t const index = std::size_t(position), count = std::size_t(n);
						bool threw = false;
						try {
							switch (operation) {
							case 0:
								sequence.insert(index, 7);
								model.insert(model.begin() + position, 7);
								break;
							case 1:
								sequence.erase(index, count);
								model.resize(index);
								break;
							case 2:
								if (position < n) {
									sequence.erase(index);
									model.erase(model.begin() + position);
								}
								break;
							case 3:
								if (position < n) {
									sequence.set(index, 7);
									model[index] = 7;
								}
								break;
							case 4:
								sequence.apply(index, count, 3);
								for (std::size_t k = index; k < count; ++k) model[k] *= 3;
								break;
							case 5:
								sequence.reverse(index, count);
								std::reverse(model.begin() + position, model.end());
								break;
							case 6:
								tail = sequence.split(index);
								model.resize(index);
								break;
							case 7:
								sequence.concat(std::move(tail));
								model.push_back(103);
								break;
							case 8:
								(void)sequence.max_right(index, [](int x) { return throwing_less{}(x, 25); });
								break;
							case 9:
								(void)sequence.fold(index, count);
								break;
							case 10:
								if (position < n) (void)sequence.at(index);
								break;
							case 11:
								sequence.emplace_back(7);
								model.push_back(7);
								break;
							case 12:
								sequence.emplace_front(7);
								model.insert(model.begin(), 7);
								break;
							}
						} catch (int) {
							threw = true;
						}
						disable_failures();
						CAPTURE(n, position, operation, callable, budget, threw);
						REQUIRE(bounded_values(sibling, 2) == std::vector<int>{101});
						auto const actual = bounded_values(sequence, std::size_t(n + 2));
						(void)bounded_values(tail, std::size_t(n + 2));
						if (!threw) REQUIRE(actual == model);
						sequence.clear();
						tail.clear();
						model.clear();
						for (int k = 0; k < n + 4; ++k) {
							sequence.push_back(k);
							tail.push_back(200 + k);
							model.push_back(k);
						}
						REQUIRE(bounded_values(sequence, model.size() + 1) == model);
						REQUIRE(bounded_values(sibling, 2) == std::vector<int>{101});
						if (!threw) break;
						REQUIRE(budget < 1000);
					}
				}
			}
		}
	}
}

namespace {
	struct mutation_bomb {
		static inline int remaining = -1;
		int value = 0;

		static void tick() {
			if (remaining == 0) throw 11;
			if (remaining > 0) --remaining;
		}

		mutation_bomb() { tick(); }

		explicit mutation_bomb(int v) : value(v) { tick(); }

		mutation_bomb(mutation_bomb const &other) : value(other.value) { tick(); }

		mutation_bomb(mutation_bomb &&other) : value(other.value) { tick(); }

		mutation_bomb &operator=(mutation_bomb const &other) {
			value = other.value;
			tick();
			return *this;
		}

		mutation_bomb &operator=(mutation_bomb &&other) {
			value = other.value;
			tick();
			return *this;
		}

		bool operator==(mutation_bomb const &) const = default;
	};

	struct bomb_sum {
		mutation_bomb operator()(mutation_bomb const &a, mutation_bomb const &b) const { return mutation_bomb(a.value + b.value); }
	};

	struct bomb_mapping {
		int operator()(mutation_bomb const &f, int value) const { return f.value * value; }
	};

	struct bomb_compose {
		mutation_bomb operator()(mutation_bomb const &a, mutation_bomb const &b) const { return mutation_bomb(a.value * b.value); }
	};

	using mutation_maps = std::tuple<atl::treap_map<int, mutation_bomb, std::less<>, bomb_sum>,
									 atl::splay_map<int, mutation_bomb, std::less<>, bomb_sum>,
									 atl::treap_map<int, mutation_bomb>, atl::splay_map<int, mutation_bomb>>;

	template<typename Map>
	std::vector<int> bounded_keys(Map const &tree, std::size_t limit) {
		std::vector<int> result;
		tree.for_each([&](int key, mutation_bomb const &) { REQUIRE(result.size() < limit); result.push_back(key); });
		REQUIRE(result.size() == tree.size());
		return result;
	}
}

TEMPLATE_LIST_TEST_CASE("maps: throwing payload mutations preserve shared-pool ownership", "[treap_map][splay_map][exceptions]", mutation_maps) {
	for (int const n : {1, 3, 9}) {
		for (int position = 0; position <= n; ++position) {
			for (int operation = 0; operation < 8; ++operation) {
				for (int budget = 0;; ++budget) {
					mutation_bomb::remaining = -1;
					auto tree = [] {
						if constexpr (std::constructible_from<TestType, mutation_bomb, bomb_sum>)
							return TestType(mutation_bomb(0), bomb_sum{});
						else
							return TestType{};
					}();
					for (int k = 0; k < n; ++k) tree.insert(2 * k, mutation_bomb(k));
					auto sibling = tree.sibling();
					sibling.insert(101, mutation_bomb(101));
					auto tail = tree.sibling();
					for (int k = 0; k < n; ++k) tail.insert(3 * k, mutation_bomb(k));
					mutation_bomb::remaining = budget;
					bool threw = false;
					try {
						switch (operation) {
						case 0:
							tree.insert(2 * position - 1, mutation_bomb(7));
							break;
						case 1:
							tree.insert_or_assign(2 * position, mutation_bomb(7));
							break;
						case 2:
							tree.update(2 * position, [](mutation_bomb const &v) { return mutation_bomb(v.value + 1); });
							break;
						case 3:
							tree.erase(2 * position);
							break;
						case 4:
							tree.erase(2 * position, 2 * n);
							break;
						case 5:
							tail = tree.split(2 * position);
							break;
						case 6:
							if constexpr (requires { tree.merge_union(std::move(tail)); }) tree.merge_union(std::move(tail));
							break;
						case 7:
							tail = tree;
							break;
						}
					} catch (int) {
						threw = true;
					}
					mutation_bomb::remaining = -1;
					CAPTURE(n, position, operation, budget, threw);
					if (!threw) {
						std::map<int, int> expected;
						for (int k = 0; k < n; ++k) expected.emplace(2 * k, k);
						if (operation == 0) expected.emplace(2 * position - 1, 7);
						if (operation == 1) expected[2 * position] = 7;
						if (operation == 2) ++expected[2 * position];
						if (operation == 3) expected.erase(2 * position);
						if (operation == 4 || operation == 5) expected.erase(expected.lower_bound(2 * position), expected.end());
						if (operation == 6) {
							if constexpr (requires { tree.merge_union(std::move(tail)); })
								for (int k = 0; k < n; ++k) expected.emplace(3 * k, k);
						}
						std::vector<std::pair<int, int>> actual;
						tree.for_each([&](int key, mutation_bomb const &value) { actual.emplace_back(key, value.value); });
						REQUIRE(actual == std::vector<std::pair<int, int>>(expected.begin(), expected.end()));
					}
					(void)bounded_keys(tree, std::size_t(2 * n + 2));
					(void)bounded_keys(tail, std::size_t(2 * n + 2));
					REQUIRE(bounded_keys(sibling, 2) == std::vector<int>{101});
					tree.clear();
					tail.clear();
					std::vector<int> model;
					for (int k = 0; k < n + 4; ++k) {
						tree.insert(k, mutation_bomb(k));
						tail.insert(200 + k, mutation_bomb(200 + k));
						model.push_back(k);
					}
					REQUIRE(bounded_keys(tree, model.size() + 1) == model);
					REQUIRE(bounded_keys(sibling, 2) == std::vector<int>{101});
					if (!threw) break;
					REQUIRE(budget < 2000);
				}
			}
		}
	}
}

TEST_CASE("splay_sequence: throwing payload and tag operations retain all nodes", "[splay_sequence][exceptions]") {
	for (int const n : {1, 3, 9}) {
		for (int position = 0; position <= n; ++position) {
			for (int operation = 0; operation < 7; ++operation) {
				for (int budget = 0;; ++budget) {
					mutation_bomb::remaining = -1;
					atl::reversible_splay_sequence<mutation_bomb, bomb_sum> sequence(std::vector<mutation_bomb>(std::size_t(n), mutation_bomb(1)), mutation_bomb(0), bomb_sum{});
					auto sibling = sequence.sibling();
					sibling.emplace_back(101);
					auto tail = sequence.sibling();
					tail.emplace_back(103);
					mutation_bomb::remaining = budget;
					bool threw = false;
					try {
						switch (operation) {
						case 0:
							sequence.emplace(std::size_t(position), 7);
							break;
						case 1:
							sequence.erase(std::size_t(position), sequence.size());
							break;
						case 2:
							if (position < n) sequence.set(std::size_t(position), mutation_bomb(7));
							break;
						case 3:
							sequence.reverse(std::size_t(position), sequence.size());
							break;
						case 4:
							tail = sequence.split(std::size_t(position));
							break;
						case 5:
							sequence.concat(std::move(tail));
							break;
						case 6:
							tail = sequence;
							break;
						}
					} catch (int) {
						threw = true;
					}
					mutation_bomb::remaining = -1;
					CAPTURE(n, position, operation, budget, threw);
					std::size_t count = 0;
					sequence.for_each([&](mutation_bomb const &) { REQUIRE(++count <= std::size_t(n + 1)); });
					REQUIRE(count == sequence.size());
					REQUIRE(sibling.at(0).value == 101);
					sequence.clear();
					tail.clear();
					for (int k = 0; k < n + 4; ++k) {
						sequence.emplace_back(k);
						tail.emplace_back(200 + k);
					}
					for (int k = 0; k < n + 4; ++k) {
						REQUIRE(sequence.at(std::size_t(k)).value == k);
						REQUIRE(tail.at(std::size_t(k)).value == 200 + k);
					}
					if (!threw) break;
					REQUIRE(budget < 2000);
				}
			}
		}
	}
	for (int budget = 0; budget < 100; ++budget) {
		mutation_bomb::remaining = -1;
		atl::reversible_splay_sequence<int, throwing_sum, mutation_bomb, bomb_mapping, bomb_compose> sequence(std::vector<int>(17, 1), 0, mutation_bomb(1), throwing_sum{}, bomb_mapping{}, bomb_compose{});
		sequence.apply(0, 17, mutation_bomb(2));
		auto sibling = sequence.sibling();
		sibling.push_back(101);
		mutation_bomb::remaining = budget;
		try {
			sequence.erase(4, 13);
		} catch (int) {
		}
		mutation_bomb::remaining = -1;
		(void)bounded_values(sequence, 18);
		sequence.clear();
		for (int k = 0; k < 32; ++k) sequence.push_back(k);
		REQUIRE(bounded_values(sibling, 2) == std::vector<int>{101});
	}
}

TEST_CASE("persistent_treap_sequence: failed edits preserve published versions", "[persistent_treap_sequence][exceptions]") {
	for (int const n : {1, 3, 9, 32}) {
		for (int position = 0; position < n; ++position) {
			for (int operation = 0; operation < 4; ++operation) {
				for (int budget = 0;; ++budget) {
					throwing_sum::remaining = -1;
					std::vector<int> model(std::size_t(n), 1);
					atl::persistent_treap_sequence<int, throwing_sum> sequence(model, 0, throwing_sum{});
					auto version = sequence;
					throwing_sum::remaining = budget;
					bool threw = false;
					try {
						if (operation == 0) (void)sequence.insert(std::size_t(position), 7);
						if (operation == 1) (void)sequence.erase(std::size_t(position));
						if (operation == 2) (void)sequence.set(std::size_t(position), 7);
						if (operation == 3) (void)sequence.split(std::size_t(position));
					} catch (int) {
						threw = true;
					}
					throwing_sum::remaining = -1;
					REQUIRE(values(sequence) == model);
					REQUIRE(values(version) == model);
					REQUIRE(sequence.fold() == n);
					if (!threw) break;
					REQUIRE(budget < 1000);
				}
			}
		}
	}
}

TEST_CASE("splay_sequence: tag construction and assignment budgets cover every edit", "[splay_sequence][exceptions]") {
	using sequence_type = atl::reversible_splay_sequence<int, throwing_sum, mutation_bomb, bomb_mapping, bomb_compose>;
	for (int const n : {1, 3, 9}) {
		for (int position = 0; position <= n; ++position) {
			for (int operation = 0; operation < 10; ++operation) {
				for (int budget = 0;; ++budget) {
					mutation_bomb::remaining = -1;
					sequence_type sequence(std::vector<int>(std::size_t(n), 1), 0, mutation_bomb(1), throwing_sum{}, bomb_mapping{}, bomb_compose{});
					sequence.apply(0, sequence.size(), mutation_bomb(2));
					sequence.reverse(0, sequence.size());
					auto sibling = sequence.sibling();
					sibling.push_back(101);
					auto tail = sequence.sibling();
					tail.push_back(103);
					mutation_bomb::remaining = budget;
					bool threw = false;
					try {
						switch (operation) {
						case 0:
							sequence.insert(std::size_t(position), 7);
							break;
						case 1:
							sequence.erase(std::size_t(position), sequence.size());
							break;
						case 2:
							if (position < n) sequence.set(std::size_t(position), 7);
							break;
						case 3:
							sequence.reverse(std::size_t(position), sequence.size());
							break;
						case 4:
							tail = sequence.split(std::size_t(position));
							break;
						case 5:
							sequence.concat(std::move(tail));
							break;
						case 6:
							sequence.apply(std::size_t(position), sequence.size(), mutation_bomb(3));
							break;
						case 7:
							sequence.emplace_back(7);
							break;
						case 8:
							sequence.emplace_front(7);
							break;
						case 9:
							(void)sequence.max_right(std::size_t(position), [](int x) { return x < 10; });
							break;
						}
					} catch (int) {
						threw = true;
					}
					mutation_bomb::remaining = -1;
					CAPTURE(n, position, operation, budget, threw);
					(void)bounded_values(sequence, std::size_t(n + 2));
					(void)bounded_values(tail, std::size_t(n + 2));
					REQUIRE(bounded_values(sibling, 2) == std::vector<int>{101});
					sequence.clear();
					tail.clear();
					std::vector<int> model;
					for (int k = 0; k < n + 4; ++k) {
						sequence.push_back(k);
						tail.push_back(k + 200);
						model.push_back(k);
					}
					REQUIRE(bounded_values(sequence, model.size() + 1) == model);
					REQUIRE(bounded_values(sibling, 2) == std::vector<int>{101});
					if (!threw) break;
					REQUIRE(budget < 2000);
				}
			}
		}
	}
}

TEST_CASE("treap_map: union recovers all split and recursion frontiers", "[treap_map][exceptions]") {
	using map_type = atl::treap_map<int, void, throwing_less, throwing_sum>;
	for (int const n : {1, 3, 9, 32}) {
		for (int position = 0; position <= n; ++position) {
			for (int callable = 0; callable < 2; ++callable) {
				for (int budget = 0;; ++budget) {
					disable_failures();
					map_type tree(0, throwing_sum{}, throwing_less{});
					auto tail = tree.sibling();
					std::vector<int> model;
					for (int k = 0; k < n; ++k) {
						tree.insert(2 * k);
						model.push_back(2 * k);
					}
					for (int k = position; k < n + position; ++k) {
						tail.insert(3 * k);
						model.push_back(3 * k);
					}
					std::ranges::sort(model);
					model.erase(std::unique(model.begin(), model.end()), model.end());
					auto sibling = tree.sibling();
					sibling.insert(101);
					if (callable == 0)
						throwing_sum::remaining = budget;
					else
						throwing_less::remaining = budget;
					bool threw = false;
					try {
						tree.merge_union(std::move(tail));
					} catch (int) {
						threw = true;
					}
					disable_failures();
					CAPTURE(n, position, callable, budget, threw);
					auto const actual = bounded_values(tree, std::size_t(2 * n + 1));
					REQUIRE(tail.empty());
					if (!threw) REQUIRE(actual == model);
					tree.clear();
					for (int k = 0; k < 2 * n + 4; ++k) {
						tree.insert(k);
						tail.insert(200 + k);
					}
					REQUIRE(bounded_values(sibling, 2) == std::vector<int>{101});
					REQUIRE(tree.size() == std::size_t(2 * n + 4));
					if (!threw) break;
					REQUIRE(budget < 2000);
				}
			}
		}
	}
}
