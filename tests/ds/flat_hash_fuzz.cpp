#include <atl/ds/flat_hash_map.hpp>
#include <atl/ds/flat_hash_set.hpp>
#include <atl/types/alias.hpp>
#include <array>
#include <catch2/catch.hpp>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <random>
#include <ranges>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include "../fuzz_support.hpp"

TEST_CASE("flat hash A1: mapped arguments survive growth", "[flat_hash_fuzz][A1]") {
	SECTION("plain mapped argument") {
		atl::flat_hash_map<int, int> values;
		values[0] = 42;
		for (int key = 1; key < 64; ++key) {
			REQUIRE(values.try_emplace(key, values.at(0)));
			REQUIRE(values.at(key) == 42);
		}
	}
	SECTION("allocating mapped argument") {
		atl::flat_hash_map<int, std::string> values;
		std::string const expected(100, 'x');
		values[0] = expected;
		for (int key = 1; key < 64; ++key) {
			REQUIRE(values.insert(key, values.at(0)));
			REQUIRE(values.at(key) == expected);
		}
	}
}

TEST_CASE("flat hash A2: failed reserve preserves storage", "[flat_hash_fuzz][A2]") {
	auto const failures = atl_test::fuzz::allocation_sweep([] {
		atl::flat_hash_map<std::string, std::string> values;
		values.insert(std::string(100, 'k'), std::string(100, 'v'));
		auto const capacity = values.capacity();
		auto const *entry = std::addressof(*values.begin());
		return std::tuple(std::move(values), capacity, entry); }, [](auto &state) { std::get<0>(state).reserve(128); }, [](auto const &state, bool has_failed) {
		auto const &values = std::get<0>(state);
		REQUIRE(values.size() == 1);
		REQUIRE(values.begin() != values.end());
		REQUIRE(values.find(std::string(100, 'k')) != values.end());
		REQUIRE(values.at(std::string(100, 'k')) == std::string(100, 'v'));
		if (has_failed) {
			REQUIRE(values.capacity() == std::get<1>(state));
			REQUIRE(std::addressof(*values.begin()) == std::get<2>(state));
		} });
	REQUIRE(failures >= 2);
}

namespace {
	/** @brief Keys and values span frequent duplicates and allocating strings. */
	template<typename T>
	T fuzz_value(std::uint64_t number) {
		if constexpr (std::same_as<T, std::string>)
			return std::to_string(number) + std::string(96, 'x');
		else if constexpr (std::same_as<T, std::unique_ptr<int>>)
			return std::make_unique<int>(static_cast<int>(number % 10000));
		else
			return static_cast<T>(number);
	}

	/** @brief Compare nullable ownership by value rather than address. */
	template<typename T>
	bool equal_mapped(T const &actual, T const &expected) {
		if constexpr (std::same_as<T, std::unique_ptr<int>>) {
			if (static_cast<bool>(actual) != static_cast<bool>(expected)) return false;
			return !actual || *actual == *expected;
		} else {
			return actual == expected;
		}
	}

	/** @brief Verify membership, payloads and exactly one iteration visit per key. */
	template<typename Map, typename Model>
	void check_map(Map const &values, Model const &model) {
		REQUIRE(values.size() == model.size());
		std::unordered_set<typename Map::key_type> visited;
		for (auto const &entry : values) {
			REQUIRE(visited.insert(entry.first).second);
			auto const expected = model.find(entry.first);
			REQUIRE(expected != model.end());
			REQUIRE(equal_mapped(entry.second, expected->second));
			auto const found = values.find(entry.first);
			REQUIRE(found != values.end());
			REQUIRE(equal_mapped(found->second, entry.second));
		}
		REQUIRE(visited.size() == values.size());
		for (auto const &entry : model) {
			auto const found = values.find(entry.first);
			REQUIRE(found != values.end());
			REQUIRE(equal_mapped(found->second, entry.second));
		}
	}

	/** @brief Verify membership and exactly one iteration visit per key. */
	template<typename Set, typename Model>
	void check_set(Set const &values, Model const &model) {
		REQUIRE(values.size() == model.size());
		std::unordered_set<typename Set::key_type> visited;
		for (auto const &key : values) {
			REQUIRE(visited.insert(key).second);
			REQUIRE(model.contains(key));
			REQUIRE(values.find(key) != values.end());
		}
		REQUIRE(visited.size() == values.size());
		for (auto const &key : model) REQUIRE(values.contains(key));
	}

	/** @brief Differential insertion using live key/value arguments, including move-only ownership. */
	template<typename Key, typename T>
	void alias_map(atl::flat_hash_map<Key, T> &values, std::unordered_map<Key, T> &model, Key key, std::mt19937_64 &random) {
		auto &entry = atl_test::fuzz::alias(values, random);
		Key const source_key = entry.first;
		if constexpr (std::same_as<T, std::unique_ptr<int>>) {
			REQUIRE(values.try_emplace(key, std::move(entry.second)) == model.try_emplace(key, std::move(model.at(source_key))).second);
		} else {
			T const expected = entry.second;
			switch (random() % 6) {
			case 0:
				REQUIRE(values.try_emplace(key, entry.second) == model.try_emplace(key, expected).second);
				break;
			case 1: {
				bool const is_new = model.emplace(key, expected).second;
				REQUIRE(values.insert(std::move(key), entry.second) == is_new);
				break;
			}
			case 2:
				REQUIRE(equal_mapped(values[entry.first], model.at(source_key)));
				break;
			case 3:
				REQUIRE(values.emplace(key, entry.second) == model.emplace(key, expected).second);
				break;
			case 4:
				if constexpr (std::same_as<Key, T>) {
					Key const destination = entry.second;
					T const payload = entry.first;
					REQUIRE(values.try_emplace(entry.second, entry.first) == model.try_emplace(destination, payload).second);
				} else {
					REQUIRE_FALSE(values.insert(entry.first, entry.second));
				}
				break;
			default:
				if constexpr (std::same_as<Key, T>) {
					Key const destination = entry.second;
					REQUIRE(equal_mapped(values[entry.second], model[destination]));
				} else {
					REQUIRE_FALSE(values.try_emplace(entry.first, entry.second));
				}
			}
		}
	}

	/** @brief Exercise the complete map API against the standard container. */
	template<typename Key, typename T>
	void fuzz_map() {
		auto const seed = atl_test::fuzz::setting("ATL_FUZZ_SEED", 0x41544c);
		auto const iterations = atl_test::fuzz::setting("ATL_FUZZ_ITERS", 1200);
		INFO("ATL_FUZZ_SEED=" << seed << " ATL_FUZZ_ITERS=" << iterations);
		atl::set_hash_seed(seed);
		atl::flat_hash_map<Key, T> values;
		std::unordered_map<Key, T> model;
		atl_test::fuzz::sequence([&](std::mt19937_64 &random, std::uint64_t step) {
			auto const number = random();
			Key key = fuzz_value<Key>(number % 8 == 0 ? number % 100000 : number % 32);
			auto const payload = random() % 10000;
			if (!values.empty() && random() % 4 == 0) {
				alias_map(values, model, key, random);
			} else {
				switch (random() % 23) {
				case 0: {
					auto &actual = values[key];
					auto &expected = model[key];
					REQUIRE(equal_mapped(actual, expected));
					actual = fuzz_value<T>(payload);
					expected = fuzz_value<T>(payload);
					break;
				}
				case 1: {
					T value = fuzz_value<T>(payload);
					if constexpr (std::copyable<T>)
						REQUIRE(values.insert(key, value) == model.emplace(key, value).second);
					else
						REQUIRE(values.insert(key, std::move(value)) == model.emplace(key, fuzz_value<T>(payload)).second);
					break;
				}
				case 2: {
					Key moved_key = key;
					REQUIRE(values.insert(std::move(moved_key), fuzz_value<T>(payload)) == model.emplace(key, fuzz_value<T>(payload)).second);
					break;
				}
				case 3:
					REQUIRE(values.try_emplace(key, fuzz_value<T>(payload)) == model.try_emplace(key, fuzz_value<T>(payload)).second);
					break;
				case 4: {
					Key moved_key = key;
					REQUIRE(values.try_emplace(std::move(moved_key), fuzz_value<T>(payload)) == model.try_emplace(key, fuzz_value<T>(payload)).second);
					break;
				}
				case 5:
					REQUIRE(values.emplace(key, fuzz_value<T>(payload)) == model.emplace(key, fuzz_value<T>(payload)).second);
					break;
				case 6:
					REQUIRE(values.erase(key) == (model.erase(key) != 0));
					break;
				case 7: {
					auto const actual = values.find(key);
					auto const expected = model.find(key);
					REQUIRE((actual == values.end()) == (expected == model.end()));
					if (actual != values.end()) REQUIRE(equal_mapped(actual->second, expected->second));
					break;
				}
				case 8:
					REQUIRE(values.contains(key) == model.contains(key));
					REQUIRE(values.count(key) == model.count(key));
					break;
				case 9:
					if (model.contains(key)) REQUIRE(equal_mapped(values.at(key), model.at(key)));
					if constexpr (std::copyable<T>) {
						T fallback = fuzz_value<T>(payload);
						REQUIRE(values.at_or(key, fallback) == (model.contains(key) ? model.at(key) : fallback));
					}
					break;
				case 10:
					if (random() % 16 == 0) {
						values.clear();
						model.clear();
					}
					break;
				case 11:
					values.reserve(static_cast<std::size_t>(random() % 512));
					break;
				case 12:
					if constexpr (std::copyable<T>) {
						auto copied = values;
						check_map(copied, model);
						copied.clear();
						copied.insert(key, fuzz_value<T>(payload));
						copied = values;
						check_map(copied, model);
						values = copied;
					}
					break;
				case 13: {
					auto moved = std::move(values);
					atl_test::fuzz::moved_from(values, [&](auto const &source) { check_map(source, std::unordered_map<Key, T>{}); });
					check_map(moved, model);
					values = std::move(moved);
					atl_test::fuzz::moved_from(moved, [&](auto const &source) { check_map(source, std::unordered_map<Key, T>{}); });
					moved.try_emplace(key, fuzz_value<T>(payload));
					REQUIRE(moved.contains(key));
					break;
				}
				case 14: {
					if (random() % 16 != 0) break;
					auto &self = values;
					values = std::move(self);
					model.clear();
					atl_test::fuzz::moved_from(values, [&](auto const &source) { check_map(source, model); });
					break;
				}
				case 15:
					if constexpr (std::copyable<T>) {
						auto const &self = values;
						values = self;
					}
					break;
				case 16: {
					if (random() % 8 != 0) break;
					atl::flat_hash_map<Key, T> other;
					std::unordered_map<Key, T> other_model;
					other.try_emplace(key, fuzz_value<T>(payload));
					other_model.try_emplace(key, fuzz_value<T>(payload));
					std::swap(values, other);
					model.swap(other_model);
					check_map(other, other_model);
					break;
				}
				case 17: {
					std::vector<std::pair<Key, T>> entries;
					for (std::uint64_t index = 0; index < 3; ++index) {
						Key const range_key = fuzz_value<Key>(index == 2 ? number % 32 : (number + index) % 32);
						entries.emplace_back(range_key, fuzz_value<T>(payload + index));
						model.emplace(range_key, fuzz_value<T>(payload + index));
					}
					if constexpr (std::copyable<T>) {
						if (random() % 2 == 0)
							values.insert(entries);
						else
							values.insert(std::move(entries));
					} else {
						values.insert(std::move(entries));
					}
					break;
				}
				case 18:
					check_map(values, model);
					break;
				case 19: {
					bool const is_new = !model.contains(key);
					REQUIRE(values.insert_or_assign(key, fuzz_value<T>(payload)) == is_new);
					model.insert_or_assign(key, fuzz_value<T>(payload));
					break;
				}
				case 20:
					if constexpr (std::same_as<Key, std::string>) {
						std::string_view const view(key);
						REQUIRE(values.contains(view) == model.contains(key));
						REQUIRE(values.count(view) == model.count(key));
						REQUIRE((values.find(view) == values.end()) == !model.contains(key));
						if (model.contains(key)) REQUIRE(values.at(view) == model.at(key));
						T const fallback = fuzz_value<T>(payload);
						REQUIRE(values.at_or(view, fallback) == (model.contains(key) ? model.at(key) : fallback));
					}
					break;
				case 21:
					if constexpr (std::same_as<Key, std::string>) REQUIRE(values.erase(std::string_view(key)) == (model.erase(key) != 0));
					break;
				default: {
					Key moved_key = key;
					bool const is_new = !model.contains(key);
					REQUIRE(values.insert_or_assign(std::move(moved_key), fuzz_value<T>(payload)) == is_new);
					model.insert_or_assign(key, fuzz_value<T>(payload));
				}
				}
			}
			REQUIRE(values.size() == model.size());
			if (step % 7 == 0) check_map(values, model);
		});
		INFO("step=" << iterations);
		check_map(values, model);
	}

	/** @brief Exercise set mutation, lookup and ownership against the standard container. */
	template<typename Key>
	void fuzz_set() {
		auto const seed = atl_test::fuzz::setting("ATL_FUZZ_SEED", 0x41544c);
		auto const iterations = atl_test::fuzz::setting("ATL_FUZZ_ITERS", 1200);
		INFO("ATL_FUZZ_SEED=" << seed << " ATL_FUZZ_ITERS=" << iterations);
		atl::set_hash_seed(seed);
		atl::flat_hash_set<Key> values;
		std::unordered_set<Key> model;
		atl_test::fuzz::sequence([&](std::mt19937_64 &random, std::uint64_t step) {
			auto const number = random();
			Key key = fuzz_value<Key>(number % 8 == 0 ? number % 100000 : number % 32);
			if (!values.empty() && random() % 4 == 0) {
				auto const &stored = atl_test::fuzz::alias(values, random);
				REQUIRE_FALSE(values.insert(stored));
				REQUIRE_FALSE(values.emplace(stored));
			} else {
				switch (random() % 16) {
				case 0:
					REQUIRE(values.insert(key) == model.insert(key).second);
					break;
				case 1: {
					Key moved_key = key;
					REQUIRE(values.insert(std::move(moved_key)) == model.insert(key).second);
					break;
				}
				case 2:
					REQUIRE(values.emplace(key) == model.emplace(key).second);
					break;
				case 3:
					REQUIRE(values.erase(key) == (model.erase(key) != 0));
					break;
				case 4:
					REQUIRE((values.find(key) == values.end()) == (model.find(key) == model.end()));
					REQUIRE(values.contains(key) == model.contains(key));
					REQUIRE(values.count(key) == model.count(key));
					break;
				case 5:
					if (random() % 16 == 0) {
						values.clear();
						model.clear();
					}
					break;
				case 6:
					values.reserve(static_cast<std::size_t>(random() % 512));
					break;
				case 7: {
					auto copied = values;
					check_set(copied, model);
					copied.clear();
					copied.insert(key);
					copied = values;
					check_set(copied, model);
					values = copied;
					break;
				}
				case 8: {
					auto moved = std::move(values);
					atl_test::fuzz::moved_from(values, [&](auto const &source) { check_set(source, std::unordered_set<Key>{}); });
					check_set(moved, model);
					values = std::move(moved);
					atl_test::fuzz::moved_from(moved, [&](auto const &source) { check_set(source, std::unordered_set<Key>{}); });
					REQUIRE(moved.insert(key));
					break;
				}
				case 9: {
					auto const &self = values;
					values = self;
					break;
				}
				case 10: {
					if (random() % 16 != 0) break;
					auto &self = values;
					values = std::move(self);
					model.clear();
					atl_test::fuzz::moved_from(values, [&](auto const &source) { check_set(source, model); });
					break;
				}
				case 11: {
					if (random() % 8 != 0) break;
					atl::flat_hash_set<Key> other;
					std::unordered_set<Key> other_model;
					other.insert(key);
					other_model.insert(key);
					std::swap(values, other);
					model.swap(other_model);
					check_set(other, other_model);
					break;
				}
				case 12: {
					std::vector<Key> entries{key, fuzz_value<Key>((number + 1) % 32), key};
					model.insert(entries.begin(), entries.end());
					if (random() % 2 == 0)
						values.insert(entries);
					else
						values.insert(std::move(entries));
					break;
				}
				case 13:
					if constexpr (std::same_as<Key, std::string>) {
						std::string_view const view(key);
						REQUIRE(values.contains(view) == model.contains(key));
						REQUIRE(values.count(view) == model.count(key));
						REQUIRE((values.find(view) == values.end()) == !model.contains(key));
					}
					break;
				case 14:
					if constexpr (std::same_as<Key, std::string>) REQUIRE(values.erase(std::string_view(key)) == (model.erase(key) != 0));
					break;
				default:
					check_set(values, model);
				}
			}
			REQUIRE(values.size() == model.size());
			if (step % 7 == 0) check_set(values, model);
		});
		INFO("step=" << iterations);
		check_set(values, model);
	}
}

TEST_CASE("flat hash map uint64 uint32 differential fuzz", "[flat_hash_fuzz][fuzz]") { fuzz_map<atl::uint64, atl::uint32>(); }

TEST_CASE("flat hash map string differential fuzz", "[flat_hash_fuzz][fuzz]") { fuzz_map<std::string, std::string>(); }

TEST_CASE("flat hash map move-only differential fuzz", "[flat_hash_fuzz][fuzz]") { fuzz_map<int, std::unique_ptr<int>>(); }

TEST_CASE("flat hash set uint32 differential fuzz", "[flat_hash_fuzz][fuzz]") { fuzz_set<atl::uint32>(); }

TEST_CASE("flat hash set string differential fuzz", "[flat_hash_fuzz][fuzz]") { fuzz_set<std::string>(); }

TEST_CASE("flat hash map rvalue range preserves source keys", "[flat_hash_fuzz][range]") {
	using default_map = atl::flat_hash_map<std::string, std::unique_ptr<int>>;
	using alternate_map = atl::flat_hash_map<std::string, std::unique_ptr<int>, std::hash<std::string>, std::equal_to<std::string>>;
	auto check_transfer = []<typename Source, typename Destination>() {
		Source source;
		Destination destination;
		for (std::uint64_t key = 0; key < 16; ++key) source.insert(fuzz_value<std::string>(key), fuzz_value<std::unique_ptr<int>>(key + 100));

		destination.insert(std::move(source));

		std::unordered_map<std::string, std::unique_ptr<int>> source_model;
		for (std::uint64_t key = 0; key < 16; ++key) source_model.emplace(fuzz_value<std::string>(key), nullptr);
		atl_test::fuzz::moved_from(source, [&](auto const &value) { check_map(value, source_model); }, [](auto const &value) { REQUIRE(value.size() == 16); });
		std::unordered_set<std::string> visited;
		for (auto const &entry : source) {
			visited.insert(entry.first);
			REQUIRE(source.contains(entry.first));
			REQUIRE_FALSE(entry.second);
		}
		REQUIRE(source.size() == visited.size());
		REQUIRE(source.size() == 16);
		REQUIRE(destination.size() == 16);
		for (std::uint64_t key = 0; key < 16; ++key) {
			auto const expected = fuzz_value<std::string>(key);
			REQUIRE(visited.contains(expected));
			REQUIRE(destination.contains(expected));
			REQUIRE(destination.at(expected));
			REQUIRE(*destination.at(expected) == static_cast<int>(key + 100));
		}
	};
	SECTION("same specialization") { check_transfer.template operator()<default_map, default_map>(); }
	SECTION("different source policies") { check_transfer.template operator()<alternate_map, default_map>(); }
	SECTION("different destination policies") { check_transfer.template operator()<default_map, alternate_map>(); }
}

namespace {
	/** @brief A copy-assignment failure can leave an unpublished slot partially written. */
	struct throwing_key {
		int value = 0;							 ///< Key identity.
		static inline bool should_throw = false; ///< Arm copy assignment only.
		throwing_key() = default;

		explicit throwing_key(int input) : value(input) {}

		throwing_key(throwing_key const &) = default;
		throwing_key(throwing_key &&) noexcept = default;
		throwing_key &operator=(throwing_key &&) noexcept = default;

		throwing_key &operator=(throwing_key const &other) {
			value = other.value;
			if (should_throw) throw std::runtime_error("key assignment");
			return *this;
		}

		bool operator==(throwing_key const &) const = default;
	};

	/** @brief All keys share a probe chain, making tombstone reuse deterministic. */
	struct collision_hash {
		std::size_t operator()(throwing_key const &) const noexcept { return 0; }
	};

	/** @brief Construction and assignment can fail independently of key storage. */
	struct throwing_mapped {
		int value = 0;								  ///< Payload.
		static inline bool should_throw = false;	  ///< Arm conversion construction.
		static inline bool should_throw_move = false; ///< Arm assignment into a slot.
		throwing_mapped() = default;

		explicit throwing_mapped(int input) : value(input) {
			if (should_throw) throw std::runtime_error("mapped construction");
		}

		throwing_mapped(throwing_mapped const &) = default;
		throwing_mapped(throwing_mapped &&) noexcept = default;
		throwing_mapped &operator=(throwing_mapped const &) = default;

		throwing_mapped &operator=(throwing_mapped &&other) {
			value = other.value;
			if (should_throw_move) throw std::runtime_error("mapped assignment");
			return *this;
		}
	};

	/** @brief Reset exception switches even if a Catch assertion fails. */
	struct reset_throw_switches {
		~reset_throw_switches() {
			throwing_key::should_throw = false;
			throwing_mapped::should_throw = false;
			throwing_mapped::should_throw_move = false;
		}
	};
}

TEST_CASE("flat hash A3: throwing key assignment retains tombstone accounting", "[flat_hash_fuzz][A3]") {
	reset_throw_switches reset;
	SECTION("set") {
		atl::flat_hash_set<throwing_key, collision_hash> values(3);
		for (int key = 0; key < 5; ++key) values.emplace(key);
		auto const capacity = values.capacity();
		REQUIRE(values.erase(throwing_key(0)));
		throwing_key const candidate(5);
		throwing_key::should_throw = true;
		REQUIRE_THROWS_AS(values.insert(candidate), std::runtime_error);
		throwing_key::should_throw = false;
		REQUIRE(values.size() == 4);
		REQUIRE_FALSE(values.contains(candidate));
		REQUIRE(values.insert(candidate));
		REQUIRE(values.capacity() == capacity);
		REQUIRE(values.emplace(6));
		REQUIRE(values.capacity() > capacity);
		for (int key = 1; key <= 6; ++key) REQUIRE(values.contains(throwing_key(key)));
	}
	SECTION("map") {
		atl::flat_hash_map<throwing_key, int, collision_hash> values(3);
		for (int key = 0; key < 5; ++key) values.try_emplace(throwing_key(key), key);
		auto const capacity = values.capacity();
		REQUIRE(values.erase(throwing_key(0)));
		throwing_key const candidate(5);
		throwing_key::should_throw = true;
		REQUIRE_THROWS_AS(values.try_emplace(candidate, 5), std::runtime_error);
		throwing_key::should_throw = false;
		REQUIRE(values.size() == 4);
		REQUIRE_FALSE(values.contains(candidate));
		REQUIRE(values.try_emplace(candidate, 5));
		REQUIRE(values.capacity() == capacity);
		REQUIRE(values.try_emplace(throwing_key(6), 6));
		REQUIRE(values.capacity() > capacity);
		for (int key = 1; key <= 6; ++key) REQUIRE(values.at(throwing_key(key)) == key);
	}
}

TEST_CASE("flat hash A4: throwing mapped operations do not publish keys", "[flat_hash_fuzz][A4]") {
	reset_throw_switches reset;
	atl::flat_hash_map<int, throwing_mapped> values(16);
	values.try_emplace(0, 7);
	throwing_mapped::should_throw = true;
	REQUIRE_FALSE(values.try_emplace(0, 42));
	REQUIRE_THROWS_AS(values.try_emplace(1, 42), std::runtime_error);
	throwing_mapped::should_throw = false;
	REQUIRE(values.size() == 1);
	REQUIRE_FALSE(values.contains(1));
	REQUIRE(values.at(0).value == 7);
	throwing_mapped const payload(19);
	throwing_mapped::should_throw_move = true;
	REQUIRE_THROWS_AS(values.insert(2, payload), std::runtime_error);
	REQUIRE_THROWS_AS(values.emplace(3, payload), std::runtime_error);
	REQUIRE_THROWS_AS(values.insert_or_assign(4, payload), std::runtime_error);
	REQUIRE_THROWS_AS(values[5], std::runtime_error);
	throwing_mapped::should_throw_move = false;
	REQUIRE(values.size() == 1);
	for (int key = 1; key <= 5; ++key) REQUIRE_FALSE(values.contains(key));
	REQUIRE(values.try_emplace(1, 42));
	REQUIRE(values.at(1).value == 42);
}

TEST_CASE("flat hash A1: every map insertion consumes aliases before growth", "[flat_hash_fuzz][A1]") {
	for (unsigned operation = 0; operation < 9; ++operation) {
		INFO("insertion overload=" << operation);
		atl::flat_hash_map<std::string, std::string> values(3);
		for (std::uint64_t key = 0; key < 5; ++key) values.insert(fuzz_value<std::string>(key), fuzz_value<std::string>(key + 100));
		auto const capacity = values.capacity();
		auto const source = fuzz_value<std::string>(0);
		auto const destination = values.at(source);
		auto const expected = values.at(source);
		std::string const candidate = fuzz_value<std::string>(999);
		switch (operation) {
		case 0:
			REQUIRE(values.try_emplace(candidate, values.at(source)));
			break;
		case 1:
			REQUIRE(values.try_emplace(std::string(candidate), values.at(source).data(), values.at(source).size()));
			break;
		case 2:
			REQUIRE(values.insert(candidate, values.at(source)));
			break;
		case 3:
			REQUIRE(values.insert(std::string(candidate), values.at(source)));
			break;
		case 4:
			REQUIRE(values.emplace(candidate, values.at(source)));
			break;
		case 5:
			REQUIRE(values[values.at(source)].empty());
			break;
		case 6:
			REQUIRE(values.try_emplace(values.at(source), values.begin()->first));
			break;
		case 7:
			REQUIRE(values.insert_or_assign(values.at(source), expected));
			break;
		default:
			REQUIRE(values.insert(values.at(source).c_str(), values.at(source)));
		}
		REQUIRE(values.capacity() > capacity);
		REQUIRE(values.at(source) == expected);
		if (operation < 5) REQUIRE(values.at(candidate) == expected);
		if (operation == 5) REQUIRE(values.contains(destination));
	}
}

namespace {
	using string_map = atl::flat_hash_map<std::string, std::string>;
	using string_set = atl::flat_hash_set<std::string>;

	/** @brief A five-element table is one fresh slot away from growth. */
	string_map allocation_map() {
		string_map values(3);
		for (std::uint64_t key = 0; key < 5; ++key) values.insert(fuzz_value<std::string>(key), fuzz_value<std::string>(key + 100));
		return values;
	}

	/** @brief Reference contents for the allocation-failure map. */
	std::unordered_map<std::string, std::string> allocation_map_model() {
		std::unordered_map<std::string, std::string> model;
		for (std::uint64_t key = 0; key < 5; ++key) model.emplace(fuzz_value<std::string>(key), fuzz_value<std::string>(key + 100));
		return model;
	}

	/** @brief A five-element set is one fresh slot away from growth. */
	string_set allocation_set() {
		string_set values(3);
		for (std::uint64_t key = 0; key < 5; ++key) values.insert(fuzz_value<std::string>(key));
		return values;
	}

	/** @brief Reference contents for the allocation-failure set. */
	std::unordered_set<std::string> allocation_set_model() {
		std::unordered_set<std::string> model;
		for (std::uint64_t key = 0; key < 5; ++key) model.insert(fuzz_value<std::string>(key));
		return model;
	}
}

TEST_CASE("flat hash string map allocation failure sweeps", "[flat_hash_fuzz][allocations]") {
	auto const old = allocation_map_model();
	auto const key = fuzz_value<std::string>(5);
	auto const payload = fuzz_value<std::string>(100);
	for (bool has_spare_capacity : {false, true}) {
		for (unsigned operation = 0; operation < 4; ++operation) {
			INFO("map operation=" << operation << " spare capacity=" << has_spare_capacity);
			auto const failures = atl_test::fuzz::allocation_sweep([&] {
			auto values = allocation_map();
			if (has_spare_capacity) values.reserve(128);
			return values; }, [&](auto &values) {
			switch (operation) {
			case 0:
				values.insert(key, values.at(fuzz_value<std::string>(0)));
				break;
			case 1:
				values.try_emplace(key, values.at(fuzz_value<std::string>(0)));
				break;
			case 2:
				values.reserve(1024);
				break;
			case 3: {
				std::array<std::pair<std::string, std::string>, 1> const entries{std::pair(key, payload)};
				values.insert(entries);
				break;
			}
			} }, [&](auto const &values, bool has_failed) {
			auto expected = old;
			if (operation != 2 && (!has_failed || values.contains(key))) expected.emplace(key, payload);
			check_map(values, expected); });
			REQUIRE(failures > 0);
		}
	}
	for (std::size_t const reservation : {std::size_t(0), std::size_t(128)}) {
		atl_test::fuzz::allocation_sweep([&] {
			auto target = allocation_map();
			target.reserve(reservation);
			auto source = allocation_map();
			for (std::uint64_t index = 5; index < 12; ++index) source.insert(fuzz_value<std::string>(index), fuzz_value<std::string>(index + 100));
			return std::pair(std::move(target), std::move(source)); }, [](auto &state) { state.first = state.second; }, [&](auto const &state, bool has_failed) {
			auto source_model = old;
			for (std::uint64_t index = 5; index < 12; ++index) source_model.emplace(fuzz_value<std::string>(index), fuzz_value<std::string>(index + 100));
			check_map(state.second, source_model);
			check_map(state.first, has_failed ? old : source_model); });
	}
}

TEST_CASE("flat hash string set allocation failure sweeps", "[flat_hash_fuzz][allocations]") {
	auto const old = allocation_set_model();
	auto const key = fuzz_value<std::string>(5);
	for (bool has_spare_capacity : {false, true}) {
		for (unsigned operation = 0; operation < 5; ++operation) {
			INFO("set operation=" << operation << " spare capacity=" << has_spare_capacity);
			auto const failures = atl_test::fuzz::allocation_sweep([&] {
			auto values = allocation_set();
			if (has_spare_capacity) values.reserve(128);
			return values; }, [&](auto &values) {
			switch (operation) {
			case 0:
				values.insert(key);
				break;
			case 1:
				values.emplace(key.data(), key.size());
				break;
			case 2:
				values.reserve(1024);
				break;
			case 3: {
				std::array<std::string, 1> const entries{key};
				values.insert(entries);
				break;
			}
			default: {
				auto range = std::views::single(key) | std::views::filter([](auto const &) { return true; });
				values.insert(range);
			}
			} }, [&](auto const &values, bool has_failed) {
			auto expected = old;
			if (operation != 2 && (!has_failed || values.contains(key))) expected.insert(key);
			check_set(values, expected); });
			REQUIRE(failures > 0);
		}
	}
	for (std::size_t const reservation : {std::size_t(0), std::size_t(128)}) {
		atl_test::fuzz::allocation_sweep([&] {
			auto target = allocation_set();
			target.reserve(reservation);
			auto source = allocation_set();
			for (std::uint64_t index = 5; index < 12; ++index) source.insert(fuzz_value<std::string>(index));
			return std::pair(std::move(target), std::move(source)); }, [](auto &state) { state.first = state.second; }, [&](auto const &state, bool has_failed) {
			auto source_model = old;
			for (std::uint64_t index = 5; index < 12; ++index) source_model.insert(fuzz_value<std::string>(index));
			check_set(state.second, source_model);
			check_set(state.first, has_failed ? old : source_model); });
	}
}

namespace {
	/** @brief Count all constructions without adding allocation to the insertion path. */
	struct counted_mapped {
		int value = 0;							  ///< Payload.
		static inline unsigned constructions = 0; ///< Constructors since the last reset.

		counted_mapped() { ++constructions; }

		explicit counted_mapped(int input) : value(input) { ++constructions; }

		counted_mapped(counted_mapped const &other) : value(other.value) { ++constructions; }

		counted_mapped(counted_mapped &&other) noexcept : value(other.value) { ++constructions; }

		counted_mapped &operator=(counted_mapped const &) = default;
		counted_mapped &operator=(counted_mapped &&) noexcept = default;
	};
}

TEST_CASE("flat hash insertion keeps hit and non-growing construction costs", "[flat_hash_fuzz][construction_cost]") {
	atl::flat_hash_map<int, counted_mapped> values(3);
	for (int key = 0; key < 5; ++key) values.try_emplace(key, key);
	auto const capacity = values.capacity();
	counted_mapped::constructions = 0;
	bool was_inserted = true;
	REQUIRE_FALSE(audit_allocations::fails_after(0, [&] { was_inserted = values.try_emplace(values.begin()->first, 19); }));
	REQUIRE_FALSE(was_inserted);
	REQUIRE(counted_mapped::constructions == 0);
	REQUIRE(values.capacity() == capacity);
	values.reserve(32);
	counted_mapped::constructions = 0;
	REQUIRE(values.try_emplace(5, values.at(0).value));
	REQUIRE(counted_mapped::constructions == 1);
	counted_mapped::constructions = 0;
	REQUIRE(values.emplace(6, 6));
	REQUIRE(counted_mapped::constructions == 1);
	counted_mapped const payload(7);
	counted_mapped::constructions = 0;
	REQUIRE(values.insert(7, payload));
	REQUIRE(counted_mapped::constructions == 1);
	counted_mapped::constructions = 0;
	REQUIRE(values[8].value == 0);
	REQUIRE(counted_mapped::constructions == 1);
}

TEST_CASE("flat hash A4: construction failures at the growth boundary", "[flat_hash_fuzz][A4]") {
	reset_throw_switches reset;
	atl::flat_hash_map<throwing_key, throwing_mapped, collision_hash> values(3);
	for (int key = 0; key < 5; ++key) values.try_emplace(throwing_key(key), key);
	auto const capacity = values.capacity();
	throwing_key const candidate(5);
	throwing_key::should_throw = true;
	REQUIRE_THROWS_AS(values.try_emplace(candidate, 5), std::runtime_error);
	throwing_key::should_throw = false;
	throwing_mapped::should_throw = true;
	REQUIRE_THROWS_AS(values.try_emplace(candidate, 5), std::runtime_error);
	throwing_mapped::should_throw = false;
	REQUIRE(values.capacity() == capacity);
	REQUIRE(values.size() == 5);
	REQUIRE_FALSE(values.contains(candidate));
	for (int key = 0; key < 5; ++key) REQUIRE(values.at(throwing_key(key)).value == key);
	REQUIRE(values.try_emplace(candidate, 5));
	REQUIRE(values.capacity() > capacity);
}

TEST_CASE("flat hash copy assignment allocation failure is transactional", "[flat_hash_fuzz][copy_assignment]") {
	atl::flat_hash_map<atl::uint32, int, atl::identity_hash> target;
	target[0] = 42;
	atl::flat_hash_map<atl::uint32, int, atl::identity_hash> source(32);
	source[1] = 7;
	auto const capacity = target.capacity();
	REQUIRE(audit_allocations::fails_after(1, [&] { target = source; }));
	REQUIRE(target.size() == 1);
	REQUIRE(target.capacity() == capacity);
	REQUIRE(target.begin() != target.end());
	REQUIRE(target.begin()->first == 0);
	REQUIRE(target.begin()->second == 42);
	REQUIRE(source.at(1) == 7);
}

TEST_CASE("flat hash set rvalue range preserves source keys", "[flat_hash_fuzz][range]") {
	atl::flat_hash_set<std::string> source, destination;
	std::unordered_set<std::string> source_model;
	for (std::uint64_t key = 0; key < 16; ++key) {
		auto const stored = fuzz_value<std::string>(key);
		source.insert(stored);
		source_model.insert(stored);
		if (key % 2 == 0) destination.insert(stored);
	}
	destination.insert(std::move(source));
	// Set iteration exposes const keys, so a range transfer copies them and retains the source.
	atl_test::fuzz::moved_from(source, [&](auto const &values) { check_set(values, source_model); }, [&](auto const &values) { REQUIRE(values.size() == source_model.size()); });
	check_set(destination, source_model);
}
