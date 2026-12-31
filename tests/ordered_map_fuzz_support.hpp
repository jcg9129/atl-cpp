#pragma once

#include <atl/types/tags.hpp>
#include <atl/utils/hash.hpp>
#include <algorithm>
#include <catch2/catch.hpp>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <optional>
#include <random>
#include <ranges>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>
#include "fuzz_support.hpp"
#include "strings/input_only.hpp"

namespace atl_test::ordered_fuzz {
	/** @brief Allocating strings and bounded integers, with deterministic replay. */
	template<typename T>
	T value(std::uint64_t number) {
		if constexpr (std::same_as<T, std::string>)
			return std::to_string(number) + std::string(48, 'x');
		else if constexpr (std::same_as<T, std::unique_ptr<int>>)
			return std::make_unique<int>(static_cast<int>(number % 10000));
		else
			return static_cast<T>(number % 10000);
	}

	/** @brief Compare ownership by payload; -1 denotes a default/null mapped value. */
	template<typename T>
	auto project(T const &input) {
		if constexpr (std::same_as<T, std::unique_ptr<int>>)
			return input ? *input : -1;
		else
			return input;
	}

	template<typename T>
	using observed = decltype(project(std::declval<T const &>()));

	/** @brief Construct either the plain tier or the ordered sum/concatenation tier. */
	template<typename Map, typename T, typename Compare>
	Map make_map() {
		if constexpr (requires(Map const &values) { values.fold(); })
			return Map(T{}, std::plus<>{}, Compare{});
		else if constexpr (std::is_constructible_v<Map, Compare>)
			return Map(Compare{});
		else
			return Map();
	}

	/** @brief Exercise the matching sorted constructor with any permitted range category. */
	template<typename Map, typename T, typename Compare, typename R>
	Map build(R &&entries) {
		if constexpr (requires(Map const &values) { values.fold(); })
			return Map(atl::sorted_unique, std::forward<R>(entries), T{}, std::plus<>{}, Compare{});
		else
			return Map(atl::sorted_unique, std::forward<R>(entries), Compare{});
	}

	/** @brief Full const traversal checks ordering, payloads, uniqueness, size and emptiness. */
	template<typename Map, typename Model>
	void check(Map const &values, Model const &model) {
		REQUIRE(values.size() == model.size());
		REQUIRE(values.empty() == model.empty());
		auto expected = model.begin();
		values.for_each([&](auto const &key, auto const &payload) {
			REQUIRE(expected != model.end());
			REQUIRE(key == expected->first);
			REQUIRE(project(payload) == expected->second);
			++expected;
		});
		REQUIRE(expected == model.end());
	}

	/** @brief A value snapshot, safe across reference-invalidating operations. */
	template<typename Key, typename T, typename Map>
	auto snapshot(Map const &values) {
		std::vector<std::pair<Key, observed<T>>> result;
		values.for_each([&](auto const &key, auto const &payload) { result.emplace_back(key, project(payload)); });
		return result;
	}

	/** @brief There are no iterators: select every rank forward and backward against a sorted vector. */
	template<typename Map, typename Model>
	void check_order(Map &values, Model const &model) {
		check(values, model);
		using item = std::pair<typename Model::key_type, typename Model::mapped_type>;
		std::vector<item> const sorted(model.begin(), model.end());
		for (std::size_t index = 0; index < sorted.size(); ++index) {
			auto const entry = values.kth(index);
			REQUIRE(entry.key == sorted[index].first);
			REQUIRE(project(entry.value) == sorted[index].second);
			REQUIRE(values.rank(sorted[index].first) == index);
		}
		for (std::size_t index = sorted.size(); index > 0; --index) {
			auto const entry = values.kth(index - 1);
			REQUIRE(entry.key == sorted[index - 1].first);
			REQUIRE(project(entry.value) == sorted[index - 1].second);
		}
	}

	/** @brief The B-tree source contract only permits empty queries, clear and assignment. */
	template<typename Map>
	void check_source(Map const &source) {
		fuzz::moved_from(source, [](auto const &values) {
			REQUIRE(values.size() == 0);
			REQUIRE(values.empty());
			if constexpr (requires { values.sibling(); }) {
				values.for_each([](auto const &...) { FAIL("moved-from traversal visited an entry"); });
			}
		});
	}

	/** @brief Query inclusive bounds and rank against std::map's lower/upper bounds. */
	template<typename Map, typename Model, typename Lookup>
	void query(Map &values, Model const &model, Lookup const &key, unsigned first = 0) {
		auto const found = model.find(key);
		auto const lower = model.lower_bound(key);
		for (unsigned offset = 0; offset < 6; ++offset) {
			switch ((first + offset) % 6) {
			case 0:
				REQUIRE(values.contains(key) == (found != model.end()));
				break;
			case 1: {
				auto const *actual = values.find(key);
				REQUIRE((actual != nullptr) == (found != model.end()));
				if (actual != nullptr) REQUIRE(project(*actual) == found->second);
				break;
			}
			case 2:
				if (found != model.end()) REQUIRE(project(values.at(key)) == found->second);
				break;
			case 3:
				REQUIRE(values.rank(key) == static_cast<std::size_t>(std::distance(model.begin(), lower)));
				break;
			case 4: {
				auto const successor = values.next(key);
				REQUIRE(successor.has_value() == (lower != model.end()));
				if (successor) {
					REQUIRE(successor->key == lower->first);
					REQUIRE(project(successor->value) == lower->second);
				}
				break;
			}
			default: {
				auto upper = model.upper_bound(key);
				auto const predecessor = values.prev(key);
				REQUIRE(predecessor.has_value() == (upper != model.begin()));
				if (predecessor) {
					--upper;
					REQUIRE(predecessor->key == upper->first);
					REQUIRE(project(predecessor->value) == upper->second);
				}
			}
			}
		}
	}

	/** @brief Compare re-entrant reads with the model, including splaying update callbacks. */
	template<typename Map, typename Model, typename Key>
	void callback_read(Map &values, Model const &model, [[maybe_unused]] Key const &key) {
		REQUIRE(values.size() == model.size());
		REQUIRE(values.empty() == model.empty());
		if constexpr (requires { values.contains(key); }) {
			auto const expected = model.find(key);
			REQUIRE(values.contains(key) == (expected != model.end()));
			auto const *actual = values.find(key);
			REQUIRE((actual != nullptr) == (expected != model.end()));
			if (actual != nullptr) REQUIRE(project(*actual) == expected->second);
		}
	}

	/** @brief Replay all map-tier operations, aliases, ownership and range operations. */
	template<typename Map, typename Key, typename T, typename Compare = std::less<>>
	void run() {
		using Model = std::map<Key, observed<T>, Compare>;
		auto const seed = fuzz::setting("ATL_FUZZ_SEED", 0x41544c);
		auto const iterations = fuzz::setting("ATL_FUZZ_ITERS", 1200);
		INFO("ATL_FUZZ_SEED=" << seed << " ATL_FUZZ_ITERS=" << iterations);
		atl::set_hash_seed(seed);
		auto values = make_map<Map, T, Compare>();
		Model model;
		for (std::uint64_t number = 0; number < 96; ++number) {
			auto const key = value<Key>(number);
			values.insert(key, value<T>(number));
			model.emplace(key, project(value<T>(number)));
		}
		check_order(values, model);
		fuzz::sequence([&](std::mt19937_64 &random, std::uint64_t step) {
			auto const number = random();
			Key const key = value<Key>(random() % 8 == 0 ? number % 10000 : number % 32);
			Key const bound = value<Key>(random() % 64);
			auto const payload = random() % 10000;
			auto operation = random() % 40;
			// Weight insertions to retain crowded trees between destructive operations.
			if (operation >= 25) operation %= 3;
			INFO("operation=" << operation);
			switch (operation) {
			case 0:
			case 1:
				REQUIRE(values.insert(key, value<T>(payload)) == model.emplace(key, project(value<T>(payload))).second);
				break;
			case 2:
				REQUIRE(values.insert_or_assign(key, value<T>(payload)) == model.insert_or_assign(key, project(value<T>(payload))).second);
				break;
			case 3: {
				auto const previous = model.contains(key) ? model.at(key) : project(T{});
				unsigned calls = 0;
				auto callback = fuzz::reentrant_callback([&] { return values.size(); }, [&](T const &old) {
					++calls;
					REQUIRE(project(old) == previous);
					callback_read(values, model, bound);
					return value<T>(payload); });
				REQUIRE(project(values.update(key, callback)) == project(value<T>(payload)));
				REQUIRE(calls == 1);
				model.insert_or_assign(key, project(value<T>(payload)));
				break;
			}
			case 4:
				REQUIRE(values.erase(key) == (model.erase(key) != 0));
				break;
			case 5:
				query(values, model, key, static_cast<unsigned>(random() % 6));
				break;
			case 6: {
				auto first = model.lower_bound(key), last = model.lower_bound(bound);
				auto const count = Compare{}(key, bound) ? static_cast<std::size_t>(std::distance(first, last)) : 0;
				REQUIRE(values.erase(key, bound) == count);
				if (count != 0) model.erase(first, last);
				break;
			}
			case 7: {
				auto const before = snapshot<Key, T>(values);
				std::vector<std::pair<Key, observed<T>>> visited;
				values.for_each(key, bound, [&](Key const &stored, T const &mapped) {
					callback_read(std::as_const(values), model, stored);
					visited.emplace_back(stored, project(mapped));
				});
				REQUIRE(snapshot<Key, T>(values) == before);
				std::vector<std::pair<Key, observed<T>>> expected;
				if (Compare{}(key, bound))
					for (auto it = model.lower_bound(key); it != model.lower_bound(bound); ++it) expected.emplace_back(*it);
				REQUIRE(visited == expected);
				break;
			}
			case 8:
				values.reserve(static_cast<std::size_t>(random() % 128));
				break;
			case 9:
				if constexpr (std::copyable<T>) {
					auto copied(values);
					check_order(copied, model);
					copied.clear();
					copied.insert(key, value<T>(payload));
					check(values, model);
					copied = values;
					check_order(copied, model);
					values = copied;
				}
				break;
			case 10: {
				auto moved(std::move(values));
				check_source(values);
				check_order(moved, model);
				if constexpr (!requires { values.sibling(); }) values = make_map<Map, T, Compare>();
				REQUIRE(values.insert(key, value<T>(payload)));
				values = std::move(moved);
				check_source(moved);
				// Reassignment is permitted even for a B-tree's inactive moved-from state.
				moved.clear();
				if constexpr (!requires { moved.sibling(); }) moved = make_map<Map, T, Compare>();
				REQUIRE(moved.insert(key, value<T>(payload)));
				Model reused;
				reused.emplace(key, project(value<T>(payload)));
				check_order(moved, reused);
				break;
			}
			case 11:
				if constexpr (std::copyable<T>) {
					auto const &self = values;
					values = self;
				}
				break;
			case 12: {
				auto other = make_map<Map, T, Compare>();
				other.insert(key, value<T>(payload));
				Model other_model;
				other_model.emplace(key, project(value<T>(payload)));
				std::swap(values, other);
				model.swap(other_model);
				check_order(other, other_model);
				break;
			}
			case 13:
				if (random() % 8 == 0) {
					values.clear();
					model.clear();
					REQUIRE(values.insert(key, value<T>(payload)));
					model.emplace(key, project(value<T>(payload)));
				}
				break;
			case 14:
				if constexpr (std::copyable<T>) {
					std::vector<std::pair<Key, T>> entries(model.begin(), model.end());
					auto rebuilt = [&] {
						switch (random() % 5) {
						case 0:
							return build<Map, T, Compare>(entries);
						case 1:
							return build<Map, T, Compare>(std::move(entries));
						case 2:
							return build<Map, T, Compare>(entries | std::views::filter([](auto const &) { return true; }));
						case 3:
							return build<Map, T, Compare>(entries | std::views::transform([](auto const &item) { return item; }));
						default: {
							test::input_only input(entries);
							return build<Map, T, Compare>(input);
						}
						}
					}();
					check_order(rebuilt, model);
					values = std::move(rebuilt);
					check_source(rebuilt);
				} else {
					std::vector<std::pair<Key, T>> entries;
					for (auto const &[stored, mapped] : model) entries.emplace_back(stored, mapped == -1 ? T{} : value<T>(static_cast<std::uint64_t>(mapped)));
					auto rebuilt = build<Map, T, Compare>(std::move(entries));
					check_order(rebuilt, model);
					values = std::move(rebuilt);
					check_source(rebuilt);
				}
				break;
			case 15:
				if constexpr (requires { values.split(key); }) {
					Key pivot = key;
					if (!values.empty() && random() % 2 == 0) {
						auto const entry = values.kth(static_cast<std::size_t>(random() % values.size()));
						pivot = entry.key;
						// The actual split argument aliases the stored key across restructuring.
						auto tail = values.split(entry.key);
						Model tail_model(model.lower_bound(pivot), model.end());
						model.erase(model.lower_bound(pivot), model.end());
						check_order(values, model);
						check_order(tail, tail_model);
						if constexpr (requires { values.merge_union(std::move(tail)); }) {
							values.merge_union(std::move(tail));
							check_source(tail);
							model.insert(tail_model.begin(), tail_model.end());
						} else {
							values = std::move(tail);
							check_source(tail);
							model = std::move(tail_model);
						}
					} else {
						auto tail = values.split(pivot);
						Model tail_model(model.lower_bound(pivot), model.end());
						model.erase(model.lower_bound(pivot), model.end());
						check_order(values, model);
						check_order(tail, tail_model);
					}
				}
				break;
			case 16:
				if constexpr (requires { values.sibling(); }) {
					auto other = values.sibling();
					Model other_model;
					check(other, other_model);
					for (std::uint64_t index = 0; index < 8; ++index) {
						auto const other_key = value<Key>(index);
						other.insert(other_key, value<T>(payload + index));
						other_model.emplace(other_key, project(value<T>(payload + index)));
					}
					check_order(values, model);
					check_order(other, other_model);
					if constexpr (requires { values.merge_union(std::move(other)); }) {
						values.merge_union(std::move(other));
						check_source(other);
						model.insert(other_model.begin(), other_model.end());
					}
				}
				break;
			case 17:
				if (!values.empty()) {
					auto const entry = values.kth(static_cast<std::size_t>(random() % values.size()));
					if constexpr (std::copyable<T>) {
						Key const stored_key = entry.key;
						T const stored_value = entry.value;
						if (random() % 2 == 0) {
							REQUIRE(values.insert(key, entry.value) == model.emplace(key, stored_value).second);
						} else {
							REQUIRE(values.insert_or_assign(entry.value, entry.key) == model.insert_or_assign(stored_value, stored_key).second);
						}
					} else {
						REQUIRE_FALSE(values.insert(entry.key, value<T>(payload)));
					}
				}
				break;
			case 18:
				if (!values.empty()) {
					auto const entry = values.kth(static_cast<std::size_t>(random() % values.size()));
					Key const stored_key = entry.key;
					if (random() % 2 == 0) {
						REQUIRE(values.erase(entry.key));
						model.erase(stored_key);
					} else {
						auto const last = model.lower_bound(bound);
						auto const first = model.lower_bound(stored_key);
						auto const count = Compare{}(stored_key, bound) ? static_cast<std::size_t>(std::distance(first, last)) : 0;
						REQUIRE(values.erase(entry.key, bound) == count);
						if (count != 0) model.erase(first, last);
					}
				}
				break;
			case 19:
				if constexpr (requires { values.fold(); }) {
					T total{}, partial{};
					for (auto const &[stored, mapped] : model) {
						total = std::plus<>{}(total, mapped);
						if (!Compare{}(stored, key) && Compare{}(stored, bound)) partial = std::plus<>{}(partial, mapped);
					}
					REQUIRE(values.fold() == total);
					REQUIRE(values.fold(key, bound) == partial);
				}
				break;
			case 20:
				if constexpr (std::same_as<Key, std::string>)
					query(values, model, std::string_view(key), static_cast<unsigned>(random() % 6));
				else
					query(values, model, static_cast<long>(key), static_cast<unsigned>(random() % 6));
				break;
			case 21:
				if constexpr (requires { values.sibling(); }) {
					if (random() % 16 != 0) break;
					auto &self = values;
					values = std::move(self);
					model.clear();
					check_source(values);
					REQUIRE(values.insert(key, value<T>(payload)));
					model.emplace(key, project(value<T>(payload)));
				}
				break;
			case 22:
				if (!values.empty()) {
					auto const entry = values.kth(static_cast<std::size_t>(random() % values.size()));
					Key const stored_key = entry.key;
					auto const previous = model.at(stored_key);
					unsigned calls = 0;
					T replacement = value<T>(payload);
					// An rvalue-reference result must still refer to the caller's live payload.
					auto callback = fuzz::reentrant_callback([&] { return values.size(); }, [&](T const &old) -> T && {
						++calls;
						REQUIRE(project(old) == previous);
						callback_read(values, model, bound);
						return std::move(replacement); });
					REQUIRE(project(values.update(entry.key, callback)) == project(value<T>(payload)));
					REQUIRE(calls == 1);
					model.insert_or_assign(stored_key, project(value<T>(payload)));
				}
				break;
			case 23:
				if (!values.empty()) {
					auto const low = values.kth(static_cast<std::size_t>(random() % values.size()));
					auto const high = values.kth(static_cast<std::size_t>(random() % values.size()));
					Key const low_key = low.key, high_key = high.key;
					auto const first = model.lower_bound(low_key), last = model.lower_bound(high_key);
					auto const count = Compare{}(low_key, high_key) ? static_cast<std::size_t>(std::distance(first, last)) : 0;
					REQUIRE(values.erase(low.key, high.key) == count);
					if (count != 0) model.erase(first, last);
				}
				break;
			default: {
				auto const before = snapshot<Key, T>(values);
				auto expected = model.begin();
				values.for_each([&](Key const &stored, T const &mapped) {
					REQUIRE(expected != model.end());
					REQUIRE(stored == expected->first);
					REQUIRE(project(mapped) == expected->second);
					callback_read(std::as_const(values), model, stored);
					++expected;
				});
				REQUIRE(expected == model.end());
				REQUIRE(snapshot<Key, T>(values) == before);
			}
			}
			REQUIRE(values.size() == model.size());
			query(values, model, key, static_cast<unsigned>(random() % 6));
			if (step % 7 == 0) check_order(values, model);
		});
		check_order(values, model);
	}

	/** @brief Self-move has its own case so a disagreement need not hide the random driver. */
	template<typename Map>
	void self_move() {
		Map values;
		values.insert(1, 7);
		auto &self = values;
		values = std::move(self);
		check_source(values);
		values = Map{};
		REQUIRE(values.insert(2, 9));
		check_order(values, std::map<int, int>{{2, 9}});
	}
}

namespace atl_test::ordered_fuzz {
	/** @brief Match the B-tree's payload budget using the instantiated key and mapped types. */
	template<typename Map>
	constexpr std::size_t btree_node_capacity() {
		using Key = typename Map::key_type;
		using T = std::remove_cvref_t<decltype(std::declval<Map &>().at(std::declval<Key const &>()))>;
		return (std::clamp)(std::size_t(256) / (sizeof(Key) + sizeof(T)), std::size_t(4), std::size_t(255));
	}

	/** @brief Sweep every allocation of insertion, growth, cloning and sorted construction. */
	template<typename Map, typename T = std::string>
	void allocations() {
		atl::set_hash_seed(fuzz::setting("ATL_FUZZ_SEED", 0x41544c));
		using Model = std::map<T, T, std::less<>>;
		auto make_model = [](std::uint64_t count) {
			Model result;
			for (std::uint64_t index = 0; index < count; ++index) result.emplace(value<T>(index), value<T>(100 + index));
			return result;
		};
		auto populate = [&](std::uint64_t count) {
			Map result;
			for (auto const &[key, payload] : make_model(count)) result.insert(key, payload);
			return result;
		};
		std::ptrdiff_t allocation_failures = 0;
		for (std::uint64_t count : {std::uint64_t(0), static_cast<std::uint64_t>(btree_node_capacity<Map>()), std::uint64_t(96)}) {
			auto const old = make_model(count);
			auto const key = value<T>(9000);
			auto const payload = value<T>(777);
			for (unsigned operation = 0; operation < 7; ++operation) {
#if defined(_MSC_VER) && defined(_M_X64) && _MSC_VER < 1952
				// MSVC 19.44 x64 unwinds a throwing by-value argument copy of a stored element through a bad
				// destructor address (issue #140); 19.52 passes, so only older x64 compilers skip it.
				if (operation == 4) continue;
#endif
				INFO("insertion allocation operation=" << operation << " initial size=" << count);
				auto const failures = fuzz::allocation_sweep([&] { return populate(count); }, [&](auto &values) {
					switch (operation) {
					case 0: values.insert(key, payload); break;
					case 1: values.insert_or_assign(key, payload); break;
					case 2: values.update(key, [&](T const &) { return payload; }); break;
					case 3: values.reserve(1024); break;
					case 4:
						if (!values.empty()) values.insert(key, values.at(old.begin()->first));
						else values.insert(key, payload);
						break;
					case 5:
						if (!values.empty()) values.insert_or_assign(old.begin()->first, payload);
						else values.insert_or_assign(key, payload);
						break;
					default:
						values.update(values.empty() ? key : old.begin()->first, [&](T const &) { return payload; });
					} }, [&](auto &values, bool has_failed) {
					auto expected = old;
					if (!has_failed && operation != 3) {
						if (operation == 4 && !old.empty()) expected.emplace(key, old.begin()->second);
						else if (operation >= 5 && !old.empty()) expected.insert_or_assign(old.begin()->first, payload);
						else expected.insert_or_assign(key, payload);
					}
					// These plain tiers promise unchanged contents for allocation/entry construction failure.
					check_order(values, expected);
					// Retry on the original object before clearing any recovery state.
					if (has_failed) {
						values.insert_or_assign(key, payload);
						expected.insert_or_assign(key, payload);
						check_order(values, expected);
					}
					values.clear();
					REQUIRE(values.insert(key, payload));
					check_order(values, Model{{key, payload}}); });
				allocation_failures += failures;
				if constexpr (std::same_as<T, std::string>) REQUIRE(failures > 0);
			}
		}
		// Integer overwrites and inserts into spare slots can be allocation-free.
		REQUIRE(allocation_failures > 0);
		for (bool shares_pool : {false, true}) {
			INFO("copy assignment shared pool=" << shares_pool);
			auto const old = make_model(3);
			auto const source_model = make_model(24);
			fuzz::allocation_sweep([&] {
				auto source = populate(24);
				auto target = populate(3);
				if constexpr (requires { source.sibling(); }) {
					if (shares_pool) {
						target = source.sibling();
						for (auto const &[key, payload] : old) target.insert(key, payload);
					}
				}
				return std::pair(std::move(target), std::move(source)); }, [](auto &state) { state.first = state.second; }, [&](auto &state, bool has_failed) {
				check_order(state.second, source_model);
				check_order(state.first, has_failed ? old : source_model);
				state.first.clear();
				REQUIRE(state.first.insert(value<T>(9000), value<T>(777)));
				check_order(state.first, Model{{value<T>(9000), value<T>(777)}}); });
		}
		auto const expected = make_model(24);
		std::vector<std::pair<T, T>> const entries(expected.begin(), expected.end());
		for (unsigned operation = 0; operation < 4; ++operation) {
			INFO("bulk allocation operation=" << operation);
			auto const failures = fuzz::allocation_sweep([&] { return std::pair(std::optional<Map>{}, entries); }, [&](auto &state) {
				switch (operation) {
				case 0: state.first.emplace(atl::sorted_unique, state.second); break;
				case 1: state.first.emplace(atl::sorted_unique, std::move(state.second)); break;
				case 2: {
					test::input_only input(state.second);
					state.first.emplace(atl::sorted_unique, input);
					break;
				}
				default: {
					Map source(atl::sorted_unique, state.second);
					state.first.emplace(source);
				}
				} }, [&](auto &state, bool has_failed) {
				REQUIRE(state.first.has_value() == !has_failed);
				if (state.first) check_order(*state.first, expected);
				if (operation != 1) REQUIRE(state.second == entries); });
			REQUIRE(failures > 0);
		}
	}
}

namespace atl_test::ordered_fuzz {
	/** @brief Union failures empty the source and leave unrelated shared-pool handles intact. */
	template<typename Map>
	void union_allocations() {
		atl::set_hash_seed(fuzz::setting("ATL_FUZZ_SEED", 0x41544c));
		using T = std::string;
		using Model = std::map<T, T>;

		struct state {
			Map destination;
			Map source;
			Map bystander;
		};

		Model expected;
		for (std::uint64_t index = 0; index < 12; ++index) expected.emplace(value<T>(index), value<T>(index < 8 ? index : index + 100));
		auto const failures = fuzz::allocation_sweep([] {
			Map destination;
			auto source = destination.sibling();
			auto bystander = destination.sibling();
			for (std::uint64_t index = 0; index < 8; ++index) destination.insert(value<T>(index), value<T>(index));
			for (std::uint64_t index = 4; index < 12; ++index) source.insert(value<T>(index), value<T>(index + 100));
			bystander.insert(value<T>(99), value<T>(999));
			return std::make_unique<state>(state{std::move(destination), std::move(source), std::move(bystander)}); }, [](auto &current) { current->destination.merge_union(std::move(current->source)); }, [&](auto const &current, bool has_failed) {
			fuzz::moved_from(current->source, [&](auto const &source) { check(source, Model{}); });
			check(current->bystander, Model{{value<T>(99), value<T>(999)}});
			if (!has_failed) check_order(current->destination, expected);
			else {
				// String key copies can throw while relinking: only the restricted guarantee applies.
				current->destination.clear();
				REQUIRE(current->destination.insert(value<T>(1), value<T>(2)));
				check_order(current->destination, Model{{value<T>(1), value<T>(2)}});
			}
			REQUIRE(current->source.insert(value<T>(42), value<T>(24)));
			check_order(current->source, Model{{value<T>(42), value<T>(24)}}); });
		REQUIRE(failures > 0);
	}
}

namespace atl_test::ordered_fuzz {
	/** @brief Exercise allocating aggregates, observing each family's documented recovery contract. */
	template<typename Map>
	void fold_allocations() {
		atl::set_hash_seed(fuzz::setting("ATL_FUZZ_SEED", 0x41544c));
		using T = std::string;
		using Model = std::map<T, T>;

		struct state {
			Map values{T{}, std::plus<>{}};
			Map source{T{}, std::plus<>{}};
			std::optional<Map> built;
			std::vector<std::pair<T, T>> entries;
		};

		auto verify_fold = [](Map &values, Model const &model) {
			check_order(values, model);
			T total;
			for (auto const &entry : model) total += entry.second;
			REQUIRE(values.fold() == total);
		};
		for (std::uint64_t count : {std::uint64_t(0), std::uint64_t(9)}) {
			Model old, source_model;
			for (std::uint64_t index = 0; index < count; ++index) old.emplace(value<T>(index), value<T>(100 + index));
			for (std::uint64_t index = 0; index < 12; ++index) source_model.emplace(value<T>(index), value<T>(200 + index));
			T const key = value<T>(999), hit = count == 0 ? key : old.begin()->first, payload = value<T>(777);
			for (unsigned operation = 0; operation < 7; ++operation) {
				INFO("fold allocation operation=" << operation << " initial size=" << count);
				auto const failures = fuzz::allocation_sweep([&] {
					auto current = std::make_unique<state>();
					for (auto const &[stored, mapped] : old) current->values.insert(stored, mapped);
					for (auto const &[stored, mapped] : source_model) current->source.insert(stored, mapped);
					current->entries.assign(source_model.begin(), source_model.end());
					return current; }, [&](auto &current) {
					switch (operation) {
					case 0: current->values.insert(key, payload); break;
					case 1: current->values.insert_or_assign(hit, payload); break;
					case 2: current->values.update(key, [&](T const &) { return payload; }); break;
					case 3: current->values.update(hit, [&](T const &) { return payload; }); break;
					case 4: current->values.reserve(1024); break;
					case 5: current->values = current->source; break;
					default: current->built.emplace(atl::sorted_unique, current->entries, T{}, std::plus<>{});
					} }, [&](auto const &current, bool has_failed) {
					verify_fold(current->source, source_model);
					REQUIRE(current->entries == std::vector<std::pair<T, T>>(source_model.begin(), source_model.end()));
					auto expected = old;
					if (operation < 4) expected.insert_or_assign(operation == 1 || operation == 3 ? hit : key, payload);
					else if (operation == 5) expected = source_model;
					if (!has_failed) verify_fold(current->values, expected);
					else if (operation >= 4) verify_fold(current->values, old);
					else if constexpr (!requires { current->values.sibling(); }) {
						// B-tree: allocation in Op may commit the complete entry change; ordering stays usable.
						auto const &changed_key = operation == 1 || operation == 3 ? hit : key;
						auto const *found = current->values.find(changed_key);
						check_order(current->values, found != nullptr && *found == payload ? expected : old);
					}
					if (operation == 6) {
						REQUIRE(current->built.has_value() == !has_failed);
						if (current->built) verify_fold(*current->built, source_model);
					}
					// Treap/splay aggregate failures permit only clear or assignment before ordinary reuse.
					current->values.clear();
					REQUIRE(current->values.insert(key, payload));
					verify_fold(current->values, Model{{key, payload}}); });
				REQUIRE(failures > 0);
			}
		}
	}

	/** @brief Move-only sorted construction and insertion cannot rely on payload copies for rollback. */
	template<typename Map>
	void move_only_allocations() {
		atl::set_hash_seed(fuzz::setting("ATL_FUZZ_SEED", 0x41544c));
		using T = std::unique_ptr<int>;
		std::map<int, int> const old{{1, 10}, {3, 30}, {5, 50}};
		for (unsigned operation = 0; operation < 4; ++operation) {
			INFO("move-only allocation operation=" << operation);
			auto const failures = fuzz::allocation_sweep([&] {
				auto values = std::make_unique<Map>();
				for (auto const &[key, payload] : old) values->insert(key, std::make_unique<int>(payload));
				return std::pair(std::move(values), std::make_unique<int>(70)); }, [&](auto &current) {
				auto &values = current.first;
				switch (operation) {
				case 0: values->insert(7, std::move(current.second)); break;
				case 1: values->insert_or_assign(1, std::move(current.second)); break;
				case 2: values->update(7, [&](T const &) { return std::move(current.second); }); break;
				default: values->reserve(1024);
				} }, [&](auto &current, bool has_failed) {
				auto &values = current.first;
				auto expected = old;
				if (!has_failed && operation != 3) expected.insert_or_assign(operation == 1 ? 1 : 7, 70);
				check_order(*values, expected);
				values->clear();
				REQUIRE(values->insert(9, std::make_unique<int>(90)));
				check_order(*values, std::map<int, int>{{9, 90}}); });
			if (operation == 3) REQUIRE(failures > 0);
		}
		fuzz::allocation_sweep([&] {
			std::vector<std::pair<int, T>> entries;
			for (auto const &[key, payload] : old) entries.emplace_back(key, std::make_unique<int>(payload));
			return std::pair(std::optional<Map>{}, std::move(entries)); }, [](auto &current) { current.first.emplace(atl::sorted_unique, std::move(current.second)); }, [&](auto &current, bool has_failed) {
			REQUIRE(current.first.has_value() == !has_failed);
			if (current.first) {
				check_order(*current.first, old);
				for (auto const &entry : current.second) REQUIRE_FALSE(entry.second);
			} });
	}
}

namespace atl_test::ordered_fuzz {
	/** @brief Monotone insertion hits root, cascading-parent and leaf-block splits, then recycled slots. */
	template<typename Map>
	void btree_boundary_allocations() {
		using T = std::remove_cvref_t<decltype(std::declval<Map &>().at(0))>;
		constexpr auto capacity = btree_node_capacity<Map>();
		constexpr auto stride = (capacity + 1) / 2 + 1;
		// With monotone keys each split adds one leaf, every stride insertions.
		// Leaves are allocated in blocks of 64; the 65th leaf needs a new block.
		std::size_t const sizes[] = {capacity, capacity + capacity * stride, capacity + 63 * stride, capacity};
		for (unsigned scenario = 0; scenario < 4; ++scenario) {
			auto const count = sizes[scenario];
			INFO("B-tree boundary=" << scenario << " capacity=" << capacity << " initial size=" << count);
			std::map<int, observed<T>> old;
			for (std::size_t index = 0; index < count; ++index) old.emplace(static_cast<int>(index), project(value<T>(index)));
			for (unsigned operation = 0; operation < 3; ++operation) {
				INFO("boundary insertion operation=" << operation);
				auto const failures = fuzz::allocation_sweep([&] {
					auto values = std::make_unique<Map>();
					if (scenario == 3) {
						for (std::size_t index = 0; index <= capacity; ++index) values->insert(static_cast<int>(index), value<T>(index));
						for (std::size_t index = 0; index <= capacity; ++index) REQUIRE(values->erase(static_cast<int>(index)));
					}
					for (std::size_t index = 0; index < count; ++index) values->insert(static_cast<int>(index), value<T>(index));
					// Construct allocating move-only payloads before enabling injection.
					return std::pair(std::move(values), value<T>(777)); }, [&](auto &current) {
					auto &values = *current.first;
					auto const key = static_cast<int>(count);
					switch (operation) {
					case 0: values.insert(key, std::move(current.second)); break;
					case 1: values.insert_or_assign(key, std::move(current.second)); break;
					default: values.update(key, [&](T const &) { return std::move(current.second); });
					} }, [&](auto &current, bool has_failed) {
					auto &values = *current.first;
					auto expected = old;
					if (!has_failed) expected.emplace(static_cast<int>(count), project(value<T>(777)));
					check_order(values, expected);
					// Retry on the original failed object, before clearing its pool.
					if (has_failed) {
						REQUIRE(values.insert(static_cast<int>(count), value<T>(777)));
						expected.emplace(static_cast<int>(count), project(value<T>(777)));
						check_order(values, expected);
					}
					values.clear();
					REQUIRE(values.insert(-1, value<T>(42)));
					check_order(values, std::map<int, observed<T>>{{-1, project(value<T>(42))}}); });
				if (scenario == 0 || scenario == 2) REQUIRE(failures > 0);
				if (scenario == 3) REQUIRE(failures == 0);
			}
		}
	}
}
