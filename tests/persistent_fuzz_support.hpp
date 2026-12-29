#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <random>
#include <ranges>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
#include "fuzz_support.hpp"
#include "strings/input_only.hpp"

namespace atl_test::persistent_fuzz {
	struct explicit_default {
		int value;

		constexpr explicit explicit_default(int v = 0) noexcept : value(v) {}

		friend bool operator==(explicit_default const &, explicit_default const &) = default;
	};

	static_assert(std::semiregular<explicit_default>);

	template<typename S>
	inline constexpr bool has_iteration = std::ranges::forward_range<S const>;
	template<typename S>
	inline constexpr bool has_front = requires(S const &s) { s.front(); };
	template<typename S>
	inline constexpr bool has_back = requires(S const &s) { s.back(); };
	template<typename S>
	inline constexpr bool has_reserve = requires(S &s) { s.reserve(std::size_t(0)); };
	template<typename S>
	inline constexpr bool has_push_back = requires(S const &s) { s.push_back(s[0]); };
	template<typename S>
	inline constexpr bool has_push_front = requires(S const &s) { s.push_front(s[0]); };
	template<typename S>
	inline constexpr bool has_slice = requires(S const &s) { s.slice(std::size_t(0), std::size_t(0)); };
	template<typename S>
	inline constexpr bool has_equality = std::equality_comparable<S>;

	template<typename T>
	T value(std::uint64_t number) {
		if constexpr (std::same_as<T, int>)
			return static_cast<int>(number % 2001) - 1000;
		else
			return std::string(80, static_cast<char>('a' + number % 26)) + std::to_string(number);
	}

	inline std::size_t pick(std::mt19937_64 &random, std::size_t count) {
		REQUIRE(count > 0);
		return static_cast<std::size_t>(random() % static_cast<std::uint64_t>(count));
	}

	template<typename T>
	std::vector<T> model(std::size_t count) {
		std::vector<T> result;
		for (std::size_t i = 0; i < count; ++i) result.push_back(value<T>(i));
		return result;
	}

	/** @brief Exercise every read and forward-iterator operation without allocating inside the structure. */
	template<typename S, typename T>
	void check(S const &actual, std::vector<T> const &expected) {
		REQUIRE(actual.size() == expected.size());
		REQUIRE(actual.empty() == expected.empty());
		for (std::size_t i = 0; i < expected.size(); ++i) {
			INFO("element=" << i);
			REQUIRE(actual[i] == expected[i]);
		}
		if (!expected.empty()) {
			if constexpr (has_front<S>) REQUIRE(actual.front() == expected.front());
			if constexpr (has_back<S>) REQUIRE(actual.back() == expected.back());
		}
		if constexpr (has_iteration<S>) {
			typename S::iterator singular{}, other{};
			REQUIRE(singular == other);
			auto it = actual.begin();
			for (std::size_t i = 0; i < expected.size(); ++i) {
				REQUIRE(it != actual.end());
				auto saved = it;
				REQUIRE(*saved == expected[i]);
				REQUIRE(it.operator->() == std::addressof(*it));
				if (i % 2 == 0) {
					auto old = it++;
					REQUIRE(old == saved);
					REQUIRE(*old == expected[i]);
				} else
					REQUIRE(std::addressof(++it) == std::addressof(it));
				REQUIRE(*saved == expected[i]);
			}
			REQUIRE(it == actual.end());
			REQUIRE(std::ranges::equal(actual, expected));
		}
	}

	/** @brief Exercise default slots, filled/range construction and both update overloads. */
	template<typename S>
	void explicit_default_elements() {
		check(S{}, std::vector<explicit_default>{});
		S original(std::size_t(5));
		check(original, std::vector<explicit_default>(5));
		auto next = original.set(2, explicit_default(7));
		next = std::move(next).set(0, explicit_default(1));
		check(next, std::vector<explicit_default>{explicit_default(1), explicit_default(), explicit_default(7), explicit_default(), explicit_default()});
		check(original, std::vector<explicit_default>(5));
		S filled(std::size_t(3), explicit_default(8));
		check(filled, std::vector<explicit_default>(3, explicit_default(8)));
		auto input = std::vector<explicit_default>{explicit_default(2), explicit_default(3)};
		check(S(input), input);
	}

	template<typename S>
	void empty_source(S const &source) {
		fuzz::moved_from(source, [](S const &s) {
			REQUIRE(s.size() == 0);
			if constexpr (has_iteration<S>) REQUIRE(s.begin() == s.end());
		});
	}

	/** @brief Reuse an empty source through both appending overloads, or reserve/assignment for fixed arrays. */
	template<typename S, typename T>
	void reuse_empty(S &source) {
		empty_source(source);
		if constexpr (has_push_back<S> || has_push_front<S>) {
			auto first = [&] {
				if constexpr (has_push_back<S>)
					return source.push_back(value<T>(700));
				else
					return source.push_front(value<T>(700));
			}();
			empty_source(source);
			auto second = [&] {
				if constexpr (has_push_back<S>)
					return std::move(source).emplace_back(value<T>(701));
				else
					return std::move(source).emplace_front(value<T>(701));
			}();
			empty_source(source);
			check(first, std::vector<T>{value<T>(700)});
			check(second, std::vector<T>{value<T>(701)});
			source = std::move(second);
			empty_source(second);
			check(source, std::vector<T>{value<T>(701)});
		} else {
			source.reserve(2);
			check(source, std::vector<T>{});
			source = S(std::size_t(2), value<T>(701));
			check(source, std::vector<T>(2, value<T>(701)));
		}
	}

	/** @brief Special members, including aliases and reuse after moves, independent of update timelines. */
	template<typename S, typename T>
	void lifetime(S const &original, std::vector<T> const &expected) {
		S copy(original);
		check(copy, expected);
		auto *self = std::addressof(copy);
		copy = *self;
		check(copy, expected);
		S moved(std::move(copy));
		reuse_empty<S, T>(copy);
		check(moved, expected);
		// A failed copy assignment of a reference model need not preserve its old buffer (MSVC).
		// Model updates and all assertions deliberately happen outside allocation injection.
		copy = original;
		check(copy, expected);
		S assigned(std::size_t(2), value<T>(900));
		assigned = std::move(copy);
		reuse_empty<S, T>(copy);
		check(assigned, expected);
		copy = original;
		using std::swap;
		swap(copy, moved);
		check(copy, expected);
		check(moved, expected);
		S distinct(std::size_t(3), value<T>(901));
		swap(copy, distinct);
		check(copy, std::vector<T>(3, value<T>(901)));
		check(distinct, expected);
		copy = original; // Replace a nonempty object from a different family.
		check(copy, expected);
		swap(distinct, distinct);
		check(distinct, expected);
		assigned = std::move(*std::addressof(assigned));
		empty_source(assigned);
		S empty_copy(assigned);
		check(empty_copy, std::vector<T>{});
		S empty_move(std::move(empty_copy));
		empty_source(empty_copy);
		empty_source(empty_move);
		copy = assigned;
		empty_source(copy);
		copy = std::move(empty_move);
		empty_source(copy);
		empty_source(empty_move);
		if constexpr (has_reserve<S>) {
			assigned.reserve(0);
			check(assigned, std::vector<T>{});
			assigned.reserve(3);
			check(assigned, std::vector<T>{});
		}
		reuse_empty<S, T>(assigned);
		assigned = original;
		check(assigned, expected);
		check(original, expected);
	}

	/** @brief Sized lvalues, owning rvalues, borrowed views, input-only ranges and yielded prvalues. */
	template<typename S, typename T>
	void construction(std::size_t radix) {
		for (auto count : {std::size_t(0), std::size_t(1), radix - 1, radix, radix + 1, radix * radix - 1, radix * radix, radix * radix + 1, std::size_t(65)}) {
			INFO("construction size=" << count);
			auto expected = model<T>(count);
			S from_lvalue(expected);
			check(from_lvalue, expected);
			auto donor = expected;
			S from_rvalue(std::move(donor));
			check(from_rvalue, expected);
			fuzz::moved_from(donor, [](auto const &) {}, [&](auto const &source) { REQUIRE(source.size() == count); });
			S from_view{std::span<T>(expected)};
			check(from_view, expected);
			check(from_lvalue, expected);
			test::input_only input(expected);
			auto sized = std::ranges::subrange(input.begin(), input.end(), count);
			S from_input(sized);
			check(from_input, expected);
			auto generated = std::views::iota(std::size_t(0), count) | std::views::transform([](std::size_t i) { return value<T>(i); });
			S from_prvalues(generated);
			check(from_prvalues, expected);
			if constexpr (has_iteration<S>) {
				auto own_range = std::ranges::subrange(from_lvalue.begin(), from_lvalue.end(), count);
				S from_own_storage(own_range);
				check(from_own_storage, expected);
			}
			S filled(count, value<T>(42));
			check(filled, std::vector<T>(count, value<T>(42)));
			S default_filled(count);
			check(default_filled, std::vector<T>(count));
			lifetime(from_lvalue, expected);
		}
		check(S{}, std::vector<T>{});
	}

	/**
	 * @brief Two histories execute identical commands through const& and && respectively.
	 * Full persistence chooses any parent; partial persistence chooses the latest of several families.
	 */
	template<typename S, typename T, bool Linear = false, typename Edit>
	void history(std::size_t radix, Edit edit) {
		std::vector<S> copies, consumed;
		std::vector<std::vector<T>> references;
		std::vector<std::size_t> latest;
		for (auto count : {std::size_t(0), std::size_t(1), radix - 1, radix, radix + 1, radix * radix + 1, std::size_t(65)}) {
			auto expected = model<T>(count);
			copies.emplace_back(expected);
			consumed.emplace_back(expected); // Separate pools allow the same edits on partial timelines.
			references.push_back(expected);
			latest.push_back(references.size() - 1);
		}
		auto verify = [&](std::size_t index) {
			INFO("version=" << index);
			check(copies[index], references[index]);
			check(consumed[index], references[index]);
		};
		fuzz::sequence([&](std::mt19937_64 &random, std::uint64_t step) {
			auto const family = pick(random, latest.size());
			auto const parent = Linear ? latest[family] : pick(random, references.size());
			INFO("parent=" << parent);
			auto expected = references[parent];
			S source(consumed[parent]);
			auto result = edit(copies[parent], source, expected, random);
			empty_source(source);
			check(result.first, expected);
			check(result.second, expected);
			verify(parent);
			copies.push_back(std::move(result.first));
			consumed.push_back(std::move(result.second));
			references.push_back(std::move(expected));
			latest[family] = references.size() - 1;
			verify(pick(random, references.size()));
			verify(pick(random, references.size()));
			if constexpr (has_equality<S>) {
				auto const a = pick(random, copies.size()), b = pick(random, copies.size());
				REQUIRE((copies[a] == copies[b]) == (references[a] == references[b]));
				REQUIRE(copies[a] == consumed[a]); // Equal content, different arenas.
				REQUIRE(copies[a] == copies[a]);
			}
			if (step % 37 == 0) lifetime(copies[parent], references[parent]);
			if (step % 64 == 0) {
				for (std::size_t i = 0; i < references.size(); ++i) verify(i);
			}
		},
					   160);
		for (std::size_t i = 0; i < references.size(); ++i) verify(i);
	}

	/** @brief Cold paths that create a new pool when a moved-from object is reused. */
	template<typename S, typename T>
	void empty_allocations() {
		struct state {
			S source, backup;
			std::optional<S> output;
		};

		auto const expected = model<T>(5);
		for (bool consumes : {false, true}) {
			for (unsigned operation = 0; operation < 8; ++operation) {
				if (operation < 2 && !has_reserve<S>) continue;
				if (operation >= 2 && operation <= 3 && !has_push_back<S> && !has_push_front<S>) continue;
				if (operation >= 4 && !has_slice<S>) continue;
				INFO("empty source operation=" << operation << " consuming=" << consumes);
				fuzz::allocation_sweep([&] {
					S source(expected);
					S backup(std::move(source));
					return std::make_unique<state>(state{std::move(source), std::move(backup), std::nullopt}); }, [&](auto &s) {
					if (operation < 2) {
						if constexpr (has_reserve<S>) s->source.reserve(operation == 0 ? 0 : 20);
					} else {
						auto edit = [&](auto &&active) -> S {
							if constexpr (has_push_back<S>) {
								if (operation == 2) return std::forward<decltype(active)>(active).push_back(s->backup[0]);
								if (operation == 3) return std::forward<decltype(active)>(active).emplace_back(s->backup[0]);
							} else if constexpr (has_push_front<S>) {
								if (operation == 2) return std::forward<decltype(active)>(active).push_front(s->backup[0]);
								if (operation == 3) return std::forward<decltype(active)>(active).emplace_front(s->backup[0]);
							}
							if constexpr (has_slice<S>) {
								if (operation == 4) return std::forward<decltype(active)>(active).slice(0, 0);
								if (operation == 5) return std::forward<decltype(active)>(active).concat(s->backup);
								if (operation == 6) return std::forward<decltype(active)>(active).insert(0, s->backup[0]);
								return std::forward<decltype(active)>(active).emplace(0, s->backup[0]);
							} else return S(std::forward<decltype(active)>(active));
						};
						if (consumes) s->output.emplace(edit(std::move(s->source)));
						else s->output.emplace(edit(std::as_const(s->source)));
					} }, [&](auto &s, bool failed) {
					empty_source(s->source);
					check(s->backup, expected);
					if (failed || operation < 2) REQUIRE_FALSE(s->output.has_value());
					else check(*s->output, operation == 4 ? std::vector<T>{} : operation == 5 ? expected : std::vector<T>{expected[0]});
					reuse_empty<S, T>(s->source);
					check(s->backup, expected); });
			}
		}
	}

	/** @brief All bulk construction overloads and special members under allocation failure. */
	template<typename S, typename T>
	void construction_allocations(std::size_t radix) {
		empty_allocations<S, T>();
		auto const expected = model<T>(radix + 1);

		struct state {
			S values, backup;
			std::vector<T> input;
			std::optional<S> output;
		};

		for (unsigned operation = 0; operation < 11; ++operation) {
			INFO("construction allocation operation=" << operation);
			auto const failures = fuzz::allocation_sweep([&] {
				S values(expected);
				return std::make_unique<state>(state{values, values, expected, std::nullopt}); }, [&](auto &s) {
				switch (operation) {
				case 0: s->output.emplace(); break;
				case 1: s->output.emplace(s->input); break;
				case 2: s->output.emplace(std::move(s->input)); break;
				case 3: s->output.emplace(std::span<T>(s->input)); break;
				case 4: {
					test::input_only input(s->input);
					auto sized = std::ranges::subrange(input.begin(), input.end(), s->input.size());
					s->output.emplace(sized);
					break;
				}
				case 5: s->output.emplace(expected.size(), value<T>(42)); break;
				case 6: s->output.emplace(expected.size()); break;
				case 7: s->output.emplace(s->values); break;
				case 8: s->values = s->backup; break;
				case 9: s->values = *std::addressof(s->values); break;
				default: {
					auto generated = std::views::iota(std::size_t(0), expected.size()) | std::views::transform([](std::size_t i) { return value<T>(i); });
					s->output.emplace(generated);
					break;
				}
				} }, [&](auto &s, bool failed) {
				check(s->values, expected);
				check(s->backup, expected);
				if (operation != 2) REQUIRE(s->input == expected);
				if (failed || operation == 8 || operation == 9) REQUIRE_FALSE(s->output.has_value());
				else {
					auto output_model = operation == 0 ? std::vector<T>{} : operation == 5 ? std::vector<T>(expected.size(), value<T>(42)) : operation == 6 ? std::vector<T>(expected.size()) : expected;
					check(*s->output, output_model);
				}
				s->values = S{};
				check(s->values, std::vector<T>{});
				s->values = s->backup;
				check(s->values, expected); });
			if (operation < 7 || operation == 10) REQUIRE(failures > 0);
		}
	}
}
