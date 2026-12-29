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
		else if constexpr (std::same_as<T, explicit_default>)
			return explicit_default(static_cast<int>(number % 2001) - 1000);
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

	/** @brief Special members for version handles whose constructors/queries differ from sequences. */
	template<typename S, typename Model, typename Verify>
	void version_lifetime(S const &original, Model const &expected, Verify verify) {
		S copy(original);
		copy = *std::addressof(copy);
		verify(copy, expected);
		S moved(std::move(copy));
		empty_source(copy); // Ordinary moves promise empty, readable sources, even for trees/heaps.
		copy = original;
		verify(copy, expected);
		S assigned;
		assigned = std::move(copy);
		empty_source(copy);
		verify(assigned, expected);
		copy = original;
		using std::swap;
		swap(copy, moved);
		verify(copy, expected);
		verify(moved, expected);
		S distinct;
		swap(copy, distinct);
		empty_source(copy);
		verify(distinct, expected);
		swap(distinct, distinct);
		verify(distinct, expected);
		assigned = std::move(*std::addressof(assigned));
		empty_source(assigned);
		copy = assigned;
		empty_source(copy);
		S empty_copy(copy), empty_move(std::move(empty_copy));
		empty_source(empty_copy);
		empty_source(empty_move);
		copy = original; // Reuse and assignment across independently constructed families.
		verify(copy, expected);
		verify(original, expected);
	}

	/**
	 * @brief Paired copying/consuming histories for non-sequence interfaces.
	 * Independent origins permit linear-only backings to execute the same commands.
	 * Edit sees another version from the corresponding pool, including itself.
	 */
	template<bool Linear = false, typename S, typename Model, typename Edit, typename Verify>
	void branching_history(S initial, S consuming_initial, Model initial_model, Edit edit, Verify verify) {
		std::vector<S> copies, consumed;
		copies.push_back(std::move(initial));
		consumed.push_back(std::move(consuming_initial));
		std::vector<Model> references{std::move(initial_model)};
		auto check_version = [&](std::size_t i) {
			INFO("version=" << i);
			verify(copies[i], references[i]);
			verify(consumed[i], references[i]);
		};
		fuzz::sequence([&](std::mt19937_64 &random, std::uint64_t step) {
			auto const parent = Linear ? references.size() - 1 : pick(random, references.size());
			auto const other = step % 5 == 0 ? parent : pick(random, references.size());
			INFO("parent=" << parent << " other=" << other);
			auto expected = references[parent];
			S source(consumed[parent]);
			auto result = edit(copies[parent], source, copies[other], consumed[other], expected, references[other], random, step);
			// A consumed heap/tree only permits assignment or destruction. Adapter tests
			// additionally check their stronger postcondition inside edit.
			source = consumed[parent];
			verify(source, references[parent]);
			verify(result.first, expected);
			verify(result.second, expected);
			check_version(parent);
			copies.push_back(std::move(result.first));
			consumed.push_back(std::move(result.second));
			references.push_back(std::move(expected));
			check_version(pick(random, references.size()));
			check_version(pick(random, references.size()));
			if (step % 37 == 0) version_lifetime(copies[parent], references[parent], verify);
			if (step % 64 == 0)
				for (std::size_t i = 0; i < references.size(); ++i) check_version(i);
		},
					   140);
		for (std::size_t i = 0; i < references.size(); ++i) check_version(i);
	}

	/** @brief Exercise sized/input-only/borrowed/owning/prvalue construction through a factory. */
	template<typename T, typename Make, typename Verify>
	void range_construction(Make make, Verify verify, T (*generate)(std::uint64_t) = value<T>) {
		for (std::size_t count : {0u, 1u, 2u, 17u, 33u, 65u}) {
			std::vector<T> expected;
			for (std::size_t i = 0; i < count; ++i) expected.push_back(generate(i));
			auto const reference = expected;
			auto original = make(expected);
			REQUIRE(expected == reference);
			verify(original, expected);
			auto donor = expected;
			verify(make(std::move(donor)), expected);
			verify(make(std::span<T>(expected)), expected);
			verify(make(std::span<T>(expected) | std::views::as_rvalue), expected);
			REQUIRE(expected == reference);
			test::input_only input(expected);
			auto sized = std::ranges::subrange(input.begin(), input.end(), count);
			verify(make(sized), expected);
			auto generated = std::views::iota(std::size_t(0), count) | std::views::transform([=](std::size_t i) { return generate(i); });
			verify(make(generated), expected);
			verify(original, expected);
			version_lifetime(original, expected, verify);
		}
	}

	/** @brief Sweep every range-construction form; retry after each failed construction. */
	template<typename T, typename Make, typename Verify>
	void range_allocations(Make make, Verify verify, T (*generate)(std::uint64_t) = value<T>) {
		using S = decltype(make(std::declval<std::vector<T> &>()));

		struct state {
			std::vector<T> input;
			std::optional<S> output;
		};

		std::vector<T> expected;
		for (std::size_t i = 0; i < 17; ++i) expected.push_back(generate(i));
		for (unsigned operation = 0; operation < 5; ++operation) {
			INFO("range construction=" << operation);
			fuzz::allocation_sweep([&] { return state{expected, std::nullopt}; }, [&](auto &s) {
				switch (operation) {
				case 0: s.output.emplace(make(s.input)); break;
				case 1: s.output.emplace(make(std::move(s.input))); break;
				case 2: s.output.emplace(make(std::span<T>(s.input))); break;
				case 3: {
					test::input_only input(s.input);
					auto sized = std::ranges::subrange(input.begin(), input.end(), s.input.size());
					s.output.emplace(make(sized));
					break;
				}
				default: {
					auto generated = std::views::iota(std::size_t(0), expected.size()) | std::views::transform([=](std::size_t i) { return generate(i); });
					s.output.emplace(make(generated));
				}
				} }, [&](auto &s, bool failed) {
				if (operation != 1) REQUIRE(s.input == expected);
				if (failed) {
					REQUIRE_FALSE(s.output.has_value());
					s.input = expected;
					s.output.emplace(make(s.input));
				}
				verify(*s.output, expected); });
		}
	}

	template<typename S>
	inline constexpr bool has_descend = requires(S const &s, bool (*choose)(typename S::value_type const &, typename S::value_type const &)) { S::descend(s, s, choose); };

	/** @brief Compare all point reads and all intervals, preserving noncommutative order. */
	template<typename A, typename S>
	void tree_check(S const &tree, std::vector<typename A::value_type> const &expected) {
		REQUIRE(tree.size() == expected.size());
		REQUIRE(tree.empty() == expected.empty());
		for (std::size_t i = 0; i < expected.size(); ++i) REQUIRE(tree.at(i) == expected[i]);
		for (std::size_t l = 0; l <= expected.size(); ++l) {
			auto result = A::identity();
			REQUIRE(tree.fold(l, l) == result);
			for (std::size_t r = l; r < expected.size(); ++r) {
				result = typename A::operation{}(result, expected[r]);
				REQUIRE(tree.fold(l, r + 1) == result);
			}
			if (l == 0) REQUIRE(tree.fold() == result);
		}
		if constexpr (has_descend<S>) {
			// Check each reachable leaf and the left folds supplied to the chooser.
			for (std::size_t target = 0; target < expected.size(); ++target) {
				std::size_t lo = 0, hi = expected.size();
				auto choose = [&](auto const &a, auto const &b) {
					auto const mid = lo + (hi - lo) / 2;
					auto fold = A::identity();
					for (auto i = lo; i < mid; ++i) fold = typename A::operation{}(fold, expected[i]);
					REQUIRE(a == fold);
					REQUIRE(b == fold);
					bool const left = target < mid;
					if (left)
						hi = mid;
					else
						lo = mid;
					return left;
				};
				REQUIRE(S::descend(tree, tree, choose) == target);
			}
		}
		REQUIRE(tree.arena_size() > 0);
	}

	template<bool Lazy, typename A, typename Make>
	void tree_history(Make make) {
		using T = typename A::value_type;
		using S = decltype(make(std::declval<std::vector<T> &>()));
		auto verify = [](S const &s, auto const &m) { tree_check<A>(s, m); };
		range_construction<T>(make, verify, A::value);
		std::vector<T> input;
		for (std::size_t i = 0; i < 17; ++i) input.push_back(A::value(i));
		branching_history(make(input), make(input), input, [](S const &left, S &right, S const &other, S const &consuming_other, auto &expected, auto const &other_model, auto &random, std::uint64_t) {
				auto operation = random() % (Lazy ? 7 : 5);
				auto const i = pick(random, expected.size()), j = pick(random, expected.size());
				auto l = pick(random, expected.size() + 1), r = pick(random, expected.size() + 1);
				if (l > r) std::swap(l, r);
				if (operation == 0) {
					auto x = A::value(random());
					expected[i] = x;
					return std::pair(left.set(i, x), std::move(right).set(i, x));
				}
				if (operation == 1) {
					expected[i] = expected[j];
					return std::pair(left.set(i, left.at(j)), std::move(right).set(i, right.at(j)));
				}
				if (operation == 2) {
					auto callback = fuzz::reentrant_callback([&] { return std::pair(left.fold(), other.fold()); }, [x = A::value(random())](T const &old) { return typename A::operation{}(old, x); });
					expected[i] = callback(expected[i]);
					return std::pair(left.update(i, callback), std::move(right).update(i, callback));
				}
				if (operation == 3) {
					for (auto k = l; k < r; ++k) expected[k] = other_model[k];
					return std::pair(left.copy_range(other, l, r), std::move(right).copy_range(consuming_other, l, r));
				}
				if constexpr (Lazy) {
					if (operation >= 5) {
						if (operation == 6) { l = 0; r = expected.size(); }
						auto tag = A::tag(random);
						for (auto k = l; k < r; ++k) expected[k] = typename A::mapping{}(tag, expected[k]);
						return std::pair(left.apply(l, r, tag), std::move(right).apply(l, r, tag));
					}
				}
				return std::pair(left.copy_range(left, l, r), std::move(right).copy_range(right, l, r)); }, verify);
	}

	/** @brief Sweep mutations, reservation, special members and cold construction. */
	template<bool Lazy, typename A, typename Make, typename Filled>
	void tree_allocations(Make make, Filled filled) {
		using T = typename A::value_type;
		using S = decltype(make(std::declval<std::vector<T> &>()));
		constexpr std::size_t count = 9, last = count - 1, middle = count / 2;
		auto verify = [](S const &s, auto const &m) { tree_check<A>(s, m); };
		range_allocations<T>(make, verify, A::value);
		std::vector<T> input;
		for (std::size_t i = 0; i < count; ++i) input.push_back(A::value(i));

		struct state {
			S source, backup, other;
			std::optional<S> output;
			std::optional<T> observed;
		};

		for (unsigned preparation : {0u, 1u, 5u}) {
			auto pending_tags = [&]([[maybe_unused]] auto visit) {
				if constexpr (Lazy) {
					std::mt19937_64 seeded(987);
					if (preparation > 0) visit(std::size_t(0), input.size(), A::tag(seeded));
					if (preparation > 1) visit(std::size_t(2), input.size() - 2, A::tag(seeded));
				}
			};
			auto expected = input;
			pending_tags([&](std::size_t l, std::size_t r, auto const &tag) {
				if constexpr (Lazy)
					for (auto i = l; i < r; ++i) expected[i] = typename A::mapping{}(tag, expected[i]);
			});
			auto other_model = expected;
			other_model[3] = A::value(999);
			constexpr unsigned reads = Lazy ? 12u : 11u;
			for (bool consumes : {false, true}) {
				for (unsigned operation = 0; operation < reads + 3; ++operation) {
					INFO("tree allocation operation=" << operation << " consuming=" << consumes << " preparation=" << preparation);
					auto result_model = expected;
					if (operation == 0) result_model[0] = expected[last];
					if (operation == 1) result_model[0] = typename A::operation{}(expected[0], expected[last]);
					if (operation == 2)
						for (std::size_t i = 1; i < last; ++i) result_model[i] = other_model[i];
					auto observed_model = A::identity();
					if (operation >= reads) {
						if (operation == reads + 2)
							observed_model = expected[middle];
						else {
							auto const l = operation == reads ? std::size_t(1) : 0;
							auto const r = operation == reads ? last : expected.size();
							for (auto i = l; i < r; ++i) observed_model = typename A::operation{}(observed_model, expected[i]);
						}
					}
					std::mt19937_64 random(123);
					auto edit = [&](auto &&active, S const &other) -> S {
						if (operation == 0) return std::forward<decltype(active)>(active).set(0, active.at(last));
						if (operation == 1) return std::forward<decltype(active)>(active).update(0, [&](T const &old) { return typename A::operation{}(old, expected[last]); });
						if (operation == 2) return std::forward<decltype(active)>(active).copy_range(other, 1, last);
						if constexpr (Lazy) {
							if (operation == 11) return std::forward<decltype(active)>(active).apply(1, last, A::tag(random));
						}
						return std::forward<decltype(active)>(active).copy_range(active, 1, last);
					};
					if constexpr (Lazy) {
						if (operation == 11) {
							auto tag = A::tag(random);
							for (std::size_t i = 1; i < last; ++i) result_model[i] = typename A::mapping{}(tag, result_model[i]);
						}
					}
					fuzz::allocation_sweep([&] {
					random.seed(123);
					auto source = make(input);
					pending_tags([&](std::size_t l, std::size_t r, auto const &tag) {
						if constexpr (Lazy) source = std::move(source).apply(l, r, tag);
					});
					auto backup = source;
					auto other = source.set(3, other_model[3]);
					for (unsigned i = 0; i < preparation; ++i) source = source.set(0, expected[0]);
					return state{source, backup, other, std::nullopt, std::nullopt}; }, [&](auto &s) {
					if (operation == reads) s.observed.emplace(s.source.fold(1, last));
					else if (operation == reads + 1) s.observed.emplace(s.source.fold());
					else if (operation == reads + 2) s.observed.emplace(s.source.at(middle));
					else if (operation == 4) s.source.reserve(512);
					else if (operation == 5) s.output.emplace();
					else if (operation == 6) s.output.emplace(filled(count));
					else if (operation == 7) s.output.emplace(s.source);
					else if (operation == 8) s.source = s.other;
					else if (operation == 9) s.source = *std::addressof(s.source);
					else if (operation == 10) s.output.emplace(filled(0));
					else if (consumes) s.output.emplace(edit(std::move(s.source), s.other));
					else s.output.emplace(edit(std::as_const(s.source), s.other)); }, [&](auto &s, bool failed) {
					verify(s.backup, expected);
					verify(s.other, other_model);
					if (operation == 8 && !failed) verify(s.source, other_model);
					else if (!consumes || (operation >= 4 && operation <= 10) || operation >= reads) verify(s.source, expected);
					if (!failed && operation >= reads) REQUIRE(*s.observed == observed_model);
					if (!failed && s.output) {
						if (operation == 5) { empty_source(*s.output); REQUIRE(s.output->fold() == T{}); REQUIRE(s.output->fold(0, 0) == T{}); }
						else if (operation == 10) verify(*s.output, std::vector<T>{});
						else if (operation == 6) verify(*s.output, std::vector<T>(count, A::identity()));
						else if (operation == 7) verify(*s.output, expected);
						else verify(*s.output, result_model);
					}
					if (failed) {
						random.seed(123);
						if (operation < 4 || (Lazy && operation == 11)) verify(edit(std::as_const(s.backup), s.other), result_model);
						else if (operation == reads) REQUIRE(s.backup.fold(1, last) == observed_model);
						else if (operation == reads + 1) REQUIRE(s.backup.fold() == observed_model);
						else if (operation == reads + 2) REQUIRE(s.backup.at(middle) == observed_model);
						else if (operation == 4) s.backup.reserve(512);
						else if (operation == 5) { S retry; empty_source(retry); }
						else if (operation == 6 || operation == 10) verify(filled(operation == 6 ? count : 0), operation == 6 ? std::vector<T>(count, A::identity()) : std::vector<T>{});
						auto different = expected;
						different[middle] = A::value(456);
						verify(s.backup.set(middle, different[middle]), different);
						verify(s.backup, expected);
						verify(s.other, other_model);
					} });
				}
			}
		}
	}

}
