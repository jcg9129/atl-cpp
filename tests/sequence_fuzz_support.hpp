#pragma once

#include <atl/utils/hash.hpp>
#include <algorithm>
#include <array>
#include <catch2/catch.hpp>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <ranges>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
#include "fuzz_support.hpp"
#include "strings/input_only.hpp"

namespace atl_test::sequence_fuzz {

	template<typename T>
	T value(std::uint64_t number) {
		if constexpr (std::same_as<T, std::string>) {
			auto result = std::to_string(number % 1000000);
			result.resize(48, static_cast<char>('a' + number % 26));
			return result;
		} else {
			return static_cast<T>(number % 101);
		}
	}

	/** @brief Endpoints, interior positions and dense/wide distributions are independent draws. */
	inline std::size_t position(std::mt19937_64 &random, std::size_t count) {
		switch (random() % 5) {
		case 0:
			return 0;
		case 1:
			return count;
		case 2:
			return count / 2;
		default: {
			bool const is_dense = random() % 2 == 0;
			auto const span = is_dense ? (std::min)(count, std::size_t(5)) : count;
			return static_cast<std::size_t>(random() % (span + 1));
		}
		}
	}

	inline auto interval(std::mt19937_64 &random, std::size_t count) {
		auto left = position(random, count);
		auto right = position(random, count);
		if (left > right) std::swap(left, right);
		return std::pair(left, right);
	}

	template<typename T>
	struct plain {
		using value_type = T;
		static constexpr bool has_fold = false;
		static constexpr bool has_tags = false;
	};

	struct sum {
		using value_type = int;
		using operation = std::plus<int>;
		static constexpr bool has_fold = true;
		static constexpr bool has_tags = false;

		static int identity() { return 0; }

		static bool accepts(int result, std::size_t limit) { return result <= static_cast<int>(limit); }
	};

	struct minimum_op {
		int operator()(int left, int right) const { return (std::min)(left, right); }
	};

	struct maximum_op {
		int operator()(int left, int right) const { return (std::max)(left, right); }
	};

	struct minimum {
		using value_type = int;
		using operation = minimum_op;
		static constexpr bool has_fold = true;
		static constexpr bool has_tags = false;

		static int identity() { return (std::numeric_limits<int>::max)(); }

		static bool accepts(int result, std::size_t limit) { return result >= static_cast<int>(limit); }
	};

	struct maximum {
		using value_type = int;
		using operation = maximum_op;
		static constexpr bool has_fold = true;
		static constexpr bool has_tags = false;

		static int identity() { return (std::numeric_limits<int>::lowest)(); }

		static bool accepts(int result, std::size_t limit) { return result <= static_cast<int>(limit); }
	};

	struct string_fold {
		using value_type = std::string;
		using operation = std::plus<std::string>;
		static constexpr bool has_fold = true;
		static constexpr bool has_tags = false;

		static std::string identity() { return {}; }
	};

	struct assign_int {
		int operator()(int tag, int input) const { return tag == (std::numeric_limits<int>::max)() ? input : tag; }
	};

	struct assigned_minimum : minimum {
		using tag_type = int;
		using mapping = assign_int;
		using composition = assign_int;
		static constexpr bool has_tags = true;

		static int tag_identity() { return identity(); }

		static int tag(std::mt19937_64 &random) { return value<int>(random()); }
	};

	struct assign_string {
		std::string operator()(std::string const &tag, std::string const &input) const {
			if (tag.empty()) return input;
			std::string result;
			result.reserve(input.size());
			for (std::size_t index = 0; index < input.size() / 48; ++index) result += tag;
			return result;
		}
	};

	struct compose_string {
		std::string operator()(std::string const &newer, std::string const &older) const { return newer.empty() ? older : newer; }
	};

	struct assigned_string : string_fold {
		using tag_type = std::string;
		using mapping = assign_string;
		using composition = compose_string;
		static constexpr bool has_tags = true;

		static std::string tag_identity() { return {}; }

		static std::string tag(std::mt19937_64 &random) { return value<std::string>(random()); }
	};

	struct statistics {
		long long total = 0;
		std::size_t width = 0;
		long long least = (std::numeric_limits<long long>::max)();
		long long greatest = (std::numeric_limits<long long>::lowest)();
		bool operator==(statistics const &) const = default;
	};

	template<>
	inline statistics value<statistics>(std::uint64_t number) {
		auto const scalar = static_cast<long long>(number % 101);
		return {scalar, 1, scalar, scalar};
	}

	struct affine {
		long long factor = 1;
		long long offset = 0;
		bool operator==(affine const &) const = default;
	};

	struct statistics_op {
		statistics operator()(statistics const &left, statistics const &right) const {
			return {left.total + right.total, left.width + right.width, (std::min)(left.least, right.least), (std::max)(left.greatest, right.greatest)};
		}
	};

	struct affine_mapping {
		statistics operator()(affine const &tag, statistics const &input) const {
			if (input.width == 0) return input;
			return {tag.factor * input.total + tag.offset * static_cast<long long>(input.width), input.width,
					tag.factor * input.least + tag.offset, tag.factor * input.greatest + tag.offset};
		}
	};

	struct affine_composition {
		affine operator()(affine const &newer, affine const &older) const { return {newer.factor * older.factor, newer.factor * older.offset + newer.offset}; }
	};

	struct affine_statistics {
		using value_type = statistics;
		using operation = statistics_op;
		using tag_type = affine;
		using mapping = affine_mapping;
		using composition = affine_composition;
		static constexpr bool has_fold = true;
		static constexpr bool has_tags = true;

		static statistics identity() { return {}; }

		static affine tag_identity() { return {}; }

		static affine tag(std::mt19937_64 &random) { return {static_cast<long long>(random() % 2), static_cast<long long>(random() % 13) - 6}; }
	};

	template<typename Seq, typename Algebra, typename R>
	Seq construct(R &&input) {
		if constexpr (Algebra::has_tags)
			return Seq(std::forward<R>(input), Algebra::identity(), Algebra::tag_identity(), typename Algebra::operation{}, typename Algebra::mapping{}, typename Algebra::composition{});
		else if constexpr (Algebra::has_fold)
			return Seq(std::forward<R>(input), Algebra::identity(), typename Algebra::operation{});
		else
			return Seq(std::forward<R>(input));
	}

	template<typename Seq, typename Algebra>
	Seq make(std::vector<typename Seq::value_type> const &input = {}) {
		return construct<Seq, Algebra>(input);
	}

	template<typename Algebra>
	auto model_fold(std::vector<typename Algebra::value_type> const &model, std::size_t left, std::size_t right) {
		auto result = Algebra::identity();
		if constexpr (std::same_as<typename Algebra::value_type, std::string>) {
			std::size_t length = 0;
			for (auto index = left; index < right; ++index) length += model[index].size();
			result.reserve(length);
			for (auto index = left; index < right; ++index) result.append(model[index]);
		} else {
			for (auto index = left; index < right; ++index) result = typename Algebra::operation{}(result, model[index]);
		}
		return result;
	}

	template<typename Algebra>
	auto search_predicate([[maybe_unused]] std::vector<typename Algebra::value_type> const &model, [[maybe_unused]] std::size_t left, std::mt19937_64 &random) {
		using T = typename Algebra::value_type;
		if constexpr (std::same_as<T, std::string>) {
			auto const boundary = left + position(random, model.size() - left);
			auto target = model_fold<Algebra>(model, left, boundary);
			if (boundary < model.size() && random() % 2 == 0) {
				auto next = model[boundary];
				// Fail inside the next element, after a nonempty matching prefix.
				auto const mismatch = next.size() / 2;
				next[mismatch] = next[mismatch] == '!' ? '?' : '!';
				target.append(next);
			}
			return [target = std::move(target)](T const &candidate) { return target.starts_with(candidate); };
		} else if constexpr (std::same_as<T, statistics>) {
			auto const threshold = static_cast<long long>(random() % 115) - 10;
			bool const uses_greatest = random() % 2 == 0;
			return [threshold, uses_greatest](T const &candidate) { return uses_greatest ? candidate.greatest <= threshold : candidate.least >= threshold; };
		} else {
			auto const limit = static_cast<std::size_t>(random() % 128);
			return [limit](T const &candidate) { return Algebra::accepts(candidate, limit); };
		}
	}

	template<typename Seq>
	auto snapshot(Seq const &values) {
		std::vector<typename Seq::value_type> result;
		result.reserve(values.size());
		values.for_each([&](auto const &stored) { result.push_back(stored); });
		return result;
	}

	template<typename Seq, typename Algebra>
	void check(Seq const &values, std::vector<typename Seq::value_type> const &model) {
		REQUIRE(values.size() == model.size());
		REQUIRE(values.empty() == model.empty());
		REQUIRE(snapshot(values) == model);
		if constexpr (Algebra::has_fold) REQUIRE(values.fold() == model_fold<Algebra>(model, 0, model.size()));
	}

	template<typename Seq, typename Algebra>
	void check_source(Seq const &values) {
		fuzz::moved_from(values, [](auto const &source) { check<Seq, Algebra>(source, {}); });
	}

	/** @brief Read only const operations: splaying lookups are forbidden during callbacks. */
	template<typename Seq, typename Algebra>
	void callback_read(Seq const &values, std::vector<typename Seq::value_type> const &model, [[maybe_unused]] typename Seq::value_type const &total) {
		REQUIRE(values.size() == model.size());
		REQUIRE(values.empty() == model.empty());
		// Returning a string fold copies the whole aggregate; defer that comparison to check().
		if constexpr (Algebra::has_fold && !std::same_as<typename Seq::value_type, std::string>) REQUIRE(values.fold() == total);
		if constexpr (requires { values.at(std::size_t(0)); }) {
			if (!model.empty()) REQUIRE(values.at(model.size() / 2) == model[model.size() / 2]);
		}
	}

	template<typename Seq, typename Algebra>
	void visit(Seq const &values, std::vector<typename Seq::value_type> const &model) {
		using T = typename Seq::value_type;
		auto const before = snapshot(values);
		T const total = [&] {
			if constexpr (Algebra::has_fold)
				return model_fold<Algebra>(model, 0, model.size());
			else
				return T{};
		}();
		std::size_t index = 0;
		auto visitor = fuzz::reentrant_callback([&] { return values.size(); }, [&](T const &stored) {
			REQUIRE(index < model.size());
			REQUIRE(stored == model[index]);
			callback_read<Seq, Algebra>(values, model, total);
			++index; });
		values.for_each(std::ref(visitor));
		REQUIRE(index == model.size());
		REQUIRE(snapshot(values) == before);
	}

	/** @brief Shuffle reads because indexed/fold/search reads change a splay's next shape. */
	template<typename Seq, typename Algebra>
	void query(Seq &values, std::vector<typename Seq::value_type> const &model, std::mt19937_64 &random) {
		[[maybe_unused]] auto const arena_before = [&] {
			if constexpr (requires { values.arena_size(); })
				return values.arena_size();
			else
				return std::size_t(0);
		}();
		[[maybe_unused]] auto const [left, right] = interval(random, model.size());
		auto const index = model.empty() ? 0 : position(random, model.size() - 1);
		auto const first = static_cast<unsigned>(random() % 3);
		for (unsigned offset = 0; offset < 3; ++offset) {
			switch ((first + offset) % 3) {
			case 0:
				if (!model.empty()) REQUIRE(values.at(index) == model[index]);
				break;
			case 1:
				if constexpr (Algebra::has_fold) REQUIRE(values.fold(left, right) == model_fold<Algebra>(model, left, right));
				break;
			default:
				if constexpr (Algebra::has_fold && requires { values.max_right(left, [](auto const &) { return true; }); }) {
					auto accepts = search_predicate<Algebra>(model, left, random);
					auto expected = left;
					auto aggregate = Algebra::identity();
					while (expected < model.size()) {
						if constexpr (std::same_as<typename Algebra::value_type, std::string>)
							aggregate.append(model[expected]);
						else
							aggregate = typename Algebra::operation{}(aggregate, model[expected]);
						if (!accepts(aggregate)) break;
						++expected;
					}
					// Predicates must not read a splay sequence during the search; re-entrant reads have their own tests.
					REQUIRE(values.max_right(left, std::ref(accepts)) == expected);
				}
				break;
			}
		}
		if constexpr (requires { values.arena_size(); }) REQUIRE(values.arena_size() == arena_before);
	}

	template<typename Seq, typename Algebra>
	void apply_model(Seq &values, std::vector<typename Seq::value_type> &model, [[maybe_unused]] std::size_t left, [[maybe_unused]] std::size_t right, std::mt19937_64 &random) {
		if constexpr (Algebra::has_tags) {
			auto tag = Algebra::tag(random);
			if constexpr (std::same_as<typename Algebra::tag_type, typename Seq::value_type>) {
				if (!model.empty() && random() % 2 == 0) {
					auto const source = position(random, model.size() - 1);
					tag = model[source];
					values.apply(left, right, values.at(source));
				} else
					values.apply(left, right, tag);
			} else
				values.apply(left, right, tag);
			for (auto index = left; index < right; ++index) model[index] = typename Algebra::mapping{}(tag, model[index]);
		} else {
			query<Seq, Algebra>(values, model, random);
		}
	}

	template<typename Seq, typename Algebra>
	void construction();

	/** @brief Every mutable public operation, including aliases surviving pool growth and surgery. */
	template<typename Seq, typename Algebra>
	void mutable_run() {
		using T = typename Seq::value_type;
		construction<Seq, Algebra>();
		atl::set_hash_seed(fuzz::setting("ATL_FUZZ_SEED", 0x41544c));
		std::vector<T> model;
		for (std::uint64_t index = 0; index < 9; ++index) model.push_back(value<T>(index));
		auto values = make<Seq, Algebra>(model);
		fuzz::sequence([&](std::mt19937_64 &random, [[maybe_unused]] std::uint64_t step) {
			auto const count = model.size();
			auto const gap = position(random, count);
			auto const [left, right] = interval(random, count);
			auto const source = count == 0 ? 0 : position(random, count - 1);
			bool const uses_alias = count != 0 && random() % 2 == 0;
			T const payload = uses_alias ? model[source] : value<T>(random());
			auto operation = static_cast<unsigned>(random() % 29);
			if (count > 80) operation = 9;
			INFO("operation=" << operation << " size=" << count << " gap=" << gap << " range=" << left << ',' << right << " alias=" << uses_alias);
			auto argument = [&](auto &&body) {
				if (uses_alias)
					std::invoke(body, values.at(source));
				else
					std::invoke(body, payload);
			};
			switch (operation) {
			case 0:
				argument([&](auto const &input) { values.insert(gap, input); });
				model.insert(model.begin() + static_cast<std::ptrdiff_t>(gap), payload);
				break;
			case 1:
				argument([&](auto const &input) { values.emplace(gap, input); });
				model.insert(model.begin() + static_cast<std::ptrdiff_t>(gap), payload);
				break;
			case 2:
				argument([&](auto const &input) { values.push_back(input); });
				model.push_back(payload);
				break;
			case 3:
				argument([&](auto const &input) { values.push_front(input); });
				model.insert(model.begin(), payload);
				break;
			case 4:
				argument([&](auto const &input) { values.emplace_back(input); });
				model.push_back(payload);
				break;
			case 5:
				argument([&](auto const &input) { values.emplace_front(input); });
				model.insert(model.begin(), payload);
				break;
			case 6:
				if (count != 0) {
					values.pop_back();
					model.pop_back();
				}
				break;
			case 7:
				if (count != 0) {
					values.pop_front();
					model.erase(model.begin());
				}
				break;
			case 8:
				if (count != 0) {
					values.erase(source);
					model.erase(model.begin() + static_cast<std::ptrdiff_t>(source));
				}
				break;
			case 9:
				values.erase(left, right);
				model.erase(model.begin() + static_cast<std::ptrdiff_t>(left), model.begin() + static_cast<std::ptrdiff_t>(right));
				break;
			case 10:
				if (count != 0) {
					argument([&](auto const &input) { values.set(gap == count ? count - 1 : gap, input); });
					model[gap == count ? count - 1 : gap] = payload;
				}
				break;
			case 11:
				if constexpr (requires { values.reverse(left, right); }) {
					values.reverse(left, right);
					std::ranges::reverse(model.begin() + static_cast<std::ptrdiff_t>(left), model.begin() + static_cast<std::ptrdiff_t>(right));
				}
				break;
			case 12:
				apply_model<Seq, Algebra>(values, model, left, right, random);
				break;
			case 13: {
				auto tail = values.split(gap);
				check<Seq, Algebra>(values, std::vector<T>(model.begin(), model.begin() + static_cast<std::ptrdiff_t>(gap)));
				check<Seq, Algebra>(tail, std::vector<T>(model.begin() + static_cast<std::ptrdiff_t>(gap), model.end()));
				auto joined = values.sibling();
				check<Seq, Algebra>(joined, {});
				joined.concat(std::move(tail));
				check_source<Seq, Algebra>(tail);
				joined.concat(std::move(values));
				check_source<Seq, Algebra>(values);
				values = std::move(joined);
				check_source<Seq, Algebra>(joined);
				std::ranges::rotate(model, model.begin() + static_cast<std::ptrdiff_t>(gap));
				break;
			}
			case 14: {
				auto suffix = values.split(right);
				auto middle = values.split(left);
				suffix.concat(std::move(middle));
				check_source<Seq, Algebra>(middle);
				values.concat(std::move(suffix));
				check_source<Seq, Algebra>(suffix);
				std::ranges::rotate(model.begin() + static_cast<std::ptrdiff_t>(left), model.begin() + static_cast<std::ptrdiff_t>(right), model.end());
				break;
			}
			case 15: {
				Seq copy(values);
				check<Seq, Algebra>(copy, model);
				if (count < 32) {
					values.concat(std::move(copy));
					check_source<Seq, Algebra>(copy);
					auto const old = model;
					model.insert(model.end(), old.begin(), old.end());
				} else {
					copy.clear();
					check<Seq, Algebra>(copy, {});
				}
				break;
			}
			case 16: {
				auto copy = make<Seq, Algebra>({payload});
				copy = values;
				check<Seq, Algebra>(copy, model);
				values.clear();
				check<Seq, Algebra>(values, {});
				check<Seq, Algebra>(copy, model);
				values = copy;
				break;
			}
			case 17: {
				Seq moved(std::move(values));
				check_source<Seq, Algebra>(values);
				values.push_back(payload);
				check<Seq, Algebra>(values, {payload});
				values = std::move(moved);
				check_source<Seq, Algebra>(moved);
				moved.push_front(payload);
				check<Seq, Algebra>(moved, {payload});
				break;
			}
			case 18: {
				auto const &self = values;
				values = self;
				break;
			}
			case 19: {
				auto &self = values;
				values = std::move(self);
				model.clear();
				check_source<Seq, Algebra>(values);
				values.push_back(payload);
				model.push_back(payload);
				break;
			}
			case 20: {
				auto other = make<Seq, Algebra>({payload});
				std::swap(values, other);
				check<Seq, Algebra>(values, {payload});
				check<Seq, Algebra>(other, model);
				std::swap(values, other);
				break;
			}
			case 21:
				values.clear();
				model.clear();
				check<Seq, Algebra>(values, model);
				values.emplace_back(payload);
				model.push_back(payload);
				break;
			case 22:
				visit<Seq, Algebra>(values, model);
				break;
			case 23: {
				auto refs = std::views::iota(std::size_t(0), count) | std::views::transform([&](std::size_t index) -> decltype(auto) { return values.at(index); });
				auto rebuilt = construct<Seq, Algebra>(refs);
				check<Seq, Algebra>(rebuilt, model);
				check<Seq, Algebra>(values, model);
				break;
			}
			case 24: {
				auto const input = model;
				auto rebuilt = construct<Seq, Algebra>(input);
				check<Seq, Algebra>(rebuilt, model);
				auto owning = model;
				auto moved_range = construct<Seq, Algebra>(std::move(owning));
				check<Seq, Algebra>(moved_range, model);
				break;
			}
			case 25: {
				test::input_only input(model);
				auto sized = std::ranges::subrange(input.begin(), input.end(), count);
				auto rebuilt = construct<Seq, Algebra>(sized);
				check<Seq, Algebra>(rebuilt, model);
				break;
			}
			default:
				query<Seq, Algebra>(values, model, random);
				break;
			}
			check<Seq, Algebra>(values, model);
			query<Seq, Algebra>(values, model, random);
			check<Seq, Algebra>(values, model);
		});
		check<Seq, Algebra>(values, model);
		for (auto index = model.size(); index != 0; --index) REQUIRE(values.at(index - 1) == model[index - 1]);
	}

	/** @brief Branch from retained snapshots and recheck every retained version after every edit. */
	template<typename Seq, typename Algebra>
	void persistent_run() {
		using T = typename Seq::value_type;
		construction<Seq, Algebra>();
		std::vector<T> initial;
		for (std::uint64_t index = 0; index < 9; ++index) initial.push_back(value<T>(index));
		std::vector<Seq> versions;
		std::vector<std::vector<T>> models{initial};
		versions.push_back(make<Seq, Algebra>(initial));
		// These four early branch points are pinned; only later slots may be evicted.
		{
			auto changed = initial;
			changed[3] = value<T>(777);
			versions.push_back(versions.front().set(3, changed[3]));
			models.push_back(changed);
			changed = initial;
			changed.erase(changed.begin() + 2, changed.begin() + 4);
			versions.push_back(versions.front().erase(2, 4));
			models.push_back(changed);
			changed = initial;
			changed.push_back(value<T>(888));
			versions.push_back(versions.front().push_back(changed.back()));
			models.push_back(changed);
		}
		fuzz::sequence([&](std::mt19937_64 &random, std::uint64_t step) {
			auto check_history = [&] {
				for (std::size_t slot = 0; slot < versions.size(); ++slot) {
					INFO("retained version=" << slot);
					check<Seq, Algebra>(versions[slot], models[slot]);
					if constexpr (Algebra::has_fold) {
						auto const [range_left, range_right] = interval(random, models[slot].size());
						REQUIRE(versions[slot].fold(range_left, range_right) == model_fold<Algebra>(models[slot], range_left, range_right));
					}
				}
			};
			auto keep = [&](Seq const &version, std::vector<T> const &expected) {
				check_history();
				if (versions.size() < 12) {
					versions.push_back(version);
					models.push_back(expected);
				} else {
					auto const slot = std::size_t(4) + static_cast<std::size_t>(random() % (versions.size() - 4));
					versions[slot] = version;
					models[slot] = expected;
				}
			};
			auto const base = static_cast<std::size_t>(random() % versions.size());
			Seq values = versions[base];
			auto model = models[base];
			auto const count = model.size();
			auto const gap = position(random, count);
			auto const [left, right] = interval(random, count);
			auto const source = count == 0 ? 0 : position(random, count - 1);
			bool const uses_alias = count != 0 && random() % 2 == 0;
			bool const consumes = random() % 2 == 0;
			T const payload = uses_alias ? model[source] : value<T>(random());
			auto operation = static_cast<unsigned>(random() % 25);
			if (count > 72) operation = 21;
			INFO("operation=" << operation << " version=" << base << " size=" << count << " gap=" << gap << " range=" << left << ',' << right << " consuming=" << consumes);
			auto edit = [&](auto &&body) {
				// Successful consuming edits permit only destruction or assignment of the source.
				if (consumes)
					values = std::invoke(body, std::move(values));
				else {
					auto edited = std::invoke(body, std::as_const(values));
					check<Seq, Algebra>(values, model);
					values = std::move(edited);
				}
			};
			switch (operation) {
			case 0:
				edit([&](auto &&active) { return std::forward<decltype(active)>(active).insert(gap, uses_alias ? active.at(source) : payload); });
				model.insert(model.begin() + static_cast<std::ptrdiff_t>(gap), payload);
				break;
			case 1:
				if (count != 0) {
					edit([&](auto &&active) { return std::forward<decltype(active)>(active).erase(source); });
					model.erase(model.begin() + static_cast<std::ptrdiff_t>(source));
				}
				break;
			case 2:
				edit([&](auto &&active) { return std::forward<decltype(active)>(active).erase(left, right); });
				model.erase(model.begin() + static_cast<std::ptrdiff_t>(left), model.begin() + static_cast<std::ptrdiff_t>(right));
				break;
			case 3:
				if (count != 0) {
					edit([&](auto &&active) { return std::forward<decltype(active)>(active).set(source, uses_alias ? active.at(count - 1 - source) : payload); });
					model[source] = uses_alias ? model[count - 1 - source] : payload;
				}
				break;
			case 4:
				edit([&](auto &&active) { return std::forward<decltype(active)>(active).push_back(uses_alias ? active.at(source) : payload); });
				model.push_back(payload);
				break;
			case 5:
				edit([&](auto &&active) { return std::forward<decltype(active)>(active).push_front(uses_alias ? active.at(source) : payload); });
				model.insert(model.begin(), payload);
				break;
			case 6:
			case 7:
			case 8:
				if (operation == 6 || count != 0) {
					auto const boundary = operation == 6 ? gap : operation == 7 ? std::size_t(1)
																				: count - 1;
					auto parts = [&] {
						if (operation == 6) return consumes ? std::move(values).split(gap) : values.split(gap);
						if (operation == 7) return consumes ? std::move(values).split_first() : values.split_first();
						return consumes ? std::move(values).split_last() : values.split_last();
					}();
					std::vector<T> prefix(model.begin(), model.begin() + static_cast<std::ptrdiff_t>(boundary));
					std::vector<T> suffix(model.begin() + static_cast<std::ptrdiff_t>(boundary), model.end());
					check<Seq, Algebra>(parts.first, prefix);
					check<Seq, Algebra>(parts.second, suffix);
					if (!consumes) check<Seq, Algebra>(values, model);
					keep(parts.first, prefix);
					keep(parts.second, suffix);
					values = consumes ? std::move(parts.second).concat(parts.first) : parts.second.concat(parts.first);
					check<Seq, Algebra>(parts.first, prefix);
					if (!consumes) check<Seq, Algebra>(parts.second, suffix);
					std::ranges::rotate(model, model.begin() + static_cast<std::ptrdiff_t>(boundary));
				}
				break;
			case 9: {
				auto const other = static_cast<std::size_t>(random() % versions.size());
				if (count + models[other].size() <= 72) {
					edit([&](auto &&active) { return std::forward<decltype(active)>(active).concat(versions[other]); });
					model.insert(model.end(), models[other].begin(), models[other].end());
				}
				break;
			}
			case 10:
				if (count <= 32) {
					auto const old = model;
					edit([](auto &&active) { return std::forward<decltype(active)>(active).concat(active); });
					model.insert(model.end(), old.begin(), old.end());
				}
				break;
			case 11: {
				// Both operands overlap the original tree, and sometimes overlap each other.
				if (right + count - left <= 72) {
					auto prefix_parts = values.split(right);
					auto suffix_parts = values.split(left);
					check<Seq, Algebra>(values, model);
					check<Seq, Algebra>(prefix_parts.first, std::vector<T>(model.begin(), model.begin() + static_cast<std::ptrdiff_t>(right)));
					check<Seq, Algebra>(prefix_parts.second, std::vector<T>(model.begin() + static_cast<std::ptrdiff_t>(right), model.end()));
					check<Seq, Algebra>(suffix_parts.first, std::vector<T>(model.begin(), model.begin() + static_cast<std::ptrdiff_t>(left)));
					check<Seq, Algebra>(suffix_parts.second, std::vector<T>(model.begin() + static_cast<std::ptrdiff_t>(left), model.end()));
					auto &prefix = prefix_parts.first;
					auto &suffix = suffix_parts.second;
					values = consumes ? std::move(prefix).concat(suffix) : prefix.concat(suffix);
					if (!consumes) check<Seq, Algebra>(prefix, std::vector<T>(model.begin(), model.begin() + static_cast<std::ptrdiff_t>(right)));
					check<Seq, Algebra>(suffix, std::vector<T>(model.begin() + static_cast<std::ptrdiff_t>(left), model.end()));
					auto old = model;
					model.assign(old.begin(), old.begin() + static_cast<std::ptrdiff_t>(right));
					model.insert(model.end(), old.begin() + static_cast<std::ptrdiff_t>(left), old.end());
				}
				break;
			}
			case 12:
				if constexpr (Algebra::has_tags) {
					auto tag = Algebra::tag(random);
					if constexpr (std::same_as<typename Algebra::tag_type, T>) {
						if (uses_alias) tag = model[source];
						edit([&](auto &&active) { return std::forward<decltype(active)>(active).apply(left, right, uses_alias ? active.at(source) : tag); });
					} else
						edit([&](auto &&active) { return std::forward<decltype(active)>(active).apply(left, right, tag); });
					for (auto index = left; index < right; ++index) model[index] = typename Algebra::mapping{}(tag, model[index]);
				}
				break;
			case 13: {
				auto compact = values.compacted();
				check<Seq, Algebra>(compact, model);
				REQUIRE(compact.arena_size() == model.size() + 1);
				if (!model.empty()) {
					auto changed = compact.set(0, payload);
					auto expected = model;
					expected[0] = payload;
					check<Seq, Algebra>(changed, expected);
					check<Seq, Algebra>(compact, model);
				}
				break;
			}
			case 14: {
				auto const nodes = values.arena_size();
				values.reserve(static_cast<std::size_t>(random() % 5));
				REQUIRE(values.arena_size() == nodes);
				break;
			}
			case 15: {
				Seq copy(values);
				auto const &self = copy;
				copy = self;
				auto independent = make<Seq, Algebra>({payload});
				independent = copy;
				check<Seq, Algebra>(independent, model);
				values = independent;
				break;
			}
			case 16: {
				Seq moved(std::move(values));
				check_source<Seq, Algebra>(values);
				auto reused = values.push_back(payload);
				check_source<Seq, Algebra>(values);
				check<Seq, Algebra>(reused, {payload});
				values = std::move(moved);
				check_source<Seq, Algebra>(moved);
				break;
			}
			case 17: {
				Seq moved = values.erase(0, count);
				check<Seq, Algebra>(moved, {});
				check<Seq, Algebra>(values, model);
				moved = std::move(values);
				check_source<Seq, Algebra>(values);
				values = std::move(moved);
				check_source<Seq, Algebra>(moved);
				break;
			}
			case 18: {
				auto &self = values;
				values = std::move(self);
				model.clear();
				check_source<Seq, Algebra>(values);
				edit([&](auto &&active) { return std::forward<decltype(active)>(active).push_front(payload); });
				model.push_back(payload);
				break;
			}
			case 19: {
				auto other = make<Seq, Algebra>({payload});
				std::swap(values, other);
				check<Seq, Algebra>(values, {payload});
				check<Seq, Algebra>(other, model);
				std::swap(values, other);
				break;
			}
			case 20: {
				auto const previous = static_cast<std::size_t>(random() % versions.size());
				values = versions[previous];
				model = models[previous];
				break;
			}
			case 21:
				edit([&](auto &&active) { return std::forward<decltype(active)>(active).erase(0, count); });
				model.clear();
				break;
			case 22:
				visit<Seq, Algebra>(values, model);
				break;
			case 23: {
				auto refs = std::views::iota(std::size_t(0), count) | std::views::transform([&](std::size_t index) { return values.at(index); });
				auto rebuilt = construct<Seq, Algebra>(refs);
				check<Seq, Algebra>(rebuilt, model);
				break;
			}
			default:
				query<Seq, Algebra>(values, model, random);
				break;
			}
			check<Seq, Algebra>(values, model);
			query<Seq, Algebra>(values, model, random);
			keep(values, model);
			for (std::size_t slot = 0; slot < versions.size(); ++slot) {
				if (!models[slot].empty()) {
					auto const index = position(random, models[slot].size() - 1);
					REQUIRE(versions[slot].at(index) == models[slot][index]);
				}
			}
			if (step % 7 == 0) {
				for (auto index = model.size(); index != 0; --index) REQUIRE(values.at(index - 1) == model[index - 1]);
			}
		});
		for (std::size_t slot = 0; slot < versions.size(); ++slot) check<Seq, Algebra>(versions[slot], models[slot]);
	}

	/** @brief Exercise count constructors only when inherited constrained constructors are usable. */
	template<typename Seq, typename Algebra>
	std::optional<Seq> count_construct([[maybe_unused]] std::size_t count) {
		using T = typename Seq::value_type;
		if constexpr (Algebra::has_tags) {
			if constexpr (std::is_constructible_v<Seq, std::size_t, T, typename Algebra::tag_type, typename Algebra::operation, typename Algebra::mapping, typename Algebra::composition>)
				return Seq(count, Algebra::identity(), Algebra::tag_identity(), typename Algebra::operation{}, typename Algebra::mapping{}, typename Algebra::composition{});
			else
				return std::nullopt;
		} else if constexpr (Algebra::has_fold) {
			if constexpr (std::is_constructible_v<Seq, std::size_t, T, typename Algebra::operation>)
				return Seq(count, Algebra::identity(), typename Algebra::operation{});
			else
				return std::nullopt;
		} else {
			if constexpr (std::is_constructible_v<Seq, std::size_t, T>)
				return Seq(count, value<T>(37));
			else
				return std::nullopt;
		}
	}

	template<typename Seq, typename Algebra>
	void construction() {
		using T = typename Seq::value_type;
		for (auto const count : {std::size_t(0), std::size_t(11)}) {
			auto filled = count_construct<Seq, Algebra>(count);
			if (filled) {
				T const fill = [] {
					if constexpr (Algebra::has_fold)
						return Algebra::identity();
					else
						return value<T>(37);
				}();
				check<Seq, Algebra>(*filled, std::vector<T>(count, fill));
			}
		}
		if constexpr (!Algebra::has_fold && std::is_default_constructible_v<Seq>) {
			Seq empty;
			check<Seq, Algebra>(empty, {});
		}
	}

	template<typename Seq, typename Algebra>
	void prepare_pending([[maybe_unused]] Seq &values, std::vector<typename Seq::value_type> &model) {
		using T = typename Seq::value_type;
		if (model.size() < 4) return;
		if constexpr (Algebra::has_tags) {
			auto apply = [&](std::size_t left, std::size_t right, unsigned number) {
				auto const tag = [&] {
					if constexpr (std::same_as<typename Algebra::tag_type, T>)
						return value<T>(number);
					else
						return typename Algebra::tag_type{0, static_cast<long long>(number) - 85};
				}();
				if constexpr (requires { values.arena_size(); })
					values = values.apply(left, right, tag);
				else
					values.apply(left, right, tag);
				for (auto index = left; index < right; ++index) model[index] = typename Algebra::mapping{}(tag, model[index]);
			};
			apply(0, model.size(), 77);
			apply(0, model.size() - 1, 88);
			if constexpr (requires { values.reverse(std::size_t(0), model.size()); }) {
				values.reverse(0, model.size());
				std::ranges::reverse(model);
			}
			apply(1, model.size() - 1, 99);
		} else if constexpr (requires { values.reverse(std::size_t(0), model.size()); }) {
			values.reverse(0, model.size());
			std::ranges::reverse(model);
		}
	}

	/** @brief Allocation failures follow the documented strong or restricted guarantee per tier. */
	template<typename Seq, typename Algebra>
	void mutable_allocations() {
		using T = typename Seq::value_type;

		struct state {
			Seq values;
			Seq source;
			Seq bystander;
			std::vector<T> input;
			std::optional<Seq> output;
			std::optional<T> result;
			std::size_t boundary = 0;
			std::function<bool(T const &)> accepts;
		};

		std::array<std::ptrdiff_t, 25> failures_seen{};
		for (auto const count : {std::size_t(0), std::size_t(7), std::size_t(31)}) {
			std::vector<T> old;
			for (std::size_t index = 0; index < count; ++index) old.push_back(value<T>(index));
			std::vector<T> input;
			for (std::uint64_t index = 0; index < 6; ++index) input.push_back(value<T>(index + 50));
			auto const seed = old;
			if (count == 31) {
				auto reference = make<Seq, Algebra>(seed);
				prepare_pending<Seq, Algebra>(reference, old);
			}
			T const payload = value<T>(777);
			for (unsigned operation = 0; operation < 25; ++operation) {
				INFO("mutable allocation operation=" << operation << " initial size=" << count);
				auto const failures = fuzz::allocation_sweep([&] {
					auto values = make<Seq, Algebra>(seed);
					if (count == 31) {
						auto expected = seed;
						prepare_pending<Seq, Algebra>(values, expected);
					}
					Seq bystander(values);
					auto source = operation == 9 && count != 7 ? make<Seq, Algebra>() : values.sibling();
					for (auto const &element : input) source.push_back(element);
					std::function<bool(T const &)> accepts;
					if constexpr (Algebra::has_fold) {
						std::mt19937_64 search_random(0x41544c);
						accepts = search_predicate<Algebra>(old, count / 3, search_random);
					}
					return std::make_unique<state>(state{std::move(values), std::move(source), std::move(bystander), input, std::nullopt, std::nullopt, 0, std::move(accepts)}); }, [&](auto &current) {
					auto &values = current->values;
					auto const middle = count / 2;
					switch (operation) {
					case 0: values.insert(middle, payload); break;
					case 1: values.emplace(middle, count == 0 ? payload : values.at(count - 1)); break;
					case 2: values.push_back(count == 0 ? payload : values.at(0)); break;
					case 3: values.push_front(payload); break;
					case 4: values.emplace_back(payload); break;
					case 5: values.emplace_front(count == 0 ? payload : values.at(count - 1)); break;
					case 6: values.insert(middle, count == 0 ? payload : values.at(0)); break;
					case 7: current->output.emplace(values.split(middle)); break;
					case 8: values.concat(std::move(current->source)); break;
					case 9: values = current->source; break;
					case 10: current->output.emplace(construct<Seq, Algebra>(current->input)); break;
					case 11: current->output.emplace(construct<Seq, Algebra>(std::move(current->input))); break;
					case 12: {
						test::input_only single_pass(current->input);
						auto sized = std::ranges::subrange(single_pass.begin(), single_pass.end(), current->input.size());
						current->output.emplace(construct<Seq, Algebra>(sized));
						break;
					}
					case 13: current->output.emplace(values); break;
					case 14: current->output = count_construct<Seq, Algebra>(6); break;
					case 15: if (count != 0) values.set(middle, values.at(0)); break;
					case 16: if constexpr (requires { values.reverse(std::size_t(0), count); }) { if (count > 2) values.reverse(1, count - 1); } break;
					case 17:
						if constexpr (Algebra::has_tags) {
							if constexpr (std::same_as<typename Algebra::tag_type, T>) values.apply(0, count, count == 0 ? payload : values.at(0));
							else values.apply(0, count, typename Algebra::tag_type{0, 3});
						}
						break;
					case 24: values.erase(count > 2 ? 1 : 0, count > 2 ? count - 1 : count); break;
					case 19: if (count != 0) values.erase(middle); break;
					case 20: if (count != 0) values.pop_back(); break;
					case 21: if (count != 0) values.pop_front(); break;
					case 22:
						if constexpr (Algebra::has_fold) {
							current->result.emplace(values.fold(count > 2 ? 1 : 0, count > 2 ? count - 1 : count));
						}
						break;
					case 23:
						if constexpr (Algebra::has_fold) {
							current->boundary = values.max_right(count / 3, current->accepts);
						}
						break;
					default: {
						auto refs = std::views::iota(std::size_t(0), count) | std::views::transform([&](std::size_t index) -> decltype(auto) { return values.at(index); });
						current->output.emplace(construct<Seq, Algebra>(refs));
					}
					} }, [&](auto &current, bool has_failed) {
					check<Seq, Algebra>(current->bystander, old);
					if (operation != 8) check<Seq, Algebra>(current->source, input);
					if (operation != 11) REQUIRE(current->input == input);
					if (!has_failed) {
						auto expected = old;
						if (operation <= 6) {
							auto const insertion = operation == 2 || operation == 4 ? count : operation == 3 || operation == 5 ? 0 : count / 2;
							T const inserted = count != 0 && (operation == 1 || operation == 5) ? old.back() : count != 0 && (operation == 2 || operation == 6) ? old.front() : payload;
							expected.insert(expected.begin() + static_cast<std::ptrdiff_t>(insertion), inserted);
						} else if (operation == 7) {
							expected.resize(count / 2);
							REQUIRE(current->output.has_value());
							check<Seq, Algebra>(*current->output, std::vector<T>(old.begin() + static_cast<std::ptrdiff_t>(count / 2), old.end()));
						} else if (operation == 8) {
							expected.insert(expected.end(), input.begin(), input.end());
							check_source<Seq, Algebra>(current->source);
						} else if (operation == 9) expected = input;
						else if (operation == 15 && count != 0) expected[count / 2] = old[0];
						else if (operation == 16) {
							if constexpr (requires { current->values.reverse(std::size_t(0), count); }) { if (count > 2) std::ranges::reverse(expected.begin() + 1, expected.end() - 1); }
						} else if (operation == 17) {
							if constexpr (Algebra::has_tags) {
								auto const tag = [&] {
									if constexpr (std::same_as<typename Algebra::tag_type, T>) return count == 0 ? payload : old[0];
									else return typename Algebra::tag_type{0, 3};
								}();
								for (auto &element : expected) element = typename Algebra::mapping{}(tag, element);
							}
						}
						if (operation == 24) expected.erase(expected.begin() + (count > 2 ? 1 : 0), expected.end() - (count > 2 ? 1 : 0));
						if (count != 0) {
							if (operation == 19) expected.erase(expected.begin() + static_cast<std::ptrdiff_t>(count / 2));
							if (operation == 20) expected.pop_back();
							if (operation == 21) expected.erase(expected.begin());
						}
						if constexpr (Algebra::has_fold) {
							if (operation == 22) {
								REQUIRE(current->result.has_value());
								REQUIRE(*current->result == model_fold<Algebra>(old, count > 2 ? 1 : 0, count > 2 ? count - 1 : count));
							}
							if (operation == 23) {
								auto boundary = count / 3;
								while (boundary < count && current->accepts(model_fold<Algebra>(old, count / 3, boundary + 1))) ++boundary;
								REQUIRE(current->boundary == boundary);
							}
						}
						check<Seq, Algebra>(current->values, expected);
						if (operation >= 10 && operation <= 13) {
							REQUIRE(current->output.has_value());
							check<Seq, Algebra>(*current->output, operation == 13 ? old : input);
						}
						if (operation == 14 && count_construct<Seq, Algebra>(0).has_value()) {
							REQUIRE(current->output.has_value());
							T const fill = [] { if constexpr (Algebra::has_fold) return Algebra::identity(); else return value<T>(37); }();
							check<Seq, Algebra>(*current->output, std::vector<T>(6, fill));
						}
						if (operation == 18) {
							REQUIRE(current->output.has_value());
							check<Seq, Algebra>(*current->output, old);
						}
					} else {
						// Allocating aggregates permit only clear/assignment after failed surgery.
						if constexpr (!(Algebra::has_fold && std::same_as<T, std::string>)) check<Seq, Algebra>(current->values, old);
						else if (operation >= 9 && operation <= 14) check<Seq, Algebra>(current->values, old);
						else if constexpr (requires(Seq const &source) { source.at(std::size_t(0)); }) {
							if (operation == 22 || operation == 23) check<Seq, Algebra>(current->values, old);
						}
						if (operation == 8) {
							if constexpr (requires(Seq const &source) { source.at(std::size_t(0)); }) check_source<Seq, Algebra>(current->source);
							else if constexpr (!(Algebra::has_fold && std::same_as<T, std::string>)) check<Seq, Algebra>(current->source, input);
							// With allocating splay algebra both participants permit only cleanup.
						}
						REQUIRE_FALSE(current->output.has_value());
					}
					current->values.clear();
					current->source.clear();
					check<Seq, Algebra>(current->values, {});
					check<Seq, Algebra>(current->source, {});
					current->values.push_back(payload);
					current->source.push_front(payload);
					check<Seq, Algebra>(current->values, {payload});
					check<Seq, Algebra>(current->source, {payload});
					check<Seq, Algebra>(current->bystander, old); });
				failures_seen[operation] += failures;
			}
		}
		for (unsigned operation = 0; operation < failures_seen.size(); ++operation) {
			INFO("operation requiring allocation=" << operation);
			bool expects_allocation = operation >= 9 && operation <= 14;
			if (operation == 14) expects_allocation = count_construct<Seq, Algebra>(0).has_value();
			if constexpr (std::same_as<T, std::string>) expects_allocation = expects_allocation || operation <= 6 || operation == 15 || operation == 18;
			if constexpr (Algebra::has_fold && std::same_as<T, std::string>) expects_allocation = true;
			if constexpr (!Algebra::has_tags) {
				if (operation == 17) expects_allocation = false;
			}
			if constexpr (!requires(Seq &values) { values.reverse(std::size_t(0), std::size_t(0)); }) {
				if (operation == 16) expects_allocation = false;
			}
			if (expects_allocation) REQUIRE(failures_seen[operation] > 0);
		}
	}

	/** @brief Const and consuming edits preserve all published versions on every failed allocation. */
	template<typename Seq, typename Algebra>
	void persistent_allocations() {
		using T = typename Seq::value_type;

		struct state {
			Seq values;
			Seq backup;
			Seq source;
			std::vector<T> input;
			std::optional<Seq> output;
			std::optional<std::pair<Seq, Seq>> parts;
		};

		std::vector<T> old, input;
		for (std::uint64_t index = 0; index < 7; ++index) old.push_back(value<T>(index));
		for (std::uint64_t index = 0; index < 5; ++index) input.push_back(value<T>(index + 50));
		auto const seed = old;
		{
			auto reference = make<Seq, Algebra>(seed);
			prepare_pending<Seq, Algebra>(reference, old);
		}
		T const payload = value<T>(777);
		for (bool consumes : {false, true}) {
			for (unsigned operation = 0; operation < 20; ++operation) {
				INFO("persistent allocation operation=" << operation << " consuming=" << consumes);
				auto const failures = fuzz::allocation_sweep([&] {
					auto values = make<Seq, Algebra>(seed);
					auto expected = seed;
					prepare_pending<Seq, Algebra>(values, expected);
					Seq backup(values);
					auto empty = values.erase(0, old.size());
					auto source = operation == 15 ? make<Seq, Algebra>(input) : empty;
					if (operation != 15) {
						for (auto const &element : input) source = std::move(source).push_back(element);
					}
					return std::make_unique<state>(state{std::move(values), std::move(backup), std::move(source), input, std::nullopt, std::nullopt}); }, [&](auto &current) {
					auto edit = [&](auto &&body) {
						if (consumes) current->output.emplace(std::invoke(body, std::move(current->values)));
						else current->output.emplace(std::invoke(body, std::as_const(current->values)));
					};
					auto &values = current->values;
					switch (operation) {
					case 0: edit([&](auto &&active) { return std::forward<decltype(active)>(active).insert(3, payload); }); break;
					case 1: edit([](auto &&active) { return std::forward<decltype(active)>(active).insert(3, active.at(0)); }); break;
					case 2: edit([&](auto &&active) { return std::forward<decltype(active)>(active).push_back(payload); }); break;
					case 3: edit([](auto &&active) { return std::forward<decltype(active)>(active).push_front(active.at(6)); }); break;
					case 4: edit([](auto &&active) { return std::forward<decltype(active)>(active).set(3, active.at(0)); }); break;
					case 5: edit([](auto &&active) { return std::forward<decltype(active)>(active).erase(3); }); break;
					case 6: edit([](auto &&active) { return std::forward<decltype(active)>(active).erase(1, 6); }); break;
					case 7: current->parts.emplace(consumes ? std::move(values).split(3) : values.split(3)); break;
					case 8: current->parts.emplace(consumes ? std::move(values).split_first() : values.split_first()); break;
					case 9: current->parts.emplace(consumes ? std::move(values).split_last() : values.split_last()); break;
					case 10: edit([&](auto &&active) { return std::forward<decltype(active)>(active).concat(current->source); }); break;
					case 11: edit([](auto &&active) { return std::forward<decltype(active)>(active).concat(active); }); break;
					case 12:
						if constexpr (Algebra::has_tags) {
							if constexpr (std::same_as<typename Algebra::tag_type, T>) edit([](auto &&active) { return std::forward<decltype(active)>(active).apply(1, 6, active.at(0)); });
							else edit([](auto &&active) { return std::forward<decltype(active)>(active).apply(1, 6, typename Algebra::tag_type{0, 3}); });
						}
						break;
					case 13: current->output.emplace(values.compacted()); break;
					case 14: values.reserve(10); break;
					case 15: values = current->source; break;
					case 16: current->output.emplace(construct<Seq, Algebra>(current->input)); break;
					case 17: current->output.emplace(construct<Seq, Algebra>(std::move(current->input))); break;
					case 18: {
						test::input_only single_pass(current->input);
						auto sized = std::ranges::subrange(single_pass.begin(), single_pass.end(), current->input.size());
						current->output.emplace(construct<Seq, Algebra>(sized));
						break;
					}
					default: current->output.emplace(values);
					} }, [&](auto &current, bool has_failed) {
					check<Seq, Algebra>(current->backup, old);
					check<Seq, Algebra>(current->source, input);
					if (operation != 17) REQUIRE(current->input == input);
					if (has_failed) {
						check<Seq, Algebra>(current->values, old);
						REQUIRE_FALSE(current->output.has_value());
						REQUIRE_FALSE(current->parts.has_value());
					} else {
						auto expected = old;
						switch (operation) {
						case 0: expected.insert(expected.begin() + 3, payload); break;
						case 1: expected.insert(expected.begin() + 3, old[0]); break;
						case 2: expected.push_back(payload); break;
						case 3: expected.insert(expected.begin(), old[6]); break;
						case 4: expected[3] = old[0]; break;
						case 5: expected.erase(expected.begin() + 3); break;
						case 6: expected.erase(expected.begin() + 1, expected.begin() + 6); break;
						case 10: expected.insert(expected.end(), input.begin(), input.end()); break;
						case 11: expected.insert(expected.end(), old.begin(), old.end()); break;
						case 12:
							if constexpr (Algebra::has_tags) {
								auto const tag = [&] { if constexpr (std::same_as<typename Algebra::tag_type, T>) return old[0]; else return typename Algebra::tag_type{0, 3}; }();
								for (std::size_t index = 1; index < 6; ++index) expected[index] = typename Algebra::mapping{}(tag, expected[index]);
							}
							break;
						default: if (operation >= 16 && operation <= 18) expected = input; break;
						}
						bool produces_output = operation <= 6 || (operation >= 10 && operation <= 13) || operation >= 16;
						if constexpr (!Algebra::has_tags) { if (operation == 12) produces_output = false; }
						if (produces_output) {
							REQUIRE(current->output.has_value());
							check<Seq, Algebra>(*current->output, expected);
						}
						if (operation >= 7 && operation <= 9) {
							REQUIRE(current->parts.has_value());
							auto const boundary = operation == 7 ? std::size_t(3) : operation == 8 ? std::size_t(1) : old.size() - 1;
							check<Seq, Algebra>(current->parts->first, std::vector<T>(old.begin(), old.begin() + static_cast<std::ptrdiff_t>(boundary)));
							check<Seq, Algebra>(current->parts->second, std::vector<T>(old.begin() + static_cast<std::ptrdiff_t>(boundary), old.end()));
						}
						bool observes_source = !consumes || operation >= 13;
						if constexpr (!Algebra::has_tags) observes_source = observes_source || operation == 12;
						if (observes_source) check<Seq, Algebra>(current->values, operation == 15 ? input : old);
					}
					// Assignment is allowed even after a successful consuming operation.
					current->values = current->backup;
					current->values = current->values.push_back(payload);
					auto expected = old;
					expected.push_back(payload);
					check<Seq, Algebra>(current->values, expected);
					check<Seq, Algebra>(current->backup, old); });
				bool expects_allocation = operation <= 13 || operation == 14 || (operation >= 16 && operation <= 18);
				// Operation 12 can be allocation-free depending on the standard library's layouts.
				if (operation == 12) expects_allocation = false;
				if (expects_allocation) REQUIRE(failures > 0);
			}
		}
	}

#if !defined(_MSC_VER)
	// Explicit instantiation in each test exposes storage only for capacity-based fixtures.
	template<typename Tag, auto Member>
	struct pool_access {
		friend auto pool_of(Tag, typename Tag::sequence_type const &values) { return values.*Member; }
	};
#endif

	template<typename Seq, typename PoolOf>
	void full_pool_allocations(PoolOf get_pool) {
		using Algebra = plain<int>;

		struct state {
			Seq values;
			Seq bystander;
			Seq padding;
			std::optional<Seq> output;
			std::size_t capacity;
		};

		std::vector<int> const model{0, 1, 2, 3, 4, 5, 6, 7, 8};
		for (unsigned operation = 0; operation < 9; ++operation) {
			INFO("full pool operation=" << operation);
			[[maybe_unused]] bool saw_partial_growth = false;
			auto const failures = fuzz::allocation_sweep([&] {
				auto values = make<Seq, Algebra>(model);
				Seq bystander(values);
				auto padding = values.sibling();
				auto pool = get_pool(values);
				auto const capacity = [&] {
					if constexpr (requires { pool->nodes; }) return pool->nodes.capacity();
					else if constexpr (requires { pool->store.nodes; }) return pool->store.nodes.capacity();
					else return pool->store.links.capacity();
				}();
				auto slots = [&] {
					if constexpr (requires { pool->nodes; }) return pool->nodes.size();
					else return pool->slot_count();
				};
				while (slots() < capacity) padding.push_back(99);
				REQUIRE(slots() == capacity);
				if constexpr (requires { pool->store.payloads; }) REQUIRE(pool->store.payloads.size() == pool->store.payloads.capacity());
				return std::make_unique<state>(state{std::move(values), std::move(bystander), std::move(padding), std::nullopt, capacity}); }, [&](auto &current) {
				auto &values = current->values;
				switch (operation) {
				case 0: values.insert(4, values.at(2)); break;
				case 1: values.emplace(4, values.at(2)); break;
				case 2: values.push_back(values.at(2)); break;
				case 3: values.push_front(values.at(2)); break;
				case 4: values.emplace_back(values.at(2)); break;
				case 5: values.emplace_front(values.at(2)); break;
				case 6: current->output.emplace(values); break;
				case 7: current->bystander = values; break;
				default: values.insert(0, values.at(8)); break;
				} }, [&](auto &current, bool has_failed) {
				[[maybe_unused]] auto pool = get_pool(current->values);
				if constexpr (requires { pool->store.payloads; }) {
					if (has_failed && pool->store.links.capacity() > current->capacity && pool->store.payloads.capacity() == current->capacity) saw_partial_growth = true;
				}
				auto expected = model;
				if (!has_failed && (operation < 6 || operation == 8)) {
					auto const gap = operation < 2 ? std::size_t(4) : operation == 2 || operation == 4 ? model.size() : std::size_t(0);
					expected.insert(expected.begin() + static_cast<std::ptrdiff_t>(gap), operation == 8 ? 8 : 2);
				}
				check<Seq, Algebra>(current->values, expected);
				check<Seq, Algebra>(current->bystander, model);
				REQUIRE(snapshot(current->padding) == std::vector<int>(current->padding.size(), 99));
				if (!has_failed && operation == 6) {
					REQUIRE(current->output.has_value());
					check<Seq, Algebra>(*current->output, model);
				} else REQUIRE_FALSE(current->output.has_value()); });
			REQUIRE(failures > 0);
			if constexpr (requires { get_pool(std::declval<Seq const &>())->store.payloads; }) REQUIRE(saw_partial_growth);
		}
	}

	template<typename Algebra>
	struct observing_operation {
		std::function<void()> *observe = nullptr;

		auto operator()(typename Algebra::value_type const &left, typename Algebra::value_type const &right) const {
			if (observe != nullptr && *observe) std::invoke(*observe);
			return typename Algebra::operation{}(left, right);
		}
	};

	template<typename Algebra>
	struct observing_mapping {
		std::function<void()> *observe = nullptr;

		auto operator()(typename Algebra::tag_type const &tag, typename Algebra::value_type const &input) const {
			if (observe != nullptr && *observe) std::invoke(*observe);
			return typename Algebra::mapping{}(tag, input);
		}
	};

	/** @brief Algebra and visitor callbacks may observe stable, non-restructuring reads. */
	template<typename Seq, typename Algebra>
	void algebra_callbacks() {
		using T = typename Seq::value_type;
		std::function<void()> operation_observer, mapping_observer;
		std::vector<T> model;
		for (std::uint64_t index = 0; index < 9; ++index) model.push_back(value<T>(index));
		auto values = [&] {
			if constexpr (Algebra::has_tags)
				return Seq(model, Algebra::identity(), Algebra::tag_identity(), observing_operation<Algebra>{&operation_observer}, observing_mapping<Algebra>{&mapping_observer}, typename Algebra::composition{});
			else
				return Seq(model, Algebra::identity(), observing_operation<Algebra>{&operation_observer});
		}();
		if constexpr (Algebra::has_tags) {
			std::mt19937_64 random(0x41544c);
			auto const tag = Algebra::tag(random);
			if constexpr (requires { values.arena_size(); })
				values = values.apply(1, 8, tag);
			else
				values.apply(1, 8, tag);
			for (std::size_t index = 1; index < 8; ++index) model[index] = typename Algebra::mapping{}(tag, model[index]);
		}
		if constexpr (requires { values.reverse(std::size_t(0), model.size()); }) {
			values.reverse(0, model.size());
			std::ranges::reverse(model);
		}
		[[maybe_unused]] auto const total = model_fold<Algebra>(model, 0, model.size());
		auto const before = snapshot(values);
		unsigned operation_calls = 0, mapping_calls = 0;
		auto observe = [&] {
			REQUIRE(values.size() == model.size());
			REQUIRE_FALSE(values.empty());
			if constexpr (!std::same_as<T, std::string>) REQUIRE(std::as_const(values).fold() == total);
			if constexpr (!Algebra::has_tags && requires(Seq const &source) { source.at(std::size_t(0)); }) REQUIRE(std::as_const(values).at(4) == model[4]);
		};
		operation_observer = [&] { ++operation_calls; observe(); };
		mapping_observer = [&] { ++mapping_calls; observe(); };
		if constexpr (requires(Seq const &source) { source.fold(std::size_t(0), std::size_t(0)); }) {
			REQUIRE(std::as_const(values).fold(1, 8) == model_fold<Algebra>(model, 1, 8));
		}
		visit<Seq, Algebra>(values, model);
		operation_observer = {};
		mapping_observer = {};
		if constexpr (requires(Seq const &source) { source.fold(std::size_t(0), std::size_t(0)); })
			REQUIRE(operation_calls > 0u);
		else
			REQUIRE(operation_calls == 0u);
		if constexpr (Algebra::has_tags)
			REQUIRE(mapping_calls > 0u);
		else
			REQUIRE(mapping_calls == 0u);
		REQUIRE(snapshot(values) == before);
		REQUIRE_THROWS_AS(values.for_each([](T const &) { throw std::runtime_error("visitor"); }), std::runtime_error);
		check<Seq, Algebra>(values, model);
		operation_observer = [] { throw std::runtime_error("operation"); };
		mapping_observer = [] { throw std::runtime_error("mapping"); };
		if constexpr (requires(Seq const &source) { source.fold(std::size_t(0), std::size_t(0)); }) {
			REQUIRE_THROWS_AS(std::as_const(values).fold(1, 8), std::runtime_error);
		} else {
			// A splay's non-restructuring tagged traversal invokes Mapping, but never Op.
			REQUIRE_THROWS_AS(values.for_each([](T const &) {}), std::runtime_error);
		}
		operation_observer = {};
		mapping_observer = {};
		check<Seq, Algebra>(values, model);
	}
}
