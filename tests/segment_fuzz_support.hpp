#pragma once

#include <atl/ds/dual_segment_tree.hpp>
#include <atl/ds/dynamic_lazy_segment_tree.hpp>
#include <atl/ds/dynamic_segment_tree.hpp>
#include <atl/ds/lazy_segment_tree.hpp>
#include <atl/ds/segment_tree.hpp>
#include <atl/ds/segment_tree_beats.hpp>
#include <algorithm>
#include <bit>
#include <catch2/catch.hpp>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
#include "fuzz_support.hpp"

namespace atl_test::segment_fuzz {
	inline std::size_t position(std::mt19937_64 &random, std::size_t last) {
		switch (random() % 6) {
		case 5:
			return last == 0 ? 0 : last - 1;
		case 0:
			return 0;
		case 1:
			return last;
		case 2:
			return last / 2;
		default:
			return last == (std::numeric_limits<std::size_t>::max)() ? static_cast<std::size_t>(random()) : static_cast<std::size_t>(random() % (static_cast<std::uint64_t>(last) + 1));
		}
	}

	inline auto interval(std::mt19937_64 &random, std::size_t count) {
		auto left = position(random, count), right = position(random, count);
		if (left > right) std::swap(left, right);
		return std::pair(left, right);
	}

	struct statistics {
		long long sum = 0;
		std::size_t width = 0;
		long long least = (std::numeric_limits<long long>::max)();
		long long greatest = (std::numeric_limits<long long>::lowest)();
		bool operator==(statistics const &) const = default;
	};

	inline statistics scalar(long long x, std::size_t width = 1) {
		return width == 0 ? statistics{} : statistics{x * static_cast<long long>(width), width, x, x};
	}

	struct statistics_op {
		statistics operator()(statistics const &a, statistics const &b) const {
			return {a.sum + b.sum, a.width + b.width, (std::min)(a.least, b.least), (std::max)(a.greatest, b.greatest)};
		}
	};

	struct affine {
		long long factor = 1, offset = 0;
		bool operator==(affine const &) const = default;
	};

	struct affine_map {
		statistics operator()(affine f, statistics const &x) const {
			if (x.width == 0) return x;
			auto low = f.factor * x.least + f.offset, high = f.factor * x.greatest + f.offset;
			if (low > high) std::swap(low, high);
			return {f.factor * x.sum + f.offset * static_cast<long long>(x.width), x.width, low, high};
		}
	};

	struct affine_compose {
		affine operator()(affine f, affine g) const { return {f.factor * g.factor, f.factor * g.offset + f.offset}; }
	};

	struct affine_statistics {
		using value_type = statistics;
		using tag_type = affine;
		using operation = statistics_op;
		using mapping = affine_map;
		using composition = affine_compose;

		static statistics identity() { return {}; }

		static affine tag_identity() { return {}; }

		static statistics value(std::uint64_t x) { return scalar(static_cast<long long>(x % 41) - 20); }

		static affine tag(std::mt19937_64 &random) { return {static_cast<long long>(random() % 3) - 1, static_cast<long long>(random() % 13) - 6}; }

		static statistics fill(std::size_t width) { return scalar(0, width); }
	};

	struct add_map {
		statistics operator()(long long f, statistics const &x) const { return affine_map{}({1, f}, x); }
	};

	struct add_statistics : affine_statistics {
		using tag_type = long long;
		using mapping = add_map;
		using composition = std::plus<long long>;

		static long long tag_identity() { return 0; }

		static statistics value(std::uint64_t x) { return scalar(static_cast<long long>(x % 31)); }

		static long long tag(std::mt19937_64 &random) { return static_cast<long long>(random() % 7); }
	};

	struct assign_string {
		std::string operator()(std::string const &f, std::string const &x) const {
			if (f.empty()) return x;
			std::string result;
			result.reserve(x.size());
			for (std::size_t i = 0; i < x.size() / 48; ++i) result.append(f, 0, 48);
			return result;
		}
	};

	struct compose_string {
		std::string operator()(std::string const &f, std::string const &g) const { return f.empty() ? g : f; }
	};

	struct strings {
		using value_type = std::string;
		using tag_type = std::string;
		using operation = std::plus<std::string>;
		using mapping = assign_string;
		using composition = compose_string;

		static std::string identity() { return {}; }

		static std::string tag_identity() { return {}; }

		static std::string value(std::uint64_t x) {
			auto result = std::to_string(x % 10000);
			result.resize(48, static_cast<char>('a' + x % 26));
			return result;
		}

		static std::string tag(std::mt19937_64 &random) { return value(random()); }

		static std::string fill(std::size_t width) {
			std::string result;
			for (std::size_t i = 0; i < width; ++i) result += value(0);
			return result;
		}
	};

	struct minimum_op {
		long long operator()(long long a, long long b) const { return (std::min)(a, b); }
	};

	struct assign_int {
		long long operator()(long long f, long long x) const { return f == (std::numeric_limits<long long>::max)() ? x : f; }
	};

	struct assigned_minimum {
		using value_type = long long;
		using tag_type = long long;
		using operation = minimum_op;
		using mapping = assign_int;
		using composition = assign_int;

		static long long identity() { return (std::numeric_limits<long long>::max)(); }

		static long long tag_identity() { return identity(); }

		static long long value(std::uint64_t x) { return static_cast<long long>(x % 61) - 30; }

		static long long tag(std::mt19937_64 &random) { return value(random()); }

		static long long fill(std::size_t width) { return width == 0 ? identity() : 0; }
	};

	template<typename A>
	struct uniform_fill {
		auto operator()(std::size_t width) const { return A::fill(width); }
	};

	// Explicit profiles keep API selection independent of compiler requires-expression behavior.
	enum class family { dense,
						dual,
						commutative_dual,
						lazy,
						dynamic,
						dynamic_lazy,
						beats };

	template<family Kind>
	struct profile {
		static constexpr bool has_fold = Kind != family::dual && Kind != family::commutative_dual;
		static constexpr bool has_tags = Kind != family::dense && Kind != family::dynamic;
		static constexpr bool has_update = !has_tags;
		static constexpr bool has_segments = Kind == family::dense;
		static constexpr bool is_dynamic = Kind == family::dynamic || Kind == family::dynamic_lazy;
		static constexpr bool has_min_left = has_fold && Kind != family::dynamic_lazy;
		static constexpr bool is_dual = !has_fold;
	};

	template<family Kind, typename A>
	struct tree_type;

	template<typename A>
	struct tree_type<family::dense, A> {
		using type = atl::segment_tree<typename A::value_type, typename A::operation>;
	};

	template<typename A>
	struct tree_type<family::dual, A> {
		using type = atl::dual_segment_tree<typename A::value_type, typename A::tag_type, typename A::mapping, typename A::composition>;
	};

	template<typename A>
	struct tree_type<family::commutative_dual, A> {
		using type = atl::dual_segment_tree<typename A::value_type, typename A::tag_type, typename A::mapping, typename A::composition, atl::commutative_tags_t>;
	};

	template<typename A>
	struct tree_type<family::lazy, A> {
		using type = atl::lazy_segment_tree<typename A::value_type, typename A::tag_type, typename A::operation, typename A::mapping, typename A::composition>;
	};

	template<typename A>
	struct tree_type<family::dynamic, A> {
		using type = atl::dynamic_segment_tree<typename A::value_type, typename A::operation>;
	};

	template<typename A>
	struct tree_type<family::dynamic_lazy, A> {
		using type = atl::dynamic_lazy_segment_tree<typename A::value_type, typename A::tag_type, typename A::operation, typename A::mapping, typename A::composition, uniform_fill<A>>;
	};

	template<typename A>
	struct fallible_mapping {
		bool operator()(typename A::tag_type const &f, typename A::value_type &x) const {
			x = typename A::mapping{}(f, x);
			return true;
		}
	};

	template<typename A>
	struct tree_type<family::beats, A> {
		using type = atl::segment_tree_beats<typename A::value_type, typename A::tag_type, typename A::operation, fallible_mapping<A>, typename A::composition>;
	};

	template<family Kind, typename A>
	using tree = typename tree_type<Kind, A>::type;

	template<family Kind, typename A, typename R>
	tree<Kind, A> construct(R &&input) {
		using S = tree<Kind, A>;
		if constexpr (profile<Kind>::is_dynamic) {
			S result = [&] {
				if constexpr (Kind == family::dynamic)
					return S(std::ranges::size(input), A::identity(), typename A::operation{});
				else
					return S(std::ranges::size(input), A::identity(), A::tag_identity(), typename A::operation{}, typename A::mapping{}, typename A::composition{}, uniform_fill<A>{});
			}();
			std::size_t i = 0;
			for (auto const &x : input) result.set(i++, x);
			return result;
		} else if constexpr (profile<Kind>::is_dual) {
			if constexpr (Kind == family::commutative_dual)
				return S(atl::commutative_tags, std::forward<R>(input), A::tag_identity(), typename A::mapping{}, typename A::composition{});
			else
				return S(std::forward<R>(input), A::tag_identity(), typename A::mapping{}, typename A::composition{});
		} else if constexpr (Kind == family::dense)
			return S(std::forward<R>(input), A::identity(), typename A::operation{});
		else if constexpr (Kind == family::beats)
			return S(std::forward<R>(input), A::identity(), A::tag_identity(), typename A::operation{}, fallible_mapping<A>{}, typename A::composition{});
		else
			return S(std::forward<R>(input), A::identity(), A::tag_identity(), typename A::operation{}, typename A::mapping{}, typename A::composition{});
	}

	template<family Kind, typename A>
	tree<Kind, A> make(std::vector<typename A::value_type> const &input) { return construct<Kind, A>(input); }

	template<typename A>
	auto fold(std::vector<typename A::value_type> const &model, std::size_t left, std::size_t right) {
		auto result = A::identity();
		for (auto i = left; i < right; ++i) result = typename A::operation{}(result, model[i]);
		return result;
	}

	template<family Kind, typename A>
	void check(tree<Kind, A> &values, std::vector<typename A::value_type> const &model) {
		REQUIRE(values.size() == model.size());
		REQUIRE(values.empty() == model.empty());
		if constexpr (profile<Kind>::has_fold) REQUIRE(values.fold() == fold<A>(model, 0, model.size()));
		auto inspect = [&](auto &source) {
			for (std::size_t i = 0; i < model.size(); ++i) REQUIRE(source.at(i) == model[i]);
		};
		if constexpr (Kind == family::lazy || Kind == family::beats) {
			// Validate all leaves without draining the original tree's pending tags.
			auto copy = values;
			inspect(copy);
		} else
			inspect(values);
		if constexpr (profile<Kind>::is_dual) REQUIRE(std::as_const(values).values() == model);
	}

	template<family Kind, typename A>
	void source_check(tree<Kind, A> &values) {
		// Allocating configuration can be moved out; only empty reads independent of it are required.
		fuzz::moved_from(values, []([[maybe_unused]] auto const &source) {
			if constexpr (profile<Kind>::is_dual && !std::same_as<typename A::value_type, std::string>) REQUIRE(source.values().empty());
		});
		if constexpr (!std::same_as<typename A::value_type, std::string> && profile<Kind>::has_fold) {
			REQUIRE(values.fold() == A::identity());
			REQUIRE(values.fold(0, 0) == A::identity());
			REQUIRE(values.max_right(0, [](auto const &) { return true; }) == 0u);
			if constexpr (profile<Kind>::has_min_left) REQUIRE(values.min_left(0, [](auto const &) { return true; }) == 0u);
		}
	}

	template<typename A>
	auto predicate([[maybe_unused]] std::vector<typename A::value_type> const &model, [[maybe_unused]] std::size_t anchor, [[maybe_unused]] bool from_right, std::mt19937_64 &random) {
		using T = typename A::value_type;
		if constexpr (std::same_as<T, std::string>) {
			auto const other = position(random, from_right ? anchor : model.size() - anchor);
			auto target = from_right ? fold<A>(model, other, anchor) : fold<A>(model, anchor, anchor + other);
			if (random() % 2 != 0) {
				// A mismatch in a candidate element tests content as well as fold length.
				if (from_right && other != 0) target = strings::value(random()) + target;
				if (!from_right && anchor + other < model.size()) target += strings::value(random());
			}
			return [target = std::move(target), from_right](T const &x) { return from_right ? target.ends_with(x) : target.starts_with(x); };
		} else if constexpr (std::same_as<T, statistics>) {
			auto const threshold = static_cast<long long>(random() % 71) - 35;
			auto const mode = static_cast<unsigned>(random() % (std::same_as<A, add_statistics> ? 3 : 2));
			return [threshold, mode](T const &x) { return mode == 0 ? x.least >= threshold : mode == 1 ? x.greatest <= threshold
																									   : x.sum <= threshold + 35; };
		} else {
			auto const threshold = static_cast<long long>(random() % 71) - 35;
			return [threshold](T x) { return x >= threshold; };
		}
	}

	template<family Kind, typename A>
	void query(tree<Kind, A> &values, std::vector<typename A::value_type> const &model, std::mt19937_64 &random) {
		auto const [left, right] = interval(random, model.size());
		if (!model.empty()) {
			auto const index = position(random, model.size() - 1);
			REQUIRE(values.at(index) == model[index]);
		}
		if constexpr (profile<Kind>::has_fold) {
			REQUIRE(values.fold(left, right) == fold<A>(model, left, right));
			auto pred = predicate<A>(model, left, false, random);
			auto end = left;
			while (end < model.size() && pred(fold<A>(model, left, end + 1))) ++end;
			auto const total = fold<A>(model, 0, model.size());
			auto observe = [&] { REQUIRE(std::as_const(values).fold() == total); return values.size(); };
			auto callback = fuzz::reentrant_callback(observe, std::ref(pred));
			REQUIRE(values.max_right(left, std::ref(callback)) == end);
			if constexpr (profile<Kind>::has_min_left) {
				auto reverse_pred = predicate<A>(model, right, true, random);
				auto begin = right;
				while (begin != 0 && reverse_pred(fold<A>(model, begin - 1, right))) --begin;
				auto reverse_callback = fuzz::reentrant_callback(observe, std::ref(reverse_pred));
				REQUIRE(values.min_left(right, std::ref(reverse_callback)) == begin);
			}
		}
		if constexpr (profile<Kind>::has_segments) {
			std::vector<typename A::value_type> expected_segments, actual_segments;
			for (auto cursor = left; cursor < right;) {
				auto width = std::bit_floor(right - cursor);
				while (cursor % width != 0) width /= 2;
				expected_segments.push_back(fold<A>(model, cursor, cursor + width));
				cursor += width;
			}
			auto aggregate = A::identity();
			auto callback = fuzz::reentrant_callback([&] { return values.fold(); }, [&](auto const &x) {
				REQUIRE(values.fold() == fold<A>(model, 0, model.size()));
				if (!model.empty()) REQUIRE(values.at(0) == model[0]);
				actual_segments.push_back(x);
				aggregate = typename A::operation{}(aggregate, x); });
			values.for_each_segment(left, right, std::ref(callback));
			REQUIRE(actual_segments == expected_segments);
			REQUIRE(aggregate == fold<A>(model, left, right));
		}
	}

	template<family Kind, typename A>
	tree<Kind, A> count_construct(std::size_t count) {
		using S = tree<Kind, A>;
		if constexpr (Kind == family::dense || Kind == family::dynamic)
			return S(count, A::identity(), typename A::operation{});
		else if constexpr (Kind == family::dual)
			return S(count, A::identity(), A::tag_identity(), typename A::mapping{}, typename A::composition{});
		else if constexpr (Kind == family::commutative_dual)
			return S(atl::commutative_tags, count, A::identity(), A::tag_identity(), typename A::mapping{}, typename A::composition{});
		else if constexpr (Kind == family::dynamic_lazy)
			return S(count, A::identity(), A::tag_identity(), typename A::operation{}, typename A::mapping{}, typename A::composition{}, uniform_fill<A>{});
		else if constexpr (Kind == family::beats)
			return S(count, A::identity(), A::tag_identity(), typename A::operation{}, fallible_mapping<A>{}, typename A::composition{});
		else
			return S(count, A::identity(), A::tag_identity(), typename A::operation{}, typename A::mapping{}, typename A::composition{});
	}

	template<family Kind, typename A>
	void construction() {
		using T = typename A::value_type;
		tree<Kind, A> placeholder;
		REQUIRE(placeholder.empty());
		placeholder = make<Kind, A>({});
		check<Kind, A>(placeholder, {});
		for (std::size_t count : {0u, 1u, 2u, 7u, 16u, 31u}) {
			auto counted = count_construct<Kind, A>(count);
			std::vector<T> defaults(count, A::identity());
			if constexpr (Kind == family::dynamic_lazy) std::ranges::fill(defaults, A::fill(1));
			check<Kind, A>(counted, defaults);
			std::vector<T> input;
			for (std::size_t i = 0; i < count; ++i) input.push_back(A::value(i));
			auto values = make<Kind, A>(input);
			check<Kind, A>(values, input);
			auto borrowed = construct<Kind, A>(std::span<T>(input));
			check<Kind, A>(borrowed, input);
			auto copied_input = input;
			auto owned = construct<Kind, A>(std::move(copied_input));
			check<Kind, A>(owned, input);
			check<Kind, A>(values, input);
		}
	}

	template<family Kind, typename A>
	void run() {
		using S = tree<Kind, A>;
		using T = typename A::value_type;
		construction<Kind, A>();
		std::vector<T> model;
		for (std::uint64_t i = 0; i < 17; ++i) model.push_back(A::value(i));
		auto values = make<Kind, A>(model);
		fuzz::sequence([&](std::mt19937_64 &random, std::uint64_t step) {
			auto const n = model.size();
			auto const [left, right] = interval(random, n);
			auto const index = n == 0 ? 0 : position(random, n - 1);
			auto const source = n == 0 ? 0 : position(random, n - 1);
			auto const operation = random() % 13;
			INFO("operation=" << operation << " size=" << n << " index=" << index << " source=" << source << " range=" << left << ',' << right);
			switch (operation) {
			case 0:
				if (n != 0) {
					auto x = A::value(random());
					values.set(index, x);
					model[index] = x;
				}
				break;
			case 1:
				if (n != 0) {
					auto x = model[source];
					values.set(index, values.at(source));
					model[index] = x;
				}
				break;
			case 2:
				if constexpr (profile<Kind>::has_update) {
					if (n != 0) {
						auto x = A::value(random());
						unsigned calls = 0;
						values.update(index, [&](T const &old) { ++calls; REQUIRE(old == model[index]); return x; });
						REQUIRE(calls == 1u);
						model[index] = x;
					}
				}
				break;
			case 3:
			case 4:
			case 5:
				if constexpr (profile<Kind>::has_tags) {
					auto tag = A::tag(random);
					auto const point = operation == 3 && n != 0;
					auto const lo = point ? index : left, hi = point ? index + 1 : right;
					auto apply = [&](auto const &f) { if (point) values.apply(index, f); else values.apply(left, right, f); };
					if constexpr (std::same_as<typename A::value_type, typename A::tag_type>) {
						if (n != 0 && random() % 2 == 0) {
							tag = model[source];
							apply(values.at(source));
						} else if constexpr (profile<Kind>::has_fold) {
							if (random() % 2 == 0) {
								tag = fold<A>(model, 0, n);
								apply(values.fold());
							} else
								apply(tag);
						} else
							apply(tag);
					} else
						apply(tag);
					for (auto i = lo; i < hi; ++i) model[i] = typename A::mapping{}(tag, model[i]);
				}
				break;
			case 6: {
				S copy(values);
				check<Kind, A>(copy, model);
				if (n != 0) {
					auto copy_model = model;
					copy_model[index] = A::value(random());
					copy.set(index, copy_model[index]);
					check<Kind, A>(copy, copy_model);
					check<Kind, A>(values, model);
				}
				break;
			}
			case 7: {
				auto copy = make<Kind, A>({});
				copy = values;
				check<Kind, A>(copy, model);
				values = copy;
				break;
			}
			case 8: {
				S moved(std::move(values));
				source_check<Kind, A>(values);
				values = std::move(moved);
				source_check<Kind, A>(moved);
				moved = make<Kind, A>(model);
				check<Kind, A>(moved, model);
				break;
			}
			case 9: {
				auto *self = &values;
				values = *self;
				check<Kind, A>(values, model);
				values = std::move(*self);
				source_check<Kind, A>(values);
				values = make<Kind, A>(model);
				break;
			}
			case 10: {
				auto other_model = model;
				std::ranges::reverse(other_model);
				other_model.resize(position(random, 23), A::value(73));
				auto other = make<Kind, A>(other_model);
				using std::swap;
				swap(values, other);
				check<Kind, A>(other, model);
				model = std::move(other_model);
				break;
			}
			case 11:
				if constexpr (profile<Kind>::is_dynamic) {
					auto const before = values.node_count();
					values.reserve(2);
					REQUIRE(values.node_count() == before);
					if constexpr (Kind == family::dynamic_lazy) values.reserve_nodes(before + 11);
				}
				break;
			default:
				query<Kind, A>(values, model, random);
				break;
			}
			check<Kind, A>(values, model);
			query<Kind, A>(values, model, random);
			if (step % 43 == 0) {
				model.clear();
				auto const count = position(random, 31);
				for (std::size_t i = 0; i < count; ++i) model.push_back(A::value(random()));
				values = make<Kind, A>(model);
				check<Kind, A>(values, model);
			}
		});
	}

	template<family Kind, typename A>
	void allocations() {
		using S = tree<Kind, A>;
		std::vector<typename A::value_type> model;
		for (std::uint64_t i = 0; i < 9; ++i) model.push_back(A::value(i));
		auto const construction_failures = fuzz::allocation_sweep([] { return std::optional<S>{}; }, [&](auto &state) { state.emplace(make<Kind, A>(model)); }, [&](auto &state, bool failed) {
			if (failed) REQUIRE_FALSE(state.has_value()); else check<Kind, A>(*state, model); });
		REQUIRE(construction_failures > 0);
		auto original = model;
		for (auto &x : original) x = A::value(91);
		if constexpr (profile<Kind>::is_dynamic) original.resize(3);
		auto const copy_failures = fuzz::allocation_sweep([&] { return std::pair(make<Kind, A>(model), make<Kind, A>(original)); }, [](auto &state) { state.second = state.first; }, [&](auto &state, bool failed) {
			check<Kind, A>(state.first, model);
			if (failed) {
				if constexpr (profile<Kind>::is_dynamic) check<Kind, A>(state.second, original);
				state.second = make<Kind, A>(original);
			}
			check<Kind, A>(state.second, failed ? original : model); });
		// Copying into existing equal-capacity storage need not allocate on every STL.
		static_cast<void>(copy_failures);
		auto const empty_copy_failures = fuzz::allocation_sweep([&] { return std::pair(make<Kind, A>(model), make<Kind, A>({})); }, [](auto &state) { state.second = state.first; }, [&](auto &state, bool failed) {
			check<Kind, A>(state.first, model);
			if (failed) {
				if constexpr (profile<Kind>::is_dynamic) check<Kind, A>(state.second, {});
				state.second = make<Kind, A>(original);
			}
			check<Kind, A>(state.second, failed ? original : model); });
		REQUIRE(empty_copy_failures > 0);
		auto values = make<Kind, A>(model);
		std::optional<S> moved;
		REQUIRE_FALSE(audit_allocations::fails_after(0, [&] { moved.emplace(std::move(values)); }));
		source_check<Kind, A>(values);
		check<Kind, A>(*moved, model);
		REQUIRE_FALSE(audit_allocations::fails_after(0, [&] { values = std::move(*moved); }));
		source_check<Kind, A>(*moved);
		check<Kind, A>(values, model);
		if constexpr (profile<Kind>::is_dynamic) {
			auto const growth_failures = fuzz::allocation_sweep([&] { return make<Kind, A>({}); }, [](auto &state) { state.reserve(100); }, [&](auto &state, bool failed) { static_cast<void>(failed); check<Kind, A>(state, {}); });
			REQUIRE(growth_failures > 0);
		}
	}
}

namespace atl_test::segment_fuzz {
	template<typename A>
	void sparse_run() {
		using T = typename A::value_type;
		using S = tree<family::dynamic, A>;
		auto const n = (std::numeric_limits<std::size_t>::max)();
		S values(n, A::identity(), typename A::operation{});
		std::map<std::size_t, T> model;
		auto model_fold = [&](std::size_t left, std::size_t right) {
			auto result = A::identity();
			for (auto it = model.lower_bound(left); it != model.end() && it->first < right; ++it) result = typename A::operation{}(result, it->second);
			return result;
		};
		fuzz::sequence([&](std::mt19937_64 &random, std::uint64_t step) {
			auto const index = position(random, n - 1);
			auto const [left, right] = interval(random, n);
			INFO("sparse index=" << index << " range=" << left << ',' << right);
			switch (random() % 5) {
			case 0: {
				auto x = A::value(random());
				values.set(index, x);
				model[index] = x;
				break;
			}
			case 1: {
				auto const found = model.find(index);
				auto const before = found == model.end() ? A::identity() : found->second;
				auto const x = A::value(random());
				unsigned calls = 0;
				values.update(index, [&](T const &old) { ++calls; REQUIRE(old == before); return x; });
				REQUIRE(calls == 1u);
				model[index] = x;
				break;
			}
			case 2:
				values.set(index, values.fold());
				model[index] = model_fold(0, n);
				break;
			case 3:
				values.reserve(1);
				break;
			default: {
				auto copy = values;
				values = std::move(copy);
				source_check<family::dynamic, A>(copy);
				break;
			}
			}
			REQUIRE(values.size() == n);
			REQUIRE(values.fold() == model_fold(0, n));
			for (auto const &[i, x] : model) REQUIRE(values.at(i) == x);
			auto const before = values.node_count();
			REQUIRE(values.fold(left, right) == model_fold(left, right));
			auto const found = model.find(index);
			REQUIRE(values.at(index) == (found == model.end() ? A::identity() : found->second));
			if constexpr (std::same_as<T, std::string>) {
				auto const target = model_fold(left, right);
				auto pred = [&](T const &x) { return target.starts_with(x); };
				auto aggregate = A::identity();
				auto expected = n;
				for (auto it = model.lower_bound(left); it != model.end(); ++it) {
					aggregate = typename A::operation{}(aggregate, it->second);
					if (!pred(aggregate)) {
						expected = it->first;
						break;
					}
				}
				REQUIRE(values.max_right(left, pred) == expected);
				auto reverse_pred = [&](T const &x) { return target.ends_with(x); };
				aggregate = A::identity();
				expected = 0;
				auto it = model.lower_bound(right);
				while (it != model.begin()) {
					--it;
					aggregate = typename A::operation{}(it->second, aggregate);
					if (!reverse_pred(aggregate)) {
						expected = it->first + 1;
						break;
					}
				}
				REQUIRE(values.min_left(right, reverse_pred) == expected);
			} else {
				auto const threshold = static_cast<long long>(random() % 61) - 30;
				auto pred = [threshold](T x) { return x >= threshold; };
				auto expected = n;
				for (auto it = model.lower_bound(left); it != model.end(); ++it)
					if (!pred(it->second)) {
						expected = it->first;
						break;
					}
				REQUIRE(values.max_right(left, pred) == expected);
				expected = 0;
				auto it = model.lower_bound(right);
				while (it != model.begin()) {
					--it;
					if (!pred(it->second)) {
						expected = it->first + 1;
						break;
					}
				}
				REQUIRE(values.min_left(right, pred) == expected);
			}
			REQUIRE(values.node_count() == before);
			// Bound aggregate size even when set(fold()) duplicates all stored strings.
			if (step % 17 == 0) {
				model.clear();
				values = S(n, A::identity(), typename A::operation{});
			}
		});
	}

	inline void sparse_lazy_run() {
		using A = affine_statistics;
		using S = tree<family::dynamic_lazy, A>;
		auto const n = static_cast<std::size_t>((std::min)(std::uint64_t(1) << 40, static_cast<std::uint64_t>((std::numeric_limits<std::size_t>::max)() / 4)));
		S values(n, statistics{}, affine{}, statistics_op{}, affine_map{}, affine_compose{}, uniform_fill<A>{});
		long long background = 0;
		std::map<std::size_t, long long> model;
		auto model_at = [&](std::size_t i) { auto const it = model.find(i); return it == model.end() ? background : it->second; };
		auto model_fold = [&](std::size_t left, std::size_t right) {
			auto result = statistics{};
			auto cursor = left;
			for (auto it = model.lower_bound(left); it != model.end() && it->first < right; ++it) {
				result = statistics_op{}(result, scalar(background, it->first - cursor));
				result = statistics_op{}(result, scalar(it->second));
				cursor = it->first + 1;
			}
			return statistics_op{}(result, scalar(background, right - cursor));
		};
		fuzz::sequence([&](std::mt19937_64 &random, std::uint64_t step) {
			auto const index = position(random, n - 1);
			auto const tag = A::tag(random);
			auto const [left, right] = interval(random, n);
			auto const operation = random() % 8;
			INFO("sparse lazy operation=" << operation << " index=" << index << " range=" << left << ',' << right);
			if (operation == 0) {
				values.apply(0, n, tag);
				background = tag.factor * background + tag.offset;
				for (auto &[i, x] : model) {
					static_cast<void>(i);
					x = tag.factor * x + tag.offset;
				}
			} else if (operation == 1) {
				auto const end = index + (std::min)(std::size_t(5), n - index);
				values.apply(index, end, tag);
				for (auto i = index; i < end; ++i) model[i] = tag.factor * model_at(i) + tag.offset;
			} else if (operation == 2) {
				auto const x = A::value(random());
				values.set(index, x);
				model[index] = x.sum;
			} else if (operation == 3) {
				values.apply(index, tag);
				model[index] = tag.factor * model_at(index) + tag.offset;
			} else if (operation == 4) {
				values.set(index, values.fold(index, index + 1));
				model[index] = model_at(index);
			} else if (operation == 5) {
				values.reserve(1);
				values.reserve_nodes(values.node_count() + 1);
			} else if (operation == 6) {
				auto copy = values;
				values = std::move(copy);
				source_check<family::dynamic_lazy, A>(copy);
			}
			REQUIRE(values.fold() == model_fold(0, n));
			for (auto const &[i, x] : model) REQUIRE(values.at(i) == scalar(x));
			auto const before = values.node_count();
			REQUIRE(values.at(index) == scalar(model_at(index)));
			REQUIRE(values.fold(left, right) == model_fold(left, right));
			auto const threshold = static_cast<long long>(random() % 61) - 30;
			auto pred = [threshold](statistics const &x) { return x.greatest <= threshold; };
			auto expected = n, cursor = left;
			for (auto it = model.lower_bound(left); it != model.end(); ++it) {
				if (cursor < it->first && background > threshold) {
					expected = cursor;
					break;
				}
				if (it->second > threshold) {
					expected = it->first;
					break;
				}
				cursor = it->first + 1;
			}
			if (expected == n && cursor < n && background > threshold) expected = cursor;
			REQUIRE(values.max_right(left, pred) == expected);
			REQUIRE(values.node_count() == before);
			if (step % 41 == 0) {
				model.clear();
				background = 0;
				values = S(n, statistics{}, affine{}, statistics_op{}, affine_map{}, affine_compose{}, uniform_fill<A>{});
			}
		});
	}

	template<family Kind>
	void dynamic_growth_allocations() {
		using A = affine_statistics;
		using S = tree<Kind, A>;
		auto make_empty = [] {
			if constexpr (Kind == family::dynamic)
				return S(std::size_t(1000003), A::identity(), statistics_op{});
			else
				return S(std::size_t(1000003), A::identity(), affine{}, statistics_op{}, affine_map{}, affine_compose{}, uniform_fill<A>{});
		};
		auto const failures = fuzz::allocation_sweep(make_empty, [](S &state) {
			for (std::size_t i = 0; i < 17; ++i) {
				if constexpr (Kind == family::dynamic) state.set(i * 50021, scalar(static_cast<long long>(i)));
				else state.apply(i * 50021, i * 50021 + 7, affine{0, static_cast<long long>(i)});
			} }, [&](S &state, bool failed) {
			// Dynamic mutations explicitly have no rollback guarantee: destruction/assignment is supported.
			if (failed) state = make_empty();
			for (std::size_t i = 0; i < 17; ++i) {
				if constexpr (Kind == family::dynamic) REQUIRE(state.at(i * 50021) == (failed ? statistics{} : scalar(static_cast<long long>(i))));
				else REQUIRE(state.at(i * 50021) == scalar(failed ? 0 : static_cast<long long>(i)));
			} });
		// A fresh pool cannot accommodate all these distinct paths without allocation.
		REQUIRE(failures > 0);
	}
}

namespace atl_test::segment_fuzz {
	/** @brief Keep tags pending while an aliased argument's source is overwritten or storage grows. */
	template<family Kind, typename A>
	void pending_aliases() {
		using T = typename A::value_type;
		std::vector<T> model;
		for (std::uint64_t i = 0; i < 17; ++i) model.push_back(A::value(i));
		auto values = make<Kind, A>(model);
		std::mt19937_64 random(fuzz::setting("ATL_FUZZ_SEED", 0x41544c));
		auto pending = [&] {
			auto const tag = A::tag(random);
			values.apply(0, model.size(), tag);
			for (auto &x : model) x = typename A::mapping{}(tag, x);
			// Reading just the root leaves all descendant tags pending.
			if constexpr (profile<Kind>::has_fold) REQUIRE(values.fold() == fold<A>(model, 0, model.size()));
		};
		for (bool point : {false, true}) {
			pending();
			if constexpr (profile<Kind>::has_fold) {
				auto const expected = fold<A>(model, 0, model.size());
				if (point)
					values.apply(8, values.fold());
				else
					values.apply(1, 16, values.fold());
				for (std::size_t i = point ? 8u : 1u; i < (point ? 9u : 16u); ++i) model[i] = typename A::mapping{}(expected, model[i]);
				check<Kind, A>(values, model);
			}
			pending();
			auto const expected = model[8];
			if (point)
				values.apply(8, values.at(8));
			else
				values.apply(1, 16, values.at(8));
			for (std::size_t i = point ? 8u : 1u; i < (point ? 9u : 16u); ++i) model[i] = typename A::mapping{}(expected, model[i]);
			check<Kind, A>(values, model);
			pending();
			auto const old = model[8];
			values.set(8, values.at(8));
			model[8] = old;
			check<Kind, A>(values, model);
		}
	}
}

namespace atl_test::segment_fuzz {
	template<typename A>
	struct observing_operation {
		std::function<void()> *observe = nullptr;

		auto operator()(typename A::value_type const &a, typename A::value_type const &b) const {
			if (observe != nullptr && *observe) std::invoke(*observe);
			return typename A::operation{}(a, b);
		}
	};

	template<typename A>
	struct observing_mapping {
		std::function<void()> *observe = nullptr;

		auto operator()(typename A::tag_type const &f, typename A::value_type const &x) const {
			if (observe != nullptr && *observe) std::invoke(*observe);
			return typename A::mapping{}(f, x);
		}
	};

	template<typename A>
	struct observing_fallible_mapping {
		std::function<void()> *observe = nullptr;

		bool operator()(typename A::tag_type const &f, typename A::value_type &x) const {
			if (observe != nullptr && *observe) std::invoke(*observe);
			x = typename A::mapping{}(f, x);
			return true;
		}
	};

	/** @brief During reads, callbacks observe const accessors only; lazy reads never re-enter settling paths. */
	template<family Kind>
	void callbacks() {
		using A = affine_statistics;
		std::function<void()> operation_observer, mapping_observer;
		std::vector<statistics> model;
		for (std::uint64_t i = 0; i < 17; ++i) model.push_back(A::value(i));
		auto values = [&] {
			if constexpr (Kind == family::dense)
				return atl::segment_tree(model, statistics{}, observing_operation<A>{&operation_observer});
			else if constexpr (Kind == family::dual)
				return atl::dual_segment_tree(model, affine{}, observing_mapping<A>{&mapping_observer}, affine_compose{});
			else if constexpr (Kind == family::lazy)
				return atl::lazy_segment_tree(model, statistics{}, affine{}, observing_operation<A>{&operation_observer}, observing_mapping<A>{&mapping_observer}, affine_compose{});
			else if constexpr (Kind == family::dynamic)
				return atl::dynamic_segment_tree(model.size(), statistics{}, observing_operation<A>{&operation_observer});
			else if constexpr (Kind == family::dynamic_lazy)
				return atl::dynamic_lazy_segment_tree(model.size(), statistics{}, affine{}, observing_operation<A>{&operation_observer}, observing_mapping<A>{&mapping_observer}, affine_compose{}, uniform_fill<A>{});
			else
				return atl::segment_tree_beats(model, statistics{}, affine{}, observing_operation<A>{&operation_observer}, observing_fallible_mapping<A>{&mapping_observer}, affine_compose{});
		}();
		if constexpr (profile<Kind>::is_dynamic)
			for (std::size_t i = 0; i < model.size(); ++i) values.set(i, model[i]);
		if constexpr (profile<Kind>::has_tags) {
			affine const tag{-1, 7};
			values.apply(0, model.size(), tag);
			for (auto &x : model) x = affine_map{}(tag, x);
		}
		auto const total = fold<A>(model, 0, model.size());
		unsigned operation_calls = 0, mapping_calls = 0;
		bool inside_observer = false;
		auto observe = [&] {
			if (inside_observer) return;
			inside_observer = true;
			REQUIRE(values.size() == model.size());
			REQUIRE_FALSE(values.empty());
			if constexpr (profile<Kind>::has_fold) REQUIRE(std::as_const(values).fold() == total);
			// These at() overloads are const and do not propagate tags or restructure storage.
			if constexpr (Kind == family::dense || Kind == family::dual || profile<Kind>::is_dynamic) REQUIRE(std::as_const(values).at(8) == model[8]);
			inside_observer = false;
		};
		operation_observer = [&] { ++operation_calls; observe(); };
		mapping_observer = [&] { ++mapping_calls; observe(); };
		if constexpr (profile<Kind>::has_fold)
			REQUIRE(values.fold(2, 15) == fold<A>(model, 2, 15));
		else
			REQUIRE(std::as_const(values).values() == model);
		operation_observer = {};
		mapping_observer = {};
		if constexpr (profile<Kind>::has_fold) REQUIRE(operation_calls > 0u);
		if constexpr (profile<Kind>::has_tags) REQUIRE(mapping_calls > 0u);
		for (std::size_t i = 0; i < model.size(); ++i) REQUIRE(values.at(i) == model[i]);
	}
}

namespace atl_test::segment_fuzz {
	struct xor_mapping {
		std::uint64_t operator()(std::uint64_t f, std::uint64_t x) const {
			return x ^ ((x >> 63) != 0 ? f & ((std::uint64_t(1) << 63) - 1) : 0);
		}
	};

	struct xor_words {
		using value_type = std::uint64_t;
		using tag_type = std::uint64_t;
		using operation = std::bit_xor<std::uint64_t>;
		using mapping = xor_mapping;
		using composition = std::bit_xor<std::uint64_t>;

		static value_type identity() { return 0; }

		static tag_type tag_identity() { return 0; }

		static value_type value(std::uint64_t x) { return (std::uint64_t(1) << 63) | (x % 8191 + 1); }

		static tag_type tag(std::mt19937_64 &random) { return random() & ((std::uint64_t(1) << 63) - 1); }

		static value_type fill(std::size_t width) { return std::uint64_t(width % 2) << 63; }
	};

	template<family Kind, typename A>
	void root_compositions() {
		for (std::size_t n : {2u, 4u, 8u, 16u, 32u}) {
			std::vector<typename A::value_type> model;
			for (std::size_t i = 0; i < n; ++i) model.push_back(A::value(i));
			auto values = make<Kind, A>(model);
			std::mt19937_64 random(123);
			for (unsigned step = 0; step < 24; ++step) {
				auto const tag = A::tag(random);
				values.apply(0, n, tag);
				for (auto &x : model) x = typename A::mapping{}(tag, x);
			}
			check<Kind, A>(values, model);
			if constexpr (!std::same_as<A, xor_words>) query<Kind, A>(values, model, random);
		}
		if constexpr (std::same_as<A, affine_statistics>) {
			auto values = make<Kind, A>(std::vector(8, scalar(4)));
			values.apply(0, 8, affine{1, 3});
			values.apply(0, 8, affine{-1, 0});
			for (std::size_t i = 0; i < 8; ++i) REQUIRE(values.at(i) == scalar(-7));
		}
	}

	template<family Kind>
	void pending_string_allocations() {
		using A = strings;
		using S = tree<Kind, A>;
		std::vector<std::string> const source_model(8, A::value(73)), original(3, A::value(91));
		auto make_source = [&] {
			auto result = make<Kind, A>(std::vector<std::string>(8, A::value(17)));
			result.apply(0, 8, source_model[0]);
			return result;
		};
		auto failures = fuzz::allocation_sweep([&] { return std::pair(make_source(), make<Kind, A>(original)); }, [](auto &state) { state.second = state.first; }, [&](auto &state, bool failed) {
			check<Kind, A>(state.first, source_model);
			if (failed) {
				if constexpr (profile<Kind>::is_dynamic) check<Kind, A>(state.second, original);
				state.second = make<Kind, A>(original);
			}
			check<Kind, A>(state.second, failed ? original : source_model); });
		REQUIRE(failures > 0);
		failures = fuzz::allocation_sweep([&] { return std::optional<S>(make_source()); }, [](auto &state) { state->apply(1, 7, A::value(55)); }, [&](auto &state, bool failed) {
			if (failed) state = make<Kind, A>(original);
			else {
				auto expected = source_model;
				for (std::size_t i = 1; i < 7; ++i) expected[i] = A::value(55);
				check<Kind, A>(*state, expected);
			} });
		REQUIRE(failures > 0);
		failures = fuzz::allocation_sweep([&] { return std::optional<S>(make_source()); }, [](auto &state) { static_cast<void>(state->at(3)); }, [&](auto &state, bool failed) {
			if (failed) state = make<Kind, A>(original);
			check<Kind, A>(*state, failed ? original : source_model); });
		REQUIRE(failures > 0);
	}
}

namespace atl_test::segment_fuzz {
	struct configured_sum {
		long long sum = 0;
		std::size_t width = 0;
		bool operator==(configured_sum const &) const = default;
	};

	struct configured_op {
		long long modulus;

		configured_sum operator()(configured_sum a, configured_sum b) const { return {(a.sum + b.sum) % modulus, a.width + b.width}; }
	};

	struct configured_map {
		long long modulus;

		configured_sum operator()(affine f, configured_sum x) const { return {(f.factor * x.sum + f.offset * static_cast<long long>(x.width)) % modulus, x.width}; }
	};

	struct configured_compose {
		long long modulus;

		affine operator()(affine f, affine g) const { return {f.factor * g.factor % modulus, (f.factor * g.offset + f.offset) % modulus}; }
	};

	struct configured_fallible_map {
		long long modulus;

		bool operator()(affine f, configured_sum &x) const {
			x = configured_map{modulus}(f, x);
			return true;
		}
	};

	struct configured_fill {
		long long modulus, base;

		configured_sum operator()(std::size_t width) const { return {base * static_cast<long long>(width) % modulus, width}; }
	};

	template<family Kind>
	void configurations() {
		auto make_configured = [](std::size_t n, long long modulus, long long base) {
			[[maybe_unused]] std::vector<configured_sum> input(n, configured_sum{base, 1});
			if constexpr (Kind == family::dense)
				return atl::segment_tree(input, configured_sum{}, configured_op{modulus});
			else if constexpr (Kind == family::dynamic) {
				atl::dynamic_segment_tree result(n, configured_sum{}, configured_op{modulus});
				for (std::size_t i = 0; i < n; ++i) result.set(i, input[i]);
				return result;
			} else if constexpr (Kind == family::dual)
				return atl::dual_segment_tree(input, affine{}, configured_map{modulus}, configured_compose{modulus});
			else if constexpr (Kind == family::lazy)
				return atl::lazy_segment_tree(input, configured_sum{}, affine{}, configured_op{modulus}, configured_map{modulus}, configured_compose{modulus});
			else if constexpr (Kind == family::beats)
				return atl::segment_tree_beats(input, configured_sum{}, affine{}, configured_op{modulus}, configured_fallible_map{modulus}, configured_compose{modulus});
			else
				return atl::dynamic_lazy_segment_tree(n, configured_sum{}, affine{}, configured_op{modulus}, configured_map{modulus}, configured_compose{modulus}, configured_fill{modulus, base});
		};
		auto verify = [](auto &values, std::size_t n, long long modulus, long long base) {
			REQUIRE(values.size() == n);
			std::vector<configured_sum> model(n, configured_sum{base, 1});
			if constexpr (profile<Kind>::has_tags) {
				values.apply(0, n, affine{2, 5});
				values.apply(0, n, affine{3, 4});
				values.apply(1, n - 1, affine{1, 2});
				for (std::size_t i = 0; i < n; ++i) {
					model[i] = configured_map{modulus}(affine{2, 5}, model[i]);
					model[i] = configured_map{modulus}(affine{3, 4}, model[i]);
					if (i > 0 && i < n - 1) model[i] = configured_map{modulus}(affine{1, 2}, model[i]);
				}
			} else {
				values.set(1, configured_sum{modulus - 1, 1});
				model[1] = {modulus - 1, 1};
			}
			for (std::size_t i = 0; i < n; ++i) REQUIRE(values.at(i) == model[i]);
			if constexpr (profile<Kind>::has_fold) {
				for (std::size_t l = 0; l <= n; ++l) {
					configured_sum total;
					for (std::size_t r = l; r <= n; ++r) {
						REQUIRE(values.fold(l, r) == total);
						if (r < n) total = configured_op{modulus}(total, model[r]);
					}
				}
			}
		};
		auto source = make_configured(8, 7, 2), destination = make_configured(5, 11, 4);
		auto copy = source;
		verify(copy, 8, 7, 2);
		destination = source;
		verify(destination, 8, 7, 2);
		destination = make_configured(5, 11, 4);
		using std::swap;
		swap(source, destination);
		verify(source, 5, 11, 4);
		verify(destination, 8, 7, 2);
		source = make_configured(8, 7, 2);
		auto moved(std::move(source));
		REQUIRE(source.empty());
		verify(moved, 8, 7, 2);
		source = make_configured(8, 7, 2);
		destination = make_configured(5, 11, 4);
		destination = std::move(source);
		REQUIRE(source.empty());
		verify(destination, 8, 7, 2);
	}
}

namespace atl_test::segment_fuzz {
	template<family Kind>
	void identity_slots() {
		using A = assigned_minimum;
		std::vector<long long> model(17, A::identity());
		auto values = make<Kind, A>(model);
		if constexpr (profile<Kind>::has_tags) {
			values.apply(0, model.size(), 7);
			std::ranges::fill(model, 7);
			values.apply(8, -3);
			model[8] = -3;
		} else {
			unsigned calls = 0;
			values.update(8, [&](long long x) { ++calls; REQUIRE(x == A::identity()); return -3LL; });
			REQUIRE(calls == 1u);
			model[8] = -3;
		}
		check<Kind, A>(values, model);
	}

	template<family Kind>
	void sum_searches() {
		using A = add_statistics;
		std::vector<statistics> model;
		for (long long x = 1; x <= 17; ++x) model.push_back(scalar(x));
		auto values = make<Kind, A>(model);
		if constexpr (profile<Kind>::has_tags) {
			values.apply(0, 17, 3);
			values.apply(0, 17, 2);
			for (auto &x : model) x = add_map{}(5, x);
		}
		for (std::size_t anchor = 0; anchor <= 17; ++anchor) {
			for (long long threshold : {0, 1, 7, 23, 60, 200, 400}) {
				auto pred = [threshold](statistics const &x) { return x.sum <= threshold; };
				auto end = anchor;
				long long sum = 0;
				while (end < 17 && sum + model[end].sum <= threshold) sum += model[end++].sum;
				auto fresh = values;
				REQUIRE(fresh.max_right(anchor, pred) == end);
				if constexpr (profile<Kind>::has_min_left) {
					auto begin = anchor;
					sum = 0;
					while (begin != 0 && sum + model[begin - 1].sum <= threshold) sum += model[--begin].sum;
					fresh = values;
					REQUIRE(fresh.min_left(anchor, pred) == begin);
				}
			}
		}
	}
}

namespace atl_test::segment_fuzz {
	struct copy_only_statistics_op {
		copy_only_statistics_op() = default;
		copy_only_statistics_op(copy_only_statistics_op const &) = default;
		copy_only_statistics_op(copy_only_statistics_op &&) = delete;
		copy_only_statistics_op &operator=(copy_only_statistics_op const &) = default;
		copy_only_statistics_op &operator=(copy_only_statistics_op &&) = delete;

		statistics operator()(statistics const &a, statistics const &b) const { return statistics_op{}(a, b); }
	};

	template<family Kind>
	void copy_only_configuration() {
		copy_only_statistics_op op;
		auto make_configured = [&](std::size_t n) {
			if constexpr (Kind == family::dynamic)
				return atl::dynamic_segment_tree(n, statistics{}, op);
			else
				return atl::dynamic_lazy_segment_tree(n, statistics{}, affine{}, op, affine_map{}, affine_compose{}, uniform_fill<affine_statistics>{});
		};
		auto source = make_configured(8), destination = make_configured(3);
		source.set(5, scalar(9));
		destination.set(1, scalar(7));
		destination = source;
		REQUIRE(destination.size() == 8u);
		REQUIRE(destination.at(5) == scalar(9));
		REQUIRE(destination.fold().sum == 9);
	}
}
