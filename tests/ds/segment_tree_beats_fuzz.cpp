#include "../segment_fuzz_support.hpp"

using namespace atl_test::segment_fuzz;

TEST_CASE("segment_tree_beats: replayable public API differential fuzz", "[segment_tree_beats][fuzz]") {
	SECTION("strings") { run<family::beats, strings>(); }
	SECTION("assigned_minimum") { run<family::beats, assigned_minimum>(); }
	SECTION("affine_statistics") { run<family::beats, affine_statistics>(); }
	SECTION("add_statistics") { run<family::beats, add_statistics>(); }
}

TEST_CASE("segment_tree_beats: allocation failure sweeps", "[segment_tree_beats][allocations]") {
	SECTION("strings") { allocations<family::beats, strings>(); }
	SECTION("affine_statistics") { allocations<family::beats, affine_statistics>(); }
}

namespace {
	using extremes = atl::beats::extremes<long long>;
	using clamp = atl::beats::clamp_add<long long>;
	using clamp_tree = atl::segment_tree_beats<extremes, clamp>;

	// Compute every field independently, including strict second extrema and counts.
	extremes brute_extremes(std::vector<long long> const &model, std::size_t left, std::size_t right) {
		extremes result;
		for (auto i = left; i < right; ++i) {
			auto const x = model[i];
			result.sum += x;
			++result.width;
			if (x > result.max) {
				result.second_max = result.max;
				result.max = x;
				result.max_count = 1;
			} else if (x == result.max)
				++result.max_count;
			else
				result.second_max = (std::max)(result.second_max, x);
			if (x < result.min) {
				result.second_min = result.min;
				result.min = x;
				result.min_count = 1;
			} else if (x == result.min)
				++result.min_count;
			else
				result.second_min = (std::min)(result.second_min, x);
		}
		return result;
	}

	void check_beats(clamp_tree &values, std::vector<long long> const &model) {
		REQUIRE(values.size() == model.size());
		REQUIRE(values.empty() == model.empty());
		REQUIRE(values.fold() == brute_extremes(model, 0, model.size()));
		auto copy = values;
		for (std::size_t i = 0; i < model.size(); ++i) {
			REQUIRE(copy.at(i) == extremes::of(model[i]));
			{
				auto fresh = values;
				REQUIRE(fresh.element(i) == model[i]);
			}
		}
	}
}

TEST_CASE("segment_tree_beats: clamp add and derived operations", "[segment_tree_beats][fuzz]") {
	std::vector<long long> model{7, -2, 7, 4, -2, 4, 10, 0, 7, 1, 4, 10, 0, 3, 5, 6, 8};
	clamp_tree values(model);
	atl_test::fuzz::sequence([&](std::mt19937_64 &random, std::uint64_t step) {
		auto const n = model.size();
		auto const [left, right] = interval(random, n);
		auto const index = n == 0 ? 0 : position(random, n - 1);
		auto const source = n == 0 ? 0 : position(random, n - 1);
		auto const x = static_cast<long long>(random() % 101) - 50;
		auto const operation = random() % 12;
		INFO("beats operation=" << operation << " size=" << n << " range=" << left << ',' << right << " value=" << x);
		switch (operation) {
		case 0:
			values.chmin(left, right, x);
			for (auto i = left; i < right; ++i) model[i] = (std::min)(model[i], x);
			break;
		case 1:
			values.chmax(left, right, x);
			for (auto i = left; i < right; ++i) model[i] = (std::max)(model[i], x);
			break;
		case 2:
			values.add(left, right, x);
			for (auto i = left; i < right; ++i) model[i] += x;
			break;
		case 3:
			values.assign(left, right, x);
			for (auto i = left; i < right; ++i) model[i] = x;
			break;
		case 4:
			if (n != 0) {
				values.set(index, x);
				model[index] = x;
			}
			break;
		case 5:
			if (n != 0) {
				auto const old = model[source];
				values.set(index, values.at(source));
				model[index] = old;
			}
			break;
		case 6: {
			clamp tag{x, -30, 30};
			values.apply(left, right, tag);
			for (auto i = left; i < right; ++i) model[i] = std::clamp(model[i] + x, -30LL, 30LL);
			break;
		}
		case 7:
			if (n != 0) {
				values.apply(index, clamp{x, -30, 30});
				model[index] = std::clamp(model[index] + x, -30LL, 30LL);
			}
			break;
		case 8: {
			// A genuinely node-dependent rule declines heterogeneous nodes and flattens each leaf to its square.
			values.apply_derived(left, right, [](extremes const &s) -> std::optional<clamp> {
				if (s.min != s.max) return std::nullopt;
				auto const mapped = (s.max % 31) * (s.max % 31);
				return clamp{0, mapped, mapped};
			});
			for (auto i = left; i < right; ++i) model[i] = (model[i] % 31) * (model[i] % 31);
			break;
		}
		case 9: {
			auto copy = values;
			check_beats(copy, model);
			values = std::move(copy);
			REQUIRE(copy.empty());
			REQUIRE(copy.fold() == extremes{});
			break;
		}
		case 10: {
			auto *self = &values;
			values = *self;
			auto other_model = std::vector<long long>(n + 1, x);
			clamp_tree other(other_model);
			using std::swap;
			swap(values, other);
			check_beats(other, model);
			model = std::move(other_model);
			break;
		}
		default:
			break;
		}
		check_beats(values, model);
		auto const expected = brute_extremes(model, left, right);
		{
			auto fresh = values;
			REQUIRE(fresh.sum(left, right) == expected.sum);
		}
		if (left != right) {
			{
				auto fresh = values;
				REQUIRE((fresh.min)(left, right) == expected.min);
			}
			{
				auto fresh = values;
				REQUIRE((fresh.max)(left, right) == expected.max);
			}
		}
		{
			auto fresh = values;
			REQUIRE(fresh.fold(left, right) == expected);
		}
		auto accepts = [x](extremes const &s) { return s.max <= x; };
		auto end = left;
		while (end < model.size() && model[end] <= x) ++end;
		{
			auto fresh = values;
			REQUIRE(fresh.max_right(left, accepts) == end);
		}
		auto begin = right;
		while (begin != 0 && model[begin - 1] <= x) --begin;
		{
			auto fresh = values;
			REQUIRE(fresh.min_left(right, accepts) == begin);
		}
		if (step % 47 == 0) {
			auto const count = position(random, 31);
			model.assign(count, 0);
			values = clamp_tree(count);
			check_beats(values, model);
		}
	});
}

TEST_CASE("segment_tree_beats: library algebra construction and allocation failures", "[segment_tree_beats][allocations]") {
	std::vector<long long> const model{7, -2, 7, 4, -2, 4, 10, 0, 7};
	std::vector<extremes> summaries;
	for (auto x : model) summaries.push_back(extremes::of(x));
	clamp_tree explicit_values(summaries, extremes{}, clamp{}, atl::beats::merge{}, atl::beats::mapping{}, atl::beats::compose{});
	check_beats(explicit_values, model);
	clamp_tree by_count(model.size(), extremes{}, clamp{});
	for (std::size_t i = 0; i < model.size(); ++i) by_count.set(i, extremes::of(model[i]));
	check_beats(by_count, model);
	auto failures = atl_test::fuzz::allocation_sweep([] { return std::optional<clamp_tree>{}; }, [&](auto &s) { s.emplace(model); }, [&](auto &s, bool failed) { if (failed) REQUIRE_FALSE(s); else check_beats(*s, model); });
	REQUIRE(failures > 0);
	failures = atl_test::fuzz::allocation_sweep([&] { return std::pair(clamp_tree(model), clamp_tree(std::size_t(0))); }, [](auto &s) { s.second = s.first; }, [&](auto &s, bool failed) {
		check_beats(s.first, model);
		if (failed) { s.second = clamp_tree(model); }
		check_beats(s.second, model); });
	REQUIRE(failures > 0);
}

TEST_CASE("segment_tree_beats: pending tags and own-value arguments", "[segment_tree_beats][fuzz]") {
	SECTION("allocating strings") { pending_aliases<family::beats, strings>(); }
	SECTION("minimum assignments") { pending_aliases<family::beats, assigned_minimum>(); }
}

namespace {
	enum class extra_beats { modulo,
							 roots,
							 bits };

	template<extra_beats Kind>
	struct extra_profile;

	template<>
	struct extra_profile<extra_beats::modulo> {
		using element = long long;
		using summary = atl::beats::mod_sum<element>;
		using tag = atl::beats::assign<element>;
	};

	template<>
	struct extra_profile<extra_beats::roots> {
		using element = long long;
		using summary = atl::beats::sqrt_add_sum<element, atl::int128>;
		using tag = atl::beats::add<element>;
	};

	template<>
	struct extra_profile<extra_beats::bits> {
		using element = unsigned long long;
		using summary = atl::beats::bits_max<element>;
		using tag = atl::beats::bit_mask<element>;
	};

	template<extra_beats Kind>
	void extra_run() {
		using P = extra_profile<Kind>;
		using E = typename P::element;
		using V = typename P::summary;
		using F = typename P::tag;
		using S = atl::segment_tree_beats<V, F>;
		std::vector<E> model{0, 1, 2, 15, 16, 17, 99, 100, 101, 10000, 25, 4, 9};
		S values(model);
		auto brute = [&](std::size_t left, std::size_t right) {
			V result;
			for (auto i = left; i < right; ++i) {
				result.max = (std::max)(result.max, model[i]);
				if constexpr (Kind == extra_beats::bits) {
					result.all_ones &= model[i];
					result.any_ones |= model[i];
				} else {
					result.min = (std::min)(result.min, model[i]);
					result.sum += model[i];
					++result.width;
				}
			}
			return result;
		};
		auto check = [&](S &source_tree) {
			REQUIRE(source_tree.size() == model.size());
			REQUIRE(source_tree.empty() == model.empty());
			REQUIRE(source_tree.fold() == brute(0, model.size()));
			auto copy = source_tree;
			for (std::size_t i = 0; i < model.size(); ++i) {
				REQUIRE(copy.element(i) == model[i]);
			}
			copy = source_tree;
			for (std::size_t i = 0; i < model.size(); ++i) {
				REQUIRE(copy.at(i) == V::of(model[i]));
			}
		};
		atl_test::fuzz::sequence([&](std::mt19937_64 &random, std::uint64_t step) {
			auto const n = model.size();
			auto const [left, right] = interval(random, n);
			auto const index = n == 0 ? 0 : position(random, n - 1);
			auto const source = n == 0 ? 0 : position(random, n - 1);
			auto x = static_cast<E>(random() % 1001);
			if constexpr (Kind == extra_beats::bits)
				if (random() % 2 == 0) x |= E(1) << 63;
			auto const operation = random() % 10;
			INFO("extra beats kind=" << static_cast<unsigned>(Kind) << " operation=" << operation << " range=" << left << ',' << right << " value=" << x);
			if (operation == 0 && n != 0) {
				if constexpr (Kind == extra_beats::roots) x = random() % 4 == 0 ? E(999999999999999999LL) : static_cast<E>(random() % 2001) - 1000;
				values.set(index, x);
				model[index] = x;
			} else if (operation == 1 && n != 0) {
				auto old = model[source];
				values.set(index, values.at(source));
				model[index] = old;
			} else if (operation == 2) {
				auto copy = values;
				check(copy);
				values = std::move(copy);
				REQUIRE(copy.empty());
				REQUIRE(copy.fold() == V{});
			} else if (operation == 3) {
				auto *self = &values;
				values = *self;
				auto other_model = std::vector<E>(n == 23 ? 4 : 23, x);
				S other(other_model);
				using std::swap;
				swap(values, other);
				check(other);
				model = std::move(other_model);
			} else {
				if constexpr (Kind == extra_beats::modulo) {
					if (operation % 2 == 0) {
						values.modulo(left, right, x + 1);
						for (auto i = left; i < right; ++i) model[i] %= x + 1;
					} else {
						values.assign(left, right, x);
						for (auto i = left; i < right; ++i) model[i] = x;
					}
				} else if constexpr (Kind == extra_beats::roots) {
					if (operation % 3 == 0) {
						E shift = 0;
						for (auto i = left; i < right; ++i) shift = (std::max)(shift, -model[i]);
						if (shift != 0) {
							values.add(left, right, shift);
							for (auto i = left; i < right; ++i) model[i] += shift;
						}
						values.floor_sqrt(left, right);
						for (auto i = left; i < right; ++i) {
							E low = 0, high = 3037000500LL;
							while (low < high) {
								E const mid = low + (high - low + 1) / 2;
								if (mid <= model[i] / mid)
									low = mid;
								else
									high = mid - 1;
							}
							model[i] = low;
						}
					} else if (operation % 3 == 1) {
						values.divide(left, right, x + 1);
						for (auto i = left; i < right; ++i) {
							auto const divisor = x + 1;
							model[i] = model[i] / divisor - (model[i] < 0 && model[i] % divisor != 0 ? 1 : 0);
						}
					} else {
						values.add(left, right, x);
						for (auto i = left; i < right; ++i) model[i] += x;
					}
				} else {
					if (operation % 2 == 0) {
						values.bit_and(left, right, x);
						for (auto i = left; i < right; ++i) model[i] &= x;
					} else {
						values.bit_or(left, right, x);
						for (auto i = left; i < right; ++i) model[i] |= x;
					}
				}
			}
			check(values);
			auto const query_left = (std::min)(left, model.size()), query_right = (std::min)(right, model.size());
			auto const expected = brute(query_left, query_right);
			if (query_left != query_right) {
				auto fresh = values;
				REQUIRE((fresh.max)(query_left, query_right) == expected.max);
			}
			if constexpr (Kind != extra_beats::bits) {
				{
					auto fresh = values;
					REQUIRE(fresh.sum(query_left, query_right) == expected.sum);
				}
				if (query_left != query_right) {
					auto fresh = values;
					REQUIRE((fresh.min)(query_left, query_right) == expected.min);
				}
			}
			{
				auto fresh = values;
				REQUIRE(fresh.fold(query_left, query_right) == expected);
			}
			auto accepts = [x](V const &s) { return s.max <= x; };
			auto end = query_left;
			while (end < model.size() && model[end] <= x) ++end;
			{
				auto fresh = values;
				REQUIRE(fresh.max_right(query_left, accepts) == end);
			}
			auto begin = query_right;
			while (begin != 0 && model[begin - 1] <= x) --begin;
			{
				auto fresh = values;
				REQUIRE(fresh.min_left(query_right, accepts) == begin);
			}
			if (step % 47 == 0) {
				auto const count = position(random, 31);
				model.assign(count, 0);
				values = S(count);
				check(values);
			}
		});
	}
}

TEST_CASE("segment_tree_beats: modulo roots division and bits", "[segment_tree_beats][fuzz]") {
	SECTION("modulo and assign") { extra_run<extra_beats::modulo>(); }
	SECTION("sqrt divide and add") { extra_run<extra_beats::roots>(); }
	SECTION("bitwise and or") { extra_run<extra_beats::bits>(); }
}

TEST_CASE("segment_tree_beats: read-only algebra callback reentrancy", "[segment_tree_beats][callbacks]") {
	callbacks<family::beats>();
}

TEST_CASE("segment_tree_beats: representable results across wide intermediates", "[segment_tree_beats][regression]") {
	using V = atl::beats::extremes<int, long long>;
	using F = atl::beats::clamp_add<int>;
	using S = atl::segment_tree_beats<V, F>;
	SECTION("clamp precedes narrowing pushed shifts") {
		S values(std::vector<int>{(std::numeric_limits<int>::max)() - 1, 0});
		values.chmin(0, 2, 1);
		values.add(0, 2, 3);
		REQUIRE(values.element(0) == 4);
		REQUIRE(values.element(1) == 3);
	}
	SECTION("uniform node discards accumulated add") {
		S values(2);
		values.add(0, 2, 1200000000);
		values.chmin(0, 2, 0);
		values.add(0, 2, 1200000000);
		REQUIRE(values.element(0) == 1200000000);
		REQUIRE(values.element(1) == 1200000000);
	}
	SECTION("difference and product exceed the sum type") {
		atl::segment_tree_beats<atl::beats::extremes<int>, F> values(std::vector<int>{-2000000000, 1000000000});
		values.chmax(0, 2, 500000000);
		REQUIRE(values.sum(0, 2) == 1500000000);
		REQUIRE(values.element(0) == 500000000);
	}
	SECTION("nonconstant composition needs a wide pending add") {
		S values(std::vector<int>{-2000000000, -1999999999});
		values.add(0, 2, 2000000000);
		values.add(0, 2, 1000000000);
		REQUIRE(values.element(0) == 1000000000);
		REQUIRE(values.element(1) == 1000000001);
	}
	SECTION("one class product exceeds Sum") {
		atl::segment_tree_beats<atl::beats::extremes<int>, F> values(std::vector<int>{-1900000000, 1400000000, -1900000000, 1400000000});
		values.chmax(0, 4, -800000000);
		REQUIRE(values.sum(0, 4) == 1200000000);
		REQUIRE(values.element(2) == -800000000);
	}
	SECTION("upper class difference exceeds Sum") {
		atl::segment_tree_beats<atl::beats::extremes<int>, F> values(std::vector<int>{2000000000, -1000000000});
		values.chmin(0, 2, -500000000);
		REQUIRE(values.sum(0, 2) == -1500000000);
	}
	SECTION("unclamped sum and element shifts exceed their storage types") {
		atl::segment_tree_beats<atl::beats::extremes<int>, F> values(std::vector<int>{1800000000, 0});
		values.apply(0, 2, F{500000000, -2000000000, 1500000000});
		REQUIRE(values.sum(0, 2) == 2000000000);
		REQUIRE(values.element(0) == 1500000000);
		REQUIRE(values.element(1) == 500000000);
	}

	SECTION("32 bit elements use 64 bit shift arithmetic") {
		using E = std::int32_t;
		atl::segment_tree_beats<atl::beats::extremes<E, std::int64_t>, atl::beats::clamp_add<E>> values(std::vector<E>{(std::numeric_limits<E>::max)() - 1, 0});
		values.chmin(0, 2, 1);
		values.add(0, 2, 3);
		REQUIRE(values.element(0) == 4);
	}
	SECTION("64 bit accumulated add stays inside Element") {
		using E = long long;
		atl::segment_tree_beats<atl::beats::extremes<E, atl::int128>, atl::beats::clamp_add<E>> values(std::vector<E>{-6000000000000000000LL, -5999999999999999999LL});
		values.add(0, 2, 4000000000000000000LL);
		values.add(0, 2, 4000000000000000000LL);
		REQUIRE(values.element(0) == 2000000000000000000LL);
		REQUIRE(values.element(1) == 2000000000000000001LL);
	}
}

TEST_CASE("segment_tree_beats: root compositions and changing aliased tags", "[segment_tree_beats][fuzz]") {
	SECTION("affine order") { root_compositions<family::beats, affine_statistics>(); }
	SECTION("strings") { root_compositions<family::beats, strings>(); }
	SECTION("xor composition") { root_compositions<family::beats, xor_words>(); }
	SECTION("xor aliases") { pending_aliases<family::beats, xor_words>(); }
}

TEST_CASE("segment_tree_beats: pending allocating tags under allocation failure", "[segment_tree_beats][allocations]") {
	pending_string_allocations<family::beats>();
}

TEST_CASE("segment_tree_beats: configuration follows copies moves and swaps", "[segment_tree_beats][configuration]") {
	configurations<family::beats>();
}

TEST_CASE("beats_segment_tree: replayable differential fuzz", "[beats_segment_tree][fuzz]") {
	using S = atl::beats_segment_tree<long long>;
	std::vector<long long> model(16, 4);
	S values(model);
	auto check = [&](S &source_tree) {
		REQUIRE(source_tree.size() == model.size());
		REQUIRE(source_tree.empty() == model.empty());
		auto fresh = source_tree;
		for (std::size_t i = 0; i < model.size(); ++i) REQUIRE(fresh.element(i) == model[i]);
		REQUIRE(source_tree.fold() == brute_extremes(model, 0, model.size()));
	};
	atl_test::fuzz::sequence([&](std::mt19937_64 &random, std::uint64_t step) {
		auto const n = model.size();
		auto const [lo, hi] = interval(random, n);
		auto const x = static_cast<long long>(random() % 101) - 50;
		if (step % 13 == 0) {
			values.add(0, n, 3);
			values.chmin(0, n, 7);
			values.chmax(0, n, -3);
			values.add(0, n, -2);
			for (auto &v : model) v = (std::clamp)(v + 3, -3LL, 7LL) - 2;
		}
		switch (random() % 8) {
		case 0:
			values.add(lo, hi, x);
			for (auto i = lo; i < hi; ++i) model[i] += x;
			break;
		case 1:
			values.chmin(lo, hi, x);
			for (auto i = lo; i < hi; ++i) model[i] = (std::min)(model[i], x);
			break;
		case 2:
			values.chmax(lo, hi, x);
			for (auto i = lo; i < hi; ++i) model[i] = (std::max)(model[i], x);
			break;
		case 3:
			values.assign(lo, hi, x);
			for (auto i = lo; i < hi; ++i) model[i] = x;
			break;
		case 4:
			if (n != 0) {
				auto const source = position(random, n - 1), target = position(random, n - 1);
				auto const expected = model[source];
				values.set(target, values.at(source).max);
				model[target] = expected;
			}
			break;
		case 5: {
			auto copy = values;
			check(copy);
			values = std::move(copy);
			REQUIRE(copy.empty());
			break;
		}
		case 6: {
			auto other_model = std::vector<long long>(position(random, 23), x);
			S other(other_model);
			using std::swap;
			swap(values, other);
			check(other);
			model = std::move(other_model);
			break;
		}
		default:
			break;
		}
		auto const [left, right] = interval(random, model.size());
		auto const expected = brute_extremes(model, left, right);
		{
			auto fresh = values;
			REQUIRE(fresh.sum(left, right) == expected.sum);
		}
		if (left != right) {
			{
				auto fresh = values;
				REQUIRE((fresh.min)(left, right) == expected.min);
			}
			{
				auto fresh = values;
				REQUIRE((fresh.max)(left, right) == expected.max);
			}
		}
		{
			auto fresh = values;
			REQUIRE(fresh.fold(left, right) == expected);
		}
		auto accepts = [x](auto const &s) { return s.max <= x; };
		auto end = left;
		while (end < model.size() && model[end] <= x) ++end;
		{
			auto fresh = values;
			REQUIRE(fresh.max_right(left, accepts) == end);
		}
		auto begin = right;
		while (begin != 0 && model[begin - 1] <= x) --begin;
		{
			auto fresh = values;
			REQUIRE(fresh.min_left(right, accepts) == begin);
		}
		check(values);
		if (step % 47 == 0) {
			model.assign(std::size_t(1) << (random() % 6), 0);
			values = S(model);
		}
	});
}

TEST_CASE("segment_tree_beats: division roots and high bit endpoints", "[segment_tree_beats][regression]") {
	using V = atl::beats::sqrt_add_sum<long long>;
	using F = atl::beats::add<long long>;
	atl::segment_tree_beats<V, F> negative(std::vector<long long>{-7, -1});
	negative.divide(0, 1, 3);
	negative.divide(1, 2, 2);
	REQUIRE(negative.element(0) == -3);
	REQUIRE(negative.element(1) == -1);
	atl::segment_tree_beats<V, F> roots(std::vector<long long>{999999999999999999LL, 1000000000000000000LL});
	roots.floor_sqrt(0, 2);
	REQUIRE(roots.element(0) == 999999999);
	REQUIRE(roots.element(1) == 1000000000);
	using U = unsigned long long;
	atl::segment_tree_beats<atl::beats::bits_max<U>, atl::beats::bit_mask<U>> bits(std::vector<U>{0, U(1) << 63});
	bits.bit_or(0, 2, U(1) << 63);
	bits.bit_and(0, 2, U(1) << 63);
	REQUIRE(bits.element(0) == U(1) << 63);
	REQUIRE(bits.element(1) == U(1) << 63);
}

TEST_CASE("segment_tree_beats: identity slots accept updates", "[segment_tree_beats][regression]") {
	identity_slots<family::beats>();
}

TEST_CASE("segment_tree_beats: accumulator sensitive sum searches", "[segment_tree_beats][regression]") {
	sum_searches<family::beats>();
}

TEST_CASE("segment_tree_beats: builtin clamp root compositions preserve pending query paths", "[segment_tree_beats][regression]") {
	for (std::size_t n : {2u, 4u, 8u, 16u, 32u}) {
		std::vector<long long> model;
		for (std::size_t i = 0; i < n; ++i) model.push_back(static_cast<long long>(i) - 8);
		clamp_tree values(model);
		for (unsigned step = 0; step < 3; ++step) {
			values.chmin(0, n, 5);
			values.chmax(0, n, -3);
			values.add(0, n, 2);
			for (auto &x : model) x = (std::clamp)(x, -3LL, 5LL) + 2;
		}
		auto const expected = brute_extremes(model, 0, n - 1);
		{
			auto fresh = values;
			REQUIRE(fresh.sum(0, n - 1) == expected.sum);
		}
		{
			auto fresh = values;
			REQUIRE((fresh.min)(0, n - 1) == expected.min);
		}
		{
			auto fresh = values;
			REQUIRE((fresh.max)(0, n - 1) == expected.max);
		}
		{
			auto fresh = values;
			REQUIRE(fresh.fold(0, n - 1) == expected);
		}
		{
			auto fresh = values;
			REQUIRE(fresh.element(0) == model[0]);
		}
		{
			auto fresh = values;
			REQUIRE(fresh.at(0) == extremes::of(model[0]));
		}
		{
			auto fresh = values;
			REQUIRE(fresh.max_right(0, [&](extremes const &s) { return s.sum <= model[0]; }) == 1);
		}
		{
			auto fresh = values;
			REQUIRE(fresh.min_left(n, [&](extremes const &s) { return s.sum <= model[n - 1]; }) == n - 1);
		}
	}
}

TEST_CASE("segment_tree_beats: builtin derived and bitwise root composition", "[segment_tree_beats][regression]") {
	SECTION("sqrt add and division") {
		using V = atl::beats::sqrt_add_sum<long long>;
		atl::segment_tree_beats<V, atl::beats::add<long long>> values(std::vector<long long>(8, 4));
		values.add(0, 8, 3);
		values.add(0, 8, 2);
		values.floor_sqrt(0, 8);
		values.divide(0, 8, 2);
		values.add(0, 8, 5);
		{
			auto fresh = values;
			REQUIRE(fresh.sum(1, 7) == 36);
		}
		{
			auto fresh = values;
			REQUIRE((fresh.min)(1, 7) == 6);
		}
		{
			auto fresh = values;
			REQUIRE((fresh.max)(1, 7) == 6);
		}
		{
			auto fresh = values;
			REQUIRE(fresh.element(3) == 6);
		}
	}
	SECTION("modulo and assignments") {
		using V = atl::beats::mod_sum<long long>;
		atl::segment_tree_beats<V, atl::beats::assign<long long>> values(std::vector<long long>(8, 43));
		values.modulo(0, 8, 7);
		values.assign(0, 8, 12);
		values.modulo(0, 8, 5);
		{
			auto fresh = values;
			REQUIRE(fresh.sum(1, 7) == 12);
		}
		{
			auto fresh = values;
			REQUIRE((fresh.min)(1, 7) == 2);
		}
		{
			auto fresh = values;
			REQUIRE((fresh.max)(1, 7) == 2);
		}
		{
			auto fresh = values;
			REQUIRE(fresh.element(3) == 2);
		}
	}
	SECTION("high bit masks") {
		using E = unsigned long long;
		using V = atl::beats::bits_max<E>;
		atl::segment_tree_beats<V, atl::beats::bit_mask<E>> values(std::vector<E>(8, 0));
		values.bit_or(0, 8, E(1) << 63);
		values.bit_or(0, 8, 7);
		values.bit_and(0, 8, (E(1) << 63) | 3);
		{
			auto fresh = values;
			REQUIRE((fresh.max)(1, 7) == ((E(1) << 63) | 3));
		}
		{
			auto fresh = values;
			REQUIRE(fresh.element(3) == ((E(1) << 63) | 3));
		}
	}
}

TEST_CASE("segment_tree_beats: bounded elements with wide clamp add intermediates", "[segment_tree_beats][fuzz]") {
	using V = atl::beats::extremes<int, long long>;
	using F = atl::beats::clamp_add<int>;
	atl::segment_tree_beats<V, F> values(16);
	std::vector<long long> model(16, 0);
	atl_test::fuzz::sequence([&](std::mt19937_64 &random, std::uint64_t) {
		for (unsigned batch = 0; batch < 3; ++batch) {
			auto const delta = static_cast<long long>(random() % 4000000001ULL) - 2000000000;
			auto low = static_cast<long long>(random() % 4000000001ULL) - 2000000000;
			auto high = static_cast<long long>(random() % 4000000001ULL) - 2000000000;
			if (low > high) std::swap(low, high);
			auto const [lo, hi] = batch < 2 ? std::pair(std::size_t(0), model.size()) : interval(random, model.size());
			values.apply(lo, hi, F{delta, static_cast<int>(low), static_cast<int>(high)});
			for (auto i = lo; i < hi; ++i) model[i] = (std::clamp)(model[i] + delta, low, high);
		}
		auto const [lo, hi] = interval(random, model.size());
		auto const expected = brute_extremes(model, lo, hi);
		{
			auto fresh = values;
			REQUIRE(fresh.sum(lo, hi) == expected.sum);
		}
		if (lo != hi) {
			{
				auto fresh = values;
				REQUIRE((fresh.min)(lo, hi) == expected.min);
			}
			{
				auto fresh = values;
				REQUIRE((fresh.max)(lo, hi) == expected.max);
			}
		}
		for (std::size_t i = 0; i < model.size(); ++i) {
			auto fresh = values;
			REQUIRE(fresh.element(i) == model[i]);
		}
	});
}
