#include <stdexcept>
#include "../segment_fuzz_support.hpp"

using namespace atl_test::segment_fuzz;

TEST_CASE("dynamic_lazy_segment_tree: replayable public API differential fuzz", "[dynamic_lazy_segment_tree][fuzz]") {
	SECTION("strings") { run<family::dynamic_lazy, strings>(); }
	SECTION("assigned_minimum") { run<family::dynamic_lazy, assigned_minimum>(); }
	SECTION("affine_statistics") { run<family::dynamic_lazy, affine_statistics>(); }
	SECTION("add_statistics") { run<family::dynamic_lazy, add_statistics>(); }
}

TEST_CASE("dynamic_lazy_segment_tree: allocation failure sweeps", "[dynamic_lazy_segment_tree][allocations]") {
	SECTION("strings") { allocations<family::dynamic_lazy, strings>(); }
	SECTION("affine_statistics") { allocations<family::dynamic_lazy, affine_statistics>(); }
	SECTION("growing paths") { dynamic_growth_allocations<family::dynamic_lazy>(); }
}

TEST_CASE("dynamic_lazy_segment_tree: huge sparse affine model", "[dynamic_lazy_segment_tree][fuzz]") {
	sparse_lazy_run();
}

TEST_CASE("dynamic_lazy_segment_tree: pending tags and own-value arguments", "[dynamic_lazy_segment_tree][fuzz]") {
	SECTION("allocating strings") { pending_aliases<family::dynamic_lazy, strings>(); }
	SECTION("minimum assignments") { pending_aliases<family::dynamic_lazy, assigned_minimum>(); }
}

namespace {
	struct periodic_fill {
		statistics operator()(std::size_t lo, std::size_t hi) const {
			// Five consecutive elements sum to ten, at every phase.
			auto const width = hi - lo;
			if (width == 0) return {};
			statistics result;
			result.width = width;
			result.sum = static_cast<long long>(width / 5) * 10;
			if (width >= 5) {
				result.least = 0;
				result.greatest = 4;
			}
			for (std::size_t i = 0; i < width % 5; ++i) {
				auto const x = static_cast<long long>((lo + i) % 5);
				result.sum += x;
				result.least = (std::min)(result.least, x);
				result.greatest = (std::max)(result.greatest, x);
			}
			return result;
		}

		statistics operator()(std::size_t) const { throw std::logic_error("position form must win"); }
	};

	struct nonzero_fill {
		statistics operator()(std::size_t width) const { return scalar(7, width); }
	};

	template<typename Fill>
	void filled_run(Fill fill) {
		using S = atl::dynamic_lazy_segment_tree<statistics, affine, statistics_op, affine_map, affine_compose, Fill>;
		constexpr std::size_t n = 29;
		S values(n, statistics{}, affine{}, statistics_op{}, affine_map{}, affine_compose{}, fill);
		std::vector<statistics> model;
		for (std::size_t i = 0; i < n; ++i) {
			if constexpr (std::same_as<Fill, periodic_fill>)
				model.push_back(scalar(static_cast<long long>(i % 5)));
			else
				model.push_back(scalar(7));
		}
		atl_test::fuzz::sequence([&](std::mt19937_64 &random, std::uint64_t) {
			auto const [left, right] = interval(random, n);
			auto const index = position(random, n - 1);
			auto const tag = affine_statistics::tag(random);
			switch (random() % 5) {
			case 0:
				values.apply(left, right, tag);
				for (auto i = left; i < right; ++i) model[i] = affine_map{}(tag, model[i]);
				break;
			case 1:
				values.apply(index, tag);
				model[index] = affine_map{}(tag, model[index]);
				break;
			case 2: {
				auto const x = affine_statistics::value(random());
				values.set(index, x);
				model[index] = x;
				break;
			}
			case 3: {
				auto copy = values;
				values = std::move(copy);
				REQUIRE(copy.empty());
				REQUIRE(copy.fold() == statistics{});
				break;
			}
			default:
				break;
			}
			auto const before = values.node_count();
			REQUIRE(values.fold() == fold<affine_statistics>(model, 0, n));
			for (std::size_t i = 0; i < n; ++i) REQUIRE(values.at(i) == model[i]);
			REQUIRE(values.fold(left, right) == fold<affine_statistics>(model, left, right));
			auto const threshold = static_cast<long long>(random() % 41) - 20;
			auto accepts = [threshold](statistics const &s) { return s.least >= threshold; };
			auto end = left;
			while (end < n && model[end].least >= threshold) ++end;
			REQUIRE(values.max_right(left, accepts) == end);
			REQUIRE(values.node_count() == before);
		});
	}
}

TEST_CASE("dynamic_lazy_segment_tree: position-aware and width-only fills", "[dynamic_lazy_segment_tree][fuzz]") {
	SECTION("periodic position fill takes precedence") { filled_run(periodic_fill{}); }
	SECTION("nonzero width fill") { filled_run(nonzero_fill{}); }
}

TEST_CASE("dynamic_lazy_segment_tree: read-only algebra callback reentrancy", "[dynamic_lazy_segment_tree][callbacks]") {
	callbacks<family::dynamic_lazy>();
}

TEST_CASE("dynamic_lazy_segment_tree: root compositions and changing aliased tags", "[dynamic_lazy_segment_tree][fuzz]") {
	SECTION("affine order") { root_compositions<family::dynamic_lazy, affine_statistics>(); }
	SECTION("strings") { root_compositions<family::dynamic_lazy, strings>(); }
	SECTION("xor composition") { root_compositions<family::dynamic_lazy, xor_words>(); }
	SECTION("xor aliases") { pending_aliases<family::dynamic_lazy, xor_words>(); }
}

TEST_CASE("dynamic_lazy_segment_tree: pending allocating tags under allocation failure", "[dynamic_lazy_segment_tree][allocations]") {
	pending_string_allocations<family::dynamic_lazy>();
}

TEST_CASE("dynamic_lazy_segment_tree: configuration follows copies moves and swaps", "[dynamic_lazy_segment_tree][configuration]") {
	configurations<family::dynamic_lazy>();
}

namespace {
	struct ordered_word {
		std::uint64_t hash = 0, power = 1;
		std::size_t width = 0;
		bool operator==(ordered_word const &) const = default;
	};

	struct word_op {
		ordered_word operator()(ordered_word a, ordered_word b) const { return {a.hash * b.power + b.hash, a.power * b.power, a.width + b.width}; }
	};

	ordered_word repeated_word(ordered_word x, std::size_t count) {
		ordered_word result;
		while (count != 0) {
			if ((count & 1) != 0) result = word_op{}(result, x);
			count >>= 1;
			if (count != 0) x = word_op{}(x, x);
		}
		return result;
	}

	ordered_word letter(unsigned x) { return {x, 17, 1}; }

	struct word_map {
		ordered_word operator()(unsigned f, ordered_word x) const { return f == 0 ? x : repeated_word(letter(f), x.width); }
	};

	struct word_compose {
		unsigned operator()(unsigned f, unsigned g) const { return f == 0 ? g : f; }
	};

	struct word_fill {
		ordered_word operator()(std::size_t lo, std::size_t hi) const {
			auto const phase = static_cast<unsigned>(lo % 3);
			ordered_word period;
			for (unsigned i = 0; i < 3; ++i) period = word_op{}(period, letter((phase + i) % 3 + 1));
			auto result = repeated_word(period, (hi - lo) / 3);
			for (unsigned i = 0; i < (hi - lo) % 3; ++i) result = word_op{}(result, letter((phase + i) % 3 + 1));
			return result;
		}
	};
}

TEST_CASE("dynamic_lazy_segment_tree: ordered sparse folds over full width position defaults", "[dynamic_lazy_segment_tree][fuzz]") {
	auto const n = (std::numeric_limits<std::size_t>::max)();
	atl::dynamic_lazy_segment_tree values(n, ordered_word{}, 0u, word_op{}, word_map{}, word_compose{}, word_fill{});
	std::map<std::size_t, unsigned> model;
	unsigned background = 0;
	auto filled = [&](std::size_t lo, std::size_t hi) { return background == 0 ? word_fill{}(lo, hi) : repeated_word(letter(background), hi - lo); };
	auto brute = [&](std::size_t lo, std::size_t hi) {
		ordered_word result;
		auto cursor = lo;
		for (auto it = model.lower_bound(lo); it != model.end() && it->first < hi; ++it) {
			result = word_op{}(result, filled(cursor, it->first));
			result = word_op{}(result, letter(it->second));
			cursor = it->first + 1;
		}
		return word_op{}(result, filled(cursor, hi));
	};
	REQUIRE(values.fold() == brute(0, n));
	REQUIRE(values.fold(n - 7, n) == brute(n - 7, n));
	for (auto i : {n - 2, n - 1}) {
		values.apply(i, i + 1, 7u);
		model[i] = 7;
	}
	atl_test::fuzz::sequence([&](std::mt19937_64 &random, std::uint64_t step) {
		auto const i = position(random, n - 1);
		auto const end = i + (std::min)(std::size_t(3), n - i);
		auto const tag = static_cast<unsigned>(random() % 9 + 1);
		if (step % 41 == 40) {
			values.apply(0, n, tag);
			background = tag;
			model.clear();
		} else {
			values.apply(i, end, tag);
			for (auto j = i; j < end; ++j) model[j] = tag;
		}
		auto const before = values.node_count();
		auto const [lo, hi] = interval(random, n);
		REQUIRE(values.fold(lo, hi) == brute(lo, hi));
		REQUIRE(values.fold() == brute(0, n));
		REQUIRE(values.at(i) == brute(i, i + 1));
		REQUIRE(values.at(n - 2) == brute(n - 2, n - 1));
		REQUIRE(values.at(n - 1) == brute(n - 1, n));
		auto const limit = static_cast<std::size_t>(random() % 32);
		REQUIRE(values.max_right(lo, [limit](ordered_word x) { return x.width <= limit; }) == lo + (std::min)(limit, n - lo));
		REQUIRE(values.node_count() == before);
	});
}

TEST_CASE("dynamic_lazy_segment_tree: identity slots accept updates", "[dynamic_lazy_segment_tree][regression]") {
	identity_slots<family::dynamic_lazy>();
}

TEST_CASE("dynamic_lazy_segment_tree: accumulator sensitive sum searches", "[dynamic_lazy_segment_tree][regression]") {
	sum_searches<family::dynamic_lazy>();
}

TEST_CASE("dynamic_lazy_segment_tree: copy assignment with copy only policy", "[dynamic_lazy_segment_tree][regression]") {
	copy_only_configuration<family::dynamic_lazy>();
}
