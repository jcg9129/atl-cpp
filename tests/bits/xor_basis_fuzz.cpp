// GCC 15 at -O3 on aarch64 reports out-of-bounds writes from std::ranges::reverse on short vector<unsigned char>
// word lists below (sizes 0 to 6); the vectorized swap path is never reached for those sizes. A false positive of
// GCC's -Wstringop-overflow.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic ignored "-Wstringop-overflow"
#endif
#include <atl/bits/xor_basis.hpp>
#include <atl/types/int128.hpp>
#include <algorithm>
#include <climits>
#include <cstdint>
#include <ranges>
#include <span>
#include <tuple>
#include <vector>
#include "../fuzz_support.hpp"
#include "../strings/input_only.hpp"

namespace {
	namespace fz = atl_test::fuzz;
	using xor_words = std::tuple<unsigned char, unsigned short, unsigned int, unsigned long, unsigned long long, atl::uint128, atl::detail::software_uint128>;

	template<typename Word>
	std::vector<Word> subset_span(std::vector<Word> const &words) {
		std::vector<Word> result;
		for (unsigned mask = 0; mask < (1u << words.size()); ++mask) {
			Word value = 0;
			for (std::size_t index = 0; index < words.size(); ++index)
				if ((mask & (1u << index)) != 0) value ^= words[index];
			result.push_back(value);
		}
		std::ranges::sort(result);
		result.erase(std::unique(result.begin(), result.end()), result.end());
		return result;
	}

	// Ordinary Gaussian elimination on a vector, with no reduced-basis storage.
	template<typename Word>
	std::size_t gaussian_rank(std::vector<Word> words) {
		std::size_t rank = 0;
		for (std::size_t bit = sizeof(Word) * CHAR_BIT; bit-- > 0;) {
			std::size_t pivot = rank;
			while (pivot < words.size() && (words[pivot] & Word(Word(1) << bit)) == 0) ++pivot;
			if (pivot == words.size()) continue;
			std::swap(words[rank], words[pivot]);
			for (std::size_t row = rank + 1; row < words.size(); ++row)
				if ((words[row] & Word(Word(1) << bit)) != 0) words[row] ^= words[rank];
			++rank;
		}
		return rank;
	}

	template<typename Word>
	void check_basis(atl::xor_basis<Word> const &basis, std::vector<Word> const &words, Word probe) {
		auto const span = subset_span(words);
		REQUIRE(basis.rank() == gaussian_rank(words));
		REQUIRE(basis.empty() == (span.size() == 1));
		REQUIRE(basis.representable_count() == span.size());
		REQUIRE(basis.max_xor() == span.back());
		if (span.size() > 1) REQUIRE(basis.min_nonzero() == span[1]);
		bool ordered = true;
		for (std::size_t index = 0; index < span.size(); ++index)
			ordered &= basis.kth_smallest(Word(index)) == span[index] && basis.contains(span[index]);
		REQUIRE(ordered);
		for (Word const bound : {Word(0), Word(1), probe, Word(~Word(0))}) {
			Word smallest = bound, largest = bound;
			std::size_t below = 0;
			for (Word value : span) {
				smallest = std::min(smallest, Word(value ^ bound));
				largest = std::max(largest, Word(value ^ bound));
				below += std::size_t(value < bound);
			}
			REQUIRE(basis.reduce(bound) == smallest);
			REQUIRE(basis.min_xor(bound) == smallest);
			REQUIRE(basis.max_xor(bound) == largest);
			REQUIRE(basis.contains(bound) == (smallest == 0));
			REQUIRE(basis.count_below(bound) == Word(below));
		}
		Word pivots = 0;
		std::size_t count = 0;
		bool reduced = true;
		for (std::size_t bit = 0; bit < basis.bits; ++bit) {
			Word const row = basis.vector(bit), mask = Word(Word(1) << bit);
			if (row == 0) continue;
			++count;
			pivots |= mask;
			reduced &= (row & basis.pivot_mask()) == mask;
			// No bit above its pivot (avoid a shift by the word width).
			if (bit + 1 < basis.bits) reduced &= (row >> (bit + 1)) == 0;
		}
		REQUIRE(reduced);
		REQUIRE(count == basis.rank());
		REQUIRE(pivots == basis.pivot_mask());
	}

	template<typename Word>
	Word random_word(std::mt19937_64 &random) {
		Word value = Word(random());
		if constexpr (sizeof(Word) > 8) value = Word((value << 64) | Word(random()));
		return value;
	}
}

TEMPLATE_LIST_TEST_CASE("xor basis fuzz: span, elimination, order, merge and rebuild", "[bits][fuzz][xor_basis]", xor_words) {
	using word_type = TestType;
	atl::xor_basis<word_type> reused;
	fz::sequence([&](auto &random, auto step) {
		reused.clear();
		check_basis(reused, {}, word_type(0));
		std::vector<word_type> words(std::size_t(random() % 7));
		for (auto &word : words) {
			word = step % 5 == 0 ? word_type(0) : step % 5 == 1 ? word_type(~word_type(0))
																: random_word<word_type>(random);
			if (step % 5 == 2) word = word_type(word_type(1) << (random() % (sizeof(word_type) * CHAR_BIT)));
		}
		std::vector<word_type> prefix;
		for (word_type word : words) {
			auto const old = subset_span(prefix);
			REQUIRE(reused.insert(word) == !std::ranges::binary_search(old, word));
			prefix.push_back(word);
			REQUIRE(reused.rank() == gaussian_rank(prefix));
		}
		word_type const probe = random_word<word_type>(random);
		check_basis(reused, words, probe);
		atl::xor_basis<word_type> left, right;
		for (std::size_t index = 0; index < words.size(); ++index) (index % 2 == 0 ? left : right).insert(words[index]);
		auto const right_before = right;
		left.merge(right);
		REQUIRE(right == right_before);
		REQUIRE(left == reused);
		left.merge(left);
		REQUIRE(left == reused);
		std::ranges::reverse(words);
		REQUIRE(atl::xor_basis<word_type>(words) == reused);
		REQUIRE(atl::xor_basis<word_type>(std::span<word_type const>(words)) == reused);
		auto view = words | std::views::transform(fz::reentrant_callback([&] { return reused.rank(); }, [](word_type word) { return word; }));
		REQUIRE(atl::xor_basis<word_type>(view) == reused);
		test::input_only input(words);
		REQUIRE(atl::xor_basis<word_type>(input) == reused);
		reused.clear();
		REQUIRE_FALSE(reused.insert(0));
		REQUIRE(reused.insert(1));
		check_basis(reused, {word_type(1)}, probe);
	},
				 1000);
}

TEMPLATE_LIST_TEST_CASE("xor basis fuzz: stamped subsets with unsorted and repeated stamps", "[bits][fuzz][xor_basis]", xor_words) {
	using word_type = TestType;
	atl::stamped_xor_basis<word_type, int> reused;
	fz::sequence([&](auto &random, auto step) {
		reused.clear();
		std::vector<word_type> words(std::size_t(random() % 7));
		std::vector<int> stamps(words.size());
		std::vector<word_type> prefix;
		for (std::size_t index = 0; index < words.size(); ++index) {
			words[index] = step % 4 == 0 ? word_type(0) : step % 4 == 1 ? word_type(3)
																		: random_word<word_type>(random);
			stamps[index] = int(random() % 5) - 2;
			auto const old_rank = gaussian_rank(prefix);
			prefix.push_back(words[index]);
			REQUIRE(reused.insert(words[index], stamps[index]) == (gaussian_rank(prefix) > old_rank));
		}
		REQUIRE(reused.rank() == gaussian_rank(words));
		for (int from = -3; from <= 3; ++from) {
			std::vector<word_type> selected;
			for (std::size_t index = 0; index < words.size(); ++index)
				if (stamps[index] >= from) selected.push_back(words[index]);
			auto const span = subset_span(selected);
			word_type const probe = random_word<word_type>(random);
			word_type maximum = probe;
			for (word_type word : span) maximum = std::max(maximum, word_type(word ^ probe));
			REQUIRE(reused.rank(from) == gaussian_rank(selected));
			REQUIRE(reused.contains(probe, from) == std::ranges::binary_search(span, probe));
			REQUIRE(reused.contains(0, from));
			bool members = true;
			for (word_type word : span) members &= reused.contains(word, from);
			REQUIRE(members);
			REQUIRE(reused.max_xor(from, probe) == maximum);
			REQUIRE(reused.max_xor(from) == span.back());
			REQUIRE(reused.basis_from(from) == atl::xor_basis<word_type>(selected));
		}
		for (std::size_t bit = 0; bit < reused.bits; ++bit) {
			if (reused.vector(bit) == 0) continue;
			REQUIRE(reused.stamp(bit) >= -2);
			REQUIRE(reused.stamp(bit) <= 2);
			REQUIRE((reused.vector(bit) & word_type(word_type(1) << bit)) != 0);
		}
	},
				 1000);
}

TEST_CASE("xor basis fuzz: basis construction and mutations allocate no storage", "[bits][fuzz][xor_basis][allocation]") {
	std::vector<std::uint64_t> const words{0, 3, 5, 6, std::uint64_t(1) << 63};
	test::input_only input(words);
	auto const allocations = fz::allocation_sweep([] { return atl::xor_basis<std::uint64_t>{}; }, [&](auto &basis) {
		basis = atl::xor_basis<std::uint64_t>(input);
		basis.insert(7);
		basis.merge(basis); }, [&](auto &basis, bool failed) {
		REQUIRE_FALSE(failed);
		auto inserted = words;
		inserted.push_back(7);
		check_basis(basis, inserted, std::uint64_t(9));
		basis.clear();
		REQUIRE(basis.empty()); });
	REQUIRE(allocations == 0);
}

TEMPLATE_LIST_TEST_CASE("xor basis fuzz: full-width order and count boundaries", "[bits][fuzz][xor_basis]", xor_words) {
	using word_type = TestType;
	atl::xor_basis<word_type> basis;
	for (std::size_t bit = 0; bit < basis.bits; ++bit) REQUIRE(basis.insert(word_type(word_type(1) << bit)));
	REQUIRE(basis.rank() == basis.bits);
	REQUIRE(basis.pivot_mask() == word_type(~word_type(0)));
	REQUIRE(basis.min_nonzero() == 1);
	for (word_type probe : {word_type(0), word_type(1), word_type(~word_type(0))}) {
		REQUIRE(basis.contains(probe));
		REQUIRE(basis.reduce(probe) == 0);
		REQUIRE(basis.min_xor(probe) == 0);
		REQUIRE(basis.max_xor(probe) == word_type(~word_type(0)));
		REQUIRE(basis.kth_smallest(probe) == probe);
		REQUIRE(basis.count_below(probe) == probe);
	}
	if constexpr (sizeof(word_type) * CHAR_BIT < 64) REQUIRE(basis.representable_count() == (std::uint64_t(1) << (sizeof(word_type) * CHAR_BIT)));
	basis.clear();
	REQUIRE(basis.rank() == 0);
	REQUIRE(basis.kth_smallest(0) == 0);
}
