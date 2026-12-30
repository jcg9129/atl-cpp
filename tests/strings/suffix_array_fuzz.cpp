#include <atl/strings/suffix_array.hpp>
#include <deque>
#include <numeric>
#include "../strings_fuzz_support.hpp"

namespace {
	namespace fuzz = atl_test::fuzz;
	namespace strings_fuzz = atl_test::strings_fuzz;

	template<typename Symbol>
	std::vector<std::uint32_t> sorted_suffixes(std::vector<Symbol> const &values) {
		std::vector<std::uint32_t> order(values.size());
		std::iota(order.begin(), order.end(), 0u);
		std::sort(order.begin(), order.end(), [&](auto left, auto right) {
			if constexpr (std::is_integral_v<Symbol>) {
				std::basic_string_view<Symbol, strings_fuzz::ordered_traits<Symbol>> const view(values.data(), values.size());
				return view.substr(left) < view.substr(right);
			} else {
				return std::lexicographical_compare(values.begin() + left, values.end(), values.begin() + right, values.end());
			}
		});
		return order;
	}

	template<typename Symbol>
	std::uint32_t common_prefix(std::vector<Symbol> const &values, std::uint32_t left, std::uint32_t right) {
		std::uint32_t length = 0;
		while (length < values.size() - left && length < values.size() - right && values[left + length] == values[right + length]) ++length;
		return length;
	}

	template<typename Symbol>
	void check_suffixes(atl::suffix_array const &suffixes, std::vector<Symbol> const &values) {
		auto const expected = sorted_suffixes(values);
		REQUIRE(suffixes.size() == values.size());
		REQUIRE(suffixes.empty() == values.empty());
		REQUIRE(std::ranges::equal(suffixes.positions(), expected));
		REQUIRE(suffixes.ranks().size() == values.size());
		REQUIRE(suffixes.lcp_lengths().size() == (values.empty() ? std::size_t(0) : values.size() - 1));
		for (std::uint32_t rank_index = 0; rank_index < values.size(); ++rank_index) {
			REQUIRE(suffixes.position(rank_index) == expected[rank_index]);
			REQUIRE(suffixes.rank(expected[rank_index]) == rank_index);
			REQUIRE(suffixes.ranks()[expected[rank_index]] == rank_index);
			if (rank_index + 1 < values.size())
				REQUIRE(suffixes.lcp_lengths()[rank_index] == common_prefix(values, expected[rank_index], expected[rank_index + 1]));
		}
	}

	/** @brief Validate the documented LCP-range and caller-side pattern-search recipes. */
	void check_recipes(atl::suffix_array const &suffixes, std::vector<std::uint32_t> const &values, std::mt19937_64 &random) {
		for (std::uint32_t left = 0; left < values.size(); ++left)
			for (std::uint32_t right = 0; right < values.size(); ++right) {
				auto lower = suffixes.rank(left), upper = suffixes.rank(right);
				if (lower > upper) std::swap(lower, upper);
				auto const length = lower == upper ? std::uint32_t(values.size() - left)
												   : *std::min_element(suffixes.lcp_lengths().begin() + lower, suffixes.lcp_lengths().begin() + upper);
				REQUIRE(length == common_prefix(values, left, right));
			}
		for (unsigned probe = 0; probe < 4; ++probe) {
			auto pattern = strings_fuzz::text(random, probe + 1, 5);
			if (probe == 0) pattern.clear();
			if (probe == 1 && !values.empty()) pattern = strings_fuzz::slice(values, values.size() / 2, values.size() - values.size() / 2);
			auto const compare_prefix = [&](std::uint32_t start) {
				for (std::size_t index = 0; index < pattern.size(); ++index) {
					if (index == values.size() - start) return -1;
					if (values[start + index] < pattern[index]) return -1;
					if (pattern[index] < values[start + index]) return 1;
				}
				return 0;
			};
			auto const first = std::lower_bound(suffixes.positions().begin(), suffixes.positions().end(), 0,
												[&](auto start, int) { return compare_prefix(start) < 0; });
			auto const last = std::upper_bound(first, suffixes.positions().end(), 0,
											   [&](int, auto start) { return compare_prefix(start) > 0; });
			std::vector<std::uint32_t> found(first, last);
			std::sort(found.begin(), found.end());
			auto expected = strings_fuzz::positions(values, pattern);
			// The suffix array excludes the empty suffix, including for empty-pattern searches.
			if (pattern.empty()) expected.pop_back();
			REQUIRE(found == expected);
		}
		auto distinct = std::uint64_t(values.size()) * (values.size() + 1) / 2;
		for (auto length : suffixes.lcp_lengths()) distinct -= length;
		REQUIRE(distinct == strings_fuzz::substrings(std::vector<std::vector<std::uint32_t>>{values}).size());
	}
}

TEST_CASE("suffix_array fuzz: shaped texts, ranks, LCP and search recipes", "[strings][fuzz][suffix_array]") {
	atl::suffix_array reused;
	fuzz::sequence([&](auto &random, auto step) {
		auto const values = strings_fuzz::text(random, step, 20);
		reused = atl::suffix_array(values);
		check_suffixes(reused, values);
		check_recipes(reused, values, random);
		check_suffixes(atl::suffix_array(std::span(values)), values);
		if (step % 4 == 0) {
			std::deque<std::uint32_t> const noncontiguous(values.begin(), values.end());
			check_suffixes(atl::suffix_array(noncontiguous), values);
		}
		// Prvalue references through a non-contiguous random-access view.
		auto indices = std::views::iota(std::size_t(0), values.size());
		auto projection = fuzz::reentrant_callback([&] { return values; }, [&](std::size_t index) { return values[index]; });
		check_suffixes(atl::suffix_array(indices, std::ref(projection)), values);
	});
}

TEST_CASE("suffix_array fuzz: character limits, ordered tokens and proxy ranges", "[strings][fuzz][suffix_array]") {
	strings_fuzz::symbol_types([]<typename Symbol> {
		for (auto const &values : strings_fuzz::typed_texts<Symbol>()) {
			check_suffixes(atl::suffix_array(values), values);
			if constexpr (std::same_as<Symbol, char> || std::same_as<Symbol, signed char> || std::same_as<Symbol, unsigned char>
						  || std::same_as<Symbol, char8_t> || std::same_as<Symbol, char16_t> || std::same_as<Symbol, char32_t> || std::same_as<Symbol, wchar_t>) {
				std::basic_string<Symbol> const characters(values.begin(), values.end());
				check_suffixes(atl::suffix_array(characters), values);
				check_suffixes(atl::suffix_array(std::basic_string_view<Symbol>(characters)), values);
			}
		}
	});
	std::vector<std::string> const tokens{"z", "", "abc", "z", "abc", ""};
	check_suffixes(atl::suffix_array(tokens), tokens);
	std::vector<bool> bits{true, false, true, true, false};
	check_suffixes(atl::suffix_array(bits), std::vector<int>{1, 0, 1, 1, 0});
	std::vector<atl::int128> const wide{atl::int128(-1), atl::int128(1) << 90, atl::int128(-1)};
	check_suffixes(atl::suffix_array(wide), wide);
}

TEST_CASE("suffix_array fuzz: allocation sweeps and shorter reconstruction", "[strings][fuzz][allocation]") {
	std::vector<std::int64_t> const compact{2, -1, 2, -1, 0, 2, -1, 2};
	std::vector<std::int64_t> const sparse{0, (std::numeric_limits<std::int64_t>::max)(), 0, (std::numeric_limits<std::int64_t>::lowest)(), 0};
	std::vector<std::string> const tokens{"ab", "a", "ab", "a", "z"};
	auto sweep = [&](auto const &values) {
		atl::suffix_array const source(values);
		for (unsigned operation = 0; operation < 3; ++operation) {
			fuzz::allocation_sweep(
				[] { return atl::suffix_array(std::array{9}); },
				[&](auto &out) {
					if (operation == 0) out = atl::suffix_array(values);
					if (operation == 1) out = atl::suffix_array(source);
					if (operation == 2) out = source;
				},
				[&](auto &out, bool failed) {
					// Vector copy assignment has no aggregate strong guarantee; reconstruct before reading after a failure.
					if (!failed) check_suffixes(out, values);
					out = atl::suffix_array(values);
					check_suffixes(out, values);
					out = atl::suffix_array(std::array{0});
					check_suffixes(out, std::vector{0});
					out = atl::suffix_array{};
					check_suffixes(out, std::vector<int>{});
					check_suffixes(source, values);
				});
		}
	};
	sweep(compact);
	sweep(sparse);
	sweep(tokens);
}
