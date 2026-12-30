#include <atl/strings/lexicographic_order.hpp>
#include <deque>
#include <forward_list>
#include <numeric>
#include "../strings_fuzz_support.hpp"
#include "input_only.hpp"

namespace {
	namespace fuzz = atl_test::fuzz;
	namespace strings_fuzz = atl_test::strings_fuzz;

	/** @brief Stable sort of indices over materialized sequences, comparing symbols directly. */
	template<typename Symbol>
	std::vector<atl::uint32> reference_order(std::vector<std::vector<Symbol>> const &words) {
		std::vector<atl::uint32> order(words.size());
		std::iota(order.begin(), order.end(), 0u);
		std::stable_sort(order.begin(), order.end(), [&](auto left, auto right) {
			return strings_fuzz::less(words[left], words[right]);
		});
		return order;
	}

	template<typename Symbol, typename Range, typename Project = std::identity>
	void check_order(std::vector<std::vector<Symbol>> const &words, Range &&input, Project project = {}) {
		auto const expected = reference_order(words);
		auto const actual = atl::lexicographic_order(input, project);
		REQUIRE(actual == expected);
		REQUIRE(atl::lexicographic_order(input, project) == expected);
		for (std::size_t index = 1; index < actual.size(); ++index) {
			REQUIRE_FALSE(strings_fuzz::less(words[actual[index]], words[actual[index - 1]]));
			if (words[actual[index]] == words[actual[index - 1]]) REQUIRE(actual[index - 1] < actual[index]);
		}
	}
}

TEST_CASE("lexicographic_order fuzz: stable materialized model and radix thresholds", "[strings][fuzz][lexicographic_order]") {
	std::vector<atl::uint32> reused(100, 999);
	fuzz::sequence([&](auto &random, auto step) {
		constexpr std::array<std::size_t, 7> thresholds{0, 1, 31, 32, 33, 64, 80};
		auto const count = thresholds[std::size_t(step % thresholds.size())];
		std::vector<std::vector<signed char>> words(count);
		auto const prefix = strings_fuzz::text(random, step, 8);
		for (std::size_t index = 0; index < count; ++index) {
			auto values = strings_fuzz::text(random, step + index, 8);
			if (step % 4 == 0) values = prefix; // duplicates, including all-empty words
			for (auto symbol : values) words[index].push_back(static_cast<signed char>(int(symbol % 5) - 2));
			if (step % 4 == 1) words[index].insert(words[index].begin(), 16, static_cast<signed char>(-128));
			if (step % 4 == 2 && !words[index].empty())
				words[index].back() = index % 2 == 0 ? (std::numeric_limits<signed char>::lowest)() : (std::numeric_limits<signed char>::max)();
		}
		auto const expected = reference_order(words);
		reused = atl::lexicographic_order(words);
		REQUIRE(reused == expected);
		check_order(words, std::span(words));
		check_order(words, test::input_only(words));
		// Random-access word views, with a forward-only outer collection on alternate steps.
		auto spans = words | std::views::transform([](auto const &values) { return std::span(values); });
		check_order(words, spans);
		if (step % 8 == 0) {
			std::forward_list<std::vector<signed char>> const forward(words.begin(), words.end());
			check_order(words, forward);
		}
		// A noninjective projection deliberately creates more ties, evaluated once per symbol.
		std::vector<std::vector<int>> projected(count);
		for (std::size_t index = 0; index < count; ++index)
			for (auto symbol : words[index]) projected[index].push_back(int(symbol) / 2);
		std::size_t calls = 0;
		auto project = fuzz::reentrant_callback([&] { return std::pair{words.size(), words.empty() ? std::size_t(0) : words.front().size()}; }, [&](signed char symbol) {
			++calls;
			return int(symbol) / 2; });
		REQUIRE(atl::lexicographic_order(words, std::ref(project)) == reference_order(projected));
		REQUIRE(calls == strings_fuzz::total_size(words));
		REQUIRE(words.size() == count);
		reused = atl::lexicographic_order(std::array<std::string_view, 1>{""});
		REQUIRE(reused == std::vector<atl::uint32>{0});
	});
}

TEST_CASE("lexicographic_order fuzz: all symbol types, tokens, strings and proxies", "[strings][fuzz][lexicographic_order]") {
	strings_fuzz::symbol_types([]<typename Symbol> {
		auto const pool = strings_fuzz::typed_texts<Symbol>();
		std::vector<std::vector<Symbol>> words;
		// More than 32 words forces byte radix partitioning, including signed extremes.
		for (std::size_t index = 0; index < 70; ++index) words.push_back(pool[index % pool.size()]);
		check_order(words, words);
		check_order(words, test::input_only(words));
		std::vector<std::deque<Symbol>> noncontiguous;
		for (auto const &values : words) noncontiguous.emplace_back(values.begin(), values.end());
		check_order(words, noncontiguous);
		if constexpr (std::same_as<Symbol, char> || std::same_as<Symbol, signed char> || std::same_as<Symbol, unsigned char>
					  || std::same_as<Symbol, char8_t> || std::same_as<Symbol, char16_t> || std::same_as<Symbol, char32_t> || std::same_as<Symbol, wchar_t>) {
			std::vector<std::basic_string<Symbol>> characters;
			for (auto const &values : words) characters.emplace_back(values.begin(), values.end());
			check_order(words, characters);
			auto views = characters | std::views::transform([](auto const &values) { return std::basic_string_view<Symbol>(values); });
			check_order(words, views);
		}
	});
	std::vector<std::vector<std::string>> const tokens{{"z", "abc"}, {"abc"}, {}, {"z", "abc"}, {""}};
	check_order(tokens, tokens);
	std::vector<std::vector<bool>> const bits{{true, false}, {}, {true}, {false, true}, {true, false}};
	check_order(bits, bits);
	std::vector<std::vector<atl::int128>> const wide{{atl::int128(1) << 90}, {atl::int128(-1)}, {}, {atl::int128(1) << 90}};
	check_order(wide, wide);
}

TEST_CASE("lexicographic_order fuzz: allocation sweeps for byte, wide and single-pass paths", "[strings][fuzz][allocation]") {
	auto sweep = [](auto const &words) {
		auto const expected = reference_order(words);
		for (bool const single_pass : {false, true}) {
			fuzz::allocation_sweep(
				[] { return std::vector<atl::uint32>{99, 98, 97}; },
				[&](auto &out) {
					if (single_pass)
						out = atl::lexicographic_order(test::input_only(words));
					else
						out = atl::lexicographic_order(words);
				},
				[&](auto &out, bool failed) {
					REQUIRE(out == (failed ? std::vector<atl::uint32>{99, 98, 97} : expected));
					out = atl::lexicographic_order(words);
					REQUIRE(out == expected);
					out = atl::lexicographic_order(std::array<std::string_view, 1>{""});
					REQUIRE(out == std::vector<atl::uint32>{0});
					out = atl::lexicographic_order(std::array<std::string_view, 0>{});
					REQUIRE(out.empty());
				});
		}
	};
	std::vector<std::vector<signed char>> bytes(65);
	for (std::size_t index = 0; index < bytes.size(); ++index) {
		bytes[index].assign(20, static_cast<signed char>(-128));
		bytes[index].push_back(static_cast<signed char>(index % 7));
		if (index % 4 == 0) bytes[index].resize(index % 20);
	}
	sweep(bytes);
	sweep(std::vector<std::vector<std::uint64_t>>{{std::uint64_t(1) << 63}, {0}, {}, {0, 1}, {0}});
	sweep(std::vector<std::vector<std::string>>{{"a", "b"}, {"a"}, {}, {"a", "b"}, {"z"}});
}
