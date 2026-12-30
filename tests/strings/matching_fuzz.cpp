#include <atl/strings/matching.hpp>
#include <deque>
#include "../strings_fuzz_support.hpp"

namespace {
	namespace fuzz = atl_test::fuzz;
	namespace strings_fuzz = atl_test::strings_fuzz;

	template<typename Symbol>
	auto reference_borders(std::vector<Symbol> const &values) {
		std::vector<std::uint32_t> result(values.size());
		for (std::size_t end = 1; end <= values.size(); ++end)
			for (std::size_t length = 1; length < end; ++length)
				if (strings_fuzz::slice(values, 0, length) == strings_fuzz::slice(values, end - length, length)) result[end - 1] = std::uint32_t(length);
		return result;
	}

	template<typename Symbol, typename Range, typename Project = std::identity>
	void check_arrays(std::vector<Symbol> const &values, Range &&input, Project project = {}) {
		auto const borders = reference_borders(values);
		std::vector<std::uint32_t> common(values.size());
		for (std::size_t start = 0; start < values.size(); ++start)
			while (start + common[start] < values.size() && values[common[start]] == values[start + common[start]]) ++common[start];
		REQUIRE(atl::border_lengths(input, project) == borders);
		REQUIRE(atl::common_prefix_lengths(input, project) == common);
		REQUIRE(atl::to_border_lengths(std::span(common)) == borders);
		REQUIRE(atl::to_common_prefix_lengths(std::span(borders)) == common);
		if (values.empty()) return;
		std::vector<std::uint32_t> expected_chain, chain;
		for (std::size_t length = values.size(); length-- > 1;)
			if (strings_fuzz::slice(values, 0, length) == strings_fuzz::slice(values, values.size() - length, length)) expected_chain.push_back(std::uint32_t(length));
		for (auto length = borders.back(); length > 0; length = borders[length - 1]) chain.push_back(length);
		REQUIRE(chain == expected_chain);
		std::size_t period = 1;
		for (; period < values.size(); ++period) {
			bool valid = true;
			for (std::size_t index = period; index < values.size(); ++index)
				if (values[index] != values[index - period]) valid = false;
			if (valid) break;
		}
		REQUIRE(values.size() - borders.back() == period);
	}

	template<typename Symbol>
	void check_search(std::vector<Symbol> const &values, std::vector<Symbol> const &pattern) {
		auto const borders = reference_borders(pattern);
		// Unlike the shared naive search (and Aho-Corasick), KMP excludes empty patterns.
		auto const expected = pattern.empty() ? std::vector<std::uint32_t>{} : strings_fuzz::positions(values, pattern);
		REQUIRE(atl::occurrences(values, std::span(pattern), std::span(borders)) == expected);
		std::deque<Symbol> const noncontiguous(values.begin(), values.end());
		REQUIRE(atl::occurrences(noncontiguous, pattern, borders) == expected);
	}
}

TEST_CASE("matching fuzz: direct borders, Z, conversions, periods and all occurrences", "[strings][fuzz][matching]") {
	fuzz::sequence([](auto &random, auto step) {
		auto const values = strings_fuzz::text(random, step);
		check_arrays(values, values);
		auto indices = std::views::iota(std::size_t(0), values.size());
		auto project = fuzz::reentrant_callback([&] { return values; }, [&](std::size_t offset) { return values[offset]; });
		check_arrays(values, indices, std::ref(project));
		auto patterns = strings_fuzz::words(random, step + 1);
		patterns.push_back({});
		patterns.push_back(values);
		for (auto const &pattern : patterns) check_search(values, pattern);
	});
}

TEST_CASE("matching fuzz: all character widths and projected search", "[strings][fuzz][matching]") {
	strings_fuzz::symbol_types([]<typename Symbol> {
		for (auto const &values : strings_fuzz::typed_texts<Symbol>()) {
			check_arrays(values, std::span(values));
			check_search(values, strings_fuzz::slice(values, 0, values.size() / 2));
			if constexpr (std::same_as<Symbol, char> || std::same_as<Symbol, wchar_t> || std::same_as<Symbol, char8_t> || std::same_as<Symbol, char16_t> || std::same_as<Symbol, char32_t>) {
				std::basic_string<Symbol> const characters(values.begin(), values.end());
				check_arrays(values, characters);
				check_arrays(values, std::basic_string_view<Symbol>(characters));
			}
		}
	});
	std::vector<std::string> const tokens{"a", "bb", "a", "bb", "a"};
	check_arrays(tokens, tokens);
	check_search(tokens, std::vector<std::string>{"a", "bb"});
	std::vector<int> const values{0, 1, 0, 1, 0}, pattern{0, 1, 0};
	auto project = fuzz::reentrant_callback([&] { return std::pair{values, pattern}; }, [](int symbol) { return symbol % 2; });
	REQUIRE(atl::occurrences(values, pattern, reference_borders(pattern), std::ref(project)) == std::vector<std::uint32_t>{0, 2});
}

TEST_CASE("matching fuzz: every allocating function retries after failure", "[strings][fuzz][allocation]") {
	std::vector<int> const values{0, 1, 0, 1, 0, 1, 0}, pattern{0, 1, 0};
	auto const borders = reference_borders(values), pattern_borders = reference_borders(pattern);
	auto const common = atl::common_prefix_lengths(values);
	for (int operation = 0; operation < 5; ++operation) {
		auto invoke = [&] {
			switch (operation) {
			case 0:
				return atl::border_lengths(values);
			case 1:
				return atl::common_prefix_lengths(values);
			case 2:
				return atl::to_border_lengths(common);
			case 3:
				return atl::to_common_prefix_lengths(borders);
			default:
				return atl::occurrences(values, pattern, pattern_borders);
			}
		};
		auto const expected = invoke();
		fuzz::allocation_sweep([] { return std::vector<std::uint32_t>{99}; },
							   [&](auto &output) { output = invoke(); },
							   [&](auto &output, bool failed) {
								   REQUIRE(output == (failed ? std::vector<std::uint32_t>{99} : expected));
								   output = invoke();
								   REQUIRE(output == expected);
								   check_arrays(values, values);
								   check_arrays(std::vector<int>{}, std::vector<int>{});
							   });
	}
}
