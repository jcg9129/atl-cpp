// On 32-bit targets GCC 15 at -O3 reports that the memcmp inside std::sort's vector<char8_t> comparisons may read
// up to 2^32 - 1 bytes, more than the largest object. The lengths come from small test words, so this is a false
// positive of GCC's -Wstringop-overread.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic ignored "-Wstringop-overread"
#endif
#include <atl/strings/sorted_dictionary.hpp>
#include <deque>
#include <optional>
#include "../strings_fuzz_support.hpp"
#include "input_only.hpp"

namespace {
	namespace fuzz = atl_test::fuzz;
	namespace strings_fuzz = atl_test::strings_fuzz;

	template<typename Symbol, typename Range, typename Project = std::identity>
	void check_query(atl::sorted_dictionary<Symbol> const &dictionary, std::vector<std::vector<Symbol>> const &sorted, std::vector<Symbol> const &query, Range &&input, Project project = {}) {
		auto const [begin, end] = strings_fuzz::prefix_interval(sorted, query);
		REQUIRE(dictionary.prefix_interval(input, project) == atl::index_interval{begin, end});
	}

	template<typename Symbol>
	void check_dictionary(atl::sorted_dictionary<Symbol> const &dictionary, std::vector<std::vector<Symbol>> const &sorted, std::vector<std::vector<Symbol>> const &queries) {
		REQUIRE(dictionary.size() == sorted.size());
		REQUIRE(dictionary.empty() == sorted.empty());
		for (auto const &query : queries) {
			check_query(dictionary, sorted, query, query);
			check_query(dictionary, sorted, query, std::span(query));
		}
	}

	template<typename Symbol>
	void check_words(std::vector<std::vector<Symbol>> sorted, std::vector<std::vector<Symbol>> queries) {
		std::sort(sorted.begin(), sorted.end());
		queries.push_back({});
		for (auto const &word : sorted)
			for (std::size_t length = 0; length <= word.size(); ++length) queries.push_back(strings_fuzz::slice(word, 0, length));
		atl::sorted_dictionary const dictionary(sorted);
		check_dictionary(dictionary, sorted, queries);
		atl::sorted_dictionary const streamed{test::input_only(sorted)};
		check_dictionary(streamed, sorted, queries);
		// Moving must transfer the RMQ's borrowed views, including after replacing a larger dictionary.
		auto moved = atl::sorted_dictionary(sorted);
		moved = atl::sorted_dictionary(std::vector<std::vector<Symbol>>{{}});
		check_dictionary(moved, std::vector<std::vector<Symbol>>{{}}, queries);
		moved = atl::sorted_dictionary(sorted);
		check_dictionary(moved, sorted, queries);
	}
}

TEST_CASE("sorted_dictionary fuzz: scanned prefix intervals including insertion positions", "[strings][fuzz][sorted_dictionary]") {
	fuzz::sequence([](auto &random, auto step) {
		auto words = strings_fuzz::words(random, step);
		auto queries = strings_fuzz::words(random, step + 3);
		queries.push_back(strings_fuzz::text(random, step + 5));
		if (step % 17 == 0) words.insert(words.end(), 20, std::vector<std::uint32_t>{0, 1});
		check_words(words, queries);
		std::sort(words.begin(), words.end());
		auto build_project = fuzz::reentrant_callback([&] { return words; }, [](std::uint32_t symbol) { return symbol; });
		atl::sorted_dictionary const projected(words | std::views::all, std::ref(build_project));
		for (auto const &query : queries) {
			auto offsets = std::views::iota(std::size_t(0), query.size());
			auto query_project = fuzz::reentrant_callback([&] { return std::pair{projected.size(), query}; }, [&](std::size_t offset) { return query[offset]; });
			check_query(projected, words, query, offsets, std::ref(query_project));
		}
	});
}

TEST_CASE("sorted_dictionary fuzz: signed ordering, character ranges and owned token words", "[strings][fuzz][sorted_dictionary]") {
	strings_fuzz::symbol_types([]<typename Symbol> {
		auto const samples = strings_fuzz::typed_texts<Symbol>();
		check_words(samples, samples);
		if constexpr (std::same_as<Symbol, char> || std::same_as<Symbol, wchar_t> || std::same_as<Symbol, char8_t> || std::same_as<Symbol, char16_t> || std::same_as<Symbol, char32_t>) {
			auto sorted = samples;
			std::sort(sorted.begin(), sorted.end()); // numeric Symbol ordering, also for signed char
			std::vector<std::basic_string<Symbol>> characters;
			for (auto const &word : sorted) characters.emplace_back(word.begin(), word.end());
			atl::sorted_dictionary const dictionary(characters);
			for (auto const &word : characters) {
				std::vector<Symbol> const query(word.begin(), word.end());
				check_query(dictionary, sorted, query, word);
				check_query(dictionary, sorted, query, std::basic_string_view<Symbol>(word));
			}
		}
	});
	std::vector<std::vector<std::string>> const tokens{{}, {"a"}, {"a", "bb"}, {"a", "bb"}, {"z"}};
	auto owned = tokens;
	atl::sorted_dictionary const moved_symbols(std::move(owned));
	check_dictionary(moved_symbols, tokens, tokens);
	std::deque<std::deque<std::string>> const noncontiguous{{}, {"a"}, {"a", "bb"}, {"a", "bb"}, {"z"}};
	atl::sorted_dictionary const dictionary(noncontiguous);
	for (auto const &query : noncontiguous) check_query(dictionary, tokens, std::vector<std::string>(query.begin(), query.end()), query);
}

TEST_CASE("sorted_dictionary fuzz: construction allocation failures preserve source and permit retry", "[strings][fuzz][allocation]") {
	std::vector<std::vector<int>> const words{{}, {}, {0}, {0, 1}, {0, 1}, {0, 1, 2}, {1}, {2, 0}, {3}};
	for (bool const single_pass : {false, true}) {
		fuzz::allocation_sweep([] { return std::optional<atl::sorted_dictionary<int>>{}; },
							   [&](auto &dictionary) {
								   if (single_pass)
									   dictionary.emplace(test::input_only(words));
								   else
									   dictionary.emplace(words);
							   },
							   [&](auto &dictionary, bool failed) {
								   REQUIRE(dictionary.has_value() == !failed);
								   dictionary.emplace(words);
								   check_dictionary(*dictionary, words, words);
								   dictionary.emplace(std::vector<std::vector<int>>{{}});
								   check_dictionary(*dictionary, std::vector<std::vector<int>>{{}}, words);
								   dictionary.emplace(std::vector<std::vector<int>>{});
								   check_dictionary(*dictionary, std::vector<std::vector<int>>{}, words);
							   });
	}
	// prefix_interval is the only lookup API; it allocates no storage, and there is no comparator parameter.
	atl::sorted_dictionary const dictionary(words);
	REQUIRE_FALSE(audit_allocations::fails_after(0, [&] { (void)dictionary.prefix_interval(std::array{0}); }));
}
