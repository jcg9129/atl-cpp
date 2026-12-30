#include <atl/strings/palindrome_lengths.hpp>
#include <atl/strings/palindromic_tree.hpp>
#include <deque>
#include <set>
#include "../strings_fuzz_support.hpp"
#include "input_only.hpp"

namespace {
	namespace fuzz = atl_test::fuzz;
	namespace strings_fuzz = atl_test::strings_fuzz;
	using palindrome_word = std::vector<std::uint32_t>;
	constexpr std::size_t palindrome_alphabet = (std::numeric_limits<std::uint32_t>::max)();
	using palindrome_tree = atl::palindromic_tree<palindrome_alphabet>;

	template<typename Symbol>
	bool palindrome(std::vector<Symbol> const &values, std::size_t left, std::size_t right) {
		while (right - left > 1) {
			if (values[left] != values[right - 1]) return false;
			++left;
			--right;
		}
		return true;
	}

	template<typename Symbol>
	std::vector<Symbol> longest_suffix(std::vector<Symbol> const &values, bool proper = false) {
		for (std::size_t left = proper && !values.empty() ? 1u : 0u; left <= values.size(); ++left)
			if (palindrome(values, left, values.size())) return strings_fuzz::slice(values, left, values.size() - left);
		return {};
	}

	template<typename Symbol>
	void check_lengths(atl::palindrome_lengths const &lengths, std::vector<Symbol> const &values) {
		REQUIRE(lengths.size() == values.size());
		REQUIRE(lengths.empty() == values.empty());
		std::vector<std::uint32_t> odd(values.size()), even(values.size());
		std::uint64_t total = 0, folded = 0;
		std::uint32_t longest = 0, folded_longest = 0;
		for (std::uint32_t left = 0; left <= values.size(); ++left)
			for (std::uint32_t right = left; right <= values.size(); ++right) {
				bool const expected = palindrome(values, left, right);
				REQUIRE(lengths.is_palindrome(left, right) == expected);
				if (!expected || right == left) continue;
				++total;
				auto const length = right - left;
				longest = (std::max)(longest, length);
				if (length % 2 == 1)
					odd[left + length / 2] = (std::max)(odd[left + length / 2], length);
				else
					even[left + length / 2] = (std::max)(even[left + length / 2], length);
			}
		for (std::uint32_t center = 0; center < values.size(); ++center) {
			REQUIRE(lengths.odd_length(center) == odd[center]);
			folded += (lengths.odd_length(center) + 1) / 2;
			folded_longest = (std::max)(folded_longest, lengths.odd_length(center));
			if (center > 0) {
				REQUIRE(lengths.even_length(center) == even[center]);
				folded += lengths.even_length(center) / 2;
				folded_longest = (std::max)(folded_longest, lengths.even_length(center));
			}
		}
		REQUIRE(folded == total);
		REQUIRE(folded_longest == longest);
	}

	auto palindrome_counts(std::vector<palindrome_word> const &words) {
		std::map<palindrome_word, std::uint64_t> counts;
		for (auto const &word : words)
			for (std::size_t left = 0; left < word.size(); ++left)
				for (std::size_t right = left + 1; right <= word.size(); ++right)
					if (palindrome(word, left, right)) ++counts[strings_fuzz::slice(word, left, right - left)];
		return counts;
	}

	std::optional<std::uint32_t> locate(palindrome_tree const &tree, palindrome_word const &value) {
		std::optional current{value.size() % 2 == 1 ? tree.odd_root() : tree.even_root()};
		for (std::size_t index = value.size() / 2; current && index < value.size(); ++index) current = tree.walk(*current, value[index]);
		return current;
	}

	std::uint32_t checked_location(palindrome_tree const &tree, palindrome_word const &value) {
		auto const handle = locate(tree, value);
		REQUIRE(handle);
		REQUIRE(*handle < tree.node_count());
		return *handle;
	}

	void check_tree(palindrome_tree const &tree, std::vector<palindrome_word> const &words) {
		auto const counts = palindrome_counts(words);
		REQUIRE(tree.node_count() == counts.size() + 2);
		REQUIRE(tree.palindrome_count() == counts.size());
		REQUIRE(tree.length(tree.odd_root()) == -1);
		REQUIRE(tree.length(tree.even_root()) == 0);
		REQUIRE(tree.suffix_link(tree.even_root()) == tree.odd_root());
		REQUIRE(tree.palindromic_suffix_count(tree.odd_root()) == 0);
		REQUIRE(tree.palindromic_suffix_count(tree.even_root()) == 0);
		auto const occurrences = tree.occurrence_counts();
		auto const series = tree.series_links();
		REQUIRE(occurrences.size() == tree.node_count());
		REQUIRE(series.size() == tree.node_count());
		REQUIRE(series[tree.odd_root()] == tree.odd_root());
		REQUIRE(series[tree.even_root()] == tree.even_root());
		std::vector<palindrome_word> spelled(tree.node_count());
		std::set<std::uint32_t> seen;
		for (auto const &[value, count] : counts) {
			auto const handle = locate(tree, value);
			REQUIRE(handle);
			REQUIRE(*handle >= 2);
			REQUIRE(*handle < tree.node_count());
			REQUIRE(seen.insert(*handle).second);
			spelled[*handle] = value;
			REQUIRE(tree.length(*handle) == std::int32_t(value.size()));
			REQUIRE(tree.symbol(*handle) == value.front());
			REQUIRE(occurrences[*handle] == count); // root occurrence remainders are unspecified
			auto const parent = value.size() == 1 ? tree.odd_root() : checked_location(tree, strings_fuzz::slice(value, 1, value.size() - 2));
			REQUIRE(tree.parent(*handle) == parent);
			REQUIRE(tree.parent(*handle) < *handle);
			auto const proper = longest_suffix(value, true);
			REQUIRE(tree.suffix_link(*handle) == checked_location(tree, proper));
			REQUIRE(tree.suffix_link(*handle) < *handle);
			std::size_t suffixes = 0;
			for (std::size_t left = 0; left < value.size(); ++left)
				if (palindrome(value, left, value.size())) ++suffixes;
			REQUIRE(tree.palindromic_suffix_count(*handle) == suffixes);
			auto candidate = proper;
			auto const difference = value.size() - proper.size();
			while (!candidate.empty()) {
				auto const next = longest_suffix(candidate, true);
				if (candidate.size() - next.size() != difference) break;
				candidate = next;
			}
			REQUIRE(series[*handle] == checked_location(tree, candidate));
		}
		for (std::uint32_t handle = 0; handle < tree.node_count(); ++handle) {
			std::map<std::uint32_t, std::uint32_t> expected, found;
			for (std::uint32_t child = 2; child < tree.node_count(); ++child) {
				auto const &value = spelled[child];
				bool const matches = handle == tree.odd_root() ? value.size() == 1 : value.size() == spelled[handle].size() + 2 && strings_fuzz::slice(value, 1, value.size() - 2) == spelled[handle];
				if (matches) expected.emplace(value.front(), child);
			}
			auto visit = fuzz::reentrant_callback([&] { return tree.node_count(); }, [&](std::uint32_t symbol, std::uint32_t child) {
				REQUIRE(tree.walk(handle, symbol) == child);
				REQUIRE(found.emplace(symbol, child).second); });
			tree.for_each_child(handle, std::ref(visit));
			REQUIRE(found == expected);
			for (std::uint32_t symbol = 0; symbol < 3; ++symbol) REQUIRE(tree.walk(handle, symbol).has_value() == expected.contains(symbol));
			REQUIRE_FALSE(tree.walk(handle, -1));
			REQUIRE_FALSE(tree.walk(handle, std::uint64_t(1) << 32));
		}
	}
}

TEST_CASE("palindromes fuzz: all substrings, online suffixes and generalized occurrence counts", "[strings][fuzz][palindromes]") {
	fuzz::sequence([](auto &random, auto step) {
		auto const values = strings_fuzz::text(random, step, 10);
		atl::palindrome_lengths lengths(values);
		check_lengths(lengths, values);
		lengths = atl::palindrome_lengths(std::array{1});
		check_lengths(lengths, std::vector<int>{1});
		lengths = atl::palindrome_lengths();
		check_lengths(lengths, std::vector<int>{});
		palindrome_tree tree;
		tree.reserve(values.size());
		palindrome_word prefix;
		for (auto symbol : values) {
			prefix.push_back(symbol);
			auto const last = tree.extend(symbol);
			REQUIRE(tree.last() == last);
			REQUIRE(locate(tree, longest_suffix(prefix)) == last);
			if (prefix.size() == values.size() / 2) check_tree(tree, {prefix});
		}
		check_tree(tree, {values}); // queries also work before finish_word
		auto const last = tree.last();
		REQUIRE(tree.finish_word() == last);
		REQUIRE(tree.last() == tree.even_root());
		REQUIRE(tree.insert(test::input_only(values)) == last); // duplicate words share nodes
		auto const other = strings_fuzz::text(random, step + 1, 8);
		tree.insert(std::span(other));
		check_tree(tree, {values, values, other});
		tree.clear();
		check_tree(tree, {});
		tree.insert(std::array{1, 1});
		check_tree(tree, {{1, 1}});
	});
}

TEST_CASE("palindromes fuzz: equality-only ranges, projections and character boundaries", "[strings][fuzz][palindromes]") {
	strings_fuzz::symbol_types([]<typename Symbol> {
		for (auto const &values : strings_fuzz::typed_texts<Symbol>()) {
			check_lengths(atl::palindrome_lengths(std::span(values)), values);
			std::deque<Symbol> const noncontiguous(values.begin(), values.end());
			check_lengths(atl::palindrome_lengths(noncontiguous), values);
			auto offsets = std::views::iota(std::size_t(0), values.size());
			auto project = fuzz::reentrant_callback([&] { return values; }, [&](std::size_t offset) { return values[offset]; });
			check_lengths(atl::palindrome_lengths(offsets, std::ref(project)), values);
			palindrome_word encoded;
			for (auto symbol : values) encoded.push_back(symbol == (std::numeric_limits<Symbol>::max)() ? 1u : 0u);
			auto encode = fuzz::reentrant_callback([&] { return values; }, [](Symbol symbol) { return symbol == (std::numeric_limits<Symbol>::max)() ? 1u : 0u; });
			palindrome_tree tree;
			tree.insert(test::input_only(values), std::ref(encode));
			check_tree(tree, {encoded});
			if constexpr (std::same_as<Symbol, char> || std::same_as<Symbol, wchar_t> || std::same_as<Symbol, char8_t> || std::same_as<Symbol, char16_t> || std::same_as<Symbol, char32_t>) {
				std::basic_string<Symbol> const characters(values.begin(), values.end());
				check_lengths(atl::palindrome_lengths(characters), values);
				check_lengths(atl::palindrome_lengths(std::basic_string_view<Symbol>(characters)), values);
				tree.clear();
				tree.insert(std::basic_string_view<Symbol>(characters), std::ref(encode));
				check_tree(tree, {encoded});
			}
		}
	});
	std::vector<std::string> const tokens{"a", "bb", "a", "a", "bb", "a"};
	check_lengths(atl::palindrome_lengths(tokens), tokens);
	palindrome_tree continued;
	continued.extend(0);
	continued.insert(std::array{1, 1, 0}); // insert continues an unfinished word
	check_tree(continued, {{0, 1, 1, 0}});
	palindrome_tree extremes;
	extremes.insert(std::array<std::uint32_t, 3>{std::uint32_t(palindrome_alphabet - 1), 0, std::uint32_t(palindrome_alphabet - 1)});
	check_tree(extremes, {{std::uint32_t(palindrome_alphabet - 1), 0, std::uint32_t(palindrome_alphabet - 1)}});
	std::vector<bool> bits{true, false, false, true};
	check_lengths(atl::palindrome_lengths(bits), std::vector<int>{1, 0, 0, 1});
}

TEST_CASE("palindromes fuzz: allocating entry points recover according to their contracts", "[strings][fuzz][allocation]") {
	palindrome_word const values{0, 1, 0, 0, 1, 0};
	palindrome_tree source;
	source.insert(values);
	for (int operation = 0; operation < 9; ++operation) {
		fuzz::allocation_sweep([&] { return operation == 7 ? palindrome_tree() : source; }, [&](auto &tree) {
			switch (operation) {
			case 0: tree.extend(2); break;
			case 1: tree.insert(test::input_only(values)); break;
			case 2: tree.reserve(200); break;
			case 3: (void)tree.occurrence_counts(); break;
			case 4: (void)tree.series_links(); break;
			case 5: tree.for_each_child(tree.odd_root(), [](auto, auto) {}); break;
			case 6: { auto copied = tree; (void)copied; break; }
			case 7: tree = source; break;
			default: { palindrome_tree constructed; (void)constructed; break; }
			} }, [&](auto &tree, bool failed) {
			if (operation >= 2 && operation != 7 && (operation != 2 || !failed)) check_tree(tree, {values});
			if (!failed && operation == 0) check_tree(tree, {values, {2}});
			if (!failed && operation == 1) check_tree(tree, {values, values});
			if (!failed && operation == 7) check_tree(tree, {values});
			// Mutating allocation failures require clear or replacement before querying.
			tree.clear();
			tree.insert(test::input_only(values));
			check_tree(tree, {values});
			tree.clear();
			check_tree(tree, {}); });
	}
	atl::palindrome_lengths const length_source(values);
	for (int operation = 0; operation < 3; ++operation) {
		fuzz::allocation_sweep([] { return atl::palindrome_lengths(); }, [&](auto &lengths) {
			if (operation == 0) lengths = atl::palindrome_lengths(values);
			else if (operation == 1) { auto copied = length_source; (void)copied; }
			else lengths = length_source; }, [&](auto &lengths, bool failed) {
			if (!failed && operation != 1) check_lengths(lengths, values);
			lengths = atl::palindrome_lengths(values);
			check_lengths(lengths, values);
			lengths = atl::palindrome_lengths();
			check_lengths(lengths, palindrome_word{}); });
	}
}
