#include <atl/strings/aho_corasick.hpp>
#include <atl/strings/dense_transitions.hpp>
#include <atl/strings/lexicographic_order.hpp>
#include <atl/strings/lyndon.hpp>
#include <atl/strings/matching.hpp>
#include <atl/strings/palindrome_lengths.hpp>
#include <atl/strings/palindromic_tree.hpp>
#include <atl/strings/sorted_dictionary.hpp>
#include <atl/strings/static_trie.hpp>
#include <atl/strings/suffix_array.hpp>
#include <atl/strings/suffix_automaton.hpp>
#include <atl/strings/suffix_tree.hpp>
#include <atl/strings/trie.hpp>
#include <algorithm>
#include <array>
#include <catch2/catch.hpp>
#include <compare>
#include <cstddef>
#include <functional>
#include <memory>
#include <ranges>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace {
	struct counted_symbol {
		static inline std::size_t copies = 0; ///< Copy and relocation count.
		int value;							  ///< Numeric symbol value.

		explicit counted_symbol(int v) : value(v) {}

		counted_symbol(counted_symbol const &other) : value(other.value) { ++copies; }

		counted_symbol &operator=(counted_symbol const &) = delete;
		auto operator<=>(counted_symbol const &) const = default;
	};

	struct comparison_proxy {
		std::weak_ptr<int> left;  ///< First comparison operand.
		std::weak_ptr<int> right; ///< Second comparison operand.

		operator bool() const { return *std::shared_ptr<int>(left) < *std::shared_ptr<int>(right); }
	};

	struct proxy_symbol {
		std::shared_ptr<int> value; ///< Owned comparison operand.

		bool operator==(proxy_symbol const &other) const { return *value == *other.value; }

		auto operator<=>(proxy_symbol const &other) const { return *value <=> *other.value; }

		comparison_proxy operator<(proxy_symbol const &other) const { return {value, other.value}; }
	};
}

TEST_CASE("strings audit: moved suffix automata have reusable empty roots", "[strings][audit]") {
	atl::suffix_automaton<3> source;
	source.insert(std::array{1, 2, 1});
	source.extend(2);
	auto const states = source.state_count();
	atl::suffix_automaton<3> target(std::move(source));
	REQUIRE(target.state_count() == states);
	REQUIRE(target.length(target.last()) == 1);
	auto const check_empty = [](auto &automaton) {
		REQUIRE(automaton.state_count() == 1);
		REQUIRE(automaton.transition_count() == 0);
		REQUIRE(automaton.last() == automaton.root());
		REQUIRE(automaton.terminals().size() == 1);
		REQUIRE(automaton.terminals()[0]);
		REQUIRE(automaton.contains(std::array<int, 0>{}));
		REQUIRE(!automaton.contains(std::array{1}));
		REQUIRE(automaton.occurrence_counts() == std::vector<atl::uint64>{0});
		REQUIRE(automaton.finish_word() == automaton.root());
		automaton.extend(0);
		automaton.finish_word();
		REQUIRE(automaton.contains(std::array{0}));
		REQUIRE(automaton.terminals()[*automaton.walk(0, 0)]);
	};
	check_empty(source);
	source = std::move(target);
	REQUIRE(source.state_count() == states);
	check_empty(target);
	auto *same = &source;
	source = std::move(*same);
	check_empty(source);
	source = target;
	REQUIRE(source.contains(std::array{0}));
}

TEST_CASE("strings audit: moved suffix trees have reusable empty roots", "[strings][audit]") {
	atl::suffix_tree<3> source;
	source.insert(std::array{1, 2, 1});
	source.extend(2);
	auto const nodes = source.node_count();
	atl::suffix_tree<3> target(std::move(source));
	REQUIRE(target.node_count() == nodes);
	REQUIRE(target.size() == 4);
	REQUIRE(target.finish_word() == 1);
	auto const check_empty = [](auto &tree) {
		REQUIRE(tree.node_count() == 1);
		REQUIRE(tree.word_count() == 0);
		REQUIRE(tree.size() == 0);
		REQUIRE(!tree.walk(tree.root(), 1));
		REQUIRE(tree.occurrence_counts() == std::vector<atl::uint64>{0});
		REQUIRE(tree.finish_word() == 0);
		REQUIRE(tree.word(0).empty());
		tree.extend(0);
		REQUIRE(tree.finish_word() == 1);
		REQUIRE(std::ranges::equal(tree.word(1), std::array{0}));
		REQUIRE(tree.insert(std::array{1, 0}) == 2);
	};
	check_empty(source);
	auto const sealed_nodes = target.node_count();
	source = std::move(target);
	REQUIRE(source.node_count() == sealed_nodes);
	check_empty(target);
	auto *same = &source;
	source = std::move(*same);
	check_empty(source);
	source = target;
	REQUIRE(source.word_count() == target.word_count());
}

TEST_CASE("strings audit: suffix tree can insert its own word and subspans", "[strings][audit]") {
	atl::suffix_tree<3> tree;
	std::array const word{1, 2};
	tree.insert(word);
	for (int repeat = 0; repeat < 8; ++repeat) {
		auto const index = tree.insert(tree.word(0));
		REQUIRE(std::ranges::equal(tree.word(index), word));
	}
	tree.extend(0);
	auto const index = tree.insert(tree.word(0).subspan(1));
	REQUIRE(std::ranges::equal(tree.word(index), std::array{0, 2}));
	auto const projected = tree.insert(tree.word(0), [](atl::uint32 const &v) { return (v + 1) % 3; });
	REQUIRE(std::ranges::equal(tree.word(projected), std::array{2, 0}));
	tree.reserve(1024);
	REQUIRE(std::ranges::equal(tree.word(0), word)); // reacquire the span after reserve
	// Views over the tree's own words, across growth of its text.
	atl::suffix_tree<3> grown;
	grown.insert(word);
	for (int repeat = 0; repeat < 8; ++repeat) {
		auto const reversed = grown.insert(grown.word(0) | std::views::reverse);
		REQUIRE(std::ranges::equal(grown.word(reversed), std::array{2, 1}));
	}
}

TEST_CASE("strings audit: nested unary words avoid cubic continuation scans", "[strings][audit]") {
	constexpr std::size_t count = 4096;
	std::string const text(count, 'a');
	std::vector<std::string_view> words;
	words.reserve(count);
	for (std::size_t length = count; length != 0; --length) words.emplace_back(text.data(), length);
	atl::static_trie<128> const tree(words);
	REQUIRE(tree.node_count() == count + 1);
	REQUIRE(tree.size() == count);
	auto node = tree.root();
	for (std::size_t depth = 1; depth <= count; ++depth) {
		auto const child = tree.walk(node, 'a');
		REQUIRE(child.has_value());
		node = *child;
		REQUIRE(tree.word_count(node) == 1);
		REQUIRE(tree.prefix_count(node) == count - depth + 1);
	}
}

TEST_CASE("strings audit: projected materialization has linear relocation work", "[strings][audit]") {
	constexpr std::size_t count = 1024;
	std::vector<std::array<int, 1>> words(count);
	counted_symbol::copies = 0;
	auto const order = atl::lexicographic_order(words, [](int v) { return counted_symbol(v); });
	REQUIRE(order.size() == count);
	REQUIRE(counted_symbol::copies < 8 * count);
	for (std::size_t i = 0; i < count; ++i) REQUIRE(order[i] == i);
	// Exercise the owning, movable-word branch without an upfront reservation.
	std::vector<counted_symbol> out;
	std::identity proj;
	counted_symbol::copies = 0;
	for (std::size_t i = 0; i < count; ++i) {
		std::vector<counted_symbol> word;
		word.emplace_back(int(i));
		atl::detail::append_projected(out, std::move(word), proj);
	}
	REQUIRE(out.size() == count);
	REQUIRE(counted_symbol::copies < 8 * count);
}

TEST_CASE("strings audit: projections into prvalue elements", "[strings][audit]") {
	{ // A trivially copyable symbol projected from a prvalue element is copied out.
		auto records = std::views::iota(0, 2) | std::views::transform([](int i) { return std::array<int, 1>{i}; });
		auto first_of = [](std::array<int, 1> const &r) -> int const & { return r[0]; };
		STATIC_REQUIRE(!std::is_reference_v<decltype(atl::detail::symbol_at(first_of, std::ranges::begin(records), 0))>);
		REQUIRE(atl::detail::symbol_at(first_of, std::ranges::begin(records), 1) == 1);
	}
	{ // A projection into stable storage keeps its reference: no copy per symbol read.
		std::vector<std::string> const vocabulary{"x", "y"};
		auto indices = std::views::iota(0, 2);
		auto entry = [&](int i) -> std::string const & { return vocabulary[std::size_t(i)]; };
		STATIC_REQUIRE(std::is_lvalue_reference_v<decltype(atl::detail::symbol_at(entry, std::ranges::begin(indices), 1))>);
		auto const first = std::ranges::begin(indices);
		REQUIRE(&atl::detail::symbol_at(entry, first, 1) == &vocabulary[1]);
	}
	std::array const data{2, 1, 2, 1, 2};
	auto text = std::views::iota(std::size_t(0), data.size()) | std::views::transform([&](std::size_t i) { return std::vector<int>{data[i]}; });
	auto project = [](std::vector<int> const &v) -> int const & { return v.front(); };
	REQUIRE(atl::border_lengths(text, project) == atl::border_lengths(data));
	REQUIRE(atl::common_prefix_lengths(text, project) == atl::common_prefix_lengths(data));
	REQUIRE(atl::occurrences(text, text, atl::border_lengths(text, project), project) == std::vector<atl::uint32>{0});
	atl::palindrome_lengths const projected_palindromes(text, project);
	atl::palindrome_lengths const expected_palindromes(data);
	for (atl::uint32 i = 0; i < data.size(); ++i) {
		REQUIRE(projected_palindromes.odd_length(i) == expected_palindromes.odd_length(i));
		if (i != 0) REQUIRE(projected_palindromes.even_length(i) == expected_palindromes.even_length(i));
	}
	REQUIRE(atl::lyndon_factorization(text, project) == atl::lyndon_factorization(data));
	REQUIRE(atl::minimal_rotation_index(text, project) == atl::minimal_rotation_index(data));
	std::vector words{std::vector{2, 1, 2, 1, 2}, std::vector{2, 2}};
	atl::sorted_dictionary dictionary(words);
	REQUIRE(dictionary.prefix_interval(text, project) == atl::index_interval{0, 1});
	std::array<std::array<unsigned char, 1>, 1> const byte_words{{{7}}};
	atl::sorted_dictionary byte_dictionary(byte_words);
	auto query = std::views::iota(0, 1) | std::views::transform([](int) { return std::vector<unsigned char>{7}; });
	auto byte_project = [](auto const &v) -> unsigned char const & { return v.front(); };
	REQUIRE(byte_dictionary.prefix_interval(query, byte_project) == atl::index_interval{0, 1});
	auto word_views = std::views::iota(0, 2) | std::views::transform([&](int) { return text; });
	REQUIRE(atl::lexicographic_order(word_views, project) == std::vector<atl::uint32>{0, 1});
}

TEST_CASE("strings audit: lvalue symbol access retains references without copies", "[strings][audit]") {
	std::vector<counted_symbol> text;
	text.emplace_back(1);
	text.emplace_back(0);
	text.emplace_back(1);
	std::identity proj;
	STATIC_REQUIRE(std::is_same_v<decltype(atl::detail::symbol_at(proj, text.begin(), 0)), counted_symbol &>);
	counted_symbol::copies = 0;
	REQUIRE(atl::border_lengths(text).back() == 1);
	REQUIRE(atl::common_prefix_lengths(text).back() == 1);
	REQUIRE(atl::palindrome_lengths(text).size() > 0);
	REQUIRE(atl::minimal_rotation_index(text) == 1);
	REQUIRE(!atl::lyndon_factorization(text).empty());
	REQUIRE(counted_symbol::copies == 0);
}

TEST_CASE("strings audit: visitors receive the promised values", "[strings][audit]") {
	std::size_t calls = 0;
	auto pairs = [&](atl::uint32 &&symbol, atl::uint32 &&target) {
		REQUIRE(symbol == 1);
		REQUIRE(target != 0);
		++calls;
	};
	STATIC_REQUIRE(atl::child_visitor<decltype(pairs)>);
	atl::trie<2> trie;
	trie.insert(std::array{1});
	trie.for_each_child(trie.root(), pairs);
	atl::palindromic_tree<2> palindromes;
	palindromes.extend(1);
	palindromes.for_each_child(palindromes.odd_root(), pairs);
	atl::suffix_automaton<2> automaton;
	automaton.extend(1);
	automaton.for_each_transition(automaton.root(), pairs);
	atl::suffix_tree<2> tree;
	tree.extend(1);
	tree.for_each_child(tree.root(), [&](atl::uint32 &&target) {
		REQUIRE(target != 0);
		++calls;
	});
	REQUIRE(calls == 4);
}

TEST_CASE("strings audit: cv bool avoids unsigned conversion", "[strings][audit]") {
	STATIC_REQUIRE(!atl::detail::is_mixed_sign_integral_pair<bool volatile, int>);
	STATIC_REQUIRE(!atl::detail::is_mixed_sign_integral_pair<int, bool const>);
	STATIC_REQUIRE(!atl::detail::is_mixed_sign_integral_pair<bool const volatile, long long>);
}

TEST_CASE("strings audit: suffix compression consumes comparison proxies while alive", "[strings][audit]") {
	atl::suffix_array const suffixes(std::array{1, 0}, [](int v) { return proxy_symbol{std::make_shared<int>(v)}; });
	REQUIRE(suffixes.position(0) == 1);
	REQUIRE(suffixes.lcp_lengths()[0] == 0);
}

TEST_CASE("strings audit: dense table columns retain size_t width", "[strings][audit]") {
	using accessor = atl::uint32 (atl::dense_transitions::*)(atl::uint32, std::size_t) const;
	STATIC_REQUIRE(std::is_same_v<decltype(&atl::dense_transitions::operator()), accessor>);
	atl::dense_transitions const table({0, 0}, 2);
	REQUIRE(table(0, std::size_t(1)) == 0);
}

TEST_CASE("strings audit: automaton transition domain is independent of states", "[strings][audit]") {
	atl::suffix_automaton<256> automaton;
	for (unsigned i = 0; i < 129; ++i) automaton.extend(i);
	REQUIRE(automaton.state_count() == 130);
	REQUIRE(automaton.transition_count() == 257);
}

TEST_CASE("strings audit: suffix sorting recurses on repeated LMS substrings", "[strings][audit]") {
	std::string const text = "mmiissiissiippii";
	atl::suffix_array const suffixes(text);
	std::vector<atl::uint32> expected(text.size());
	for (std::size_t i = 0; i < text.size(); ++i) expected[i] = atl::uint32(i);
	std::ranges::sort(expected, [&](atl::uint32 a, atl::uint32 b) {
		return std::string_view(text).substr(a) < std::string_view(text).substr(b);
	});
	for (std::size_t i = 0; i < text.size(); ++i) REQUIRE(suffixes.position(atl::uint32(i)) == expected[i]);
}
