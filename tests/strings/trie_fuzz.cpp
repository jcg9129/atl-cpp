#include <atl/strings/static_trie.hpp>
#include <atl/strings/trie.hpp>
#include <optional>
#include <set>
#include "../strings_fuzz_support.hpp"
#include "input_only.hpp"

namespace {
	namespace fuzz = atl_test::fuzz;
	namespace strings_fuzz = atl_test::strings_fuzz;
	using trie_word_value = std::vector<std::uint32_t>;
	using trie_multiset = std::map<trie_word_value, std::size_t>;
	constexpr std::size_t trie_alphabet = (std::numeric_limits<std::uint32_t>::max)();

	auto all_prefixes(std::vector<trie_word_value> const &words) {
		std::set<trie_word_value> prefixes{{}};
		for (auto const &word : words)
			for (std::size_t length = 0; length <= word.size(); ++length) prefixes.insert(strings_fuzz::slice(word, 0, length));
		return prefixes;
	}

	std::size_t multiplicity(trie_multiset const &model, trie_word_value const &word) {
		auto const found = model.find(word);
		return found == model.end() ? 0 : found->second;
	}

	std::size_t prefix_total(trie_multiset const &model, trie_word_value const &query) {
		std::size_t total = 0;
		for (auto const &[word, count] : model)
			if (strings_fuzz::starts_with(word, query)) total += count;
		return total;
	}

	template<typename Dictionary, typename Range, typename Project = std::identity>
	void check_query(Dictionary const &dictionary, trie_multiset const &model, trie_word_value const &query, Range &&input, Project project = {}) {
		REQUIRE(dictionary.count(input, project) == multiplicity(model, query));
		REQUIRE(dictionary.contains(input, project) == (multiplicity(model, query) != 0));
		REQUIRE(dictionary.count_with_prefix(input, project) == prefix_total(model, query));
	}

	void check_dynamic(atl::trie<trie_alphabet> const &dictionary, trie_multiset const &model, std::map<trie_word_value, std::uint32_t> const &handles, trie_word_value const &query) {
		REQUIRE(dictionary.size() == prefix_total(model, {}));
		REQUIRE(dictionary.empty() == (dictionary.size() == 0));
		REQUIRE(dictionary.node_count() == handles.size());
		check_query(dictionary, model, query, test::input_only(query));
		REQUIRE(dictionary.find(test::input_only(query)).has_value() == handles.contains(query));
		for (auto const &[prefix, handle] : handles) {
			REQUIRE(dictionary.find(std::span(prefix)) == handle);
			REQUIRE(dictionary.word_count(handle) == multiplicity(model, prefix));
			REQUIRE(dictionary.prefix_count(handle) == prefix_total(model, prefix));
			std::map<std::uint32_t, std::uint32_t> expected, found;
			for (auto const &[longer, target] : handles)
				if (longer.size() == prefix.size() + 1 && strings_fuzz::starts_with(longer, prefix)) expected.emplace(longer.back(), target);
			auto visit = fuzz::reentrant_callback([&] { return std::pair{dictionary.size(), dictionary.node_count()}; }, [&](std::uint32_t symbol, std::uint32_t child) {
				REQUIRE(dictionary.walk(handle, symbol) == child);
				REQUIRE(found.emplace(symbol, child).second); });
			dictionary.for_each_child(handle, std::ref(visit));
			REQUIRE(found == expected); // hashed child order is deliberately unspecified
		}
	}

	void check_static(atl::static_trie<trie_alphabet> const &dictionary, std::vector<trie_word_value> const &words) {
		trie_multiset model;
		for (auto const &word : words) ++model[word];
		auto const prefixes = all_prefixes(words);
		std::vector<trie_word_value> const preorder(prefixes.begin(), prefixes.end());
		REQUIRE(dictionary.size() == words.size());
		REQUIRE(dictionary.empty() == words.empty());
		REQUIRE(dictionary.node_count() == prefixes.size());
		REQUIRE(dictionary.edge_count() + 1 == dictionary.node_count());
		auto const order = dictionary.word_order();
		REQUIRE(order.size() == words.size());
		std::vector<std::uint32_t> permutation(order.begin(), order.end());
		std::sort(permutation.begin(), permutation.end());
		for (std::size_t index = 0; index < permutation.size(); ++index) REQUIRE(permutation[index] == index);
		for (std::size_t index = 1; index < order.size(); ++index) REQUIRE(words[order[index - 1]] <= words[order[index]]);
		for (std::uint32_t handle = 0; handle < preorder.size(); ++handle) {
			auto const &prefix = preorder[handle];
			REQUIRE(dictionary.find(test::input_only(prefix)) == handle);
			check_query(dictionary, model, prefix, std::span(prefix));
			REQUIRE(dictionary.word_count(handle) == multiplicity(model, prefix));
			REQUIRE(dictionary.prefix_count(handle) == prefix_total(model, prefix));
			auto const interval = dictionary.word_interval(handle);
			std::vector<std::uint32_t> expected_ids, found_ids;
			for (std::uint32_t index = 0; index < words.size(); ++index)
				if (strings_fuzz::starts_with(words[index], prefix)) expected_ids.push_back(index);
			for (auto index = interval.begin; index < interval.end; ++index) found_ids.push_back(order[index]);
			std::sort(found_ids.begin(), found_ids.end());
			REQUIRE(found_ids == expected_ids); // equal words have unspecified relative order
			auto subtree_end = handle + 1;
			while (subtree_end < preorder.size() && strings_fuzz::starts_with(preorder[subtree_end], prefix)) ++subtree_end;
			REQUIRE(dictionary.subtree_end(handle) == subtree_end);
			std::map<std::uint32_t, std::uint32_t> expected_edges, found_edges;
			for (std::uint32_t target = handle + 1; target < subtree_end; ++target)
				if (preorder[target].size() == prefix.size() + 1) expected_edges.emplace(preorder[target].back(), target);
			auto const edges = dictionary.children(handle);
			for (std::size_t index = 0; index < edges.size(); ++index) {
				auto const &edge = edges[index];
				if (index > 0) REQUIRE(edges[index - 1].symbol < edge.symbol);
				REQUIRE(dictionary.walk(handle, edge.symbol) == edge.target);
				REQUIRE(found_edges.emplace(edge.symbol, edge.target).second);
			}
			REQUIRE(found_edges == expected_edges);
		}
		REQUIRE_FALSE(dictionary.find(std::array{-1}));
		REQUIRE_FALSE(dictionary.walk(dictionary.root(), std::uint64_t(1) << 32));
	}
}

TEST_CASE("trie fuzz: interleaved multiset edits, retained paths and stable handles", "[strings][fuzz][trie]") {
	atl::trie<trie_alphabet> dictionary;
	trie_multiset model;
	std::map<trie_word_value, std::uint32_t> handles{{{}, dictionary.root()}};
	fuzz::sequence([&](auto &random, auto step) {
		if (step % 4 == 0) {
			dictionary.clear();
			model.clear();
			handles = {{{}, dictionary.root()}};
		}
		auto const candidates = strings_fuzz::words(random, step);
		for (auto const &word : candidates) {
			auto const terminal = dictionary.insert(test::input_only(word));
			++model[word];
			for (std::size_t length = 0; length <= word.size(); ++length) {
				auto prefix = strings_fuzz::slice(word, 0, length);
				auto const found = dictionary.find(prefix);
				REQUIRE(found);
				if (handles.contains(prefix)) REQUIRE(handles.at(prefix) == *found);
				handles.emplace(std::move(prefix), *found);
			}
			REQUIRE(handles.at(word) == terminal);
			if (random() % 2 == 0) {
				REQUIRE(dictionary.erase(test::input_only(word)));
				--model[word];
			}
		}
		auto const query = strings_fuzz::text(random, step + 1, 8);
		auto const count = multiplicity(model, query);
		REQUIRE(dictionary.erase(test::input_only(query)) == (count > 0));
		if (count > 0) --model[query];
		dictionary.reserve(dictionary.node_count() + 3);
		check_dynamic(dictionary, model, handles, query);
	});
}

TEST_CASE("trie fuzz: static preorder, intervals and rebuilding smaller dictionaries", "[strings][fuzz][trie]") {
	fuzz::sequence([](auto &random, auto step) {
		auto const words = strings_fuzz::words(random, step);
		atl::static_trie<trie_alphabet> dictionary{test::input_only(words)};
		check_static(dictionary, words);
		auto const query = strings_fuzz::text(random, step + 1, 8);
		trie_multiset model;
		for (auto const &word : words) ++model[word];
		check_query(dictionary, model, query, test::input_only(query));
		REQUIRE(dictionary.find(query).has_value() == all_prefixes(words).contains(query));
		dictionary = atl::static_trie<trie_alphabet>(std::vector<trie_word_value>{{}, {0}});
		check_static(dictionary, {{}, {0}});
		dictionary = atl::static_trie<trie_alphabet>();
		check_static(dictionary, {});
	});
}

TEST_CASE("trie fuzz: projected character extremes and input range forms", "[strings][fuzz][trie]") {
	strings_fuzz::symbol_types([]<typename Symbol> {
		for (auto const &values : strings_fuzz::boundary_texts<Symbol>()) {
			auto project = fuzz::reentrant_callback([&] { return values; }, [](Symbol symbol) { return symbol == (std::numeric_limits<Symbol>::max)() ? 1u : 0u; });
			trie_word_value encoded;
			for (auto symbol : values) encoded.push_back(project(symbol));
			atl::trie<trie_alphabet> dictionary;
			auto const terminal = dictionary.insert(test::input_only(values), std::ref(project));
			REQUIRE(dictionary.find(std::span(values), std::ref(project)) == terminal);
			trie_multiset const model{{encoded, 1}};
			check_query(dictionary, model, encoded, values | std::views::all, std::ref(project));
			std::vector<std::vector<Symbol>> const words{values, values};
			atl::static_trie<trie_alphabet> const frozen{test::input_only(words), std::ref(project)};
			check_static(frozen, {encoded, encoded});
			if constexpr (std::same_as<Symbol, char> || std::same_as<Symbol, wchar_t> || std::same_as<Symbol, char8_t> || std::same_as<Symbol, char16_t> || std::same_as<Symbol, char32_t>) {
				std::basic_string<Symbol> const characters(values.begin(), values.end());
				check_query(dictionary, model, encoded, characters, std::ref(project));
				REQUIRE(dictionary.erase(std::basic_string_view<Symbol>(characters), std::ref(project)));
			}
		}
	});
	// Largest cheap alphabet on 32-bit size_t, with queries that would alias after narrowing.
	std::vector<trie_word_value> const words{{0, std::uint32_t(trie_alphabet - 1)}, {}, {std::uint32_t(trie_alphabet - 1)}};
	check_static(atl::static_trie<trie_alphabet>(words), words);
	atl::trie<0> zero;
	zero.insert(std::array<int, 0>{});
	REQUIRE(zero.count(std::array<int, 0>{}) == 1);
	REQUIRE(zero.erase(std::array<int, 0>{}));
	atl::static_trie<0> const frozen_zero(std::vector<std::vector<int>>{{}, {}});
	REQUIRE(frozen_zero.count(std::array<int, 0>{}) == 2);
}

TEST_CASE("trie fuzz: allocation sweeps for mutation, visitors and frozen construction", "[strings][fuzz][allocation]") {
	trie_word_value const word{0, 1, 0, 2, 0, 1}, longer(20, 2);
	atl::trie<trie_alphabet> replacement;
	replacement.insert(longer);
	for (int operation = 0; operation < 7; ++operation) {
		fuzz::allocation_sweep([&] {
			atl::trie<trie_alphabet> dictionary;
			dictionary.insert(word);
			dictionary.insert(std::array{1, 0});
			return dictionary; }, [&](auto &dictionary) {
			switch (operation) {
			case 0: dictionary.insert(longer); break;
			case 1: (void)dictionary.erase(word); break;
			case 2: dictionary.reserve(200); break;
			case 3: dictionary.for_each_child(dictionary.root(), [](auto, auto) {}); break;
			case 4: { auto copy = dictionary; (void)copy; break; }
			case 5: dictionary = replacement; break;
			default: { atl::trie<trie_alphabet> constructed; (void)constructed; break; }
			} }, [&](auto &dictionary, bool failed) {
			// Mutations have no transactional guarantee. Clear before reuse after any failure.
			if ((operation == 2 && !failed) || operation == 3 || operation == 4 || operation == 6) {
				REQUIRE(dictionary.count(word) == 1);
				REQUIRE(dictionary.size() == 2);
			}
			if (!failed && operation == 0) {
				REQUIRE(dictionary.count(longer) == 1);
				REQUIRE(dictionary.size() == 3);
			}
			if (!failed && operation == 1) REQUIRE(dictionary.count(word) == 0);
			if (!failed && operation == 5) REQUIRE(dictionary.count(longer) == 1);
			dictionary.clear();
			REQUIRE(dictionary.node_count() == 1);
			dictionary.insert(test::input_only(word));
			REQUIRE(dictionary.count(word) == 1);
			REQUIRE(dictionary.erase(test::input_only(word)));
			REQUIRE(dictionary.find(word));
			dictionary.insert(longer);
			REQUIRE(dictionary.count(longer) == 1);
			dictionary.reserve(200);
			REQUIRE(dictionary.count(longer) == 1); });
	}
	std::vector<trie_word_value> const words{{}, word, {1, 0}, word};
	atl::static_trie<trie_alphabet> const frozen_source(words);
	for (int operation = 0; operation < 4; ++operation) {
		fuzz::allocation_sweep([] { return atl::static_trie<trie_alphabet>(); }, [&](auto &dictionary) {
			if (operation == 0) dictionary = atl::static_trie<trie_alphabet>(test::input_only(words));
			else if (operation == 1) { atl::static_trie<trie_alphabet> copy(frozen_source); (void)copy; }
			else if (operation == 2) dictionary = frozen_source;
			else { atl::static_trie<trie_alphabet> constructed; (void)constructed; } }, [&](auto &dictionary, bool failed) {
			if (!failed && (operation == 0 || operation == 2)) check_static(dictionary, words);
			dictionary = atl::static_trie<trie_alphabet>(words);
			check_static(dictionary, words);
			dictionary = atl::static_trie<trie_alphabet>();
			check_static(dictionary, {}); });
	}
}
