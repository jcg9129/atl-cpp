// GCC 15 at -O3 reports an out-of-bounds memcpy when the allocation sweep copy-assigns a built automaton into a
// default one: it takes the default automaton's one-node buffer as the destination size, although
// vector::operator= reallocates first when the source is larger. A false positive of GCC's -Warray-bounds and -Wstringop-overflow.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic ignored "-Warray-bounds"
#pragma GCC diagnostic ignored "-Wstringop-overflow"
#endif
#include <atl/strings/aho_corasick.hpp>
#include <optional>
#include <set>
#include "../strings_fuzz_support.hpp"
#include "input_only.hpp"

namespace {
	namespace fuzz = atl_test::fuzz;
	namespace strings_fuzz = atl_test::strings_fuzz;
	using aho_word_value = std::vector<std::uint32_t>;

	bool ends_with(aho_word_value const &word, aho_word_value const &suffix) {
		return suffix.size() <= word.size() && std::equal(suffix.rbegin(), suffix.rend(), word.rbegin());
	}

	template<std::size_t Alphabet>
		requires(Alphabet <= (std::uint64_t(1) << 32))
	void check_automaton(atl::aho_corasick<Alphabet> const &automaton, std::vector<aho_word_value> const &words, aho_word_value const &text, std::size_t dense_sigma = 0) {
		// Independently assign first-touch node IDs by enumerating every pattern prefix.
		std::map<aho_word_value, std::uint32_t> node_of{{{}, 0}};
		std::vector<aho_word_value> prefixes(1);
		std::set<std::uint32_t> symbols{0};
		for (auto const &word : words)
			for (std::size_t length = 1; length <= word.size(); ++length) {
				auto prefix = strings_fuzz::slice(word, 0, length);
				if (node_of.emplace(prefix, std::uint32_t(prefixes.size())).second) prefixes.push_back(prefix);
				symbols.insert(word[length - 1]);
			}
		if constexpr (Alphabet > 0)
			symbols.insert(std::uint32_t(Alphabet - 1));
		else
			symbols.clear();
		REQUIRE(automaton.size() == words.size());
		REQUIRE(automaton.empty() == words.empty());
		REQUIRE(automaton.node_count() == prefixes.size());
		for (std::size_t index = 0; index < words.size(); ++index) REQUIRE(automaton.word_node(index) == node_of.at(words[index]));

		auto suffix_state = [&](aho_word_value const &value, bool proper) {
			for (std::size_t drop = proper ? 1u : 0u; drop < value.size(); ++drop) {
				auto const suffix = strings_fuzz::slice(value, drop, value.size() - drop);
				if (node_of.contains(suffix)) return node_of.at(suffix);
			}
			return std::uint32_t(0);
		};
		auto const order = automaton.nodes_by_depth();
		REQUIRE(order.size() == prefixes.size());
		std::vector<bool> visited(prefixes.size());
		std::uint32_t previous_depth = 0;
		for (auto handle : order) {
			REQUIRE(handle < prefixes.size());
			REQUIRE_FALSE(visited[handle]);
			visited[handle] = true;
			REQUIRE(automaton.length(handle) >= previous_depth);
			previous_depth = automaton.length(handle);
			if (handle != automaton.root()) {
				REQUIRE(automaton.parent(handle) < prefixes.size());
				REQUIRE(automaton.suffix_link(handle) < prefixes.size());
				REQUIRE(visited[automaton.parent(handle)]);
				REQUIRE(visited[automaton.suffix_link(handle)]);
			}
		}
		for (std::uint32_t handle = 0; handle < prefixes.size(); ++handle) {
			auto const &prefix = prefixes[handle];
			REQUIRE(automaton.length(handle) == prefix.size());
			std::vector<std::uint32_t> expected_ids;
			std::size_t matches = 0;
			std::optional<std::uint32_t> output;
			std::size_t output_length = 0;
			for (std::uint32_t index = 0; index < words.size(); ++index) {
				if (words[index] == prefix) expected_ids.push_back(index);
				if (ends_with(prefix, words[index])) {
					++matches;
					if (words[index].size() < prefix.size() && (!output || words[index].size() > output_length)) {
						output = node_of.at(words[index]);
						output_length = words[index].size();
					}
				}
			}
			REQUIRE(std::ranges::equal(automaton.words_at(handle), expected_ids));
			REQUIRE(automaton.word_count(handle) == expected_ids.size());
			REQUIRE(automaton.match_count(handle) == matches);
			REQUIRE(automaton.output_link(handle) == output);
			if (handle != automaton.root()) {
				REQUIRE(automaton.parent(handle) == node_of.at(strings_fuzz::slice(prefix, 0, prefix.size() - 1)));
				REQUIRE(automaton.symbol(handle) == prefix.back());
				REQUIRE(automaton.suffix_link(handle) == suffix_state(prefix, true));
			}
			for (auto symbol : symbols) {
				auto extended = prefix;
				extended.push_back(symbol);
				auto const found = node_of.find(extended);
				REQUIRE(automaton.walk(handle, symbol).has_value() == (found != node_of.end()));
				if (found != node_of.end()) REQUIRE(automaton.walk(handle, symbol) == found->second);
				REQUIRE(automaton.step(handle, symbol) == suffix_state(extended, false));
			}
			REQUIRE(automaton.step(handle, -1) == automaton.root());
			REQUIRE(automaton.step(handle, std::uint64_t(1) << 32) == automaton.root());
			REQUIRE_FALSE(automaton.walk(handle, std::uint64_t(1) << 32));
		}

		auto state = automaton.root();
		std::vector<std::uint64_t> visits(prefixes.size());
		for (std::size_t boundary = 0; boundary <= text.size(); ++boundary) {
			if (boundary > 0) state = automaton.step(state, text[boundary - 1]);
			++visits[state]; // includes the initial boundary for the empty pattern
			REQUIRE(state == suffix_state(strings_fuzz::slice(text, 0, boundary), false));
			std::vector<std::uint32_t> expected, found;
			for (std::uint32_t index = 0; index < words.size(); ++index)
				if (ends_with(strings_fuzz::slice(text, 0, boundary), words[index])) expected.push_back(index);
			std::sort(expected.begin(), expected.end(), [&](auto left, auto right) {
				return words[left].size() != words[right].size() ? words[left].size() > words[right].size() : left < right;
			});
			// Output links visit decreasing suffix lengths; words_at breaks ties by ascending input ID.
			for (std::optional<std::uint32_t> output = state; output; output = automaton.output_link(*output))
				for (auto index : automaton.words_at(*output)) found.push_back(index);
			REQUIRE(found == expected);
			REQUIRE(automaton.match_count(state) == expected.size());
		}
		for (auto it = order.rbegin(); it != order.rend(); ++it)
			if (*it != automaton.root()) visits[automaton.suffix_link(*it)] += visits[*it];
		for (std::size_t index = 0; index < words.size(); ++index) REQUIRE(visits[automaton.word_node(index)] == strings_fuzz::positions(text, words[index]).size());
		// Keep the state across two independently presented chunks, including empty chunks.
		for (auto split : {std::size_t(0), text.size() / 2, text.size()}) {
			auto streamed = automaton.root();
			for (auto symbol : std::span(text).first(split)) streamed = automaton.step(streamed, symbol);
			for (auto symbol : std::span(text).subspan(split)) streamed = automaton.step(streamed, symbol);
			REQUIRE(streamed == state);
		}
		if (dense_sigma == 0) return;
		for (auto sigma : {std::size_t(1), dense_sigma}) {
			auto const table = automaton.transition_table(sigma);
			REQUIRE(table.state_count() == prefixes.size());
			REQUIRE(table.alphabet_size() == sigma);
			for (std::uint32_t handle = 0; handle < prefixes.size(); ++handle) {
				REQUIRE(table.row(handle).size() == sigma);
				for (std::uint32_t symbol = 0; symbol < sigma; ++symbol) {
					REQUIRE(table(handle, symbol) == automaton.step(handle, symbol));
					REQUIRE(table.row(handle)[symbol] == table(handle, symbol));
				}
			}
		}
	}
}

TEST_CASE("aho_corasick fuzz: naive boundary reports, links, counts and dense snapshots", "[strings][fuzz][aho_corasick]") {
	fuzz::sequence([](auto &random, auto step) {
		auto words = strings_fuzz::words(random, step);
		auto text = strings_fuzz::text(random, step + 3);
		for (auto &word : words)
			for (auto &symbol : word) symbol %= 5;
		for (auto &symbol : text) symbol %= 7; // 5 and 6 are out-of-alphabet separators
		atl::aho_corasick<5> automaton{test::input_only(words)};
		check_automaton(automaton, words, text, 5);
		auto const full = automaton.transition_table();
		REQUIRE(full.alphabet_size() == 5);
		automaton = atl::aho_corasick<5>(std::vector<aho_word_value>{{}, {0}});
		check_automaton(automaton, {{}, {0}}, text, 3);
		automaton = atl::aho_corasick<5>();
		check_automaton(automaton, {}, text, 1);
	});
}

TEST_CASE("aho_corasick fuzz: numeric character extremes, projected ranges and sparse alphabets", "[strings][fuzz][aho_corasick]") {
	strings_fuzz::symbol_types([]<typename Symbol> {
		for (auto const &values : strings_fuzz::boundary_texts<Symbol>()) {
			std::vector<std::vector<Symbol>> const words{values, {}, values};
			auto project = fuzz::reentrant_callback([&] { return words; }, [](Symbol symbol) { return symbol == (std::numeric_limits<Symbol>::max)() ? 1u : 0u; });
			aho_word_value encoded;
			for (auto symbol : values) encoded.push_back(project(symbol));
			atl::aho_corasick<2> const automaton{test::input_only(words), std::ref(project)};
			check_automaton(automaton, {encoded, {}, encoded}, encoded, 2);
			if constexpr (std::same_as<Symbol, char> || std::same_as<Symbol, wchar_t> || std::same_as<Symbol, char8_t> || std::same_as<Symbol, char16_t> || std::same_as<Symbol, char32_t>) {
				std::basic_string<Symbol> const characters(values.begin(), values.end());
				std::vector<std::basic_string_view<Symbol>> const views{characters, characters};
				check_automaton(atl::aho_corasick<2>(views | std::views::all, std::ref(project)), {encoded, encoded}, encoded, 2);
			}
		}
	});
	constexpr auto alphabet = (std::numeric_limits<std::uint32_t>::max)();
	std::vector<aho_word_value> const words{{alphabet - 1, 0}, {0}, {}, {0, alphabet - 1}};
	check_automaton(atl::aho_corasick<alphabet>(words), words, {0, alphabet - 1, 0, alphabet - 1});
	check_automaton(atl::aho_corasick<0>(std::vector<aho_word_value>{{}, {}}), {{}, {}}, {0, 1});
}

TEST_CASE("aho_corasick fuzz: allocation sweeps retry construction and snapshots", "[strings][fuzz][allocation]") {
	std::vector<aho_word_value> const words{{}, {0}, {0, 1}, {1}, {1, 0}, {0, 1}};
	atl::aho_corasick<3> const replacement(words);
	for (int operation = 0; operation < 5; ++operation) {
		fuzz::allocation_sweep([&] { return operation == 3 ? atl::aho_corasick<3>() : atl::aho_corasick<3>(words); }, [&](auto &automaton) {
			if (operation == 0) { atl::aho_corasick<3> built{test::input_only(words)}; (void)built; }
			else if (operation == 1) { auto table = automaton.transition_table(); (void)table; }
			else if (operation == 2) { auto copied = automaton; (void)copied; }
			else if (operation == 3) automaton = replacement;
			else { atl::aho_corasick<3> constructed; (void)constructed; } }, [&](auto &automaton, bool failed) {
			if (operation != 3 || !failed) check_automaton(automaton, words, {0, 1, 0}, 3);
			automaton = atl::aho_corasick<3>(words);
			check_automaton(automaton, words, {0, 1, 0}, 3); });
	}
	auto const source = atl::aho_corasick<3>(words).transition_table();
	for (int operation = 0; operation < 3; ++operation) {
		fuzz::allocation_sweep([] { return atl::dense_transitions(); }, [&](auto &table) {
			if (operation == 0) table = source;
			else if (operation == 1) { auto copied = source; (void)copied; }
			else table = atl::dense_transitions(std::vector<std::uint32_t>{0, atl::dense_transitions::none}, 2); }, [&](auto &table, bool failed) {
			if (!failed && operation == 2) {
				REQUIRE(table.state_count() == 1);
				REQUIRE(table.alphabet_size() == 2);
				REQUIRE(table(0, 0) == 0);
				REQUIRE(table(0, 1) == atl::dense_transitions::none);
			}
			table = source;
			for (std::uint32_t handle = 0; handle < source.state_count(); ++handle) REQUIRE(std::ranges::equal(table.row(handle), source.row(handle)));
			auto moved = std::move(table);
			REQUIRE(table.state_count() == 0);
			table = std::move(moved);
			REQUIRE(moved.state_count() == 0); });
	}
}
