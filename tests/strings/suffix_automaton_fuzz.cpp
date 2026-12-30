#include <atl/strings/suffix_automaton.hpp>
#include <optional>
#include <set>
#include <utility>
#include "../strings_fuzz_support.hpp"
#include "input_only.hpp"

namespace {
	namespace fuzz = atl_test::fuzz;
	namespace strings_fuzz = atl_test::strings_fuzz;
	// Fits size_t even on 32-bit targets; includes sparse symbols near the uint32 limit.
	using FuzzAutomaton = atl::suffix_automaton<(std::numeric_limits<std::uint32_t>::max)()>;
	using AutomatonWord = std::vector<std::uint32_t>;

	std::optional<atl::uint32> state_for(FuzzAutomaton const &automaton, AutomatonWord const &pattern) {
		auto state = std::optional{automaton.root()};
		for (auto symbol : pattern) {
			state = automaton.walk(*state, symbol);
			if (!state) break;
		}
		return state;
	}

	/** @brief End positions include the word instance, so duplicate words remain distinct observations. */
	auto end_positions(std::vector<AutomatonWord> const &words, AutomatonWord const &pattern) {
		std::vector<std::pair<std::size_t, std::size_t>> found;
		for (std::size_t index = 0; index < words.size(); ++index)
			for (auto start : strings_fuzz::positions(words[index], pattern)) found.emplace_back(index, start + pattern.size());
		return found;
	}

	void check_automaton(FuzzAutomaton const &automaton, std::vector<AutomatonWord> const &words) {
		auto const model = strings_fuzz::substrings(words);
		auto const total = strings_fuzz::total_size(words);
		REQUIRE(automaton.root() == 0);
		REQUIRE(automaton.last() == automaton.root());
		REQUIRE(automaton.length(automaton.root()) == 0);
		REQUIRE(automaton.state_count() <= 2 * total + 1);
		if (words.size() == 1 && total >= 2) REQUIRE(automaton.state_count() <= 2 * total - 1);
		REQUIRE(automaton.transition_count() <= 3 * total);
		REQUIRE(automaton.distinct_substring_count() == model.size());
		auto const counts = automaton.occurrence_counts();
		auto const terminal = automaton.terminals();
		REQUIRE(counts.size() == automaton.state_count());
		REQUIRE(terminal.size() == automaton.state_count());
		REQUIRE(counts[automaton.root()] == total);
		REQUIRE(terminal[automaton.root()]);
		REQUIRE(automaton.contains(AutomatonWord{}));
		std::vector<AutomatonWord> longest(automaton.state_count());
		std::vector<std::size_t> minimum(automaton.state_count(), (std::numeric_limits<std::size_t>::max)());
		std::vector<std::vector<std::pair<std::size_t, std::size_t>>> ends(automaton.state_count());
		std::vector<std::size_t> class_size(automaton.state_count());
		for (auto const &[pattern, multiplicity] : model) {
			auto const state = state_for(automaton, pattern);
			REQUIRE(state.has_value());
			REQUIRE(*state < automaton.state_count());
			REQUIRE(automaton.contains(std::span(pattern)));
			REQUIRE(automaton.contains(test::input_only(pattern)));
			REQUIRE(counts[*state] == multiplicity);
			REQUIRE(terminal[*state] == (strings_fuzz::suffix_count(words, pattern) != 0));
			auto const observed_ends = end_positions(words, pattern);
			if (class_size[*state]++ == 0)
				ends[*state] = observed_ends;
			else
				REQUIRE(ends[*state] == observed_ends);
			minimum[*state] = (std::min)(minimum[*state], pattern.size());
			if (longest[*state].size() < pattern.size()) longest[*state] = pattern;
		}
		auto const order = automaton.states_by_length();
		REQUIRE(order.size() == automaton.state_count());
		REQUIRE(order.front() == automaton.root());
		std::set<atl::uint32> const unique(order.begin(), order.end());
		REQUIRE(unique.size() == order.size());
		std::size_t transitions = 0;
		for (std::size_t index = 0; index < order.size(); ++index) {
			auto const state = order[index];
			REQUIRE(state < automaton.state_count());
			if (index > 0) {
				REQUIRE(automaton.length(order[index - 1]) <= automaton.length(state));
				REQUIRE(automaton.length(state) == longest[state].size());
				REQUIRE(automaton.shortest_length(state) == minimum[state]);
				REQUIRE(class_size[state] == longest[state].size() - minimum[state] + 1);
				auto const link = automaton.suffix_link(state);
				REQUIRE(link < automaton.state_count());
				REQUIRE(automaton.length(link) < automaton.length(state));
				REQUIRE(automaton.shortest_length(state) == automaton.length(link) + 1);
				auto const suffix = strings_fuzz::slice(longest[state], longest[state].size() - automaton.length(link), automaton.length(link));
				REQUIRE(state_for(automaton, suffix) == std::optional{link});
			}
			std::set<atl::uint32> symbols;
			auto visit = fuzz::reentrant_callback(
				[&] { return std::pair{automaton.state_count(), automaton.distinct_substring_count()}; },
				[&](atl::uint32 symbol, atl::uint32 target) {
					REQUIRE(symbols.insert(symbol).second);
					REQUIRE(target < automaton.state_count());
					REQUIRE(automaton.walk(state, symbol) == std::optional{target});
					REQUIRE(automaton.length(state) < automaton.length(target));
					auto extended = longest[state];
					extended.push_back(symbol);
					REQUIRE(model.contains(extended));
					++transitions;
				});
			automaton.for_each_transition(state, std::ref(visit));
			REQUIRE_FALSE(automaton.walk(state, -1));
			REQUIRE_FALSE(automaton.walk(state, (std::numeric_limits<std::uint32_t>::max)()));
			REQUIRE_FALSE(automaton.walk(state, std::uint64_t(1) << 32));
		}
		REQUIRE(transitions == automaton.transition_count());
	}
}

TEST_CASE("suffix_automaton fuzz: end-position classes, streaming and multi-word models", "[strings][fuzz][suffix_automaton]") {
	FuzzAutomaton reused;
	fuzz::sequence([&](auto &random, auto step) {
		auto const values = strings_fuzz::text(random, step, 10);
		reused.clear();
		reused.reserve(values.size());
		AutomatonWord prefix;
		for (auto symbol : values) {
			prefix.push_back(symbol);
			auto const state = reused.extend(symbol);
			REQUIRE(state == reused.last());
			REQUIRE(reused.length(state) == prefix.size());
			REQUIRE(reused.distinct_substring_count() == strings_fuzz::substrings(std::vector<AutomatonWord>{prefix}).size());
			REQUIRE(reused.occurrence_counts()[reused.root()] == prefix.size());
			REQUIRE(reused.contains(prefix));
		}
		auto const ended = reused.last();
		REQUIRE(reused.finish_word() == ended);
		check_automaton(reused, {values});
		FuzzAutomaton inserted;
		auto project = fuzz::reentrant_callback([&] { return values; }, [](auto symbol) { return symbol; });
		auto const inserted_end = inserted.insert(test::input_only(values), std::ref(project));
		REQUIRE(state_for(inserted, values) == std::optional{inserted_end});
		check_automaton(inserted, {values});
		std::vector<AutomatonWord> words{values};
		if (step % 4 == 0) {
			// Prefixes, duplicates and empty words force generalized reuse and clone paths.
			words.push_back(strings_fuzz::text(random, step + 5, 8));
			words.push_back(strings_fuzz::slice(values, 0, values.size() / 2));
			words.push_back(values);
			words.emplace_back();
			for (std::size_t index = 1; index < words.size(); ++index) reused.insert(std::span(words[index]));
			check_automaton(reused, words);
		}
		for (unsigned probe = 0; probe < 4; ++probe) {
			auto const pattern = strings_fuzz::text(random, step + probe + 1, 6);
			auto const expected = pattern.empty() || strings_fuzz::substrings(words).contains(pattern);
			REQUIRE(reused.contains(pattern) == expected);
			REQUIRE(state_for(reused, pattern).has_value() == expected);
		}
		REQUIRE_FALSE(reused.contains(std::array{-1}));
		REQUIRE_FALSE(reused.contains(std::array{std::uint64_t(1) << 32}));
	});
}

TEST_CASE("suffix_automaton fuzz: typed inputs and input-reading projections", "[strings][fuzz][suffix_automaton]") {
	strings_fuzz::symbol_types([]<typename Symbol> {
		for (auto const &values : strings_fuzz::typed_texts<Symbol>()) {
			// Negative values and wide maxima require an explicit alphabet mapping.
			auto alphabet = values;
			std::sort(alphabet.begin(), alphabet.end());
			alphabet.erase(std::unique(alphabet.begin(), alphabet.end()), alphabet.end());
			auto project = fuzz::reentrant_callback([&] { return values; }, [&](Symbol symbol) { return std::uint32_t(std::lower_bound(alphabet.begin(), alphabet.end(), symbol) - alphabet.begin()); });
			AutomatonWord mapped;
			for (auto symbol : values) mapped.push_back(project(symbol));
			FuzzAutomaton automaton;
			automaton.insert(test::input_only(values), std::ref(project));
			REQUIRE(automaton.contains(values, std::ref(project)));
			check_automaton(automaton, {mapped});
		}
	});
	std::string const characters("\0\x7f\0", 3);
	FuzzAutomaton automaton;
	automaton.insert(std::string_view(characters));
	check_automaton(automaton, {{0, 127, 0}});
	automaton.clear();
	auto prvalues = std::views::iota(0, 5) | std::views::transform([](int value) { return value % 2; });
	automaton.insert(prvalues);
	check_automaton(automaton, {{0, 1, 0, 1, 0}});
	automaton.clear();
	std::vector<bool> bits{true, false, true};
	automaton.insert(bits, [](bool bit) { return std::uint32_t(bit); });
	check_automaton(automaton, {{1, 0, 1}});
}

TEST_CASE("suffix_automaton fuzz: allocation sweeps for allocating entry points", "[strings][fuzz][allocation]") {
	AutomatonWord const values{0, 1, 2, 1, 2, 0, 3, 0, 1, 2};
	FuzzAutomaton source;
	source.insert(values);
	for (unsigned operation = 0; operation < 14; ++operation) {
		fuzz::allocation_sweep(
			[&] {
				FuzzAutomaton out;
				if (operation >= 6) out = source;
				if (operation == 5)
					for (auto symbol : values) out.extend(symbol);
				return out;
			},
			[&](auto &out) {
				switch (operation) {
				case 0:
					out = FuzzAutomaton{};
					break;
				case 1:
					out.reserve(64);
					break;
				case 2:
					out.insert(values);
					break;
				case 3:
					out.insert(test::input_only(values));
					break;
				case 4:
					for (auto symbol : values) out.extend(symbol);
					break;
				case 5:
					out.finish_word();
					break;
				case 6:
					(void)out.states_by_length();
					break;
				case 7:
					(void)out.occurrence_counts();
					break;
				case 8:
					(void)out.terminals();
					break;
				case 9:
					out.for_each_transition(out.root(), [](atl::uint32, atl::uint32) {});
					break;
				case 10:
					out = source;
					break;
				case 11: {
					auto copy = FuzzAutomaton(source);
					(void)copy;
					break;
				}
				case 12: {
					auto moved = FuzzAutomaton(std::move(out));
					(void)moved;
					break;
				}
				case 13:
					out = FuzzAutomaton(source);
					break;
				}
			},
			[&](auto &out, bool failed) {
				if (operation >= 6 && operation != 12) check_automaton(out, {values});
				if (operation == 12) check_automaton(out, failed ? std::vector<AutomatonWord>{values} : std::vector<AutomatonWord>{});
				if (!failed && operation >= 2 && operation <= 5) {
					if (operation == 4) out.finish_word();
					check_automaton(out, {values});
				}
				// Mutators promise exception propagation, not rollback; clear discards a partial extension.
				out.clear();
				check_automaton(out, {});
				out.insert(values);
				check_automaton(out, {values});
				out.clear();
				out.insert(std::array{1u});
				check_automaton(out, {{1}});
			});
	}
}

TEST_CASE("suffix_automaton fuzz: distinct counts exceed uint32 on size_t32-sized input", "[strings][fuzz][suffix_automaton]") {
	// All symbols are different: every interval is a different substring. Storage remains linear.
	constexpr std::uint32_t length = 100'000;
	FuzzAutomaton automaton;
	automaton.reserve(length);
	for (std::uint32_t symbol = 0; symbol < length; ++symbol) automaton.extend(symbol);
	automaton.finish_word();
	auto const expected = std::uint64_t(length) * (std::uint64_t(length) + 1) / 2;
	REQUIRE(expected > (std::numeric_limits<std::uint32_t>::max)());
	REQUIRE(automaton.distinct_substring_count() == expected);
	REQUIRE(automaton.state_count() == std::size_t(length) + 1);
	REQUIRE(automaton.occurrence_counts()[automaton.root()] == length);
}
