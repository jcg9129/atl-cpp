#include <atl/strings/suffix_tree.hpp>
#include <optional>
#include <set>
#include <utility>
#include "../strings_fuzz_support.hpp"
#include "input_only.hpp"

namespace {
	namespace fuzz = atl_test::fuzz;
	namespace strings_fuzz = atl_test::strings_fuzz;
	using FuzzTree = atl::suffix_tree<(std::numeric_limits<std::uint32_t>::max)()>;
	using TreeWord = std::vector<std::uint32_t>;

	/** @brief Consume full edge labels; a successful pattern may end inside the last edge. */
	std::optional<atl::uint32> locus(FuzzTree const &tree, std::vector<TreeWord> const &words, TreeWord const &pattern) {
		auto node = tree.root();
		std::size_t offset = 0;
		while (offset < pattern.size()) {
			auto const child = tree.walk(node, pattern[offset]);
			if (!child) return std::nullopt;
			auto const label = tree.edge(*child);
			REQUIRE(label.word < words.size());
			REQUIRE(label.offset <= words[label.word].size());
			REQUIRE(label.length <= words[label.word].size() - label.offset);
			REQUIRE(label.length > 0);
			for (std::size_t index = 0; index < label.length && offset < pattern.size(); ++index, ++offset)
				if (words[label.word][label.offset + index] != pattern[offset]) return std::nullopt;
			node = *child;
		}
		return node;
	}

	void check_tree(FuzzTree const &tree, std::vector<TreeWord> const &words) {
		auto const model = strings_fuzz::substrings(words);
		auto const total = strings_fuzz::total_size(words);
		REQUIRE(tree.root() == 0);
		REQUIRE(tree.size() == total);
		REQUIRE(tree.word_count() == words.size());
		REQUIRE(tree.node_count() <= 2 * total + 1);
		REQUIRE(tree.length(tree.root()) == 0);
		REQUIRE(tree.suffix_count(tree.root()) == 0);
		for (std::uint32_t index = 0; index < words.size(); ++index)
			REQUIRE(std::ranges::equal(tree.word(index), words[index]));
		auto const counts = tree.occurrence_counts();
		REQUIRE(counts.size() == tree.node_count());
		REQUIRE(counts[tree.root()] == total);
		auto const order = tree.nodes_by_length();
		REQUIRE(order.size() == tree.node_count());
		REQUIRE(order.front() == tree.root());
		std::set<atl::uint32> const ids(order.begin(), order.end());
		REQUIRE(ids.size() == tree.node_count());
		std::vector<TreeWord> labels(tree.node_count());
		std::set<TreeWord> actual_nodes, actual_leaves;
		std::map<TreeWord, std::uint64_t> actual_suffixes, expected_suffixes;
		for (auto const &values : words)
			for (std::size_t start = 0; start < values.size(); ++start)
				++expected_suffixes[strings_fuzz::slice(values, start, values.size() - start)];
		std::uint64_t edge_lengths = 0;
		std::size_t transitions = 0;
		for (std::size_t index = 0; index < order.size(); ++index) {
			auto const node = order[index];
			REQUIRE(node < tree.node_count());
			if (index > 0) {
				REQUIRE(tree.length(order[index - 1]) <= tree.length(node));
				auto const parent = tree.parent(node);
				REQUIRE(parent < tree.node_count());
				REQUIRE(tree.length(parent) < tree.length(node));
				auto const label = tree.edge(node);
				REQUIRE(label.word < words.size());
				REQUIRE(label.offset <= words[label.word].size());
				REQUIRE(label.length > 0);
				REQUIRE(label.length <= words[label.word].size() - label.offset);
				labels[node] = labels[parent];
				auto const part = strings_fuzz::slice(words[label.word], label.offset, label.length);
				labels[node].insert(labels[node].end(), part.begin(), part.end());
				REQUIRE(tree.length(node) == labels[node].size());
				REQUIRE(model.contains(labels[node]));
				REQUIRE(counts[node] == model.at(labels[node]));
				REQUIRE(tree.walk(parent, part.front()) == std::optional{node});
				edge_lengths += label.length;
				auto const multiplicity = strings_fuzz::suffix_count(words, labels[node]);
				REQUIRE(tree.suffix_count(node) == multiplicity);
				if (multiplicity != 0) {
					actual_suffixes[labels[node]] = multiplicity;
					auto const representative = tree.suffix(node);
					REQUIRE(representative.word < words.size());
					REQUIRE(representative.offset < words[representative.word].size());
					REQUIRE(strings_fuzz::slice(words[representative.word], representative.offset,
												words[representative.word].size() - representative.offset)
							== labels[node]);
				}
			}
			REQUIRE(actual_nodes.insert(labels[node]).second);
			std::set<atl::uint32> children;
			auto visit = fuzz::reentrant_callback([&] { return std::pair{tree.size(), tree.node_count()}; }, [&](atl::uint32 child) {
				REQUIRE(child < tree.node_count());
				REQUIRE(tree.parent(child) == node);
				REQUIRE(children.insert(child).second); });
			tree.for_each_child(node, std::ref(visit));
			transitions += children.size();
			std::set<atl::uint32> expected_children;
			for (atl::uint32 candidate = 1; candidate < tree.node_count(); ++candidate)
				if (tree.parent(candidate) == node) expected_children.insert(candidate);
			REQUIRE(children == expected_children);
			if (children.empty()) actual_leaves.insert(labels[node]);
			REQUIRE_FALSE(tree.walk(node, -1));
			REQUIRE_FALSE(tree.walk(node, (std::numeric_limits<std::uint32_t>::max)()));
			REQUIRE_FALSE(tree.walk(node, std::uint64_t(1) << 32));
		}
		REQUIRE(transitions + 1 == tree.node_count());
		REQUIRE(edge_lengths == model.size());
		REQUIRE(actual_suffixes == expected_suffixes);
		for (atl::uint32 node = 1; node < tree.node_count(); ++node) {
			auto const link = tree.suffix_link(node);
			REQUIRE(link.has_value());
			REQUIRE(*link < tree.node_count());
			REQUIRE(labels[*link] == strings_fuzz::slice(labels[node], 1, labels[node].size() - 1));
		}
		// A plain suffix trie compressed at nonbranching, nonsuffix nodes gives these explicit labels.
		std::set<TreeWord> expected_nodes{TreeWord{}}, expected_leaves;
		for (auto const &[pattern, multiplicity] : model) {
			(void)multiplicity;
			std::set<std::uint32_t> following;
			for (auto const &values : words)
				for (auto start : strings_fuzz::positions(values, pattern))
					if (start + pattern.size() < values.size()) following.insert(values[start + pattern.size()]);
			if (following.size() > 1 || expected_suffixes.contains(pattern)) expected_nodes.insert(pattern);
			if (following.empty()) expected_leaves.insert(pattern);
			auto const found = locus(tree, words, pattern);
			REQUIRE(found.has_value());
			REQUIRE(counts[*found] == model.at(pattern));
		}
		if (total == 0) expected_leaves.insert(TreeWord{}); // The root is the sole leaf of an empty tree.
		REQUIRE(actual_nodes == expected_nodes);
		REQUIRE(actual_leaves == expected_leaves);
	}
}

TEST_CASE("suffix_tree fuzz: explicit labels, suffix endpoints, edges and online extension", "[strings][fuzz][suffix_tree]") {
	FuzzTree reused;
	fuzz::sequence([&](auto &random, auto step) {
		auto const values = strings_fuzz::text(random, step, 10);
		reused.clear();
		reused.reserve(values.size());
		std::vector<TreeWord> words;
		TreeWord prefix;
		for (auto symbol : values) {
			prefix.push_back(symbol);
			auto const repeated = reused.extend(symbol);
			std::uint32_t expected = 0;
			for (std::size_t length = 1; length <= prefix.size(); ++length) {
				auto const suffix = strings_fuzz::slice(prefix, prefix.size() - length, length);
				if (strings_fuzz::positions(prefix, suffix).size() > 1) expected = std::uint32_t(length);
			}
			REQUIRE(repeated == expected);
			REQUIRE(reused.size() == prefix.size());
			REQUIRE(reused.word_count() == 0);
			REQUIRE(reused.occurrence_counts()[reused.root()] == 0);
			auto const implicit_order = reused.nodes_by_length();
			REQUIRE(implicit_order.size() == reused.node_count());
			for (std::size_t index = 1; index < implicit_order.size(); ++index)
				REQUIRE(reused.length(implicit_order[index - 1]) <= reused.length(implicit_order[index]));
			// Edge references may name the unfinished word; use the known prefix to read them.
			REQUIRE(locus(reused, {prefix}, prefix).has_value());
		}
		REQUIRE(reused.finish_word() == 0);
		words.push_back(values);
		check_tree(reused, words);
		FuzzTree inserted;
		REQUIRE(inserted.insert(test::input_only(values)) == 0);
		check_tree(inserted, words);
		if (step % 4 == 0) {
			words.push_back(strings_fuzz::text(random, step + 5, 8));
			words.push_back(strings_fuzz::slice(values, 0, values.size() / 2));
			words.push_back(values);
			words.emplace_back();
			for (std::size_t index = 1; index < words.size(); ++index) {
				TreeWord current;
				for (auto symbol : words[index]) {
					current.push_back(symbol);
					std::uint32_t best = 0;
					for (std::size_t length = 1; length <= current.size(); ++length) {
						auto const suffix = strings_fuzz::slice(current, current.size() - length, length);
						bool repeated = strings_fuzz::positions(current, suffix).size() > 1;
						for (std::size_t previous = 0; previous < index; ++previous)
							repeated = repeated || !strings_fuzz::positions(words[previous], suffix).empty();
						if (repeated) best = std::uint32_t(length);
					}
					REQUIRE(reused.extend(symbol) == best);
				}
				REQUIRE(reused.finish_word() == index);
			}
			check_tree(reused, words);
		}
		auto const model = strings_fuzz::substrings(words);
		for (unsigned probe = 0; probe < 4; ++probe) {
			auto const pattern = strings_fuzz::text(random, step + probe + 1, 6);
			REQUIRE(locus(reused, words, pattern).has_value() == (pattern.empty() || model.contains(pattern)));
		}
	});
}

TEST_CASE("suffix_tree fuzz: character mappings, views, and retained-word aliases", "[strings][fuzz][suffix_tree]") {
	strings_fuzz::symbol_types([]<typename Symbol> {
		for (auto const &values : strings_fuzz::typed_texts<Symbol>()) {
			auto alphabet = values;
			std::sort(alphabet.begin(), alphabet.end());
			alphabet.erase(std::unique(alphabet.begin(), alphabet.end()), alphabet.end());
			auto project = fuzz::reentrant_callback([&] { return values; }, [&](Symbol symbol) { return std::uint32_t(std::lower_bound(alphabet.begin(), alphabet.end(), symbol) - alphabet.begin()); });
			TreeWord mapped;
			for (auto symbol : values) mapped.push_back(project(symbol));
			FuzzTree tree;
			tree.insert(test::input_only(values), std::ref(project));
			check_tree(tree, {mapped});
		}
	});
	FuzzTree tree;
	std::string const characters("\0\x7f\0", 3);
	tree.insert(std::string_view(characters));
	check_tree(tree, {{0, 127, 0}});
	tree.clear();
	auto prvalues = std::views::iota(0, 5) | std::views::transform([](int value) { return value % 2; });
	tree.insert(prvalues);
	check_tree(tree, {{0, 1, 0, 1, 0}});
	tree.clear();
	std::vector<bool> bits{true, false, true};
	tree.insert(bits, [](bool bit) { return std::uint32_t(bit); });
	check_tree(tree, {{1, 0, 1}});
	tree.clear();
	std::vector<TreeWord> words{{0, 1, 0, 2, 0, 1}};
	tree.insert(words.front());
	// Force text growth while the sized input views retained storage; projections reacquire spans.
	for (unsigned copy = 0; copy < 4; ++copy) {
		auto project = fuzz::reentrant_callback([&] { return TreeWord(tree.word(0).begin(), tree.word(0).end()); }, [](auto symbol) { return symbol; });
		tree.insert(tree.word(0) | std::views::reverse, std::ref(project));
		words.emplace_back(words.front().rbegin(), words.front().rend());
		check_tree(tree, words);
	}
}

TEST_CASE("suffix_tree fuzz: allocation sweeps and recovery through clear", "[strings][fuzz][allocation]") {
	TreeWord const values{0, 1, 2, 1, 2, 0, 3, 0, 1, 2};
	FuzzTree source;
	source.insert(values);
	for (unsigned operation = 0; operation < 13; ++operation) {
		fuzz::allocation_sweep(
			[&] {
				FuzzTree out;
				if (operation >= 6) out = source;
				if (operation == 5)
					for (auto symbol : values) out.extend(symbol);
				return out;
			},
			[&](auto &out) {
				switch (operation) {
				case 0:
					out = FuzzTree{};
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
					(void)out.nodes_by_length();
					break;
				case 7:
					(void)out.occurrence_counts();
					break;
				case 8:
					out.for_each_child(out.root(), [](atl::uint32) {});
					break;
				case 9:
					out = source;
					break;
				case 10: {
					auto copy = FuzzTree(source);
					(void)copy;
					break;
				}
				case 11: {
					auto moved = FuzzTree(std::move(out));
					(void)moved;
					break;
				}
				case 12:
					out = FuzzTree(source);
					break;
				}
			},
			[&](auto &out, bool failed) {
				if (operation >= 6 && operation != 11) check_tree(out, {values});
				if (operation == 11) check_tree(out, failed ? std::vector<TreeWord>{values} : std::vector<TreeWord>{});
				if (!failed && operation >= 2 && operation <= 5) {
					if (operation == 4) out.finish_word();
					check_tree(out, {values});
				}
				// No rollback is documented for insertion/extension/sealing. Clear before using a partially built tree.
				out.clear();
				check_tree(out, {});
				out.insert(values);
				check_tree(out, {values});
				out.clear();
				out.insert(std::array{1u});
				check_tree(out, {{1}});
				check_tree(source, {values});
			});
	}
}
