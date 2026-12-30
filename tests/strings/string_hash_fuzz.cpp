#include <atl/strings/string_hash.hpp>
#include <deque>
#include <optional>
#include "../strings_fuzz_support.hpp"
#include "input_only.hpp"

namespace {
	namespace fuzz = atl_test::fuzz;
	namespace strings_fuzz = atl_test::strings_fuzz;

	template<typename Symbol>
	void check_hash(atl::string_hash const &hash, std::vector<Symbol> const &values, std::uint64_t base) {
		REQUIRE(hash.size() == values.size());
		REQUIRE(hash.base() == base % atl::string_hash::mod);
		REQUIRE(hash.full_hash() == atl::hash_of(test::input_only(values), base));
		REQUIRE(hash.full_hash() < atl::string_hash::mod);
		// Store the first hash for each CONTENT, never infer different content from different hashes.
		std::map<std::vector<Symbol>, std::pair<std::size_t, std::size_t>> first_occurrence;
		for (std::size_t left = 0; left <= values.size(); ++left)
			for (std::size_t right = left; right <= values.size(); ++right) {
				auto const part = strings_fuzz::slice(values, left, right - left);
				auto const fingerprint = hash.substring_hash(left, right);
				REQUIRE(fingerprint < atl::string_hash::mod);
				REQUIRE(fingerprint == atl::hash_of(std::span(part), base));
				if (left == right) REQUIRE(fingerprint == 0);
				auto const [entry, inserted] = first_occurrence.emplace(part, std::pair{left, right});
				if (!inserted) {
					auto const [other_left, other_right] = entry->second;
					REQUIRE(hash.substring_hash(other_left, other_right) == fingerprint);
					REQUIRE(hash.equal(other_left, other_right, left, right));
				}
			}
		for (std::size_t split = 0; split <= values.size(); ++split) {
			REQUIRE(hash.concat(hash.substring_hash(0, split), hash.substring_hash(split, values.size()), values.size() - split) == hash.full_hash());
			REQUIRE(hash.lcp(split, split) == values.size() - split);
		}
		if (!values.empty()) REQUIRE_FALSE(hash.equal(0, 0, 0, 1)); // unequal lengths are always rejected
	}

	template<typename Symbol>
	void check_lcp(atl::string_hash const &left_hash, std::vector<Symbol> const &left, atl::string_hash const &right_hash, std::vector<Symbol> const &right) {
		for (std::size_t left_start = 0; left_start <= left.size(); ++left_start)
			for (std::size_t right_start = 0; right_start <= right.size(); ++right_start) {
				auto const limit = (std::min)(left.size() - left_start, right.size() - right_start);
				std::size_t common = 0;
				while (common < limit && left[left_start + common] == right[right_start + common]) ++common;
				auto const estimate = left_hash.lcp(left_start, right_hash, right_start);
				REQUIRE(estimate >= common);
				REQUIRE(estimate <= limit);
				if (&left_hash == &right_hash) REQUIRE(left_hash.lcp(left_start, right_start) == estimate);
			}
	}

	template<typename Symbol, typename Range, typename Project = std::identity>
	void check_range(std::vector<Symbol> const &values, Range &&input, std::uint64_t base, Project project = {}) {
		atl::string_hash const hash(input, base, project);
		check_hash(hash, values, base);
		REQUIRE(atl::hash_of(input, base, project) == hash.full_hash());
	}
}

TEST_CASE("string_hash fuzz: substring equality, online append, concatenation and LCP guarantees", "[strings][fuzz][string_hash]") {
	fuzz::sequence([](auto &random, auto step) {
		auto const values = strings_fuzz::text(random, step, 10);
		auto const other = strings_fuzz::text(random, step + 3, 8);
		std::array<std::uint64_t, 7> const bases{2, 131, atl::string_hash::mod - 2, atl::string_hash::mod - 1, atl::string_hash::mod + 2, (std::numeric_limits<std::uint64_t>::max)(), 2 + random() % (atl::string_hash::mod - 3)};
		auto const base = bases[std::size_t(step % bases.size())];
		atl::string_hash hash{test::input_only(values), base};
		atl::string_hash const other_hash(other, base);
		check_hash(hash, values, base);
		check_lcp(hash, values, hash, values);
		check_lcp(hash, values, other_hash, other);
		atl::string_hash online(base);
		online.reserve(values.size());
		for (std::size_t index = 0; index < values.size(); ++index) {
			online.push_back(values[index]);
			REQUIRE(online.full_hash() == hash.substring_hash(0, index + 1));
		}
		check_hash(online, values, base);
		// A shorter instance forces concat's power-by-squaring fallback for a long right part.
		atl::string_hash const tiny(base);
		auto joined = values;
		joined.insert(joined.end(), other.begin(), other.end());
		REQUIRE(tiny.concat(hash.full_hash(), other_hash.full_hash(), other.size()) == atl::hash_of(joined, base));
		// Assignment must discard all old suffixes, powers and the old base.
		hash = atl::string_hash(std::array{1}, 3);
		check_hash(hash, std::vector<int>{1}, 3);
		hash = atl::string_hash(base);
		check_hash(hash, std::vector<int>{}, base);
	});
}

TEST_CASE("string_hash fuzz: accepted widths, projected ranges and deterministic defaults", "[strings][fuzz][string_hash]") {
	strings_fuzz::symbol_types([]<typename Symbol> {
		for (auto const &values : strings_fuzz::typed_texts<Symbol>()) {
			check_range(values, values, 2);
			check_range(values, std::span(values), atl::string_hash::mod - 1);
			std::deque<Symbol> const noncontiguous(values.begin(), values.end());
			check_range(values, noncontiguous, 131);
			check_hash(atl::string_hash(test::input_only(values), 131), values, 131);
			auto offsets = std::views::iota(std::size_t(0), values.size());
			auto project = fuzz::reentrant_callback([&] { return values; }, [&](std::size_t offset) { return values[offset]; });
			check_range(values, offsets, 131, std::ref(project));
			if constexpr (std::same_as<Symbol, char> || std::same_as<Symbol, wchar_t> || std::same_as<Symbol, char8_t> || std::same_as<Symbol, char16_t> || std::same_as<Symbol, char32_t>) {
				std::basic_string<Symbol> const characters(values.begin(), values.end());
				check_range(values, characters, 131);
				check_range(values, std::basic_string_view<Symbol>(characters), 131);
			}
		}
	});
	std::vector<bool> bits{true, false, true, false};
	check_range(std::vector<int>{1, 0, 1, 0}, bits, 131, [](auto bit) { return int(bit); });
	std::vector<atl::int128> const wide{atl::int128(-1), atl::int128(1) << 90, atl::int128(-1)};
	check_range(wide, wide, 131);
	for (auto seed : {std::uint64_t(0), std::uint64_t(1), (std::numeric_limits<std::uint64_t>::max)()}) {
		atl::set_hash_seed(seed);
		atl::string_hash const first(std::string_view("aba"));
		atl::set_hash_seed(seed);
		atl::string_hash const second(std::vector<int>{'a', 'b', 'a'});
		REQUIRE(first.base() == atl::string_hash::default_base());
		REQUIRE(first.base() == second.base());
		REQUIRE(first.base() >= 2);
		REQUIRE(first.base() <= atl::string_hash::mod - 2);
		REQUIRE(first.full_hash() == second.full_hash());
		REQUIRE(atl::hash_of(std::string_view("aba")) == first.full_hash());
	}
	// At base -1, a run of zero symbols hashes to 1 at odd lengths and 0 at even lengths.
	// These conceptual right parts have the stated lengths without materializing huge strings.
	atl::string_hash const empty(atl::string_hash::mod - 1);
	REQUIRE(empty.concat(0, 1, (std::numeric_limits<std::size_t>::max)()) == 1);
	REQUIRE(empty.concat(1, 0, (std::numeric_limits<std::size_t>::max)() - 1) == 1);
}

TEST_CASE("string_hash fuzz: allocation sweeps and the strong copy assignment guarantee", "[strings][fuzz][allocation]") {
	std::vector<int> const values{0, 1, 0, 2, 0, 1, 0};
	atl::string_hash const source(values, 131);
	for (int operation = 0; operation < 8; ++operation) {
		fuzz::allocation_sweep([] { return atl::string_hash(std::array{1}, 2); }, [&](auto &hash) {
			switch (operation) {
			case 0: { atl::string_hash built{test::input_only(values), 131}; (void)built; break; }
			case 1: { auto copied = source; (void)copied; break; }
			case 2: hash = source; break;
			case 3: hash.reserve(200); break;
			case 4: hash.push_back(2); break;
			case 5: { auto moved = std::move(hash); (void)moved; hash.push_back(2); break; }
			case 6: { atl::string_hash built(values, 131); (void)built; break; }
			default: { atl::string_hash constructed(2); (void)constructed; break; }
			} }, [&](auto &hash, bool failed) {
			if ((operation == 2 && failed) || operation == 0 || operation == 1 || operation == 3 || operation == 6 || operation == 7) check_hash(hash, std::vector<int>{1}, 2);
			if (operation == 2 && !failed) check_hash(hash, values, 131);
			if (operation == 4 && !failed) check_hash(hash, std::vector<int>{1, 2}, 2);
			if (operation == 5 && !failed) check_hash(hash, std::vector<int>{2}, 2);
			// A failed append can only be destroyed or assigned; replace it before any query.
			hash = source;
			check_hash(hash, values, 131);
			hash.push_back(0);
			auto appended = values;
			appended.push_back(0);
			check_hash(hash, appended, 131); });
	}
	REQUIRE_FALSE(audit_allocations::fails_after(0, [&] { (void)atl::hash_of(test::input_only(values), 131); }));
}
