#include <atl/strings/lyndon.hpp>
#include <deque>
#include "../strings_fuzz_support.hpp"

namespace {
	namespace fuzz = atl_test::fuzz;
	namespace strings_fuzz = atl_test::strings_fuzz;

	template<typename Symbol>
	std::vector<Symbol> rotation(std::vector<Symbol> const &values, std::size_t start) {
		auto result = strings_fuzz::slice(values, start, values.size() - start);
		result.insert(result.end(), values.begin(), values.begin() + std::ptrdiff_t(start));
		return result;
	}

	/** @brief Test every positive period directly, without matching or border algorithms. */
	template<typename Symbol>
	std::vector<atl::run> reference_runs(std::vector<Symbol> const &values) {
		std::vector<atl::run> result;
		for (std::size_t left = 0; left < values.size(); ++left)
			for (std::size_t right = left + 2; right <= values.size(); ++right) {
				std::size_t period = 1;
				for (; period < right - left; ++period) {
					bool matches = true;
					for (std::size_t index = left + period; index < right; ++index)
						if (values[index] != values[index - period]) matches = false;
					if (matches) break;
				}
				if (2 * period > right - left) continue;
				if (left > 0 && values[left - 1] == values[left - 1 + period]) continue;
				if (right < values.size() && values[right] == values[right - period]) continue;
				result.push_back({std::uint32_t(period), std::uint32_t(left), std::uint32_t(right)});
			}
		std::sort(result.begin(), result.end());
		return result;
	}

	template<typename Symbol>
	void check_factors(std::vector<Symbol> const &values, std::vector<atl::uint32> const &bounds) {
		REQUIRE(!bounds.empty());
		REQUIRE(bounds.front() == 0);
		REQUIRE(bounds.back() == values.size());
		std::vector<Symbol> concatenated, preceding;
		for (std::size_t index = 1; index < bounds.size(); ++index) {
			REQUIRE(bounds[index - 1] < bounds[index]);
			REQUIRE(bounds[index] <= values.size());
			auto const factor = strings_fuzz::slice(values, bounds[index - 1], bounds[index] - bounds[index - 1]);
			for (std::size_t offset = 1; offset < factor.size(); ++offset) {
				REQUIRE(strings_fuzz::less(factor, strings_fuzz::slice(factor, offset, factor.size() - offset)));
				REQUIRE(strings_fuzz::less(factor, rotation(factor, offset)));
			}
			if (index > 1) REQUIRE_FALSE(strings_fuzz::less(preceding, factor));
			preceding = factor;
			concatenated.insert(concatenated.end(), factor.begin(), factor.end());
		}
		REQUIRE(concatenated == values);
	}

	template<typename Symbol, typename Range, typename Project = std::identity>
	void check_lyndon(std::vector<Symbol> const &values, Range &&input, Project project = {}) {
		auto const bounds = atl::lyndon_factorization(input, project);
		check_factors(values, bounds);
		REQUIRE(atl::lyndon_factorization(input, project) == bounds);
		auto const start = atl::minimal_rotation_index(input, project);
		if (values.empty()) {
			REQUIRE(start == 0);
		} else {
			REQUIRE(start < values.size());
			auto const best = rotation(values, start);
			for (std::size_t offset = 0; offset < values.size(); ++offset)
				REQUIRE_FALSE(strings_fuzz::less(rotation(values, offset), best));
		}
		REQUIRE(atl::runs(input, project) == reference_runs(values));
	}
}

TEST_CASE("lyndon fuzz: independent factor, rotation and maximal-run models", "[strings][fuzz][lyndon]") {
	fuzz::sequence([](auto &random, auto step) {
		auto const values = strings_fuzz::text(random, step, 14);
		check_lyndon(values, values);
		check_lyndon(values, std::span(values));
		std::deque<std::uint32_t> const noncontiguous(values.begin(), values.end());
		check_lyndon(values, noncontiguous);
		auto indices = std::views::iota(std::size_t(0), values.size());
		auto project = fuzz::reentrant_callback([&] { return values; }, [&](std::size_t offset) { return values[offset]; });
		check_lyndon(values, indices, std::ref(project));
	});
}

TEST_CASE("lyndon fuzz: character extremes, strings, proxies and ordered tokens", "[strings][fuzz][lyndon]") {
	strings_fuzz::symbol_types([]<typename Symbol> {
		for (auto const &values : strings_fuzz::typed_texts<Symbol>()) {
			check_lyndon(values, values);
			if constexpr (std::same_as<Symbol, char> || std::same_as<Symbol, signed char> || std::same_as<Symbol, unsigned char>
						  || std::same_as<Symbol, char8_t> || std::same_as<Symbol, char16_t> || std::same_as<Symbol, char32_t> || std::same_as<Symbol, wchar_t>) {
				std::basic_string<Symbol> const characters(values.begin(), values.end());
				check_lyndon(values, characters);
				check_lyndon(values, std::basic_string_view<Symbol>(characters));
			}
		}
	});
	std::vector<bool> bits{false, true, false, true, false};
	check_lyndon(std::vector<int>{0, 1, 0, 1, 0}, bits);
	std::vector<std::string> const tokens{"z", "abc", "z", "abc", ""};
	check_lyndon(tokens, tokens);
	std::vector<atl::int128> const wide{atl::int128(-1), atl::int128(1) << 90, atl::int128(-1), atl::int128(1) << 90};
	check_lyndon(wide, wide);
}

TEST_CASE("lyndon fuzz: allocation sweeps repeat with long, short and empty inputs", "[strings][fuzz][allocation]") {
	auto sweep = [](auto const &values) {
		for (bool const find_runs : {false, true}) {
			fuzz::allocation_sweep(
				[] { return std::vector<atl::uint32>{99, 98, 97}; },
				[&](auto &out) {
					if (find_runs)
						(void)atl::runs(values);
					else
						out = atl::lyndon_factorization(values);
				},
				[&](auto &out, bool failed) {
					if (!failed && !find_runs) check_factors(values, out);
					check_lyndon(values, values);
					out = atl::lyndon_factorization(std::array{1});
					REQUIRE(out == std::vector<atl::uint32>{0, 1});
					out = atl::lyndon_factorization(std::array<int, 0>{});
					REQUIRE(out == std::vector<atl::uint32>{0});
				});
		}
	};
	sweep(std::vector{0, 1, 0, 1, 0, 1, 0, 0, 1, 0});
	sweep(std::vector<std::int64_t>{(std::numeric_limits<std::int64_t>::lowest)(), 0, (std::numeric_limits<std::int64_t>::max)(), 0, 0});
	sweep(std::vector<std::string>{"a", "b", "a", "b", "a"});
	// Rotation has no allocating entry point; no allocation injection is needed.
}
