#include <atl/ds/coordinate_compression.hpp>
#include <array>
#include <functional>
#include <memory>
#include <vector>
#include "../ds_fuzz_support.hpp"

namespace {
	namespace support = atl_test::ds_fuzz;
	namespace fuzz = atl_test::fuzz;

	struct direction {
		bool descending = false;

		template<typename T, typename U>
		bool operator()(T a, U b) const { return descending ? a > b : a < b; }
	};

	template<typename T, typename Compare>
	std::vector<T> distinct(std::vector<T> values, Compare comp) {
		std::sort(values.begin(), values.end(), comp);
		values.erase(std::unique(values.begin(), values.end(), [&](T a, T b) { return !comp(a, b) && !comp(b, a); }), values.end());
		return values;
	}

	template<typename S, typename T, typename Compare>
	void check(S const &s, std::vector<T> const &model, Compare comp, std::vector<T> queries) {
		REQUIRE(s.size() == model.size());
		REQUIRE(s.empty() == model.empty());
		REQUIRE(std::vector<T>(s.begin(), s.end()) == model);
		for (std::size_t i = 0; i < model.size(); ++i) {
			REQUIRE(s[i] == model[i]);
			REQUIRE(s.rank(s[i]) == i); // aliased scalar argument
			REQUIRE(s.rank_upper(s[i]) == i + 1);
			REQUIRE(s.contains(s[i]));
		}
		auto batch = [&](auto &&range) {
			std::vector<atl::uint32> expected;
			for (auto const x : range) {
				auto const lower = std::lower_bound(model.begin(), model.end(), x, comp);
				auto const upper = std::upper_bound(model.begin(), model.end(), x, comp);
				auto const rank = static_cast<std::size_t>(lower - model.begin());
				REQUIRE(s.rank(x) == rank);
				REQUIRE(s.rank_upper(x) == static_cast<std::size_t>(upper - model.begin()));
				REQUIRE(s.contains(x) == (lower != upper));
				expected.push_back(static_cast<atl::uint32>(rank));
			}
			REQUIRE(s.ranks(range) == expected);
		};
		batch(queries);
		batch(support::wide_size_view<T>(queries));
		batch(s); // query range aliases the stored coordinates
		std::sort(queries.begin(), queries.end(), comp);
		batch(queries);
		if (queries.size() > 2) std::swap(queries[1], queries.back()); // sorted prefix, unsorted suffix
		batch(queries);
		auto unsized = queries | std::views::filter([](auto) { return true; });
		batch(unsized);
		std::vector<atl::uint32> expected;
		for (auto x : queries) expected.push_back(static_cast<atl::uint32>(std::lower_bound(model.begin(), model.end(), x, comp) - model.begin()));
		REQUIRE(s.ranks(support::input_view<T>(queries)) == expected);
	}

	template<typename T>
	void randomized() {
		using compression = atl::coordinate_compression<T, direction>;
		compression s;
		std::vector<T> model;
		direction comp;
		fuzz::sequence([&](auto &random, auto) {
			std::vector<T> values(support::index(random, 70));
			for (auto &x : values) x = support::value<T>(random);
			auto const operation = random() % 13;
			if (operation < 3) {
				comp.descending = random() % 2 != 0;
				model = distinct(values, comp);
				if (operation == 0) s = compression(values, std::identity{}, comp);
				if (operation == 1) s = compression(support::input_view<T>(values), std::identity{}, comp);
				if (operation == 2) s = compression(atl::sorted_unique, model, comp);
			} else if (operation == 3) {
				auto own = std::ranges::subrange(s.begin(), s.end());
				s = compression(own, std::identity{}, comp);
			} else if (operation == 4) {
				auto result = atl::compress(values, std::identity{}, comp);
				check(result.universe, distinct(values, comp), comp, values);
				REQUIRE(result.ranks == result.universe.ranks(values));
			} else {
				support::transfer(s, model, compression{}, [&](auto const &v, auto const &m) { check(v, m, comp, {}); }, operation - 5);
			}
			check(s, model, comp, values);
		},
					   110);
	}
}

TEST_CASE("coordinate_compression: differential operations, limits and custom orders", "[coordinate_compression][fuzz]") {
	randomized<std::int8_t>();
	randomized<std::uint8_t>();
	randomized<std::int64_t>();
}

TEST_CASE("coordinate_compression: radix thresholds, projections and comparator observations", "[coordinate_compression][fuzz]") {
	fuzz::sequence([](auto &random, auto step) {
		std::vector<std::int64_t> values(step % 2 ? 2047 : 2048);
		for (auto &x : values) x = support::value<std::int64_t>(random);
		auto const result = atl::compress(values);
		check(result.universe, distinct(values, std::ranges::less{}), std::ranges::less{}, values);
		REQUIRE(result.ranks == result.universe.ranks(values));
		auto const streamed = atl::compress(support::input_view<std::int64_t>(values));
		REQUIRE(streamed.ranks == result.ranks);
		REQUIRE(std::vector<std::int64_t>(streamed.universe.begin(), streamed.universe.end()) == distinct(values, std::ranges::less{}));
		check(result.universe, distinct(values, std::ranges::less{}), std::ranges::less{}, std::vector<std::int64_t>{-42});
	},
				   4);
	std::vector<std::pair<int, int>> const records{{1, 8}, {2, -4}, {3, 8}};
	atl::coordinate_compression projected(records, &std::pair<int, int>::second);
	atl::coordinate_compression wide(support::wide_size_view<std::pair<int, int>>(records), &std::pair<int, int>::second);
	check(wide, std::vector{-4, 8}, std::ranges::less{}, std::vector{-5, -4, 0, 8, 9});
	check(projected, std::vector{-4, 8}, std::ranges::less{}, std::vector{-5, -4, 0, 8, 9});
	auto result = atl::compress(records, &std::pair<int, int>::second);
	auto wide_result = atl::compress(support::wide_size_view<std::pair<int, int>>(records), &std::pair<int, int>::second);
	REQUIRE(wide_result.ranks == result.ranks);
	REQUIRE(result.ranks == std::vector<atl::uint32>{1, 0, 1});
	using compression = atl::coordinate_compression<int, std::function<bool(int, int)>>;
	compression const *observed = nullptr;
	auto observer = [&] { return observed ? std::vector<int>(observed->begin(), observed->end()) : std::vector<int>{}; };
	auto comparator = fuzz::reentrant_callback(observer, std::less<int>{});
	compression const s(std::vector{7, 1, 3, 3}, std::identity{}, comparator);
	observed = &s;
	check(s, std::vector{1, 3, 7}, std::less<int>{}, std::vector{0, 1, 4, 7, 8});
}

TEST_CASE("coordinate_compression: allocating operations preserve usable universes", "[coordinate_compression][allocations]") {
	std::vector<int> values(2050);
	for (std::size_t i = 0; i < values.size(); ++i) values[i] = static_cast<int>(i % 79) - 39;
	using compression = atl::coordinate_compression<int>;
	compression const source(values);
	auto const expected = distinct(values, std::ranges::less{});
	for (int operation = 0; operation < 12; ++operation) {
		struct state {
			compression s{std::vector{111}};
			std::vector<atl::uint32> ranks;
		};

		fuzz::allocation_sweep(
			[] { return state{}; },
			[&](state &v) {
				if (operation == 0) v.s = compression(values);
				if (operation == 1) v.s = compression(support::input_view<int>(values));
				if (operation == 2) v.s = compression(atl::sorted_unique, expected);
				if (operation == 3) v.s = compression(source);
				if (operation == 4) v.s = source;
				if (operation == 5) {
					auto result = atl::compress(values);
					v.s = std::move(result.universe);
					v.ranks = std::move(result.ranks);
				}
				if (operation == 6) {
					auto result = atl::compress(values, std::identity{}, std::greater<>{});
					v.ranks = std::move(result.ranks);
				}
				if (operation == 7) v.ranks = source.ranks(values);
				if (operation == 8) v.ranks = source.ranks(support::input_view<int>(values));
				if (operation == 9) {
					auto result = atl::compress(support::input_view<int>(values));
					v.ranks = std::move(result.ranks);
				}
				if (operation == 10) v.ranks = source.ranks(expected);
				if (operation == 11) v.ranks = source.ranks(expected | std::views::filter([](int) { return true; }));
			},
			[&](state &v, bool failed) {
				auto const model = std::vector<int>(v.s.begin(), v.s.end());
				REQUIRE(std::is_sorted(model.begin(), model.end()));
				check(v.s, model, std::ranges::less{}, values);
				if (failed || operation >= 6)
					REQUIRE(model == std::vector{111});
				else
					REQUIRE(model == expected);
				if (!failed && (operation == 5 || (operation >= 7 && operation <= 9))) REQUIRE(v.ranks == source.ranks(values));
				if (!failed && operation >= 10) REQUIRE(v.ranks == source.ranks(expected));
				v.s = compression(values);
				check(v.s, expected, std::ranges::less{}, values);
				check(source, expected, std::ranges::less{}, values);
			});
	}
}

TEST_CASE("coordinate_compression: failed comparator copy preserves coordinate ordering", "[coordinate_compression][allocations][regression]") {
	// The large capture makes std::function's copy allocate on every supported STL.
	auto comparator = [](bool descending) -> std::function<bool(int, int)> {
		return [state = std::array<int, 64>{}, descending](int a, int b) { return descending ? a + state[0] > b : a + state[0] < b; };
	};
	using compression = atl::coordinate_compression<int, std::function<bool(int, int)>>;
	compression const source(std::vector{1, 2, 3}, std::identity{}, comparator(true));
	fuzz::allocation_sweep(
		[&] { return compression(std::vector{1, 2, 3}, std::identity{}, comparator(false)); },
		[&](compression &s) { s = source; },
		[&](compression &s, bool failed) {
			// Check the public invariant before assuming any failure guarantee.
			for (std::size_t i = 0; i < s.size(); ++i) REQUIRE(s.rank(s[i]) == i);
			auto const model = failed ? std::vector{1, 2, 3} : std::vector{3, 2, 1};
			check(s, model, direction{!failed}, std::vector{0, 1, 2, 3, 4});
			s = source;
			check(s, std::vector{3, 2, 1}, direction{true}, std::vector{0, 1, 2, 3, 4});
		});
}

namespace {
	/** @brief An order whose state moves with it: a moved-from copy must never be called. */
	struct owned_less {
		std::unique_ptr<int> direction = std::make_unique<int>(1);

		bool operator()(int a, int b) const {
			REQUIRE(direction != nullptr);
			return *direction > 0 ? a < b : a > b;
		}
	};
}

TEST_CASE("coordinate_compression: moved-from object answers bulk queries without its comparator", "[coordinate_compression][regression]") {
	using C = atl::coordinate_compression<int, owned_less>;
	C a(std::array{1, 2});
	C b(std::move(a));
	REQUIRE(a.empty());
	REQUIRE(b.size() == 2);
	REQUIRE(a.ranks(std::array{7}) == std::vector<atl::uint32>{0});
	REQUIRE(a.ranks(std::array{7, 3, 9, 1}) == std::vector<atl::uint32>{0, 0, 0, 0});
	REQUIRE(b.ranks(std::array{0, 2, 3}) == std::vector<atl::uint32>{0, 1, 2});
}
