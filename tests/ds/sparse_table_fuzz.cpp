#include <atl/ds/sparse_table.hpp>
#include "../range_query_fuzz_support.hpp"

using namespace atl_test;
using namespace atl_test::range_fuzz;

namespace {
	template<template<typename, typename> typename Table>
	void run_tables() {
		auto number = [](std::uint64_t x) { return static_cast<int>(x % 41); };
		SECTION("minimum int8") {
			static_sequence<Table, std::int8_t>(minimum<std::int8_t>{}, minimum<std::int8_t>{}, [](std::uint64_t x) { return static_cast<std::int8_t>(x % 41); });
		}
		SECTION("maximum int16") {
			static_sequence<Table, std::int16_t>(maximum<std::int16_t>{}, maximum<std::int16_t>{}, [](std::uint64_t x) { return static_cast<std::int16_t>(x % 41); });
		}
		SECTION("gcd int32") { static_sequence<Table, std::int32_t>(gcd<std::int32_t>{}, gcd<std::int32_t>{}, number); }
		SECTION("minimum int64") {
			static_sequence<Table, std::int64_t>(minimum<std::int64_t>{}, minimum<std::int64_t>{}, [](std::uint64_t x) { return static_cast<std::int64_t>(x % 41); });
		}
		SECTION("unsigned and") {
			static_sequence<Table, unsigned>(std::bit_and<>{}, std::bit_and<>{}, [](std::uint64_t x) { return static_cast<unsigned>(x % 64); });
		}
		SECTION("stateful ordering") { static_sequence<Table, int>(ranked_minimum{7}, ranked_minimum{3}, number); }
	}

	template<template<typename, typename> typename Table>
	void table_allocations() {
		using S = Table<int, ranked_minimum>;
		std::vector<int> const source{1, 7, 3, 4, 5}, target{6, 7, 8};
		allocations([&] { return S(source, ranked_minimum{7}); }, [&] { return S(target, ranked_minimum{3}); },
					[&](auto const &s) { check_static(s, source, ranked_minimum{7}); },
					[&](auto const &s) { check_static(s, target, ranked_minimum{3}); });
		// Long strings allocate for copied elements, padded rows and algebra results.
		using Strings = Table<std::string, maximum<std::string>>;
		std::vector<std::string> const words{std::string(48, 'c'), std::string(48, 'a'), std::string(48, 'b')}, old{std::string(48, 'z')};
		allocations([&] { return Strings(words); }, [&] { return Strings(old); },
					[&](auto const &s) { check_static(s, words, maximum<std::string>{}); },
					[&](auto const &s) { check_static(s, old, maximum<std::string>{}); });
	}
}

TEST_CASE("sparse_table: replayable differential static ranges", "[sparse_table][fuzz]") { run_tables<atl::sparse_table>(); }

TEST_CASE("disjoint_sparse_table: replayable differential static ranges", "[disjoint_sparse_table][fuzz]") {
	run_tables<atl::disjoint_sparse_table>();
	SECTION("ordered concatenation") {
		static_sequence<atl::disjoint_sparse_table, std::string>(std::plus<>{}, std::plus<>{},
																 [](std::uint64_t x) { return std::string(1, static_cast<char>('a' + x % 26)); });
	}
	SECTION("modular sum") {
		static_sequence<atl::disjoint_sparse_table, int>(modular_add{{17}}, modular_add{{5}}, [](std::uint64_t x) { return static_cast<int>(x % 4); });
	}
}

TEST_CASE("sparse tables: allocation failure sweeps", "[sparse_table][allocations]") {
	SECTION("overlapping") { table_allocations<atl::sparse_table>(); }
	SECTION("disjoint") { table_allocations<atl::disjoint_sparse_table>(); }
	SECTION("allocating operation configuration") {
		using S = atl::disjoint_sparse_table<int, modular_add>;
		std::vector<int> const source{1, 2, 3, 4, 5}, target{3, 4};
		allocations([&] { return S(source, modular_add{{17}}); }, [&] { return S(target, modular_add{{5}}); },
					[&](auto const &s) { check_static(s, source, modular_add{{17}}); },
					[&](auto const &s) { check_static(s, target, modular_add{{5}}); });
	}
}

namespace {
	struct configured_extreme {
		bool is_maximum = false;

		int operator()(int a, int b) const { return is_maximum ? (std::max)(a, b) : (std::min)(a, b); }
	};
}

TEST_CASE("sparse tables: failed copy assignment keeps the operation with its rows", "[sparse_table][regression]") {
	auto regression = []<template<typename, typename> typename Table>() {
		using S = Table<int, configured_extreme>;
		constexpr bool is_overlapping = std::same_as<S, atl::sparse_table<int, configured_extreme>>;
		std::vector<int> const old = is_overlapping ? std::vector<int>{2, 3, 1} : std::vector<int>{1, 2};
		std::vector<int> const input = is_overlapping ? std::vector<int>{3, 4, 5, 6} : std::vector<int>{3, 4, 5};
		S const source(input, configured_extreme{true});
		S target(old, configured_extreme{false});
		REQUIRE(audit_allocations::fails_after(0, [&] { target = source; }));
		check_static(target, old, configured_extreme{false});
		target = source;
		check_static(target, input, configured_extreme{true});
	};
	SECTION("overlapping") { regression.template operator()<atl::sparse_table>(); }
	SECTION("disjoint") { regression.template operator()<atl::disjoint_sparse_table>(); }
}

TEST_CASE("sparse tables: read-only algebra callback reentrancy", "[sparse_table][callbacks]") {
	auto callbacks = []<template<typename, typename> typename Table>() {
		std::vector<int> const model{1, 2, 3, 4};
		std::function<void()> observe;
		Table<int, observed_minimum> values(model, observed_minimum{&observe});
		bool inside = false;
		observe = observer(inside, [&] { check_static(values, model, minimum<int>{}); });
		check_static(values, model, minimum<int>{});
	};
	SECTION("overlapping") { callbacks.template operator()<atl::sparse_table>(); }
	SECTION("disjoint") { callbacks.template operator()<atl::disjoint_sparse_table>(); }
}
