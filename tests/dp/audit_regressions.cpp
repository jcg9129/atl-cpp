#include <atl/dp/convex_piecewise_linear.hpp>
#include <atl/dp/optimal_partition.hpp>
#include <atl/dp/row_minima.hpp>
#include <atl/dp/segmentation.hpp>
#include <array>
#include <catch2/catch.hpp>
#include <compare>
#include <cstddef>
#include <functional>
#include <utility>
#include <vector>
#include "../../benchmarks/memory.hpp"

namespace {
	template<typename Compare>
	void check_const_comparator() {
		constexpr Compare cmp{};
		constexpr bool less = atl::detail::is_numeric_less_v<decltype(cmp), atl::uint32>;
		static_assert(less || atl::detail::is_numeric_greater_v<decltype(cmp), atl::int32>);
		static_assert(atl::detail::is_numeric_less_v<Compare const &, atl::uint32> == less);
		if constexpr (less) {
			auto cost = [](atl::uint32, atl::uint32) { return atl::uint32{3000000000u}; };
			static_assert(std::same_as<atl::detail::dp_total_t<atl::uint32, decltype(cmp)>, atl::uint64>);
			auto r = atl::optimal_segmentation<decltype(cost) &, decltype(cmp)>(2, cost, cmp);
			CHECK(r.value[2] == 3000000000u);
			CHECK(r.decision[2] == 0);
		} else {
			auto cost = [](atl::uint32, atl::uint32) { return atl::int32{-1500000000}; };
			static_assert(std::same_as<atl::detail::dp_total_t<atl::int32, decltype(cmp)>, atl::int64>);
			auto r = atl::optimal_segmentation<decltype(cost) &, decltype(cmp)>(2, cost, cmp);
			CHECK(r.value[2] == -1500000000);
			CHECK(r.decision[2] == 0);
		}
	}

	// Four useful addition signatures, including consumption of either operand.
	template<int Interface>
	struct storage_value {
		static inline int copies = 0, large_copies = 0, constructions = 0;
		std::vector<unsigned char> data;

		storage_value(unsigned n = 0) : data(n, 1) { ++constructions; }

		storage_value(storage_value const &other) : data(other.data) {
			++constructions;
			++copies;
			if (!data.empty()) ++large_copies;
		}

		storage_value(storage_value &&other) noexcept : data(std::move(other.data)) { ++constructions; }

		storage_value &operator=(storage_value const &) = default;
		storage_value &operator=(storage_value &&) noexcept = default;
		auto operator<=>(storage_value const &) const = default;

		friend storage_value operator+(storage_value const &a, storage_value b)
			requires(Interface == 0)
		{
			b.data.insert(b.data.end(), a.data.begin(), a.data.end());
			return b;
		}

		friend storage_value operator+(storage_value a, storage_value const &b)
			requires(Interface == 1)
		{
			a.data.insert(a.data.end(), b.data.begin(), b.data.end());
			return a;
		}

		friend storage_value operator+(storage_value a, storage_value b)
			requires(Interface == 2)
		{
			b.data.insert(b.data.end(), a.data.begin(), a.data.end());
			return b;
		}

		friend storage_value operator+(storage_value const &a, storage_value const &b)
			requires(Interface == 3)
		{
			return storage_value(unsigned(a.data.size() + b.data.size()));
		}
	};

	template<int Interface, bool Borrowed>
	void check_addition_budget() {
		using value = storage_value<Interface>;
		value const state;
		value const transition(4096);
		auto cost = [&](atl::uint32, atl::uint32) -> decltype(auto) {
			if constexpr (Borrowed)
				return (transition);
			else
				return value(4096);
		};
		auto measure = [&](auto run) {
			value::copies = value::large_copies = value::constructions = 0;
			auto stats = atl_bench::memory::probe(run);
			return std::array<std::size_t, 4>{std::size_t(value::copies), std::size_t(value::large_copies),
											  std::size_t(value::constructions), stats.allocations};
		};
		// The expression used on main, including its materialized previous state.
		auto baseline = measure([&] { return value(value(state) + value(cost(0, 1))); });
		auto current = measure([&] { return atl::detail::add_dp_cost<value>(state, cost, 0, 1); });
		for (std::size_t i = 0; i < baseline.size(); ++i) {
			INFO("interface=" << Interface << " borrowed=" << Borrowed << " counter=" << i);
			CHECK(current[i] <= baseline[i]);
		}
	}

	struct reusable_value {
		static inline int copies = 0;
		std::vector<int> data = std::vector<int>(1024);
		reusable_value() = default;

		reusable_value(reusable_value const &other) : data(other.data) { ++copies; }

		reusable_value(reusable_value &&) noexcept = default;
		reusable_value &operator=(reusable_value const &) = default;
		reusable_value &operator=(reusable_value &&) noexcept = default;
		auto operator<=>(reusable_value const &) const = default;

		friend reusable_value operator+(reusable_value const &a, reusable_value const &b) {
			reusable_value result;
			for (std::size_t i = 0; i < result.data.size(); ++i) result.data[i] = a.data[i] + b.data[i];
			return result;
		}
	};

	struct lvalue_sum {
		int n{};

		friend lvalue_sum operator+(lvalue_sum const &a, lvalue_sum const &b) { return {a.n + b.n}; }

		friend lvalue_sum operator+(lvalue_sum const &, lvalue_sum &&) = delete;
		friend lvalue_sum operator+(lvalue_sum const &, lvalue_sum const &&) = delete;
		auto operator<=>(lvalue_sum const &) const = default;
	};
}

TEST_CASE("audit last F1: explicit const comparators still widen totals", "[dp][audit]") {
	check_const_comparator<std::less<>>();
	check_const_comparator<std::less<unsigned long long>>();
	check_const_comparator<std::ranges::less>();
	check_const_comparator<std::greater<>>();
	check_const_comparator<std::greater<long long>>();
	check_const_comparator<std::ranges::greater>();
}

TEST_CASE("audit last F2: owned additions stay within main's construction and allocation budget", "[dp][audit]") {
	check_addition_budget<0, false>();
	check_addition_budget<1, false>();
	check_addition_budget<2, false>();
	check_addition_budget<3, false>();
	check_addition_budget<0, true>();
	check_addition_budget<1, true>();
	check_addition_budget<2, true>();
	check_addition_budget<3, true>();

	using value = storage_value<0>;
	auto cost = [](atl::uint32 j, atl::uint32) { return value(j == 0 ? 0u : 4096u); };
	value::large_copies = 0;
	auto cuts = atl::optimal_partition_cuts(64, 2, cost);
	CHECK(cuts.boundaries[1] == 1);
	CHECK(cuts.value.data.size() == 4096);
	CHECK(value::large_copies == 0);
	// Exercise the divide-and-conquer engine and segmentation's takeover searches.
	CHECK(atl::optimal_partition(64, 3, cost).back().data.size() == 8192);
	CHECK(value::large_copies == 2); // The two nonempty curve outputs are copied from their rows.
	value::large_copies = 0;
	CHECK(atl::optimal_segmentation(64, cost).value.back().data.empty());
	CHECK(value::large_copies == 0);

	auto lvalue_cost = [](atl::uint32, atl::uint32) { return lvalue_sum{1}; };
	CHECK(atl::optimal_segmentation(3, lvalue_cost).value.back().n == 1);
	CHECK(atl::optimal_partition_cuts(3, 2, lvalue_cost).value.n == 2);
}

TEST_CASE("audit last F3: borrowed costs assign directly into reusable storage", "[dp][audit]") {
	reusable_value const zero;
	auto cost = [&](atl::uint32, atl::uint32) -> reusable_value const & { return zero; };
	reusable_value::copies = 0;
	auto run = [&] { return atl::optimal_partition_cuts(32, 1, cost); };
	auto stats = atl_bench::memory::probe(run);
	// Two rows of 33 already allocated values, their two buffers, choices and boundaries.
	CHECK(stats.allocations <= 2 * 33 + 4); // An unused single-element choice buffer may be elided.
	CHECK(reusable_value::copies == 0);
	auto cuts = run();
	CHECK(cuts.boundaries == std::vector<atl::uint32>{0, 32});
	CHECK(reusable_value::copies == 0);

	// A one-row SMAWK reduction writes its first cost straight into the stack slot.
	reusable_value::copies = 0;
	auto matrix = [&] { return atl::totally_monotone_row_minima(1, 2, cost); };
	stats = atl_bench::memory::probe(matrix);
	CHECK(stats.allocations == 9);		// Seven initial buffers, a comparison and the independent best.
	CHECK(reusable_value::copies == 2); // One comparison and the independent best during interpolation.
	CHECK(matrix().column == std::vector<atl::uint32>{0});

	// Index references are consumed inside assignment/addition, in constant evaluation too.
	constexpr auto borrowed_index = [](atl::uint32 const &, atl::uint32 const &column) -> atl::uint32 const & { return column; };
	STATIC_REQUIRE([&] {
		atl::uint32 destination = 0;
		atl::detail::assign_dp_cost(destination, borrowed_index, 0, 7);
		return destination == 7 && atl::detail::add_dp_cost<atl::uint64>(atl::uint32{3}, borrowed_index, 0, 7) == 10;
	}());
}

TEST_CASE("audit last F5: copying cleared functions omits historical slots and insertion scratch", "[dp][audit]") {
	atl::convex_piecewise_linear<double> f;
	for (int i = 0; i < 4096; ++i) f.add_rising_hinge(double(i));
	(void)f.clip_slopes(0, 0);
	auto copy = [&] { return f; };
	CHECK(atl_bench::memory::probe(copy).allocations == 0);
	auto g = f;
	CHECK(g.leftmost_slope() == 0);
	CHECK(g.rightmost_slope() == 0);
	g.add_absolute(3.0);
	auto assign = [&] { g = f; };
	CHECK(atl_bench::memory::probe(assign).allocations == 0);
	CHECK(g(7.0) == 0.0);
	g.add_rising_hinge(2.0);
	CHECK(g(7.0) == 5.0);

	// Populate insertion scratch without changing the number of logical breakpoints.
	atl::convex_piecewise_linear<double> active;
	for (int i = 0; i < 4096; ++i) active.add_rising_hinge(double(i));
	(void)active.insert_segment(2048, 2.0);
	auto copy_active = [&] { return active; };
	CHECK(atl_bench::memory::probe(copy_active).allocations == 1);
	auto h = active;
	CHECK(h(5000.0) == active(5000.0));
	CHECK(h.rightmost_slope() == active.rightmost_slope());
	auto const *self = &h;
	h = *self;
	CHECK(h(5000.0) == active(5000.0));
}
