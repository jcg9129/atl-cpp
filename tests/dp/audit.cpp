#include <atl/dp/convex_piecewise_linear.hpp>
#include <atl/dp/convex_piecewise_linear_forest.hpp>
#include <atl/dp/exact_count_optimum.hpp>
#include <atl/dp/interval_merge.hpp>
#include <atl/dp/optimal_partition.hpp>
#include <atl/dp/row_minima.hpp>
#include <atl/dp/segmentation.hpp>
#include <atl/types/int128.hpp>
#include <catch2/catch.hpp>
#include <cstddef>
#include <functional>
#include <limits>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace audit_adl {
	struct cost {
		int operator()(atl::uint32, atl::uint32) const { return 7; }
	};

	template<typename Last, typename Store>
	void monotone_minima_recurse(atl::uint32, atl::uint32, atl::uint32, atl::uint32,
								 cost &, std::less<> const &, Last const &, Store &) {}

	inline void partition_divide_layer(atl::uint32, atl::uint32, atl::uint32, int const *, int *,
									   atl::uint32 *, cost &, std::less<> const &) {}

	inline atl::detail::knuth_layer_outcome partition_knuth_layer(atl::uint32, atl::uint32 first,
																  atl::uint32, atl::uint32 const *, atl::uint32, int const *, int *, atl::uint32 *, cost &,
																  std::less<> const &, atl::uint64) { return {first, 0}; }

	struct position {
		int n;

		position(int x = 0) : n(x) {}

		operator int() const { return n; }

		position &operator+=(position x) {
			n += x.n;
			return *this;
		}

		position &operator-=(position x) {
			n -= x.n;
			return *this;
		}
	};

	inline position add_forest_positions(position const &, position const &) { return {-99}; }
}

namespace {
	struct category_cost {
		int operator()(atl::uint32 &&, atl::uint32 &&) & { return 7; }

		int operator()(atl::uint32 const &, atl::uint32 const &) & = delete;
	};

	struct category_compare {
		bool operator()(int const &a, int const &b) const { return a < b; }

		bool operator()(int &, int &) const = delete;
	};

	struct score {
		int n{};

		friend score operator+(score const &a, score const &b) { return {a.n + b.n}; }

		friend score operator+(score &&, score &&) = delete;

		friend bool operator>(score const &a, score const &b) { return a.n > b.n; }

		friend bool operator<(score const &, score const &) = delete;
	};

	struct borrowed_number {
		int n;

		borrowed_number(int x = 0) : n(x) {}

		borrowed_number(borrowed_number const &) = default;
		borrowed_number &operator=(borrowed_number const &) = default;

		borrowed_number &operator=(borrowed_number &&other) noexcept {
			n = std::exchange(other.n, 0);
			return *this;
		}

		operator int() const { return n; }
	};

	struct move_only_number {
		int n{};
		move_only_number() = default;

		move_only_number(int x) : n(x) {}

		move_only_number(move_only_number const &) = delete;
		move_only_number &operator=(move_only_number const &) = delete;
		move_only_number(move_only_number &&) = default;
		move_only_number &operator=(move_only_number &&) = default;

		operator int() const { return n; }
	};

	struct member_position {
		int n{};

		member_position(int x = 0) : n(x) {}

		operator int() const { return n; }

		member_position &operator+=(member_position x) {
			n += x.n;
			return *this;
		}

		member_position &operator-=(member_position x) {
			n -= x.n;
			return *this;
		}

		void receive(int const &weight) const {
			CHECK(n == 5);
			CHECK(weight == 1);
		}
	};

	template<typename Solve>
	concept exact_callable = requires(Solve &solve) { atl::exact_count_optimum(1, 0, 0, solve); };

	struct category_number {
		int n{};
		category_number() = default;

		category_number(int &&x) : n(x) {}

		category_number(int &) = delete;

		operator int() const { return n; }
	};

	struct penalty_compare {
		bool operator()(int const &a, int const &b) const & { return a < b; }

		bool operator()(int &&, int &&) & = delete;
	};

	struct sink {
		void operator()(int const &, int const &) const {}

		void operator()(int &, int const &) const = delete;
		void operator()(int const &, int &) const = delete;
	};

	struct counted_value {
		static inline int destroyed = 0;
		long long n;

		counted_value(long long x = 0) : n(x) {}

		operator long long() const { return n; }

		counted_value &operator+=(counted_value x) {
			n += x.n;
			return *this;
		}

		counted_value &operator-=(counted_value x) {
			n -= x.n;
			return *this;
		}

		~counted_value() { ++destroyed; }
	};

	template<typename T, typename Compare>
	void check_numeric_widening(T cost, Compare comp) {
		// Independently enumerate the two segmentations and both merge children in int64.
		atl::int64 const single = cost, pair = atl::int64(cost) + cost;
		atl::int64 const expected = (std::min)(single, pair);
		auto r = atl::optimal_segmentation(2, [=](auto, auto) { return cost; }, comp);
		CHECK(r.value[2] == expected);
		CHECK(r.decision[2] == 0);
		// Check the other additive solvers on independently enumerated, representable squared costs.
		auto squared = [=](atl::uint32 l, atl::uint32 r) -> T {
			return T(atl::int64(r - l) * (r - l) * (atl::int64(cost) / 16));
		};
		atl::int64 two = squared(0, 1) + atl::int64(squared(1, 3));
		for (atl::uint32 j = 2; j < 3; ++j)
			two = (std::min)(two, atl::int64(squared(0, j)) + squared(j, 3));
		CHECK(atl::optimal_partition(3, 2, squared, comp).back() == two);
		CHECK(atl::optimal_partition_cuts(3, 2, squared, comp).value == two);
		CHECK(atl::optimal_interval_merge(3, squared, comp).value(0, 3)
			  == atl::int64(squared(0, 3)) + (std::min)(atl::int64(squared(0, 2)), atl::int64(squared(1, 3))));
	}
}

TEST_CASE("audit d1-F1: range-preserving typed numeric comparators widen totals", "[dp][audit]") {
	check_numeric_widening<atl::int16>(20000, std::less<int>{});
	check_numeric_widening<atl::int16>(20000, std::less<atl::int32>{});
	check_numeric_widening<atl::int32>(2'000'000'000, std::less<atl::int64>{});
	check_numeric_widening<atl::int32>(2'000'000'000, std::less<long long>{});
	auto negative = [](auto, auto) -> atl::int32 { return -2'000'000'000; };
	auto maximum = atl::optimal_segmentation(2, negative, std::greater<atl::int64>{});
	CHECK(maximum.value[2] == -2'000'000'000);
	CHECK(maximum.decision[2] == 0);
	static_assert(std::same_as<atl::detail::dp_total_t<atl::int16, std::greater<atl::int32>>, atl::int32>);
	static_assert(std::same_as<atl::detail::dp_total_t<atl::int32, std::less<atl::int16>>, atl::int32>);
	static_assert(std::same_as<atl::detail::dp_total_t<int, std::less<unsigned>>, int>);
}

TEST_CASE("audit d1-F7: cost and comparison categories match their concepts", "[dp][audit]") {
	category_cost cost;
	CHECK(atl::monotone_row_minima(3, 1, cost).value == std::vector<int>{7, 7, 7});
	CHECK(atl::totally_monotone_row_minima(3, 1, cost).value == std::vector<int>{7, 7, 7});
	CHECK(atl::optimal_segmentation(2, cost).value.back() == 7);
	CHECK(atl::optimal_partition(3, 2, cost).back() == 14);
	CHECK(atl::optimal_partition_cuts(3, 2, cost).value == 14);
	CHECK(atl::optimal_interval_merge(3, cost).value(0, 3) == 14);
	auto columns = [](auto, auto j) { return int(j); };
	CHECK(atl::monotone_row_minima(3, 2, columns, category_compare{}).column == std::vector<atl::uint32>{0, 0, 0});
	CHECK(atl::totally_monotone_row_minima(3, 2, columns, category_compare{}).column == std::vector<atl::uint32>{0, 0, 0});
}

TEST_CASE("audit d1-F7/F8 and d2-F7: generic addition and greater use declared operations", "[dp][audit]") {
	auto cost = [](auto, auto) { return score{1}; };
	static_assert(atl::additive_cost<decltype(cost), std::greater<>>);
	CHECK(atl::optimal_segmentation(2, cost, std::greater<>{}).value.back().n == 2);
	CHECK(atl::optimal_partition(3, 2, cost, std::greater<>{}).back().n == 2);
	CHECK(atl::optimal_partition_cuts(3, 2, cost, std::greater<>{}).value.n == 2);
	auto table = atl::optimal_interval_merge(3, cost, std::greater<>{});
	CHECK(table.value(0, 3).n == 2);
	CHECK(atl::optimal_merge_order(table).size() == 2);
	std::greater<> comp;
	atl::detail::total_order<score, std::greater<>> order{comp};
	CHECK(order(score{3}, score{2}));
	CHECK_FALSE(order(score{2}, score{3}));
}

TEST_CASE("audit d1-F9 and d2-F3: internal calls cannot be intercepted by ADL", "[dp][audit]") {
	audit_adl::cost cost;
	CHECK(atl::monotone_row_minima(3, 1, cost).value == std::vector<int>{7, 7, 7});
	CHECK(atl::optimal_partition(6, 3, cost) == std::vector<int>{7, 14, 21});
	CHECK(atl::optimal_partition_cuts(6, 3, cost).value == 21);
	using P = audit_adl::position;
	atl::detail::forest_breakpoint<P> b{P{2}, 0};
	CHECK(atl::detail::translate_breakpoint{}(P{3}, b).position.n == 5);
	CHECK(atl::detail::compose_forest_translation{}(P{2}, P{3}).n == 5);
}

TEST_CASE("audit d1-F6/F11: boolean access and large triangular indices are safe", "[dp][audit]") {
	atl::interval_merge_result<bool> bits;
	bits.items = 1;
	bits.table.push_back(true);
	// libstdc++ returns bool, libc++ a const bit proxy: both are values, never a dangling reference.
	static_assert(!std::is_reference_v<decltype(bits.value(0, 1))>);
	static_assert(std::convertible_to<decltype(bits.value(0, 1)), bool>);
	CHECK(bits.value(0, 1));
	constexpr atl::uint32 n = 65536;
	atl::interval_merge_result<unsigned char> table;
	table.items = n;
	atl::uint64 expected = 0;
	for (atl::uint32 l = 0; l + 1 < n; ++l) expected += n - l;
	CHECK(table.index(n - 1, n) == expected);
}

TEST_CASE("audit d2-F1/F5: penalized probes snapshot counts and preserve borrowed storage", "[dp][audit]") {
	borrowed_number buffer{3};
	auto solve = [&](int) { return std::tie(buffer, buffer.n); };
	for (int hi : {0, 2}) {
		auto result = atl::exact_count_optimum(3, 0, hi, solve);
		CHECK(result.value.n == 3);
		CHECK(result.price == 0);
		CHECK(result.count == 3);
		CHECK(buffer.n == 3);
	}
	auto arithmetic = atl::exact_count_optimum(1, 0, 0, [](int) { return std::pair{category_number{7}, 1}; });
	CHECK(arithmetic.value.n == 7);
	auto comparison = atl::exact_count_optimum(1, 0, 0, [](int) { return std::pair{7, 1}; }, penalty_compare{});
	CHECK(comparison.value == 7);
	std::pair<move_only_number, int> owned_pair{move_only_number{7}, 1};
	auto owned = [&owned_pair](int) { return std::move(owned_pair); };
	CHECK(atl::exact_count_optimum(1, 0, 0, owned).value.n == 7);
	std::pair<move_only_number, int> borrowed_pair{move_only_number{7}, 1};
	auto borrowed = [&borrowed_pair](int) -> auto & { return borrowed_pair; };
	STATIC_REQUIRE_FALSE(exact_callable<decltype(borrowed)>);

	// A solver may also return its cached pair by lvalue reference.
	struct cached_pair {
		std::pair<int, int> values{7, 1};
	};

	cached_pair holder;
	auto lvalue_pair = [&](int) -> auto & { return holder.values; };
	CHECK(atl::exact_count_optimum(1, 0, 0, lvalue_pair).value == 7);
}

TEST_CASE("audit d2-F2: empty-side floating translations do not shift new hinges", "[dp][audit]") {
	auto check = []<typename T>(T distance) {
		for (bool translate : {false, true}) {
			atl::convex_piecewise_linear<T> f;
			if (translate)
				f.translate(distance);
			else
				f.take_window_minimum(T(0), distance);
			f.add_falling_hinge(T(1));
			f.add_rising_hinge(T(1));
			auto m = f.minimizers();
			REQUIRE(m.lower);
			REQUIRE(m.upper);
			CHECK(*m.lower == T(1));
			CHECK(*m.upper == T(1));
			CHECK(f.minimum() == T(0));
			CHECK(f(T(1)) == T(0));
		}
	};
	check(float(33554432));
	check(double(18014398509481984.0));
}

TEST_CASE("audit d2-F4: moved-from forests have a fresh slope budget", "[dp][audit]") {
	using forest = atl::convex_piecewise_linear_forest<int, signed char>;
	for (bool assign : {false, true}) {
		forest source(1);
		source[source.id(0)].add_rising_hinge(0, 127);
		forest destination = assign ? forest(2) : forest(std::move(source));
		if (assign) destination = std::move(source);
		CHECK(source.function_count() == 0);
		auto id = source.add_function();
		source[id].add_rising_hinge(0, 1);
		CHECK(source[id].rightmost_slope() == 1);
		CHECK(destination[destination.id(0)].rightmost_slope() == 127);
	}
}

TEST_CASE("audit d2-F6: breakpoint callbacks receive const references via invoke", "[dp][audit]") {
	static_assert(atl::breakpoint_sink<sink, int, int>);
	atl::detail::breakpoint_pool<int, int> pool(1);
	pool.push(0, 5, 2);
	CHECK(pool.eat<true>(0, 1, sink{}) == 5);
	pool.visit(0, sink{});
	CHECK(pool.weight(0) == 1);
	atl::detail::breakpoint_pool<member_position, int> member_pool(1);
	member_pool.push(0, member_position{5}, 2);
	CHECK(member_pool.eat<true>(0, 1, &member_position::receive).n == 5);
	member_pool.visit(0, &member_position::receive);
}

TEST_CASE("audit d2-F8: dropping a side destroys its nontrivial breakpoints", "[dp][audit]") {
	for (bool is_falling : {false, true}) {
		for (bool should_clip : {false, true}) {
			auto cost = [&](int n) {
				atl::convex_piecewise_linear<counted_value> f;
				for (int i = 0; i < n; ++i) {
					if (is_falling)
						f.add_falling_hinge(i);
					else
						f.add_rising_hinge(i);
				}
				counted_value::destroyed = 0;
				if (should_clip)
					f.clip_slopes(0, 0);
				else if (is_falling)
					f.take_suffix_minimum();
				else
					f.take_prefix_minimum();
				int const destroyed = counted_value::destroyed;
				CHECK(destroyed >= n);
				CHECK(f.leftmost_slope() == 0);
				CHECK(f.rightmost_slope() == 0);
				f.add_absolute(3);
				CHECK(f(3).n == 0);
				CHECK(f(5).n == 2);
				return destroyed;
			};
			// Temporary values contribute a fixed cost; every removed entry is destroyed now.
			CHECK(cost(4096) - cost(16) == 4096 - 16);
		}
	}
}

namespace {
	constexpr int rounded_merge_costs[5][6] = {
		{0, 16777220, 16777222, 50331656, 83886096, 83886104},
		{0, 0, 16777220, 16777220, 50331656, 50331660},
		{0, 0, 0, 16777220, 50331652, 50331656},
		{0, 0, 0, 0, 16777222, 16777222},
		{0, 0, 0, 0, 0, 16777222}};

	struct borrowed_column {
		constexpr atl::uint32 const &operator()(atl::uint32 const &, atl::uint32 const &j) const { return j; }
	};

	template<typename Cost>
	constexpr bool borrowed_column_check() {
		auto r = atl::monotone_row_minima(1, 2, Cost{});
		return r.column[0] == 0 && r.value[0] == 0;
	}

	template<typename Cost>
	constexpr bool valid_borrowed_column = requires { typename std::enable_if_t<borrowed_column_check<Cost>()>; };

	struct borrowed_price {
		constexpr std::pair<int const &, int> operator()(int const &price) const { return {price, 1}; }
	};

	template<typename Solve>
	constexpr bool borrowed_price_check() {
		for (int hi : {7, 9}) {
			auto r = atl::exact_count_optimum(1, 7, hi, Solve{});
			if (r.value != 0 || r.price != 7 || r.count != 1) return false;
		}
		return true;
	}

	template<typename Solve>
	constexpr bool valid_borrowed_price = requires { typename std::enable_if_t<borrowed_price_check<Solve>()>; };

	struct allocated_value {
		static inline int copied_costs = 0;
		std::vector<int> data;

		allocated_value(int x = 0) : data(1024, x) {}

		allocated_value(allocated_value const &other) : data(other.data) {
			if (data[0] == 1) ++copied_costs;
		}

		allocated_value(allocated_value &&) = default;
		allocated_value &operator=(allocated_value const &) = default;
		allocated_value &operator=(allocated_value &&) = default;

		friend allocated_value operator+(allocated_value const &a, allocated_value const &b) { return allocated_value(a.data[0] + b.data[0]); }

		friend bool operator<(allocated_value const &a, allocated_value const &b) { return a.data[0] < b.data[0]; }
	};
}

TEST_CASE("audit review F1: floating merges compare complete rounded totals", "[dp][audit]") {
	float dp[6][6]{};
	atl::uint32 split[6][6]{};
	for (atl::uint32 len = 2; len <= 5; ++len) {
		for (atl::uint32 l = 0; l + len <= 5; ++l) {
			atl::uint32 const r = l + len;
			dp[l][r] = std::numeric_limits<float>::infinity();
			for (atl::uint32 m = l + 1; m < r; ++m) {
				float const children = dp[l][m] + dp[m][r];
				float const total = children + float(rounded_merge_costs[l][r]);
				if (total < dp[l][r]) {
					dp[l][r] = total;
					split[l][r] = m;
				}
			}
		}
	}
	int calls[5][6]{};
	auto result = atl::optimal_interval_merge(5, [&](atl::uint32 l, atl::uint32 r) {
		++calls[l][r];
		return float(rounded_merge_costs[l][r]);
	});
	CHECK(result.value(0, 5) == 167772192.0f);
	for (atl::uint32 l = 0; l < 5; ++l) {
		for (atl::uint32 r = l + 2; r <= 5; ++r) {
			CHECK(calls[l][r] == 1);
			CHECK(result.value(l, r) == dp[l][r]);
			CHECK(result.splits[result.index(l, r)] == split[l][r]);
		}
	}
	// Reconstruct each subinterval as well as the full tree, including the rounded tie at [0,4).
	for (atl::uint32 n : {4u, 5u}) {
		auto table = atl::optimal_interval_merge(n, [](atl::uint32 l, atl::uint32 r) { return float(rounded_merge_costs[l][r]); });
		float reconstructed[6][6]{};
		auto steps = atl::optimal_merge_order(table);
		REQUIRE(steps.size() == n - 1);
		for (auto const &step : steps) {
			CHECK(step.split == split[step.left][step.right]);
			float const children = reconstructed[step.left][step.split] + reconstructed[step.split][step.right];
			reconstructed[step.left][step.right] = children + float(rounded_merge_costs[step.left][step.right]);
		}
		CHECK(reconstructed[0][n] == dp[0][n]);
	}
}

TEST_CASE("audit review F2: typed floating comparators retain integer equivalences", "[dp][audit]") {
#if !defined(_MSC_VER) || defined(__clang__)
	// The narrowing int -> float comparisons happen inside the user's comparator, through
	// std::invoke, which MSVC reports as C4244; the traits below cover the same rule there.
	auto check = []<typename Value, typename To>(Value direct, Value split_cost) {
		auto cost = [=](atl::uint32 j, atl::uint32 i) { return i == 1 ? Value{} : (j == 0 ? direct : split_cost); };
		auto less = std::less<To>{};
		auto minimum = atl::optimal_segmentation(2, cost, less);
		atl::uint32 const expected_min = less(static_cast<To>(split_cost), static_cast<To>(direct)) ? 1u : 0u;
		CHECK(minimum.decision[2] == expected_min);
		CHECK(minimum.value[2] == (expected_min ? split_cost : direct));
		auto greater = std::greater<To>{};
		auto maximum = atl::optimal_segmentation(2, cost, greater);
		atl::uint32 const expected_max = greater(static_cast<To>(split_cost), static_cast<To>(direct)) ? 1u : 0u;
		CHECK(maximum.decision[2] == expected_max);
		CHECK(maximum.value[2] == (expected_max ? split_cost : direct));
	};
	check.operator()<atl::int32, float>(16777217, 16777216);
	check.operator()<atl::int32, float>(16777216, 16777217);
	check.operator()<atl::int64, double>(9007199254740993LL, 9007199254740992LL);
	check.operator()<atl::int64, double>(9007199254740992LL, 9007199254740993LL);
	check.operator()<atl::int64, long double>(9007199254740993LL, 9007199254740992LL);
#endif
	static_assert(!atl::detail::contains_numeric_range_v<float, atl::int32>);
	static_assert(!atl::detail::contains_numeric_range_v<double, atl::int64>);
	static_assert(atl::detail::contains_numeric_range_v<double, atl::int32>);
	static_assert(!atl::detail::contains_numeric_range_v<bool, int>);
	static_assert(atl::detail::contains_numeric_range_v<int, char>);
}

TEST_CASE("audit review F3: costs borrowing index arguments are materialized during invocation", "[dp][audit]") {
	STATIC_REQUIRE(valid_borrowed_column<borrowed_column>);
	CHECK(borrowed_column_check<borrowed_column>());
	auto r = atl::totally_monotone_row_minima(1, 2, borrowed_column{});
	CHECK(r.column[0] == 0);
	CHECK(r.value[0] == 0);
}

TEST_CASE("audit review F4: probes may borrow their price argument", "[dp][audit]") {
#if !defined(_MSC_VER) || defined(__clang__)
	// Constant evaluation turns a dangling borrowed price into a compile error; MSVC
	// cannot evaluate this search at compile time, so it keeps the runtime check below.
	STATIC_REQUIRE(valid_borrowed_price<borrowed_price>);
#endif
	CHECK(borrowed_price_check<borrowed_price>());
}

TEST_CASE("audit review F5: additive inner loops do not copy materialized transition costs", "[dp][audit]") {
	auto cost = [](atl::uint32 j, atl::uint32) { return allocated_value(j == 0 ? 3 : 1); };
	allocated_value::copied_costs = 0;
	auto r = atl::optimal_partition(2, 2, cost);
	CHECK(r[0].data[0] == 3);
	CHECK(r[1].data[0] == 4);
	CHECK(allocated_value::copied_costs == 0);
	CHECK(atl::optimal_partition_cuts(2, 2, cost).value.data[0] == 4);
	CHECK(atl::optimal_segmentation(2, cost).value[2].data[0] == 3);
	CHECK(allocated_value::copied_costs == 0);
	// Exercise the divide-and-conquer layer as well as the Knuth layer above.
	allocated_value previous[]{3, 3, 3}, current[3];
	atl::uint32 argmin[3]{};
	atl::detail::partition_divide_layer(2, 3, 1, previous, current, argmin, cost, std::less<>{});
	CHECK(current[2].data[0] == 4);
	CHECK(allocated_value::copied_costs == 0);
	auto merge_cost = [](atl::uint32, atl::uint32) { return allocated_value(1); };
	auto table = atl::optimal_interval_merge(3, merge_cost);
	CHECK(table.value(0, 3).data[0] == 2);
	// The merge cost itself is never copied. Stored child/result values can legitimately be copied elsewhere.
	CHECK(allocated_value::copied_costs == 0);
	CHECK(atl::optimal_merge_order(table).size() == 2);
	CHECK(allocated_value::copied_costs == 0);
}

TEST_CASE("audit review F7: native and software 128-bit comparator targets widen integer totals", "[dp][audit]") {
	auto cost = [](atl::uint32, atl::uint32) { return atl::uint32{1} << 31; };
	auto check = [&]<typename Integer>() {
		static_assert(atl::detail::contains_numeric_range_v<Integer, atl::uint32>);
		static_assert(std::same_as<atl::detail::dp_total_t<atl::uint32, std::less<Integer>>, atl::uint64>);
		auto r = atl::optimal_segmentation(2, cost, std::less<Integer>{});
		CHECK(r.value[2] == atl::uint32{1} << 31);
		CHECK(r.decision[2] == 0);
	};
	check.operator()<atl::int128>();
	check.operator()<atl::uint128>();
	check.operator()<atl::detail::software_int128>();
	check.operator()<atl::detail::software_uint128>();
}

TEST_CASE("audit review F8: moved functions reset both offsets and their constant", "[dp][audit]") {
	using function = atl::convex_piecewise_linear<double>;
	for (bool assign : {false, true}) {
		for (bool falling : {false, true}) {
			function f;
			if (falling)
				f.add_falling_hinge(0.0);
			else
				f.add_rising_hinge(0.0);
			f.translate(0x1p55);
			f.add_constant(3.0);
			function moved = assign ? function{} : function(std::move(f));
			if (assign) moved = std::move(f);
			CHECK(f.minimum() == 0.0);
			CHECK(f.leftmost_slope() == 0);
			CHECK(f.rightmost_slope() == 0);
			f.add_rising_hinge(1.0);
			CHECK(moved(0x1p55) == 3.0);
			CHECK(f(1.0) == 0.0);
			CHECK(f(2.0) == 1.0);
		}
	}
	// Forest moves transfer lazy translations with the pool and permit fresh source functions.
	using forest = atl::convex_piecewise_linear_forest<double>;
	for (bool assign : {false, true}) {
		forest f(1);
		f[f.id(0)].add_rising_hinge(0.0);
		f[f.id(0)].translate(0x1p55);
		forest moved = assign ? forest{} : forest(std::move(f));
		if (assign) moved = std::move(f);
		CHECK(f.function_count() == 0);
		auto id = f.add_function();
		f[id].add_rising_hinge(1.0);
		auto fresh_points = f[id].take_breakpoints();
		REQUIRE(fresh_points.size() == 1);
		CHECK(fresh_points[0].position == 1.0);
		CHECK(fresh_points[0].weight == 1);
		auto moved_points = moved[moved.id(0)].take_breakpoints();
		REQUIRE(moved_points.size() == 1);
		CHECK(moved_points[0].position == 0x1p55);
		CHECK(moved_points[0].weight == 1);
	}
}
