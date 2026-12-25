#include <atl/dp/convex_piecewise_linear.hpp>
#include <atl/dp/convex_piecewise_linear_forest.hpp>
#include <atl/dp/exact_count_optimum.hpp>
#include <atl/dp/interval_merge.hpp>
#include <atl/dp/optimal_partition.hpp>
#include <atl/dp/row_minima.hpp>
#include <atl/dp/segmentation.hpp>
#include <catch2/catch.hpp>
#include <cstddef>
#include <functional>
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
	static_assert(std::same_as<decltype(bits.value(0, 1)), bool>);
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

TEST_CASE("audit d2-F8: clearing nontrivial breakpoint storage has constant destruction cost", "[dp][audit]") {
	auto cost = [](int n) {
		atl::convex_piecewise_linear<counted_value> f;
		for (int i = 0; i < n; ++i) f.add_rising_hinge(i);
		counted_value::destroyed = 0;
		f.take_prefix_minimum();
		int const destroyed = counted_value::destroyed;
		CHECK(f.rightmost_slope() == 0);
		f.add_absolute(3);
		CHECK(f(3).n == 0);
		CHECK(f(5).n == 2);
		return destroyed;
	};
	CHECK(cost(4096) == cost(16));
}
