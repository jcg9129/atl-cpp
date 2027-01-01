#include <atl/experimental/graph/minimum_arborescence_variants.hpp>
#include <atl/graph/minimum_arborescence.hpp>
#include <array>
#include <catch2/catch.hpp>
#include <cstdint>
#include <forward_list>
#include <limits>
#include <type_traits>
#include <vector>
#include "../expect_abort.hpp"

struct arborescence_adapted_record {
	unsigned start, finish;
	short cost;
};

namespace atl::graph {
	template<>
	struct graph_traits<arborescence_adapted_record> {
		static constexpr vertex_id source(arborescence_adapted_record const &e) { return e.start; }

		static constexpr vertex_id target(arborescence_adapted_record const &e) { return e.finish; }

		static constexpr short weight(arborescence_adapted_record const &e) { return e.cost; }
	};
}

namespace {
	namespace g = atl::graph;
	using V = g::vertex_id;
	template<typename R>
	concept accepts_arborescence = requires(R const &r) { g::minimum_arborescence(3, r, 0); };
	template<typename Result>
	concept has_arborescence_total = requires(Result const &result) { result.total; };
	static_assert(!has_arborescence_total<g::arborescence_info<>>);
	static_assert(!has_arborescence_total<g::minimum_arborescence_result<>>);
	static_assert(has_arborescence_total<g::minimum_arborescence_result<int>>);
	static_assert(!accepts_arborescence<std::vector<g::arc<>>>);
	static_assert(!accepts_arborescence<std::vector<g::arc<std::vector<int>>>>);
	static_assert(accepts_arborescence<std::forward_list<g::arc<short>>>);

	template<typename Weight>
	void numeric_case() {
		std::vector<g::arc<Weight>> const edges{{0, 1, Weight(5)}, {1, 2, Weight(1)}, {2, 1, Weight(2)}, {0, 2, Weight(9)}};
		auto const result = g::minimum_arborescence<std::int64_t>(3, edges, 0);
		REQUIRE(result.is_feasible);
		REQUIRE(result.total == 6);
		REQUIRE(result.parent_edge == std::vector<V>{g::none, 0, 1});
		REQUIRE(atl::experimental::minimum_arborescence_by_leftist_heap<std::int64_t>(3, edges, 0).total == 6);
		REQUIRE(atl::experimental::minimum_arborescence_by_chu_liu_edmonds<std::int64_t>(3, edges, 0).total == 6);
	}
}

TEST_CASE("minimum arborescence contracts and expands nested cycles", "[graph][minimum_arborescence]") {
	// {1,2}, then {{1,2},3}; entering the outer cycle must replace an inner edge.
	std::vector<g::arc<int>> const edges{{2, 1, 0}, {1, 2, 0}, {3, 1, 1}, {2, 3, 0}, {0, 2, 8}, {0, 3, 10}, {1, 1, -100}, {1, 0, -200}, {0, 2, 9}};
	auto const r = g::minimum_arborescence<long long>(4, edges, 0);
	REQUIRE(r.is_feasible);
	REQUIRE(r.total == 8);
	REQUIRE(r.parent_edge == std::vector<V>{g::none, 0, 4, 3});
	std::vector<V> out;
	out.reserve(30);
	auto const capacity = out.capacity();
	REQUIRE(g::minimum_arborescence(4, edges, 0, out).is_feasible);
	REQUIRE(out == r.parent_edge);
	REQUIRE(out.capacity() == capacity);
	std::vector<g::arc<int>> const disconnected{{1, 2, -5}, {2, 1, -3}};
	auto const info = g::minimum_arborescence<long long>(3, disconnected, 0, out);
	REQUIRE_FALSE(info.is_feasible);
	REQUIRE(info.total == 0);
	REQUIRE(out.empty());
	REQUIRE(out.capacity() == capacity);
	REQUIRE(g::minimum_arborescence(4, edges, 0, out).is_feasible);
	REQUIRE(out == r.parent_edge);
}

TEST_CASE("minimum arborescence singleton, arbitrary root, forward ranges and numeric types", "[graph][minimum_arborescence]") {
	std::vector<g::arc<double>> const loops{{0, 0, -3.5}};
	auto const singleton = g::minimum_arborescence<double>(1, loops, 0);
	REQUIRE(singleton.is_feasible);
	REQUIRE(singleton.total == 0);
	REQUIRE(singleton.parent_edge == std::vector<V>{g::none});
	std::forward_list<g::arc<double>> const edges{{2, 0, -1.25}, {0, 1, -2.5}, {2, 1, 5.0}, {1, 2, -20.0}};
	auto const r = g::minimum_arborescence<double>(3, edges, 2);
	REQUIRE(r.is_feasible);
	REQUIRE(r.total == -3.75);
	REQUIRE(r.parent_edge == std::vector<V>{0, 1, g::none});
	numeric_case<signed char>();
	numeric_case<unsigned char>();
	numeric_case<short>();
	numeric_case<unsigned short>();
	numeric_case<int>();
	numeric_case<unsigned>();
	numeric_case<long long>();
	numeric_case<unsigned long long>();
	numeric_case<float>();
	numeric_case<double>();
	numeric_case<long double>();
	std::array const bool_edges{g::arc<bool>{0, 1, true}, g::arc<bool>{1, 2, false}};
	REQUIRE(g::minimum_arborescence<int>(3, bool_edges, 0).total == 1);
	std::array const wide_edges{g::arc<std::uint64_t>{0, 1, (std::numeric_limits<std::uint64_t>::max)()}, g::arc<std::uint64_t>{1, 2, 0}, g::arc<std::uint64_t>{2, 1, 1}};
	REQUIRE(g::minimum_arborescence<atl::int128>(3, wide_edges, 0).total == atl::int128((std::numeric_limits<std::uint64_t>::max)()));
}

TEST_CASE("minimum arborescence asserted preconditions", "[graph][minimum_arborescence]") {
	std::vector<g::arc<int>> const empty;
	REQUIRE(atl_test::aborts([&] { (void)g::minimum_arborescence(0, empty, 0); }));
	REQUIRE(atl_test::aborts([&] { (void)g::minimum_arborescence(V(1) << 31, empty, 0); }));
	REQUIRE(atl_test::aborts([&] { (void)g::minimum_arborescence(2, empty, 2); }));
	std::vector<g::arc<int>> const invalid{{0, 2, 0}};
	REQUIRE(atl_test::aborts([&] { (void)g::minimum_arborescence(2, invalid, 0); }));
	std::vector<g::arc<double>> const infinite{{0, 1, std::numeric_limits<double>::infinity()}};
	REQUIRE(atl_test::aborts([&] { (void)g::minimum_arborescence(2, infinite, 0); }));
	std::vector<g::arc<double>> const nan{{0, 1, std::numeric_limits<double>::quiet_NaN()}};
	REQUIRE(atl_test::aborts([&] { (void)g::minimum_arborescence(2, nan, 0); }));
}

TEST_CASE("minimum arborescence adapts edge records and accumulates in vertex order", "[graph][minimum_arborescence]") {
	std::forward_list<arborescence_adapted_record> const input{{2, 0, 5}, {2, 1, -4}, {1, 0, 1}};

	struct trace {
		std::vector<int> values;
		trace() = default;

		explicit trace(short value) : values{value} {}

		trace &operator+=(trace const &value) {
			values.insert(values.end(), value.values.begin(), value.values.end());
			return *this;
		}
	};

	auto const result = g::minimum_arborescence<trace>(3, input, 2);
	REQUIRE(result.is_feasible);
	REQUIRE(result.total.values == std::vector<int>{1, -4});
	REQUIRE(result.parent_edge == std::vector<V>{2, 1, g::none});
	std::vector<g::arc<std::int64_t>> const extreme{{0, 1, (std::numeric_limits<std::int64_t>::lowest)()}};
	REQUIRE(g::minimum_arborescence<std::int64_t>(2, extreme, 0).total == (std::numeric_limits<std::int64_t>::lowest)());
}

namespace arborescence_api_checks {
	/** @brief Accumulator whose only default constructor is explicit. */
	struct explicit_sum {
		int value;

		explicit constexpr explicit_sum(int x = 0) : value(x) {}

		constexpr explicit_sum &operator+=(explicit_sum const &other) {
			value += other.value;
			return *this;
		}
	};

	/** @brief Const iteration reachable only through ADL begin/end. */
	struct adl_only_range {
		g::arc<int> a[2]{{0, 1, 3}, {1, 2, 4}};

		g::arc<int> *begin() { return a; }

		g::arc<int> *end() { return a + 2; }

		friend g::arc<int> const *begin(adl_only_range const &r) { return r.a; }

		friend g::arc<int> const *end(adl_only_range const &r) { return r.a + 2; }
	};

	namespace app {
		struct list : std::vector<g::arc<int>> {};

		/** @brief A more specialized user overload that unqualified calls would find by ADL. */
		template<typename Sum>
		g::arborescence_info<Sum> minimum_arborescence(g::vertex_id, list const &, g::vertex_id, std::vector<g::vertex_id> &) {
			return {false};
		}
	}
}

TEST_CASE("minimum arborescence generic API: explicit accumulators, ADL ranges and overloads", "[graph][minimum_arborescence]") {
	using namespace arborescence_api_checks;
	std::vector<g::arc<int>> const one{{0, 1, 5}};
	auto const result = g::minimum_arborescence<explicit_sum>(2, one, 0);
	REQUIRE(result.is_feasible);
	REQUIRE(result.total.value == 5);
	auto const infeasible = g::minimum_arborescence<explicit_sum>(3, one, 0);
	REQUIRE_FALSE(infeasible.is_feasible);
	REQUIRE(infeasible.total.value == 0);
	static_assert(std::ranges::forward_range<adl_only_range const>);
	auto const adl = g::minimum_arborescence<int>(3, adl_only_range{}, 0);
	REQUIRE(adl.is_feasible);
	REQUIRE(adl.total == 7);
	REQUIRE(adl.parent_edge == std::vector<V>{g::none, 0, 1});
	app::list singleton;
	auto const redirected = g::minimum_arborescence(1, singleton, 0);
	REQUIRE(redirected.is_feasible);
	REQUIRE(redirected.parent_edge == std::vector<V>{g::none});
}

TEST_CASE("minimum arborescence widens float keys: rounding reproducers are exact", "[graph][minimum_arborescence]") {
	constexpr float A = 0x1p26f;
	// Cycle {1, 2}: the entering costs A and A - 1 tie in float but not in double.
	std::vector<g::arc<float>> const tie{{2, 1, -A}, {1, 2, 0}, {0, 2, A}, {0, 1, -1}};
	auto const a = g::minimum_arborescence<double>(3, tie, 0);
	REQUIRE(a.is_feasible);
	REQUIRE(a.total == -1);
	REQUIRE(a.parent_edge == std::vector<V>{g::none, 3, 1});
	// Two nested contractions: ((A + 16) - A) - 2 = 14, but (A + 16) + (-A - 2) = 16 in float.
	std::vector<g::arc<float>> const composed{{2, 1, A}, {3, 1, A + 16}, {4, 1, A + 8}, {0, 1, A + 24}, {1, 2, 0}, {4, 2, 2}, {2, 4, 0}, {0, 4, 15}, {0, 3, -A - 16}};
	auto const b = g::minimum_arborescence<double>(5, composed, 0);
	REQUIRE(b.is_feasible);
	REQUIRE(b.total == 0);
	REQUIRE(b.parent_edge == std::vector<V>{g::none, 1, 4, 8, 6});
	auto const c = atl::experimental::minimum_arborescence_by_leftist_heap<double>(5, composed, 0);
	REQUIRE(c.total == 0);
}
