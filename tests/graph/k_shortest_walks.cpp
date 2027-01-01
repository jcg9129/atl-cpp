#include <atl/graph/k_shortest_walks.hpp>
#include <atl/types/alias.hpp>
#include <algorithm>
#include <catch2/catch.hpp>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <forward_list>
#include <limits>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
#include "../expect_abort.hpp"

namespace {
	namespace g = atl::graph;
	using V = g::vertex_id;

	template<typename R, typename Sum = void>
	concept accepts_walks = requires(R const &r) { g::k_shortest_walks<Sum>(2, r, 0, 1, 2); };
	static_assert(accepts_walks<std::vector<g::arc<int>>>);
	static_assert(accepts_walks<std::vector<g::arc<double>>, atl::int128>);
	static_assert(!accepts_walks<std::vector<g::arc<std::string>>>);
	static_assert(!accepts_walks<std::vector<g::arc<int>>, std::string>);
	static_assert(!accepts_walks<std::vector<g::arc<int>>, int const>);
	static_assert(!accepts_walks<std::vector<g::arc<>>>);

	namespace adl_range {
		struct list {
			g::arc<int> data[3]{{0, 1, 1}, {0, 1, 2}, {1, 2, 0}};

			// Member lookup cannot iterate a const list; ranges must use the ADL friends.
			auto begin() { return data; }

			auto end() { return data + 3; }

			friend auto begin(list const &r) { return r.data; }

			friend auto end(list const &r) { return r.data + 3; }
		};

		// An unqualified call in an owning wrapper would select this overload.
		template<typename Sum = void>
		void k_shortest_walks(V, list const &, V, V, std::size_t, g::k_shortest_walks_result<int> &) { FAIL("ADL redirected library wrapper"); }

		template<typename Sum = void>
		void k_shortest_walks(V, list const &, V, V, std::size_t, std::vector<int> &) { FAIL("ADL redirected lengths wrapper"); }
	}
}

TEST_CASE("k shortest walks lengths and edge identity", "[graph][k_shortest_walks]") {
	std::vector<g::arc<int>> const edges{{0, 1, 1}, {1, 3, 1}, {0, 2, 2}, {2, 3, 2}, {0, 3, 5}, {3, 1, 1}};
	auto const result = g::k_shortest_walks(4, edges, 0, 3, 7);
	REQUIRE(result.lengths == std::vector<int>{2, 4, 4, 5, 6, 6, 7});
	REQUIRE(result.offsets.size() == 8);
	REQUIRE(std::vector<V>(result.edge_ids.begin(), result.edge_ids.begin() + 2) == std::vector<V>{0, 1});
	REQUIRE(g::k_shortest_walks(4, edges, 0, 3, 7, g::lengths_only) == result.lengths);
	std::vector<g::arc<int>> const parallel{{0, 1, 2}, {0, 1, 2}, {0, 1, 1}};
	auto const p = g::k_shortest_walks(2, parallel, 0, 1, 5);
	REQUIRE(p.lengths == std::vector<int>{1, 2, 2});
	REQUIRE(p.edge_ids.front() == 2);
	REQUIRE(p.edge_ids[1] != p.edge_ids[2]);
}

TEST_CASE("k shortest walks empty, unreachable, zero cycles and target departures", "[graph][k_shortest_walks]") {
	std::vector<g::arc<int>> const edges{{0, 1, 0}, {1, 0, 0}, {1, 1, 0}};
	auto const cycles = g::k_shortest_walks(3, edges, 0, 0, 20);
	REQUIRE(cycles.lengths == std::vector<int>(20, 0));
	REQUIRE(cycles.offsets[1] == 0);
	REQUIRE(cycles.offsets.back() > 0);
	for (auto k : {0u, 5u}) {
		auto const r = g::k_shortest_walks(3, edges, 0, 2, k);
		REQUIRE(r.lengths.empty());
		REQUIRE(r.edge_ids.empty());
		REQUIRE(r.offsets == std::vector<std::size_t>{0});
	}
	std::vector<g::arc<double>> const empty;
	auto const singleton = g::k_shortest_walks(1, empty, 0, 0, 4);
	REQUIRE(singleton.lengths == std::vector<double>{0});
	REQUIRE(singleton.offsets == std::vector<std::size_t>{0, 0});
}

TEST_CASE("k shortest walks ranges, numeric limits and widening", "[graph][k_shortest_walks]") {
	auto const adl = g::k_shortest_walks(3, adl_range::list{}, 0, 2, 5);
	REQUIRE(adl.lengths == std::vector<int>{1, 2});
	REQUIRE(g::k_shortest_walks(3, adl_range::list{}, 0, 2, 5, g::lengths_only) == adl.lengths);
	std::forward_list<g::arc<short>> const forward{{0, 1, 3}, {1, 2, 4}};
	REQUIRE(g::k_shortest_walks(3, forward, 0, 2, 2).lengths == std::vector<short>{7});
	std::vector<g::arc<unsigned>> const wide{{0, 1, 4000000000u}, {1, 2, 4000000000u}};
	REQUIRE(g::k_shortest_walks<atl::uint64>(3, wide, 0, 2, 1).lengths == std::vector<atl::uint64>{8000000000ULL});
	std::vector<g::arc<atl::uint64>> const extreme{{0, 1, (std::numeric_limits<atl::uint64>::max)()}};
	REQUIRE(g::k_shortest_walks(2, extreme, 0, 1, 1).lengths == std::vector<atl::uint64>{(std::numeric_limits<atl::uint64>::max)()});
	REQUIRE(g::k_shortest_walks<atl::int128>(2, extreme, 0, 1, 1).lengths.front() == atl::int128((std::numeric_limits<atl::uint64>::max)()));
	std::vector<g::arc<bool>> const bits{{0, 1, true}};
	REQUIRE(g::k_shortest_walks(2, bits, 0, 1, 1).lengths == std::vector<bool>{true});
	REQUIRE(g::k_shortest_walks<int>(2, bits, 0, 1, 1).lengths == std::vector<int>{1});
}

TEST_CASE("k shortest walks asserted preconditions", "[graph][k_shortest_walks]") {
	std::vector<g::arc<int>> const empty;
	REQUIRE(atl_test::aborts([&] { (void)g::k_shortest_walks(0, empty, 0, 0, 1); }));
	REQUIRE(atl_test::aborts([&] { (void)g::k_shortest_walks(2, empty, 2, 0, 1); }));
	REQUIRE(atl_test::aborts([&] { (void)g::k_shortest_walks(2, empty, 0, 2, 1); }));
	std::vector<g::arc<int>> const negative{{0, 1, -1}}, invalid{{0, 2, 1}};
	REQUIRE(atl_test::aborts([&] { (void)g::k_shortest_walks(2, negative, 0, 1, 1); }));
	REQUIRE(atl_test::aborts([&] { (void)g::k_shortest_walks(2, invalid, 0, 1, 1); }));
	for (double w : {(std::numeric_limits<double>::infinity)(), (std::numeric_limits<double>::quiet_NaN)()}) {
		std::vector<g::arc<double>> const edges{{0, 1, w}};
		REQUIRE(atl_test::aborts([&] { (void)g::k_shortest_walks(2, edges, 0, 1, 1); }));
	}
	std::vector<g::arc<double>> const fractional{{0, 1, 1.5}}, out_of_range{{0, 1, 2147483648.0}};
	REQUIRE(atl_test::aborts([&] { (void)g::k_shortest_walks<int>(2, fractional, 0, 1, 1); }));
	REQUIRE(atl_test::aborts([&] { (void)g::k_shortest_walks<int>(2, out_of_range, 0, 1, 1); }));
	std::vector<g::arc<unsigned>> const narrowed{{0, 1, 256}};
	REQUIRE(atl_test::aborts([&] { (void)g::k_shortest_walks<unsigned char>(2, narrowed, 0, 1, 1); }));

	std::vector<g::arc<int>> const overflow{{0, 1, (std::numeric_limits<int>::max)()}, {1, 2, 1}};
	REQUIRE(atl_test::aborts([&] { (void)g::k_shortest_walks(3, overflow, 0, 2, 1); }));
}

TEST_CASE("k shortest walks character weights and long reconstruction", "[graph][k_shortest_walks]") {
	auto const character = []<typename Weight>() {
		std::vector<g::arc<Weight>> const edges{{0, 1, Weight(1)}, {1, 2, Weight(2)}};
		REQUIRE(g::k_shortest_walks(3, edges, 0, 2, 2).lengths == std::vector<Weight>{Weight(3)});
	};
	character.template operator()<char>();
	character.template operator()<wchar_t>();
	character.template operator()<char8_t>();
	character.template operator()<char16_t>();
	character.template operator()<char32_t>();
	V const n = 20000;
	std::vector<g::arc<int>> edges;
	for (V v = 1; v < n; ++v) {
		edges.push_back({V(v - 1), v, 1});
		edges.push_back({V(v - 1), v, 2});
	}
	auto const out = g::k_shortest_walks(n, edges, 0, n - 1, 4);
	REQUIRE(out.lengths == std::vector<int>{int(n - 1), int(n), int(n), int(n)});
	REQUIRE(out.edge_ids.size() == std::size_t(n - 1) * 4);
	for (std::size_t i = 0; i < out.lengths.size(); ++i) {
		V vertex = 0;
		int length = 0;
		for (auto j = out.offsets[i]; j < out.offsets[i + 1]; ++j) {
			auto const &e = edges[out.edge_ids[j]];
			REQUIRE(e.from == vertex);
			vertex = e.to;
			length += e.weight;
		}
		REQUIRE(vertex == n - 1);
		REQUIRE(length == out.lengths[i]);
	}
	g::k_shortest_walks_result<int> reused = out;
	g::k_shortest_walks(n, edges, n - 1, 0, 4, reused);
	REQUIRE(reused.lengths.empty());
	REQUIRE(reused.edge_ids.empty());
	REQUIRE(reused.offsets == std::vector<std::size_t>{0});
}

TEST_CASE("k shortest walks widens floating distances and sidetracks", "[graph][k_shortest_walks]") {
	V constexpr cycle = 1024;
	std::vector<g::arc<float>> edges{{0, cycle, 16777216.0f}, {0, cycle, 16777728.0f}};
	for (V v = 0; v < cycle; ++v) edges.push_back({v, V((v + 1) % cycle), 1.0f});
	auto const out = g::k_shortest_walks(cycle + 1, edges, 0, cycle, 2);
	STATIC_REQUIRE(std::same_as<typename decltype(out.lengths)::value_type, float>);
	REQUIRE(out.lengths == std::vector<float>{16777216.0f, 16777728.0f});
	REQUIRE(out.offsets == std::vector<std::size_t>{0, 1, 2});
	REQUIRE(out.edge_ids == std::vector<V>{0, 1});
	auto const lengths = g::k_shortest_walks(cycle + 1, edges, 0, cycle, 16385, g::lengths_only);
	REQUIRE(lengths.size() == 16385);
	for (std::size_t i = 0; i < lengths.size(); ++i)
		REQUIRE(lengths[i] == float(16777216 + i * 512));
	REQUIRE(lengths.back() == 25165824.0f);

	// Also require widened queue keys: rounding each +1 back to float would
	// keep cycling below the second direct edge instead of emitting it.
	std::vector<g::arc<float>> const unit_cycle{{0, 1, 16777216.0f}, {0, 1, 16777218.0f}, {0, 0, 1.0f}};
	auto const unit = g::k_shortest_walks(2, unit_cycle, 0, 1, 4);
	REQUIRE(std::ranges::count(unit.edge_ids, V(1)) == 1);
	REQUIRE(unit.lengths.back() == 16777218.0f);

	// The same cancellation at double precision needs long double when wider.
	if constexpr (std::numeric_limits<long double>::digits > std::numeric_limits<double>::digits) {
		double const base = std::ldexp(1.0, std::numeric_limits<double>::digits);
		std::vector<g::arc<double>> wide{{0, 1, base}, {0, 1, base + 512}, {0, 0, 1}};
		auto const r = g::k_shortest_walks(2, wide, 0, 1, 4);
		REQUIRE(r.offsets == std::vector<std::size_t>{0, 1, 3, 6, 10});
		REQUIRE(r.edge_ids == std::vector<V>{0, 2, 0, 2, 2, 0, 2, 2, 2, 0});
	}
}

#if ATL_HAS_INT128
TEST_CASE("k shortest walks float to uint128 avoids overflowing its assertion", "[graph][k_shortest_walks]") {
	struct rounding_guard {
		int previous = std::fegetround();

		~rounding_guard() { std::fesetround(previous); }
	} restore;

	for (int mode : {FE_TONEAREST, FE_DOWNWARD}) {
		REQUIRE(std::fesetround(mode) == 0);
		std::vector<g::arc<float>> edges{{0, 1, 1.0f}};
		std::feclearexcept(FE_ALL_EXCEPT);
		auto const out = g::k_shortest_walks<atl::uint128>(2, edges, 0, 1, 1);
		REQUIRE(std::fetestexcept(FE_OVERFLOW) == 0);
		REQUIRE(out.lengths == std::vector<atl::uint128>{1});
		edges[0].weight = (std::numeric_limits<float>::max)();
		std::feclearexcept(FE_ALL_EXCEPT);
		auto const extreme = g::k_shortest_walks<atl::uint128>(2, edges, 0, 1, 1, g::lengths_only);
		REQUIRE(std::fetestexcept(FE_OVERFLOW) == 0);
		REQUIRE(extreme == std::vector<atl::uint128>{atl::uint128(edges[0].weight)});
	}
}
#endif

TEST_CASE("k shortest walks keeps size_t counts above the compact history bound", "[graph][k_shortest_walks]") {
	if constexpr (std::numeric_limits<std::size_t>::digits > std::numeric_limits<atl::uint32>::digits) {
		std::vector<g::arc<int>> const edges{{0, 1, 1}, {0, 1, 2}};
		auto const k = std::size_t((std::numeric_limits<atl::uint32>::max)()) + 1;
		auto const r = g::k_shortest_walks(2, edges, 0, 1, k);
		REQUIRE(r.lengths == std::vector<int>{1, 2});
		REQUIRE(r.edge_ids == std::vector<V>{0, 1});
		REQUIRE(r.offsets == std::vector<std::size_t>{0, 1, 2});
	}
}

TEST_CASE("k shortest walks distinguishes cyclic edge sequences", "[graph][k_shortest_walks]") {
	std::vector<g::arc<int>> const edges{{0, 0, 1}, {0, 0, 1}};
	auto const out = g::k_shortest_walks(1, edges, 0, 0, 7);
	REQUIRE(out.lengths == std::vector<int>{0, 1, 1, 2, 2, 2, 2});
	std::vector<std::vector<V>> actual;
	for (std::size_t i = 0; i < out.lengths.size(); ++i) {
		std::vector<V> ids;
		for (auto j = out.offsets[i]; j < out.offsets[i + 1]; ++j) ids.push_back(out.edge_ids[j]);
		actual.push_back(std::move(ids));
	}
	std::ranges::sort(actual);
	std::vector<std::vector<V>> expected{{}, {0}, {1}, {0, 0}, {0, 1}, {1, 0}, {1, 1}};
	std::ranges::sort(expected);
	REQUIRE(actual == expected);
}

TEST_CASE("k shortest walks rounds a widened key back to the finite length maximum", "[graph][k_shortest_walks]") {
	if constexpr (std::numeric_limits<float>::is_iec559 && std::numeric_limits<float>::digits == 24
				  && std::numeric_limits<double>::digits == 53) {
		float const maximum = (std::numeric_limits<float>::max)();
		float constexpr distance = 0x1p104f, unit = 0x1p75f;
		// The exact total is FLT_MAX; reverse accumulation in double gives FLT_MAX + unit.
		std::vector<g::arc<float>> const edges{{0, 1, 10.75f * unit}, {1, 2, 10.625f * unit}, {2, 3, 10.625f * unit}, {3, 4, distance - 32.0f * unit}, {4, 5, maximum - distance}};
		auto const out = g::k_shortest_walks(6, edges, 0, 5, 1);
		REQUIRE(out.lengths == std::vector<float>{maximum});
		REQUIRE(out.edge_ids == std::vector<V>{0, 1, 2, 3, 4});
		REQUIRE(g::k_shortest_walks(6, edges, 0, 5, 1, g::lengths_only) == out.lengths);
	}
}

TEST_CASE("k shortest walks validates input when k is zero", "[graph][k_shortest_walks]") {
	for (auto const &edges : {std::vector<g::arc<float>>{{0, 2, 1.0f}},
							  std::vector<g::arc<float>>{{0, 1, -1.0f}},
							  std::vector<g::arc<float>>{{0, 1, (std::numeric_limits<float>::infinity)()}},
							  std::vector<g::arc<float>>{{0, 1, (std::numeric_limits<float>::quiet_NaN)()}}}) {
		REQUIRE(atl_test::aborts([&] { (void)g::k_shortest_walks(2, edges, 0, 1, 0); }));
		REQUIRE(atl_test::aborts([&] { (void)g::k_shortest_walks(2, edges, 0, 1, 0, g::lengths_only); }));
	}
	std::vector<g::arc<float>> const fractional{{0, 1, 1.5f}};
	REQUIRE(atl_test::aborts([&] { (void)g::k_shortest_walks<int>(2, fractional, 0, 1, 0); }));
}

TEST_CASE("k shortest walks documents widened floating cycle absorption", "[graph][k_shortest_walks]") {
	if constexpr (std::numeric_limits<float>::is_iec559 && std::numeric_limits<float>::digits == 24
				  && std::numeric_limits<double>::is_iec559 && std::numeric_limits<double>::digits == 53) {
		V constexpr cycle = 32768;
		float constexpr base = 0x1p53f;
		std::vector<g::arc<float>> edges{{0, cycle, base}};
		for (V v = 0; v < cycle; ++v) edges.push_back({v, V((v + 1) % cycle), 1.0f});
		auto const lengths = g::k_shortest_walks(cycle + 1, edges, 0, cycle, 32769, g::lengths_only);
		REQUIRE(lengths.size() == 32769);
		// Document the current rounding limitation, not exact enumeration: the
		// true last length is base + 2^30, but the positive cycle has zero key cost.
		REQUIRE(std::ranges::all_of(lengths, [](float length) { return length == base; }));
		REQUIRE(base + 0x1p30f > lengths.back());
	}
}
