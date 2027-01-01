#include <atl/graph/k_shortest_walks.hpp>
#include <atl/types/alias.hpp>
#include <catch2/catch.hpp>
#include <cstddef>
#include <forward_list>
#include <limits>
#include <string>
#include <type_traits>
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
