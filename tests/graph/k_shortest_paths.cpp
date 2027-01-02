#include <atl/experimental/graph/k_shortest_paths_variants.hpp>
#include <atl/graph/k_shortest_paths.hpp>
#include <atl/graph/k_shortest_walks.hpp>
#include <atl/types/alias.hpp>
#include <catch2/catch.hpp>
#include <concepts>
#include <cstddef>
#include <forward_list>
#include <iterator>
#include <limits>
#include <ranges>
#include <set>
#include <string>
#include <type_traits>
#include <vector>
#include "../expect_abort.hpp"
#include "../fuzz_support.hpp"
#include "../k_shortest_paths_support.hpp"

namespace {
	namespace g = atl::graph;
	namespace sp = atl_test::simple_paths;
	using V = g::vertex_id;
	template<typename R, typename Sum = void>
	concept accepts_paths = requires(R const &r) { g::k_shortest_paths<Sum>(2, r, 0, 1, 2); };
	static_assert(accepts_paths<std::vector<g::arc<int>>>);
	static_assert(accepts_paths<std::vector<g::arc<double>>, atl::int128>);
	static_assert(!accepts_paths<std::vector<g::arc<std::string>>>);
	static_assert(!accepts_paths<std::vector<g::arc<int>>, std::string>);
	static_assert(!accepts_paths<std::vector<g::arc<int>>, int const>);
	static_assert(!accepts_paths<std::vector<g::arc<>>>);
	static_assert(std::same_as<g::k_shortest_result<int>, g::k_shortest_walks_result<int>>);

	namespace adl_range {
		struct list {
			g::arc<int> data[3]{{0, 1, 1}, {0, 1, 2}, {1, 2, 0}};

			auto begin() { return data; }

			auto end() { return data + 3; }

			friend auto begin(list const &r) { return r.data; }

			friend auto end(list const &r) { return r.data + 3; }
		};

		template<typename Sum = void>
		void k_shortest_paths(V, list const &, V, V, std::size_t, g::k_shortest_result<int> &) { FAIL("ADL redirected library wrapper"); }
	}
}

TEST_CASE("k shortest paths simple identity and walks distinction", "[graph][k_shortest_paths]") {
	std::vector<g::arc<int>> const edges{{0, 1, 1}, {1, 3, 1}, {0, 2, 2}, {2, 3, 2}, {0, 3, 5}, {3, 1, 1}};
	auto const out = g::k_shortest_paths(4, edges, 0, 3, 10);
	REQUIRE(out.lengths == std::vector<int>{2, 4, 5});
	sp::compare(4, edges, 0, 3, 10, out, sp::exhaustive(4, edges, 0, 3));
	REQUIRE(g::k_shortest_walks(4, edges, 0, 3, 5).lengths == std::vector<int>{2, 4, 4, 5, 6});
	std::vector<g::arc<int>> const parallel{{0, 1, 2}, {0, 1, 2}, {0, 1, 1}};
	auto const p = g::k_shortest_paths(2, parallel, 0, 1, 5);
	REQUIRE(p.lengths == std::vector<int>{1, 2, 2});
	REQUIRE(p.edge_ids.front() == 2);
	sp::compare(2, parallel, 0, 1, 5, p, sp::exhaustive(2, parallel, 0, 1));
}

TEST_CASE("k shortest paths zero cycles empty and unreachable", "[graph][k_shortest_paths]") {
	std::vector<g::arc<int>> const edges{{0, 1, 0}, {1, 0, 0}, {1, 1, 0}, {1, 2, 0}, {0, 2, 0}, {2, 0, 0}};
	auto const out = g::k_shortest_paths(4, edges, 0, 2, 10);
	REQUIRE(out.lengths == std::vector<int>{0, 0});
	sp::compare(4, edges, 0, 2, 10, out, sp::exhaustive(4, edges, 0, 2));
	auto const self = g::k_shortest_paths(4, edges, 0, 0, 20);
	REQUIRE(self.lengths == std::vector<int>{0});
	REQUIRE(self.offsets == std::vector<std::size_t>{0, 0});
	REQUIRE(self.edge_ids.empty());
	for (auto k : {0u, 5u}) {
		auto const r = g::k_shortest_paths(4, edges, 0, 3, k);
		REQUIRE(r.lengths.empty());
		REQUIRE(r.offsets == std::vector<std::size_t>{0});
	}
}

TEST_CASE("k shortest paths zero k needs no allocation", "[graph][k_shortest_paths][allocations]") {
	std::forward_list<g::arc<int>> const edges{{0, 1, 1}, {1, 0, 0}};
	g::k_shortest_result<int> out{{7}, {0, 1}, {0}};
	REQUIRE_FALSE(audit_allocations::fails_after(0, [&] { g::k_shortest_paths(100000, edges, 0, 1, 0, out); }));
	REQUIRE(out.lengths.empty());
	REQUIRE(out.offsets == std::vector<std::size_t>{0});
	REQUIRE(out.edge_ids.empty());
	// Owning output still allocates its mandatory offsets={0}, just as walks do.
}

TEST_CASE("k shortest paths ranges and numeric limits", "[graph][k_shortest_paths]") {
	REQUIRE(g::k_shortest_paths(3, adl_range::list{}, 0, 2, 5).lengths == std::vector<int>{1, 2});
	std::forward_list<g::arc<short>> const edges{{0, 1, 3}, {1, 2, 4}};
	REQUIRE(g::k_shortest_paths(3, edges, 0, 2, 2).lengths == std::vector<short>{7});
	std::vector<g::arc<unsigned>> const wide{{0, 1, 4000000000u}, {1, 2, 4000000000u}};
	REQUIRE(g::k_shortest_paths<atl::uint64>(3, wide, 0, 2, 1).lengths == std::vector<atl::uint64>{8000000000ULL});
	std::vector<g::arc<atl::uint64>> const extreme{{0, 1, (std::numeric_limits<atl::uint64>::max)()}};
	REQUIRE(g::k_shortest_paths(2, extreme, 0, 1, 1).lengths.front() == (std::numeric_limits<atl::uint64>::max)());
	auto const character = []<typename Weight>() {
		std::vector<g::arc<Weight>> const chars{{0, 1, Weight(1)}, {1, 2, Weight(2)}};
		REQUIRE(g::k_shortest_paths(3, chars, 0, 2, 2).lengths == std::vector<Weight>{Weight(3)});
	};
	character.template operator()<char>();
	character.template operator()<wchar_t>();
	character.template operator()<char8_t>();
	character.template operator()<char16_t>();
	character.template operator()<char32_t>();
}

TEST_CASE("k shortest paths asserted preconditions", "[graph][k_shortest_paths]") {
	std::vector<g::arc<int>> const empty, negative{{0, 1, -1}}, invalid{{0, 2, 1}};
	REQUIRE(atl_test::aborts([&] { (void)g::k_shortest_paths(0, empty, 0, 0, 1); }));
	REQUIRE(atl_test::aborts([&] { (void)g::k_shortest_paths(2, empty, 2, 0, 1); }));
	REQUIRE(atl_test::aborts([&] { (void)g::k_shortest_paths(2, empty, 0, 2, 1); }));
	REQUIRE(atl_test::aborts([&] { (void)g::k_shortest_paths(2, negative, 0, 1, 0); }));
	REQUIRE(atl_test::aborts([&] { (void)g::k_shortest_paths(2, invalid, 0, 1, 1); }));
	for (double w : {(std::numeric_limits<double>::infinity)(), (std::numeric_limits<double>::quiet_NaN)()}) {
		std::vector<g::arc<double>> const edges{{0, 1, w}};
		REQUIRE(atl_test::aborts([&] { (void)g::k_shortest_paths(2, edges, 0, 0, 1); }));
	}
	std::vector<g::arc<double>> const fractional{{0, 1, 1.5}}, range{{0, 1, 2147483648.0}};
	REQUIRE(atl_test::aborts([&] { (void)g::k_shortest_paths<int>(2, fractional, 0, 1, 1); }));
	REQUIRE(atl_test::aborts([&] { (void)g::k_shortest_paths<int>(2, range, 0, 1, 1); }));
	std::vector<g::arc<unsigned>> const narrowed{{0, 1, 256}};
	REQUIRE(atl_test::aborts([&] { (void)g::k_shortest_paths<unsigned char>(2, narrowed, 0, 1, 1); }));
	std::vector<g::arc<int>> const overflow{{0, 1, (std::numeric_limits<int>::max)()}, {1, 2, 1}};
	REQUIRE(atl_test::aborts([&] { (void)g::k_shortest_paths(3, overflow, 0, 2, 1); }));
}

TEST_CASE("k shortest paths certificate boundaries", "[graph][k_shortest_paths]") {
	g::k_shortest_result<int> out{{0, 0}, {0, 1, 0}, {}};
	REQUIRE_FALSE(sp::valid_offsets(out));
	for (auto offsets : {std::vector<std::size_t>{}, {1, 1, 1}, {0, 0, 1}}) {
		out.offsets = offsets;
		REQUIRE_FALSE(sp::valid_offsets(out));
	}
}

TEST_CASE("k shortest paths integral certificates stay exact above 53 bits", "[graph][k_shortest_paths]") {
	using Length = atl::uint64;
	Length const m = Length(1) << 53;
	std::vector<g::arc<Length>> const edges{{0, 1, m}, {1, 2, 1}, {0, 2, m}};
	// Rounded floating accumulation can mistake the longer sequence for length m.
	g::k_shortest_result<Length> wrong{{m}, {0, 2}, {0, 1}};
	REQUIRE_FALSE(sp::valid_certificate(3, edges, 0, 2, wrong));
	wrong.lengths[0] = m + 1;
	REQUIRE(sp::valid_certificate(3, edges, 0, 2, wrong));
	auto const expected = sp::exhaustive(3, edges, 0, 2);
	REQUIRE(expected.size() == 2);
	REQUIRE(expected[0].length == atl::uint128(m));
	REQUIRE(expected[0].ids == std::vector<V>{2});
	REQUIRE(expected[1].length == atl::uint128(m) + 1);
	REQUIRE(expected[1].ids == std::vector<V>{0, 1});
	// A valid certificate alone cannot establish that this is the shortest path.
	// This exact longer answer used to pass compare() on MSVC.
	REQUIRE_FALSE(sp::valid_prefix_lengths(wrong, expected, 1));
	g::k_shortest_result<Length> const shortest{{m}, {0, 1}, {2}};
	REQUIRE(sp::valid_prefix_lengths(shortest, expected, 1));
	sp::compare(3, edges, 0, 2, 2, g::k_shortest_paths(3, edges, 0, 2, 2), expected);
	// The accumulator must reject overflow rather than silently wrap.
	auto sum = (std::numeric_limits<atl::uint128>::max)();
	REQUIRE_FALSE(sp::accumulate<Length>(sum, 1));
}

TEST_CASE("k shortest paths long spur fans and parallel chain", "[graph][k_shortest_paths]") {
	V const n = 180;
	std::vector<g::arc<int>> edges;
	for (V v = 1; v < n; ++v) {
		edges.push_back({V(v - 1), v, 1});
		edges.push_back({V(v - 1), v, 2});
		if (v + 5 < n) edges.push_back({V(v - 1), V(v + 5), 7});
	}
	auto const out = g::k_shortest_paths(n, edges, 0, n - 1, 40);
	(void)sp::certify(n, edges, 0, n - 1, out);
	REQUIRE(out.lengths.size() == 40);
	REQUIRE(atl::experimental::k_shortest_paths_by_plain_yen(n, edges, 0, n - 1, 40).lengths == out.lengths);
	REQUIRE(atl::experimental::k_shortest_paths_by_target_potential(n, edges, 0, n - 1, 40).lengths == out.lengths);
}

namespace {
	struct counted_arc_iterator {
		using value_type = g::arc<int>;
		using difference_type = signed char;
		using iterator_concept = std::forward_iterator_tag;
		int position{};

		value_type operator*() const { return {0, 1, 1}; }

		counted_arc_iterator &operator++() {
			++position;
			return *this;
		}

		counted_arc_iterator operator++(int) {
			auto old = *this;
			++*this;
			return old;
		}

		bool operator==(counted_arc_iterator const &) const = default;
		friend void operator,(counted_arc_iterator &, V &) = delete;
	};
}

TEST_CASE("k shortest paths unsized counts and hostile caller iterators", "[graph][k_shortest_paths]") {
	auto const input = std::ranges::subrange(counted_arc_iterator{}, counted_arc_iterator{300});
	static_assert(std::ranges::forward_range<decltype(input)>);
	static_assert(!std::ranges::sized_range<decltype(input)>);
	auto const out = g::k_shortest_paths(2, input, 0, 1, 400);
	REQUIRE(out.lengths == std::vector<int>(300, 1));
	REQUIRE(out.edge_ids.size() == 300);
	std::set<V> const unique(out.edge_ids.begin(), out.edge_ids.end());
	REQUIRE(unique.size() == 300);
	if constexpr (std::numeric_limits<std::size_t>::digits > std::numeric_limits<atl::uint32>::digits) {
		auto const k = std::size_t((std::numeric_limits<atl::uint32>::max)()) + 1;
		REQUIRE(g::k_shortest_paths(2, input, 0, 1, k).lengths == out.lengths);
	}
}

TEST_CASE("k shortest paths widens floating search keys", "[graph][k_shortest_paths]") {
	std::vector<g::arc<float>> const edges{{0, 1, 16777216.0f}, {1, 2, 1.0f}, {2, 3, 1.0f}, {3, 4, 1.0f}, {0, 4, 16777218.0f}};
	auto const out = g::k_shortest_paths(5, edges, 0, 4, 2);
	REQUIRE(out.edge_ids.front() == 4);
	REQUIRE(out.lengths == std::vector<float>{16777218.0f, 16777220.0f});
	if constexpr (std::numeric_limits<long double>::digits > std::numeric_limits<double>::digits) {
		std::vector<g::arc<double>> const wider{{0, 1, 0x1p53}, {1, 2, 1}, {2, 3, 1}, {3, 4, 1}, {0, 4, 0x1p53 + 2}};
		auto const result = g::k_shortest_paths(5, wider, 0, 4, 2);
		REQUIRE(result.edge_ids.front() == 4);
		REQUIRE(result.lengths == std::vector<double>{0x1p53 + 2, 0x1p53 + 4});
	}
}

TEST_CASE("k shortest paths stamped workspace wrap and abandoned frontier", "[graph][k_shortest_paths]") {
	g::detail::path_workspace<int> work(4, 4);
	work.edges = {{0, 1, 1}, {1, 3, 1}, {0, 2, 1}, {2, 3, 3}};
	work.build_adjacency(false);
	work.next_search();
	REQUIRE(work.search<false>(0, 1)); // Leaves another vertex in the queue.
	work.banned_vertex[1] = work.epoch;
	work.banned_edge[2] = work.epoch;
	REQUIRE_FALSE(work.search<false>(0, 3));
	// Wrap both counters with stale marks present. A fresh search must forget
	// both the bans and all prior distance/settlement/queue state.
	work.epoch = (std::numeric_limits<std::size_t>::max)();
	work.generation = (std::numeric_limits<std::size_t>::max)();
	work.next_search();
	REQUIRE(work.banned_edge[2] == 0); // This edge is not on the winning path.
	REQUIRE(work.search<false>(0, 3));
	REQUIRE(work.distance[3] == 2);
	REQUIRE(work.path(0, 3) == std::vector<V>{0, 1});
}
