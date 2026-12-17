#include <atl/ds/indexed_d_ary_heap.hpp>
#include <atl/ds/radix_heap.hpp>
#include <atl/ds/static_vector.hpp>
#include <atl/graph/csr.hpp>
#include <atl/graph/dijkstra.hpp>
#include <algorithm>
#include <array>
#include <catch2/catch.hpp>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <limits>
#include <list>
#include <memory>
#include <new>
#include <random>
#include <ranges>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>
#include "../expect_abort.hpp"
#include "copy_failure_test_support.hpp"
#include "search_view_test_access.hpp"

namespace dijkstra_traits_fixture {
	struct entry {
		atl::graph::vertex_id endpoint;
		int length;

		entry(atl::graph::vertex_id v, int w) : endpoint(v), length(w) {}

		entry(entry const &) = delete;
		entry &operator=(entry const &) = delete;
		entry(entry &&) = default;
		entry &operator=(entry &&) = default;
	};
}

template<>
struct atl::graph::graph_traits<dijkstra_traits_fixture::entry> {
	static auto target(dijkstra_traits_fixture::entry const &e) { return e.endpoint; }

	static auto weight(dijkstra_traits_fixture::entry const &e) { return e.length; }
};

namespace g = atl::graph;

namespace {
	// Quadratic selection deliberately avoids sharing the library's heap logic.
	template<typename Dist>
	auto reference(std::vector<std::vector<g::edge<Dist>>> const &rows, std::vector<g::vertex_id> const &sources) {
		std::vector<Dist> distance(rows.size(), (std::numeric_limits<Dist>::max)());
		std::vector<bool> is_done(rows.size());
		for (auto s : sources) distance[s] = 0;
		for (std::size_t i = 0; i < rows.size(); ++i) {
			g::vertex_id best = g::none;
			for (g::vertex_id v = 0; v < rows.size(); ++v)
				if (!is_done[v] && distance[v] != (std::numeric_limits<Dist>::max)()
					&& (best == g::none || distance[v] < distance[best])) best = v;
			if (best == g::none) break;
			is_done[best] = true;
			for (auto e : rows[best]) distance[e.to] = (std::min)(distance[e.to], Dist(distance[best] + e.weight));
		}
		return distance;
	}

	template<typename Dist>
	void random_checks() {
		std::mt19937_64 rng(99817);
		for (unsigned trial = 0; trial < 100; ++trial) {
			auto n = std::size_t(1 + rng() % 65);
			std::vector<std::vector<g::edge<Dist>>> rows(n);
			std::vector<g::arc<Dist>> arcs;
			for (std::size_t i = 0, m = std::size_t(rng() % (5 * n)); i < m; ++i) {
				auto u = g::vertex_id(rng() % n), v = g::vertex_id(rng() % n);
				auto w = Dist(rng() % 33);
				if constexpr (std::floating_point<Dist>) w /= Dist(4);
				rows[u].push_back({v, w});
				arcs.push_back({u, v, w});
			}
			std::vector<g::vertex_id> const sources{g::vertex_id(rng() % n), g::vertex_id(rng() % n), 0, 0};
			auto expected = reference(rows, sources);
			auto check = [&]<typename Graph>(Graph const &graph) {
				auto search = g::dijkstra(graph, sources);
				std::vector<bool> is_seen(n);
				Dist previous = 0;
				for (auto [v, parent, distance] : search) {
					REQUIRE_FALSE(is_seen[v]);
					is_seen[v] = true;
					REQUIRE(distance >= previous);
					previous = distance;
					REQUIRE(distance == expected[v]);
					REQUIRE(search.distance(v) == distance);
					REQUIRE(search.parent(v) == parent);
					if (v != parent) {
						REQUIRE(is_seen[parent]);
						auto const &e = search.edge_to(v);
						REQUIRE(g::target(e) == v);
						REQUIRE(search.distance(parent) + g::weight(e) == distance);
						bool is_in_row = false;
						for (auto const &arc : g::out_edges(graph, parent)) is_in_row |= std::addressof(arc) == std::addressof(e);
						REQUIRE(is_in_row);
					} else
						REQUIRE(distance == 0);
				}
				for (g::vertex_id v = 0; v < n; ++v) {
					REQUIRE(search.distance(v) == expected[v]);
					REQUIRE(search.reachable(v) == is_seen[v]);
				}
			};
			check(rows);
			check(g::csr(n, arcs));
			auto queue_check = [&](auto heap) {
				auto search = g::dijkstra(rows, sources, std::move(heap));
				search.finish();
				for (g::vertex_id v = 0; v < n; ++v) REQUIRE(search.distance(v) == expected[v]);
			};
			queue_check(atl::indexed_d_ary_heap<Dist, 2>{});
			queue_check(atl::indexed_d_ary_heap<Dist, 4>{});
			if constexpr (std::integral<Dist>) queue_check(atl::radix_heap<Dist, g::vertex_id>{});
		}
	}

	template<typename Graph>
	concept has_dijkstra = requires(Graph const &graph) { g::dijkstra(graph, 0); };
	static_assert(!has_dijkstra<std::vector<std::vector<int>>>);
	static_assert(std::is_aggregate_v<g::settled<int>>);
	using test_search = decltype(g::dijkstra(std::declval<std::vector<std::vector<g::edge<int>>> const &>(), 0));
	static_assert(std::ranges::input_range<test_search>);
	static_assert(std::ranges::view<test_search>);
	static_assert(std::same_as<decltype(std::declval<test_search const &>().edge_to(0)), g::edge<int> const &>);
}

TEST_CASE("Dijkstra random integral graphs agree with quadratic reference", "[graph][dijkstra]") { random_checks<int>(); }

TEST_CASE("Dijkstra random floating graphs agree with quadratic reference", "[graph][dijkstra]") {
	random_checks<float>();
	random_checks<double>();
	random_checks<long double>();
}

TEST_CASE("Dijkstra random unsigned graphs agree with quadratic reference", "[graph][dijkstra]") { random_checks<unsigned>(); }

TEST_CASE("Dijkstra parallel arcs, zero weights, loops and paths", "[graph][dijkstra]") {
	std::vector<std::vector<g::edge<int>>> const rows{{{0, 0}, {1, 9}, {1, 2}, {2, 7}}, {{1, 3}, {2, 0}}, {{0, 1}}, {}};
	auto search = g::dijkstra(rows, 0);
	REQUIRE(&search.finish() == &search);
	REQUIRE(search.parent(0) == 0);
	REQUIRE(search.distance(0) == 0);
	REQUIRE(search.distance(2) == 2);
	REQUIRE(&search.edge_to(1) == &rows[0][2]);
	REQUIRE(&search.edge_to(2) == &rows[1][1]);
	REQUIRE(search.path_to(2) == std::vector<g::vertex_id>{0, 1, 2});
	REQUIRE(search.path_to(0) == std::vector<g::vertex_id>{0});
	REQUIRE(search.edges_to(0).empty());
	auto edges = search.edges_to(2);
	static_assert(std::same_as<std::ranges::range_reference_t<decltype(edges)>, g::edge<int> const &>);
	// Settlements are prvalues: `for (auto &node : search)` must not compile.
	static_assert(std::same_as<std::ranges::range_reference_t<decltype(search)>, g::settled<int>>);
	REQUIRE(std::ranges::distance(edges) == 2);
	auto it = edges.begin();
	REQUIRE(&*it == &search.edge_to(1));
	++it;
	REQUIRE(&*it == &search.edge_to(2));
	REQUIRE_FALSE(search.reachable(3));
	REQUIRE(search.distance(3) == (std::numeric_limits<int>::max)());
	REQUIRE(search.parent(3) == g::none);
	REQUIRE(search.path_to(3).empty());
	REQUIRE(search.edges_to(3).empty());
	REQUIRE(search.rest().begin() == search.end());
}

TEST_CASE("Dijkstra break exposes only settled results and resumes", "[graph][dijkstra]") {
	std::vector<std::vector<g::edge<int>>> const rows{{{1, 1}, {2, 10}}, {{2, 2}}, {{3, 1}}, {}};
	auto search = g::dijkstra(rows, 0);
	REQUIRE_FALSE(search.reachable(0));
	for (auto [v, parent, distance] : search) {
		REQUIRE(parent <= v);
		REQUIRE(distance == int(v));
		if (v == 1) break;
	}
	REQUIRE(search.path_to(1) == std::vector<g::vertex_id>{0, 1});
	REQUIRE(search.reachable(1));
	REQUIRE_FALSE(search.reachable(2));
	REQUIRE(search.distance(2) == (std::numeric_limits<int>::max)());
	REQUIRE(search.parent(2) == g::none);
	REQUIRE(search.path_to(2).empty());
	REQUIRE(search.edges_to(2).empty());
	auto cursor = search.rest().begin();
	REQUIRE((*cursor).vertex == 1);
	++cursor;
	REQUIRE((*cursor).vertex == 2);
	REQUIRE((*cursor).distance == 3);
	REQUIRE(search.edge_to(2).weight == 2);
	search.finish();
	REQUIRE(search.distance(3) == 4);
	REQUIRE(search.rest().begin() == search.end());
	search.finish();
}

TEST_CASE("Dijkstra sources are roots including duplicates and zero links", "[graph][dijkstra]") {
	std::vector<std::vector<g::edge<int>>> const rows{{{1, 0}}, {{2, 0}}, {{3, 1}}, {}};
	auto search = g::dijkstra(rows, std::array{0, 1, 0, 1});
	std::size_t count = 0;
	for (auto [v, parent, d] : search) {
		++count;
		if (v < 2) {
			REQUIRE(parent == v);
			REQUIRE(d == 0);
		}
	}
	REQUIRE(count == 4);
	REQUIRE(search.path_to(3) == std::vector<g::vertex_id>{1, 2, 3});
	auto empty_sources = g::dijkstra(rows, std::array<g::vertex_id, 0>{});
	empty_sources.finish();
	REQUIRE_FALSE(empty_sources.reachable(0));
}

TEST_CASE("Dijkstra generated inline rows and prvalue edges keep copies", "[graph][dijkstra]") {
	g::implicit_graph inline_rows(4, [](g::vertex_id v) {
		atl::static_vector<g::edge<int>, 1> row;
		if (v < 3) row.push_back({v + 1, int(v + 2)});
		return row;
	});
	auto copied = g::dijkstra(inline_rows, 0);
	auto cursor = copied.begin();
	++cursor;
	auto const &retained = copied.edge_to(1);
	copied.finish();
	REQUIRE(retained.to == 1);
	REQUIRE(retained.weight == 2);
	REQUIRE(copied.distance(3) == 9);
	auto values = g::implicit_graph(4, [](g::vertex_id v) {
		return std::views::iota(v + 1, g::vertex_id(4)) | std::views::transform([](g::vertex_id to) { return g::edge<int>{to, 1}; });
	});
	auto search = g::dijkstra(values, 0);
	search.finish();
	REQUIRE(search.edge_to(3).to == 3);
	REQUIRE(search.edge_to(3).weight == 1);
	REQUIRE(search.distance(3) == 1);
	int sum = 0;
	for (auto const &e : copied.edges_to(3)) sum += e.weight;
	REQUIRE(sum == 9);
}

TEST_CASE("Dijkstra stable forward rows borrow edges", "[graph][dijkstra]") {
	std::vector<std::list<g::edge<int>>> rows{{{1, 2}, {1, 1}}, {{2, 3}}, {}};
	auto search = g::dijkstra(rows, 0);
	search.finish();
	REQUIRE(&search.edge_to(1) == &rows[0].back());
	REQUIRE(search.distance(2) == 4);
}

TEST_CASE("Dijkstra widens weights before summing and supports narrow distances", "[graph][dijkstra]") {
	std::vector<std::vector<g::edge<int>>> const rows{{{1, 2000000000}}, {{2, 2000000000}}, {}};
	auto search = g::dijkstra<std::int64_t>(rows, 0);
	search.finish();
	static_assert(std::same_as<decltype(search.distance(0)), std::int64_t>);
	REQUIRE(search.distance(2) == 4000000000LL);
	std::vector<std::vector<g::edge<short>>> const narrow_rows{{{1, 2}}, {}};
	auto narrow_search = g::dijkstra(narrow_rows, 0);
	narrow_search.finish();
	REQUIRE(narrow_search.distance(1) == 2);
}

TEST_CASE("Dijkstra empty graph and million vertex generated path", "[graph][dijkstra]") {
	std::vector<std::vector<g::edge<int>>> empty;
	auto empty_search = g::dijkstra(empty, std::array<g::vertex_id, 0>{});
	REQUIRE(empty_search.begin() == empty_search.end());
	empty_search.finish();
	g::implicit_graph path(1000000, [](g::vertex_id v) {
		atl::static_vector<g::edge<int>, 1> row;
		if (v + 1 < 1000000) row.push_back({v + 1, 1});
		return row;
	});
	auto search = g::dijkstra(path, 0);
	search.finish();
	REQUIRE(search.distance(999999) == 999999);
	REQUIRE(search.path_to(999999).size() == 1000000);
	REQUIRE(std::ranges::distance(search.edges_to(999999)) == 999999);
}

TEST_CASE("Dijkstra asserts sources, targets, queries and negative scanned weights", "[graph][dijkstra]") {
	using rows_type = std::vector<std::vector<g::edge<int>>>;
	REQUIRE(atl_test::aborts([] { rows_type rows(1); auto search = g::dijkstra(rows, 1); (void)search; }));
	REQUIRE(atl_test::aborts([] { rows_type rows(1); auto search = g::dijkstra(rows, std::array{0, 1}); (void)search; }));
	REQUIRE(atl_test::aborts([] { rows_type rows{{{1, 1}}}; g::dijkstra(rows, 0).finish(); }));
	REQUIRE(atl_test::aborts([] { rows_type rows{{{0, -1}}}; g::dijkstra(rows, 0).finish(); }));
	REQUIRE(atl_test::aborts([] { rows_type rows(1); auto search = g::dijkstra(rows, 0); (void)search.distance(1); }));
	REQUIRE(atl_test::aborts([] { rows_type rows(1); auto search = g::dijkstra(rows, 0); search.finish(); (void)search.edge_to(0); }));
	REQUIRE(atl_test::aborts([] { rows_type rows{{{1, 1}}, {}}; auto search = g::dijkstra(rows, 0); (void)search.begin(); (void)search.edge_to(1); }));
	rows_type rows{{{1, -1}}, {}};
	auto search = g::dijkstra(rows, 0);
	for (auto s : search) {
		REQUIRE(s.vertex == 0);
		break;
	}
	// The negative arc is not scanned merely by settling its source.
	REQUIRE(search.reachable(0));
}

TEST_CASE("Dijkstra graph_traits, noncopyable stored edges and movable prvalues", "[graph][dijkstra]") {
	using entry = dijkstra_traits_fixture::entry;
	std::vector<std::vector<entry>> rows(3);
	rows[0].emplace_back(1, 2);
	rows[1].emplace_back(2, 3);
	auto search = g::dijkstra(rows, 0);
	search.finish();
	REQUIRE(search.distance(2) == 5);
	REQUIRE(&search.edge_to(1) == &rows[0][0]);
	auto values = g::implicit_graph(3, [](g::vertex_id v) {
		return std::views::iota(v + 1, g::vertex_id(3)) | std::views::transform([](g::vertex_id to) { return entry(to, 2); });
	});
	auto copied = g::dijkstra(values, 0);
	copied.finish();
	REQUIRE(copied.distance(2) == 2);
	REQUIRE(copied.edge_to(2).endpoint == 2);
}

TEST_CASE("Dijkstra radix boundaries, obsolete entries and fractional weights", "[graph][dijkstra]") {
	using wide = std::uint64_t;
	auto const high = wide(1) << 63;
	std::vector<std::vector<g::edge<wide>>> const rows{{{1, high + 17}, {1, high}, {2, high + 9}}, {{2, 3}}, {}};
	auto search = g::dijkstra(rows, 0);
	search.finish();
	REQUIRE(search.distance(1) == high);
	REQUIRE(search.distance(2) == high + 3);
	REQUIRE(&search.edge_to(1) == &rows[0][1]);
	std::vector<std::vector<g::edge<double>>> const fractions{{{1, 0.1}, {2, 0.8}}, {{2, 0.2}}, {}};
	auto floating = g::dijkstra(fractions, 0);
	floating.finish();
	REQUIRE(floating.distance(2) == Catch::Approx(0.3));
	REQUIRE(floating.parent(2) == 1);
	REQUIRE(atl_test::aborts([] {
		std::vector<std::vector<g::edge<double>>> const negative{{{0, -0.5}}};
		g::dijkstra(negative, 0).finish();
	}));
}

TEST_CASE("Dijkstra input cursor copies share state and referenced take settles an extra vertex", "[graph][dijkstra]") {
	std::vector<std::vector<g::edge<int>>> const rows{{{1, 1}}, {{2, 1}}, {{3, 1}}, {}};
	auto search = g::dijkstra(rows, 0);
	decltype(search.begin()) unbound;
	REQUIRE(unbound == search.end());
	auto first = search.begin();
	auto second = first;
	first++;
	REQUIRE((*second).vertex == 1);
	auto snapshot = search.clone();
	search.finish();
	REQUIRE_FALSE(snapshot.reachable(2));
	snapshot.finish();
	REQUIRE(snapshot.distance(3) == 3);
	auto limited = g::dijkstra(rows, 0);
	unsigned count = 0;
	for (auto const &node : std::ranges::ref_view(limited) | std::views::take(2)) {
		(void)node;
		++count;
	}
	REQUIRE(count == 2);
	REQUIRE(limited.reachable(2));
	REQUIRE_FALSE(limited.reachable(3));
	limited.finish();
	REQUIRE(limited.distance(3) == 3);
}

namespace {
	template<typename Dist, typename Sources, typename Heap>
	concept accepts_dijkstra_heap = requires(std::vector<std::vector<g::edge<int>>> const &graph,
											 Sources const &sources, Heap &&heap) {
		g::dijkstra<Dist>(graph, sources, std::forward<Heap>(heap));
	};

	using wide_queue = atl::indexed_d_ary_heap<long long>;
	static_assert(g::dijkstra_queue<wide_queue>);
	static_assert(g::dijkstra_queue<wide_queue &>);
	static_assert(g::dijkstra_queue<atl::radix_heap<int, g::vertex_id>>);
	static_assert(!g::dijkstra_queue<atl::radix_heap<int, int>>);
	static_assert(!g::dijkstra_queue<wide_queue const &>);
	static_assert(accepts_dijkstra_heap<long long, g::vertex_id, wide_queue>);
	static_assert(accepts_dijkstra_heap<long long, std::array<int, 2>, wide_queue &>);
	static_assert(!accepts_dijkstra_heap<int, g::vertex_id, wide_queue>);
	static_assert(!accepts_dijkstra_heap<void, g::vertex_id, wide_queue>);
	static_assert(!accepts_dijkstra_heap<void, std::array<int, 2>, wide_queue &>);
	static_assert(!accepts_dijkstra_heap<double, std::array<int, 2>, wide_queue &>);

	struct observed_queue {
		using key_type = long long;
		atl::indexed_d_ary_heap<long long> heap;
		std::unique_ptr<int> ownership = std::make_unique<int>(1);
		int *moves;
		int *resets;
		std::size_t *domain;

		observed_queue(int &move_count, int &reset_count, std::size_t &n)
			: moves(&move_count), resets(&reset_count), domain(&n) {}

		observed_queue(observed_queue &&other) noexcept
			: heap(std::move(other.heap)), ownership(std::move(other.ownership)),
			  moves(other.moves), resets(other.resets), domain(other.domain) { ++*moves; }

		observed_queue &operator=(observed_queue &&) = default;

		void reset(std::size_t n) {
			++*resets;
			*domain = n;
			heap.reset(n);
		}

		void push(long long key, g::vertex_id vertex) { heap.push(key, vertex); }

		auto pop() { return heap.pop(); }

		bool empty() const { return heap.empty(); }
	};
}

TEST_CASE("Dijkstra heap arguments deduce or check distance for single and multiple sources", "[graph][dijkstra]") {
	std::vector<std::vector<g::edge<int>>> graph{{{1, 7}, {2, 20}}, {{2, 2}}, {}};
	auto verify = [](auto search, long long target) {
		static_assert(std::same_as<decltype(search.distance(0)), long long>);
		search.finish();
		REQUIRE(search.distance(2) == target);
	};
	verify(g::dijkstra<long long>(graph, 0), 9);
	verify(g::dijkstra<long long>(graph, std::array{0, 1}), 2);
	verify(g::dijkstra(graph, 0, wide_queue{}), 9);
	verify(g::dijkstra<long long>(graph, 0, wide_queue{}), 9);
	verify(g::dijkstra(graph, std::array{0, 1}, wide_queue{}), 2);
	verify(g::dijkstra<long long>(graph, std::array{0, 1}, wide_queue{}), 2);
	wide_queue heap(20);
	heap.push(-99, 19);
	verify(g::dijkstra(graph, 0, heap), 9);
	REQUIRE(heap.empty());
	verify(g::dijkstra<long long>(graph, 0, heap), 9);
	verify(g::dijkstra(graph, std::array{0, 1}, heap), 2);
	verify(g::dijkstra<long long>(graph, std::array{0, 1}, heap), 2);
	auto floating = g::dijkstra(graph, 0, atl::indexed_d_ary_heap<double>{});
	static_assert(std::same_as<decltype(floating.distance(0)), double>);
	floating.finish();
	REQUIRE(floating.distance(2) == 9);
}

TEST_CASE("Dijkstra borrows lvalues and owns moved queues", "[graph][dijkstra]") {
	std::vector<std::vector<g::edge<int>>> graph{{{1, 3}}, {{2, 2}}, {}};
	int moves = 0, resets = 0;
	std::size_t domain = 0;
	observed_queue heap(moves, resets, domain);
	{
		auto search = g::dijkstra(graph, 0, heap);
		static_assert(std::ranges::view<decltype(search)>);
		static_assert(!std::copyable<decltype(search)>);
		REQUIRE(moves == 0);
		REQUIRE(resets == 1);
		REQUIRE(domain == 3);
		REQUIRE(heap.heap.contains(0));
		auto it = search.begin();
		REQUIRE((*it).vertex == 0);
		REQUIRE(heap.empty());
		auto resumed = std::move(search);
		resumed.finish();
		REQUIRE(resumed.distance(2) == 5);
		REQUIRE(moves == 0);
	}
	{
		auto search = g::dijkstra(graph, std::array{0, 0}, std::move(heap));
		static_assert(std::ranges::view<decltype(search)>);
		static_assert(!std::copyable<decltype(search)>);
		REQUIRE(moves > 0);
		REQUIRE(heap.ownership == nullptr);
		REQUIRE(resets == 2);
		auto resumed = std::move(search);
		resumed.finish();
		REQUIRE(resumed.distance(2) == 5);
	}
}

TEST_CASE("Dijkstra skips stale lazy entries with an explicit radix heap", "[graph][dijkstra]") {
	std::vector<std::vector<g::edge<int>>> graph{{{1, 10}, {2, 1}}, {}, {{1, 1}}};
	atl::radix_heap<int, g::vertex_id> heap;
	heap.push(100, 99);
	heap.pop();
	auto search = g::dijkstra(graph, 0, heap);
	std::vector<g::vertex_id> order;
	for (auto const &node : search) order.push_back(node.vertex);
	REQUIRE(order == std::vector<g::vertex_id>{0, 2, 1});
	REQUIRE(search.distance(1) == 2);
	REQUIRE(heap.empty());
}

TEST_CASE("Dijkstra view deduction preserves queue ownership and key type", "[graph][dijkstra]") {
	std::vector<std::vector<g::edge<int>>> graph{{{1, 7}}, {}};
	wide_queue heap;
	auto borrowed = g::dijkstra_view(graph, 0, heap);
	static_assert(std::same_as<decltype(borrowed), g::dijkstra_view<decltype(graph), long long, wide_queue &>>);
	borrowed.finish();
	REQUIRE(borrowed.distance(1) == 7);
	REQUIRE(heap.empty());
	auto owned = g::dijkstra_view(graph, std::array{0, 0}, wide_queue{});
	static_assert(std::same_as<decltype(owned), g::dijkstra_view<decltype(graph), long long, wide_queue>>);
	owned.finish();
	REQUIRE(owned.distance(1) == 7);
}

TEST_CASE("Dijkstra exact incoming arcs in noncontiguous random-access rows survive resumption", "[graph][dijkstra]") {
	std::vector<std::deque<g::edge<int>>> rows(3);
	for (int w = 300; w > 0; --w) rows[0].push_back({1, w});
	rows[1].push_back({2, 2});
	auto search = g::dijkstra(rows, 0);
	for (auto const &node : search)
		if (node.vertex == 1) break;
	auto const *incoming = &search.edge_to(1);
	REQUIRE(incoming == &rows[0].back());
	auto snapshot = search.clone();
	auto moved = std::move(search);
	moved.finish();
	snapshot.finish();
	REQUIRE(&moved.edge_to(1) == incoming);
	REQUIRE(&snapshot.edge_to(1) == incoming);
	REQUIRE(&moved.edge_to(2) == &rows[1][0]);
	REQUIRE(moved.path_to(2) == std::vector<g::vertex_id>{0, 1, 2});
}

TEST_CASE("Dijkstra incoming coordinates use the same const row as the scan", "[graph][dijkstra]") {
	struct row {
		std::array<g::edge<int>, 1> writable{}, readable{};

		auto begin() { return writable.begin(); }

		auto end() { return writable.end(); }

		auto begin() const { return readable.begin(); }

		auto end() const { return readable.end(); }
	};

	struct graph {
		mutable std::array<row, 2> rows;

		std::size_t vertex_count() const { return rows.size(); }

		row &out_edges(g::vertex_id v) const { return rows[v]; }
	};

	graph input;
	input.rows[0].writable[0] = {1, 99};
	input.rows[0].readable[0] = {1, 2};
	input.rows[1].writable[0] = input.rows[1].readable[0] = {1, 0};
	auto search = g::dijkstra(input, 0);
	search.finish();
	REQUIRE(search.distance(1) == 2);
	REQUIRE(&search.edge_to(1) == &input.rows[0].readable[0]);
}

TEST_CASE("Dijkstra indexed queues expose settlements across zero-distance ties and clones", "[graph][dijkstra]") {
	auto check = []<typename Dist, std::size_t Arity>() {
		std::vector<std::vector<g::edge<Dist>>> const rows{{{1, 0}, {2, 5}}, {{2, 0}}, {}, {}};
		atl::indexed_d_ary_heap<Dist, Arity> heap;
		auto search = g::dijkstra(rows, 0, std::move(heap));
		REQUIRE_FALSE(search.reachable(0));
		REQUIRE_FALSE(search.reachable(3));
		auto cursor = search.begin();
		REQUIRE((*cursor).vertex == 0);
		REQUIRE(search.reachable(0));
		REQUIRE_FALSE(search.reachable(1));
		++cursor;
		REQUIRE((*cursor).vertex == 1);
		REQUIRE(search.distance(1) == 0);
		REQUIRE_FALSE(search.reachable(2));
		REQUIRE(search.distance(2) == (std::numeric_limits<Dist>::max)());
		auto snapshot = search.clone();
		auto moved = std::move(search);
		moved.finish();
		snapshot.finish();
		for (auto const *result : {&moved, &snapshot}) {
			REQUIRE(result->distance(2) == 0);
			REQUIRE(result->parent(2) == 1);
			REQUIRE(result->path_to(2) == std::vector<g::vertex_id>{0, 1, 2});
			REQUIRE_FALSE(result->reachable(3));
		}
		auto borrowed = g::dijkstra(rows, std::array{0, 1, 0}, heap);
		for (auto const &node : borrowed) {
			REQUIRE(borrowed.reachable(node.vertex));
			REQUIRE_FALSE(heap.contains(node.vertex));
		}
		REQUIRE(borrowed.distance(2) == 0);
		REQUIRE_FALSE(borrowed.reachable(3));
		// A finished search releases its borrowed heap; reuse must not change its answers.
		auto again = g::dijkstra(rows, 1, heap);
		REQUIRE(heap.contains(1));
		REQUIRE(borrowed.reachable(1));
		REQUIRE(borrowed.reachable(2));
		again.finish();
	};
	check.template operator()<int, 2>();
	check.template operator()<unsigned, 4>();
	check.template operator()<double, 4>();
	check.template operator()<long double, 4>();
}

TEST_CASE("Dijkstra finish on a temporary moves the search out", "[graph][dijkstra]") {
	std::vector<std::vector<g::edge<int>>> const rows{{{1, 4}, {2, 1}}, {{3, 1}}, {{1, 2}}, {}};
	using search_t = decltype(g::dijkstra(rows, 0));
	// A temporary yields a prvalue (moved, never copied); a named search still chains by reference.
	static_assert(std::same_as<decltype(g::dijkstra(rows, 0).finish()), search_t>);
	static_assert(std::same_as<decltype(std::declval<search_t &>().finish()), search_t &>);
	// `auto &s = dijkstra(...).finish();` must not compile: a prvalue cannot bind to a non-const reference.
	static_assert(!std::is_lvalue_reference_v<decltype(g::dijkstra(rows, 0).finish())>);
	auto search = g::dijkstra(rows, 0).finish();
	REQUIRE(search.distance(3) == 4);
	REQUIRE(search.path_to(3) == std::vector<g::vertex_id>{0, 2, 1, 3});
	REQUIRE(&search.edge_to(3) == &rows[1][0]);
	REQUIRE(search.rest().begin() == search.end());
	REQUIRE(g::dijkstra(rows, 0).finish().distance(1) == 3);

	// Copies of a finished temporary are never made: a move-only queue still works.
	struct move_only_queue : atl::radix_heap<int, g::vertex_id> {
		move_only_queue() = default;
		move_only_queue(move_only_queue &&) = default;
		move_only_queue &operator=(move_only_queue &&) = default;
		move_only_queue(move_only_queue const &) = delete;
		move_only_queue &operator=(move_only_queue const &) = delete;
	};

	auto owned = g::dijkstra(rows, 0, move_only_queue{}).finish();
	REQUIRE(owned.distance(3) == 4);
}

TEST_CASE("Dijkstra accepts indexed heaps ordered by any spelling of less", "[graph][dijkstra]") {
	std::vector<std::vector<g::edge<int>>> const rows{{{1, 4}, {2, 1}}, {{3, 1}}, {{1, 2}}, {}};
	REQUIRE(g::dijkstra(rows, 0, atl::indexed_d_ary_heap<int, 4, std::less<int>>{}).finish().distance(3) == 4);
	REQUIRE(g::dijkstra(rows, 0, atl::indexed_d_ary_heap<int, 2, std::ranges::less>{}).finish().distance(3) == 4);
	// A std::greater<> heap is rejected at compile time by a static_assert in dijkstra_view.
}

TEST_CASE("Dijkstra repeats and restarts partial and complete runs", "[graph][dijkstra]") {
	std::vector<std::vector<g::edge<int>>> rows(1000);
	rows[0] = {{1, 9}, {1, 5}, {1, 1}, {2, 8}};
	rows[1] = {{2, 1}};
	rows[2] = {{3, 1}};
	rows[4] = {{5, 2}};
	auto collect = [](auto &&range) {
		std::vector<std::tuple<g::vertex_id, g::vertex_id, int>> result;
		for (auto [v, p, d] : range) result.emplace_back(v, p, d);
		return result;
	};
	auto check = [&](auto search) {
		using access = g::detail::search_view_test_access;
		auto expected = collect(search);
		REQUIRE(access::touched_size(search) == 4);
		auto const storage = access::storage(search);
		REQUIRE(collect(search) == expected);
		REQUIRE(access::storage(search) == storage);
		for (auto node : search)
			if (node.vertex == 1) break;
		REQUIRE(collect(search.rest()) == std::vector(expected.begin() + 1, expected.end()));
		auto cursor = search.begin();
		++cursor;
		REQUIRE((*cursor).vertex == 1);
		search.finish();
		REQUIRE(search.distance(3) == 3);
		for (bool is_partial : {true, false}) {
			search.restart(0);
			if (is_partial) {
				auto it = search.begin();
				++it;
			} else
				search.finish();
			auto compare = [&](auto const &fresh) {
				for (g::vertex_id v = 0; v < rows.size(); ++v) {
					REQUIRE(search.reachable(v) == fresh.reachable(v));
					REQUIRE(search.distance(v) == fresh.distance(v));
					REQUIRE(search.parent(v) == fresh.parent(v));
					if (fresh.reachable(v) && fresh.parent(v) != v) REQUIRE(&search.edge_to(v) == &fresh.edge_to(v));
				}
			};
			search.restart(4).finish();
			compare(g::dijkstra(rows, 4).finish());
			REQUIRE(access::touched_size(search) == 2);
			std::array sources{0, 4, 0};
			search.restart(sources).finish();
			compare(g::dijkstra(rows, sources).finish());
		}
		search.restart(std::array<int, 0>{}).finish();
		REQUIRE(search.rest().empty());
		REQUIRE(access::touched_size(search) == 0);
	};
	check(g::dijkstra(rows, 0));
	check(g::dijkstra(rows, 0, atl::indexed_d_ary_heap<int>{}));
}

TEST_CASE("Dijkstra restarts restore copied predecessor edges", "[graph][dijkstra]") {
	auto graph = g::implicit_graph(5, [](g::vertex_id u) {
		atl::static_vector<g::edge<int>, 3> result;
		if (u == 0) result = {{1, 9}, {1, 2}, {2, 7}};
		if (u == 1) result = {{2, 1}};
		if (u == 3) result = {{4, 5}};
		return result;
	});
	auto search = g::dijkstra(graph, 0);
	auto check = [&](auto const &fresh) {
		for (g::vertex_id v = 0; v < 5; ++v) {
			REQUIRE(search.distance(v) == fresh.distance(v));
			REQUIRE(search.parent(v) == fresh.parent(v));
			REQUIRE(search.reachable(v) == fresh.reachable(v));
			if (fresh.reachable(v) && fresh.parent(v) != v) {
				REQUIRE(search.edge_to(v).to == fresh.edge_to(v).to);
				REQUIRE(search.edge_to(v).weight == fresh.edge_to(v).weight);
			}
		}
	};
	auto cursor = search.begin();
	++cursor;
	search.restart(3).finish();
	check(g::dijkstra(graph, 3).finish());
	search.restart(std::array{0, 3, 0}).finish();
	check(g::dijkstra(graph, std::array{0, 3}).finish());
	search.restart(0).finish();
	check(g::dijkstra(graph, 0).finish());
	REQUIRE(atl_test::aborts([&] { search.restart(g::none); }));
}

TEST_CASE("Dijkstra dense reset clears tentative results and becomes sparse again", "[graph][dijkstra]") {
	using access = g::detail::search_view_test_access;
	std::vector<std::vector<g::edge<int>>> rows(4224);
	for (g::vertex_id v = 1; v < 130; ++v) rows[0].push_back({v, int(v)});
	rows[1000] = {{1001, 3}, {1001, 2}};
	auto check = [&](auto search) {
		for (bool partial : {false, true}) {
			search.restart(0);
			if (partial) {
				auto cursor = search.begin();
				++cursor;
			} else
				search.finish();
			REQUIRE(access::dense_run(search));
			REQUIRE(access::touched_size(search) == rows.size() / 64);
			REQUIRE(access::touched_capacity(search) <= rows.size() / 64);
			search.restart(1000).finish();
			auto fresh = g::dijkstra(rows, 1000).finish();
			for (g::vertex_id v = 0; v < rows.size(); ++v) {
				REQUIRE(search.distance(v) == fresh.distance(v));
				REQUIRE(search.parent(v) == fresh.parent(v));
				REQUIRE(search.reachable(v) == fresh.reachable(v));
			}
			REQUIRE_FALSE(access::dense_run(search));
			REQUIRE(access::touched_size(search) == 2);
			search.restart(0).finish();
			for (g::vertex_id v = 0; v < 130; ++v) REQUIRE(search.distance(v) == int(v));
		}
	};
	check(g::dijkstra(rows, 0));
	check(g::dijkstra(rows, 0, atl::indexed_d_ary_heap<int>{}));
}

namespace {
	struct audit_exact_queue {
		using key_type = long;
		using entry = std::pair<long, g::vertex_id>;
		std::vector<entry> data;
		std::size_t resets = 0;
		bool fail_push = false;
		bool fail_reset = false;

		void reset(std::size_t) {
			++resets;
			data.clear();
			if (std::exchange(fail_reset, false)) throw std::bad_alloc{};
		}

		void push(long key, g::vertex_id v) {
			if (std::exchange(fail_push, false)) throw std::bad_alloc{};
			data.emplace_back(key, v);
		}

		template<typename T>
		void push(T, g::vertex_id) { throw 42; }

		entry pop() {
			auto at = std::ranges::min_element(data);
			auto result = *at;
			*at = data.back();
			data.pop_back();
			return result;
		}

		bool empty() const { return data.empty(); }
	};
}

TEST_CASE("Dijkstra seeds using the queue distance type and each begin starts over", "[graph][dijkstra]") {
	std::vector<std::vector<g::edge<long>>> rows{{{1, 2}}, {}};
	std::vector<g::vertex_id> sources(4, 0);
	audit_exact_queue heap;
	auto view = g::dijkstra(rows, sources, heap);
	REQUIRE((*view.begin()).vertex == 0);
	REQUIRE(heap.resets == 1);
	{
		auto cursor = view.begin();
		REQUIRE(heap.resets == 2);
		++cursor;
		REQUIRE((*cursor).vertex == 1);
	}
	REQUIRE((*view.begin()).vertex == 0);
	REQUIRE(heap.resets == 3);
}

TEST_CASE("Dijkstra views are move-only and clone borrowed queues independently", "[graph][dijkstra]") {
	std::vector<std::vector<g::edge<long>>> rows{{{1, 2}, {2, 9}}, {{2, 3}}, {}};
	audit_exact_queue heap;
	auto view = g::dijkstra(rows, 0, heap);
	STATIC_REQUIRE(std::ranges::view<decltype(view)>);
	STATIC_REQUIRE_FALSE(std::copy_constructible<decltype(view)>);
	STATIC_REQUIRE_FALSE(std::is_copy_assignable_v<decltype(view)>);
	auto cursor = view.begin();
	++cursor;
	REQUIRE((*cursor).vertex == 1);
	REQUIRE_FALSE(heap.empty());
	auto snapshot = view.clone();
	STATIC_REQUIRE(std::same_as<decltype(snapshot), g::dijkstra_view<decltype(rows), long, audit_exact_queue>>);
	snapshot.finish();
	REQUIRE(snapshot.distance(2) == 5);
	REQUIRE_FALSE(view.reachable(2));
	REQUIRE_FALSE(heap.empty());
	view.finish();
	REQUIRE(view.distance(2) == 5);
	snapshot.restart(1).finish();
	REQUIRE(snapshot.distance(2) == 3);
	REQUIRE(view.distance(2) == 5);
	auto pipeline = view.clone() | std::views::take(1);
	REQUIRE(std::ranges::distance(pipeline) == 1);
}

TEST_CASE("Dijkstra moved-from views are empty and restartable", "[graph][dijkstra]") {
	std::vector<std::vector<g::edge<int>>> rows{{{1, 2}}, {{2, 3}}, {}};
	auto check = [](auto view) {
		(void)view.begin();
		auto moved = std::move(view);
		REQUIRE(view.begin() == view.end());
		REQUIRE(view.rest().empty());
		for (g::vertex_id v = 0; v < 3; ++v) {
			REQUIRE_FALSE(view.reachable(v));
			REQUIRE(view.distance(v) == (std::numeric_limits<int>::max)());
			REQUIRE(view.parent(v) == g::none);
			REQUIRE(view.path_to(v).empty());
			REQUIRE(view.edges_to(v).empty());
		}
		view.finish();
		moved.finish();
		view.restart(0).finish();
		REQUIRE(view.distance(2) == 5);
		view = std::move(moved);
		REQUIRE(moved.begin() == moved.end());
		moved.restart(std::array<g::vertex_id, 1>{1}).finish();
		REQUIRE(moved.distance(2) == 3);
	};
	check(g::dijkstra(rows, 0));
	check(g::dijkstra(rows, 0, atl::indexed_d_ary_heap<int>{}));
	atl::indexed_d_ary_heap<int> heap;
	check(g::dijkstra(rows, 0, heap));
}

TEST_CASE("Dijkstra restart restores state after a failed source insertion", "[graph][dijkstra]") {
	std::vector<std::vector<g::edge<long>>> rows(2048);
	rows[0] = {{1, 2}};
	audit_exact_queue heap;
	auto view = g::dijkstra(rows, std::array<g::vertex_id, 0>{}, heap);
	view.finish();
	heap.fail_push = true;
	REQUIRE_THROWS_AS(view.restart(0), std::bad_alloc);
	view.restart(0).finish();
	REQUIRE(view.reachable(0));
	REQUIRE(view.distance(1) == 2);
	REQUIRE_FALSE(view.reachable(2));
}

TEST_CASE("Dijkstra recovers from a queue reset allocation failure", "[graph][dijkstra]") {
	std::vector<std::vector<g::edge<long>>> rows(2048);
	rows[0] = {{1, 2}};
	audit_exact_queue heap;
	auto view = g::dijkstra(rows, 0, heap);
	view.finish();
	heap.fail_reset = true;
	REQUIRE_THROWS_AS(view.restart(1), std::bad_alloc);
	REQUIRE((*view.begin()).vertex == 1); // The new source was committed before reseeding.
	view.restart(1).finish();
	REQUIRE_FALSE(view.reachable(0));
	REQUIRE(view.distance(1) == 0);
}

// Re-audit 3-1.1.
namespace reaudit_dijkstra_1 {

	namespace ag = atl::graph;
	using V = decltype(ag::visit::vertex);
	using G = std::vector<std::vector<ag::edge<int>>>;

}

TEST_CASE("Dijkstra moved-from result queries report unreached vertices", "[graph][reaudit]") {
	using namespace reaudit_dijkstra_1;

	G rows(1);
	auto a = ag::dijkstra(rows, V{0});
	a.finish();
	auto b = std::move(a);
	REQUIRE(b.reachable(0));

	REQUIRE(a.begin() == a.end());
	REQUIRE(!a.reachable(0));
	REQUIRE(a.distance(0) == (std::numeric_limits<int>::max)());
	REQUIRE(a.path_to(0).empty());
	REQUIRE(a.parent(0) == ag::none);
	REQUIRE(a.edges_to(0).empty());
	REQUIRE(atl_test::aborts([&] { (void)a.reachable(1); }));
}

// Re-audit 3-1.2.
namespace reaudit_dijkstra_2 {

	namespace ag = atl::graph;
	using V = decltype(ag::visit::vertex);
	using G = std::vector<std::vector<ag::edge<int>>>;

	struct Q {
		using key_type = int;
		atl::radix_heap<int, V> h;

		Q() = default;
		Q(Q &&) = default;

		Q &operator=(Q &&) { throw 7; }

		void reset(std::size_t n) { h.reset(n); }

		void push(int d, V v) { h.push(d, v); }

		auto pop() { return h.pop(); }

		bool empty() const { return h.empty(); }
	};

}

TEST_CASE("Dijkstra recovers from throwing queue move assignment", "[graph][reaudit]") {
	using namespace reaudit_dijkstra_2;

	G rows(128);
	auto a = ag::dijkstra(rows, V{0}, Q{});
	auto b = ag::dijkstra(rows, V{1}, Q{});

	REQUIRE_THROWS_AS(a = std::move(b), int);

	a.restart(V{1});
	auto it = a.begin();
	REQUIRE(it != a.end());
	REQUIRE((*it).vertex == 1);
}

// Re-audit 3-1.3.
namespace reaudit_dijkstra_3 {

	namespace ag = atl::graph;
	using V = decltype(ag::visit::vertex);
	using G = std::vector<std::vector<ag::edge<int>>>;

	struct Q {
		using key_type = int;
		atl::radix_heap<int, V> h;
		bool fail = false;

		void reset(std::size_t n) { h.reset(n); }

		bool empty() const { return h.empty(); }

		auto pop() { return h.pop(); }

		void push(int d, V v) {
			if (v == 1 && std::exchange(fail, false))
				throw 7;
			h.push(d, v);
		}
	};

}

TEST_CASE("Dijkstra retries every source after a failed reseed push", "[graph][reaudit]") {
	using namespace reaudit_dijkstra_3;

	G rows(2);
	std::vector<V> roots{0, 1};
	Q q;
	auto s = ag::dijkstra(rows, roots, q);
	s.finish();

	q.fail = true;
	REQUIRE_THROWS_AS(s.begin(), int);

	int count = 0;
	for ([[maybe_unused]] auto x : s) ++count;
	REQUIRE(count == 2);
}

// Re-audit 3-1.9.
namespace reaudit_dijkstra_9 {

	namespace ag = atl::graph;
	using V = decltype(ag::visit::vertex);
	using G = std::vector<std::vector<ag::edge<int>>>;

	namespace user {
		struct Q {
			using key_type = int;
			atl::radix_heap<int, V> h;

			void reset(std::size_t n) { h.reset(n); }

			void push(int d, V v) { h.push(d, v); }

			auto pop() { return h.pop(); }

			bool empty() const { return h.empty(); }
		};

		int dijkstra(G const &, V, Q &) { return 42; }
	}

}

TEST_CASE("Dijkstra explicit-distance forwarding resists ADL", "[graph][reaudit]") {
	using namespace reaudit_dijkstra_9;

	G rows(1);
	user::Q q;
	auto s = ag::dijkstra<int>(rows, V{0}, q);
	STATIC_REQUIRE_FALSE(std::is_same_v<decltype(s), int>);
}

// Re-audit 3-1.11.
namespace reaudit_dijkstra_11 {

	namespace ag = atl::graph;
	using V = decltype(ag::visit::vertex);
	using G = std::vector<std::vector<ag::edge<int>>>;

	namespace user {
		struct Q {
			using key_type = int;
			atl::radix_heap<int, V> h;

			void reset(std::size_t n) { h.reset(n); }

			void push(int d, V v) { h.push(d, v); }

			auto pop() { return h.pop(); }

			bool empty() const { return h.empty(); }
		};

		using Search = ag::dijkstra_view<G, int, Q &>;

		Search *operator&(Search &) noexcept {
			return nullptr;
		}
	}

}

TEST_CASE("Dijkstra iterator binding ignores overloaded address-of", "[graph][reaudit]") {
	using namespace reaudit_dijkstra_11;

	G rows(1);
	user::Q q;
	auto s = ag::dijkstra(rows, V{0}, q);
	auto it = s.begin();

	REQUIRE(it != s.end());
}

// Re-audit 3-1.12.
namespace reaudit_dijkstra_12 {

	namespace ag = atl::graph;
	using V = decltype(ag::visit::vertex);

	struct Result {
		bool value;

		operator bool() const { return value; }

		bool operator!() const { return false; }
	};

	struct Q {
		using key_type = int;
		atl::radix_heap<int, V> h;

		void reset(std::size_t n) { h.reset(n); }

		void push(int d, V v) { h.push(d, v); }

		auto pop() { return h.pop(); }

		Result empty() const { return {h.empty()}; }
	};

	static_assert(ag::dijkstra_queue<Q>);

}

TEST_CASE("Dijkstra converts queue empty results to bool before negating", "[graph][reaudit]") {
	using namespace reaudit_dijkstra_12;

	std::vector<std::vector<ag::edge<int>>> rows(1);
	Q q;
	auto s = ag::dijkstra(rows, V{0}, q);
	REQUIRE(s.begin() != s.end());
}

// Re-audit 3-1.13.
namespace reaudit_dijkstra_13 {

	namespace ag = atl::graph;
	using V = decltype(ag::visit::vertex);

	struct Q {
		using key_type = long;
		atl::radix_heap<long, V> h;

		void reset(std::size_t n) { h.reset(n); }

		void push(int d, V v) { h.push(d, v); }

		void push(long const &d, V v) { h.push(d, v); }

		void push(long &&, V) = delete;

		auto pop() { return h.pop(); }

		bool empty() const { return h.empty(); }
	};

	static_assert(ag::dijkstra_queue<Q>);

}

TEST_CASE("Dijkstra seeds queues that accept only lvalue distance keys", "[graph][reaudit]") {
	using namespace reaudit_dijkstra_13;

	std::vector<std::vector<ag::edge<int>>> rows(1);
	Q q;
	auto s = ag::dijkstra(rows, V{0}, q);
	REQUIRE(s.begin() != s.end());
}

namespace dijkstra_reaudit {
	using V = g::vertex_id;

	struct roots {
		V data[1]{1};

		struct cursor {
			V value;

			V operator*() const { return value; }

			void operator++() { ++value; }

			bool operator==(cursor const &) const = default;
		};

		cursor begin() const { return {0}; }

		cursor end() const { return {1}; }

		friend V const *begin(roots const &r) { return r.data; }

		friend V const *end(roots const &r) { return r.data + 1; }
	};
}

TEST_CASE("Dijkstra source range failures leave consecutive starts empty", "[graph][reaudit]") {
	std::vector<std::vector<g::edge<int>>> rows(3);
	auto bad = std::views::iota(g::vertex_id(1), g::vertex_id(3))
			 | std::views::transform([](g::vertex_id v) { if (v == 2) throw 7; return v; });
	auto check = [&](auto make) {
		for (bool started : {false, true}) {
			auto view = make();
			if (started) view.finish();
			REQUIRE_THROWS_AS(view.restart(bad), int);
			for (int attempt = 0; attempt < 2; ++attempt) {
				REQUIRE(view.begin() == view.end());
				for (g::vertex_id v = 0; v < rows.size(); ++v) {
					REQUIRE_FALSE(view.reachable(v));
					REQUIRE(view.distance(v) == (std::numeric_limits<int>::max)());
					REQUIRE(view.parent(v) == g::none);
					REQUIRE(view.path_to(v).empty());
				}
			}
			REQUIRE(view.rest().empty());
			view.restart(std::array<g::vertex_id, 1>{2}).finish();
			REQUIRE(view.distance(2) == 0);
			view.restart(0).finish();
			REQUIRE(view.distance(0) == 0);
		}
	};
	check([&] { return g::dijkstra(rows, 0); });
	check([&] { return g::dijkstra(rows, std::array<g::vertex_id, 1>{0}, atl::indexed_d_ary_heap<int>{}); });
}

TEST_CASE("Dijkstra sources follow standard range access in constructors and restarts", "[graph][reaudit]") {
	std::vector<std::vector<g::edge<int>>> rows(3);
	dijkstra_reaudit::roots sources;
	auto view = g::dijkstra(rows, sources);
	REQUIRE((*view.begin()).vertex == 1);
	view.restart(sources);
	REQUIRE((*view.begin()).vertex == 1);
}

namespace dijkstra_reaudit {
	struct throwing_move_queue {
		using key_type = int;
		atl::radix_heap<int, V> heap;
		inline static bool fail_move = false;
		throwing_move_queue() = default;

		throwing_move_queue(throwing_move_queue &&other) : heap(std::move(other.heap)) {
			if (std::exchange(fail_move, false)) throw 7;
		}

		throwing_move_queue &operator=(throwing_move_queue &&other) {
			heap = std::move(other.heap);
			if (std::exchange(fail_move, false)) throw 7;
			return *this;
		}

		void reset(std::size_t n) { heap.reset(n); }

		void push(int d, V v) { heap.push(d, v); }

		auto pop() { return heap.pop(); }

		bool empty() const { return heap.empty(); }
	};
}

TEST_CASE("Dijkstra recovers when moving a queue throws after stealing its frontier", "[graph][reaudit]") {
	std::vector<std::vector<g::edge<int>>> rows(128), smaller(1);
	using queue = dijkstra_reaudit::throwing_move_queue;
	auto source = g::dijkstra(rows, 1, queue{});
	REQUIRE_THROWS_AS(([&] { queue::fail_move = true; auto moved = std::move(source); }()), int);
	REQUIRE_FALSE(source.reachable(1));
	REQUIRE(source.begin() == source.end());
	source.restart(1).finish();
	REQUIRE(source.distance(1) == 0);
	auto destination = g::dijkstra(smaller, 0, queue{});
	queue::fail_move = true;
	REQUIRE_THROWS_AS(destination = std::move(source), int);
	REQUIRE_FALSE(destination.reachable(0));
	REQUIRE_FALSE(source.reachable(1));
	destination.restart(0).finish();
	source.restart(1).finish();
	REQUIRE(destination.distance(0) == 0);
	REQUIRE(source.distance(1) == 0);
}

TEST_CASE("Dijkstra source collection allocation failures empty the saved search", "[graph][reaudit]") {
	std::vector<std::vector<g::edge<int>>> rows(4);
	std::array<g::vertex_id, 3> sources{1, 2, 3};
	for (std::size_t allocation = 0; allocation < 3; ++allocation) {
		auto view = g::dijkstra(rows, 0);
		view.finish();
		REQUIRE_THROWS_AS(([&] {
							  graph_copy_test::allocations_before_failure = allocation;
							  view.restart(sources);
						  }()),
						  std::bad_alloc);
		REQUIRE_FALSE(view.reachable(0));
		for (int attempt = 0; attempt < 2; ++attempt) {
			auto cursor = view.begin();
			REQUIRE(cursor == view.end());
			for (g::vertex_id v = 0; v < rows.size(); ++v) {
				REQUIRE_FALSE(view.reachable(v));
				REQUIRE(view.distance(v) == (std::numeric_limits<int>::max)());
				REQUIRE(view.parent(v) == g::none);
				REQUIRE(view.path_to(v).empty());
			}
		}
		view.restart(sources).finish();
		REQUIRE(view.reachable(3));
	}
}

namespace {
	struct relaxation_failure_queue {
		using key_type = int;
		using entry = std::pair<int, g::vertex_id>;
		std::vector<entry> data;
		bool fail = false;

		void reset(std::size_t) { data.clear(); }

		bool empty() const { return data.empty(); }

		void push(int key, g::vertex_id v) {
			if (key == 1 && std::exchange(fail, false)) throw std::bad_alloc{};
			data.emplace_back(key, v);
		}

		entry pop() {
			auto at = std::ranges::min_element(data);
			auto result = *at;
			data.erase(at);
			return result;
		}
	};

	static_assert(g::dijkstra_queue<relaxation_failure_queue>);
}

TEST_CASE("Dijkstra failed improving queue insertion preserves published results", "[graph][reaudit-b4]") {
	std::vector<std::vector<g::edge<int>>> rows{{{1, 0}}, {{2, 7}, {2, 1}}, {}};
	for (bool finishes : {false, true}) {
		relaxation_failure_queue queue;
		auto view = g::dijkstra(rows, 0, queue);
		auto cursor = view.begin();
		if (!finishes) ++cursor;
		auto const before = *cursor;
		queue.fail = true;
		if (finishes)
			REQUIRE_THROWS_AS(view.finish(), std::bad_alloc);
		else
			REQUIRE_THROWS_AS(++cursor, std::bad_alloc);
		REQUIRE(cursor != view.end());
		REQUIRE((*cursor).vertex == before.vertex);
		REQUIRE((*cursor).distance == view.distance(before.vertex));
		REQUIRE((*cursor).parent == view.parent(before.vertex));
		for (int repeat = 0; repeat < 2; ++repeat) {
			REQUIRE(view.reachable(0));
			REQUIRE(view.reachable(1));
			REQUIRE(view.distance(0) == 0);
			REQUIRE(view.distance(1) == 0);
			REQUIRE(view.parent(1) == 0);
			REQUIRE(&view.edge_to(1) == &rows[0][0]);
			REQUIRE(view.path_to(1) == std::vector<g::vertex_id>{0, 1});
			REQUIRE_FALSE(view.reachable(2));
			REQUIRE(view.distance(2) == (std::numeric_limits<int>::max)());
			REQUIRE(view.parent(2) == g::none);
			REQUIRE(view.path_to(2).empty());
			REQUIRE(view.edges_to(2).empty());
		}
		for (auto node : view.rest()) {
			REQUIRE(node.distance == view.distance(node.vertex));
			REQUIRE(node.parent == view.parent(node.vertex));
		}
		// finish() kept its frontier local: resumption can miss the failed improvement.
		REQUIRE(view.distance(2) == (finishes ? 7 : 1));
		REQUIRE(&view.edge_to(2) == &rows[1][finishes ? 0 : 1]);
		REQUIRE(view.path_to(2) == std::vector<g::vertex_id>{0, 1, 2});
		for (int repeat = 0; repeat < 2; ++repeat) {
			std::size_t count = 0;
			for (auto node : view) {
				REQUIRE(node.distance == view.distance(node.vertex));
				++count;
			}
			REQUIRE(count == 3);
			REQUIRE(view.distance(2) == 1);
		}
		view.restart(0).finish();
		REQUIRE(view.distance(2) == 1);
		REQUIRE(&view.edge_to(2) == &rows[1][1]);
	}
}

TEST_CASE("Dijkstra queue allocation failure preserves an untouched vertex", "[graph][reaudit-b4]") {
	// Small domains use dense reset, so the injected allocation is in queue.push().
	std::vector<std::vector<g::edge<int>>> rows{{{1, 7}, {2, 8}}, {}, {}};
	auto check = [&](auto heap) {
		auto view = g::dijkstra(rows, 0, std::move(heap));
		auto cursor = view.begin();
		graph_copy_test::allocations_before_failure = 0;
		REQUIRE_THROWS_AS(++cursor, std::bad_alloc);
		graph_copy_test::allocations_before_failure = static_cast<std::size_t>(-1);
		for (int repeat = 0; repeat < 2; ++repeat) {
			REQUIRE((*cursor).distance == view.distance(0));
			REQUIRE(view.reachable(0));
			REQUIRE_FALSE(view.reachable(2));
			REQUIRE(view.distance(2) == (std::numeric_limits<int>::max)());
			REQUIRE(view.parent(2) == g::none);
			REQUIRE(view.path_to(2).empty());
		}
		for (auto node : view.rest()) REQUIRE(node.distance == view.distance(node.vertex));
		REQUIRE(view.distance(1) == 7);
		REQUIRE(view.distance(2) == 8);
		view.restart(0).finish();
		REQUIRE(view.distance(2) == 8);
	};
	check(atl::indexed_d_ary_heap<int>{});
	check(atl::radix_heap<int, g::vertex_id>{});
}

TEST_CASE("Dijkstra sparse allocation failures keep touch reset consistent", "[graph][reaudit-b4]") {
	std::vector<std::vector<g::edge<int>>> rows(256);
	rows[0] = {{1, 7}, {2, 8}};
	auto check = [&](auto heap, std::size_t successful_allocations) {
		auto view = g::dijkstra(rows, 0, std::move(heap));
		auto cursor = view.begin();
		graph_copy_test::allocations_before_failure = successful_allocations;
		REQUIRE_THROWS_AS(++cursor, std::bad_alloc);
		graph_copy_test::allocations_before_failure = static_cast<std::size_t>(-1);
		REQUIRE((*cursor).distance == view.distance(0));
		REQUIRE_FALSE(view.reachable(2));
		REQUIRE(view.distance(2) == (std::numeric_limits<int>::max)());
		REQUIRE(view.parent(2) == g::none);
		if (successful_allocations != 0)
			REQUIRE(g::detail::search_view_test_access::touched_size(view) > 1);
		for (auto node : view) REQUIRE(node.distance == view.distance(node.vertex));
		REQUIRE(view.distance(1) == 7);
		REQUIRE(view.distance(2) == 8);
		view.restart(3).finish();
		REQUIRE(view.distance(3) == 0);
		REQUIRE_FALSE(view.reachable(0));
		REQUIRE_FALSE(view.reachable(1));
		REQUIRE_FALSE(view.reachable(2));
	};
	// Fail touch-log growth, then queue insertion after a successful touch.
	check(atl::indexed_d_ary_heap<int>{}, 0);
	check(atl::indexed_d_ary_heap<int>{}, 2);
	check(atl::radix_heap<int, g::vertex_id>{}, 0);
	check(atl::radix_heap<int, g::vertex_id>{}, 1);
}

TEST_CASE("Dijkstra replacement sources can be materialized before restart", "[graph][reaudit-b3]") {
	std::vector<std::vector<g::edge<int>>> rows(3);
	auto view = g::dijkstra(rows, std::array<g::vertex_id, 2>{0, 1});
	auto ids = std::ranges::ref_view(view) | std::views::transform([](g::settled<int> node) { return node.vertex; });
	std::vector<g::vertex_id> sources;
	for (auto v : ids) sources.push_back(v);
	std::ranges::sort(sources);
	REQUIRE(sources == std::vector<g::vertex_id>{0, 1});
	view.restart(sources).finish();
	REQUIRE(view.distance(0) == 0);
	REQUIRE(view.distance(1) == 0);
	REQUIRE_FALSE(view.reachable(2));
}
