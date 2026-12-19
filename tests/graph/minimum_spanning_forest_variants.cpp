#include <atl/graph/minimum_spanning_forest_variants.hpp>
#include <algorithm>
#include <bit>
#include <catch2/catch.hpp>
#include <compare>
#include <cstdint>
#include <forward_list>
#include <functional>
#include <limits>
#include <optional>
#include <random>
#include <vector>

namespace g = atl::graph;
namespace ex = atl::experimental;
using id = g::vertex_id;

namespace {
	template<typename W>
	void same_merges(g::kruskal_reconstruction_result<W> const &a, g::kruskal_reconstruction_result<W> const &b) {
		REQUIRE(a.roots == b.roots);
		REQUIRE(a.merges.size() == b.merges.size());
		for (std::size_t i = 0; i < a.merges.size(); ++i) {
			REQUIRE(a.merges[i].left == b.merges[i].left);
			REQUIRE(a.merges[i].right == b.merges[i].right);
			REQUIRE(a.merges[i].id == b.merges[i].id);
			REQUIRE(a.merges[i].weight == b.merges[i].weight);
		}
	}

	template<ex::mst_order Order, typename R, typename Compare>
	void check(id n, R const &edges, Compare comp) {
		auto a = g::kruskal(n, edges, comp);
		auto b = ex::kruskal_by_sorted_endpoints<Order>(n, edges, comp);
		REQUIRE(a.components == b.components);
		REQUIRE(a.edge_ids == b.edge_ids);
		same_merges(g::kruskal_reconstruction_forest(n, edges, comp), ex::reconstruction_by_sorted_endpoints<Order>(n, edges, comp));
	}

	template<typename R, typename Compare = std::less<>>
	void check_all(id n, R const &edges, Compare comp = {}) {
		check<ex::mst_order::pair_radix>(n, edges, comp);
		check<ex::mst_order::planes>(n, edges, comp);
		check<ex::mst_order::comparison>(n, edges, comp);
		check<ex::mst_order::hybrid>(n, edges, comp);
		check<ex::mst_order::radix11>(n, edges, comp);
	}

	template<typename F, typename Compare = std::less<>>
	void check_dense(id n, F cost, Compare comp = {}) {
		auto expected = g::dense_prim<std::int64_t>(n, cost, comp);
		auto a = ex::dense_prim_by_two_scan<false, std::int64_t>(n, cost, comp);
		auto b = ex::dense_prim_by_two_scan<true, std::int64_t>(n, cost, comp);
		REQUIRE(a.components == expected.components);
		REQUIRE(b.components == expected.components);
		REQUIRE(a.total == expected.total);
		REQUIRE(b.total == expected.total);
		REQUIRE(a.parent == expected.parent);
		REQUIRE(b.parent == expected.parent);
		REQUIRE(ex::dense_prim_by_two_scan(n, cost, comp).parent == expected.parent);
	}
}

TEST_CASE("MST variants: exact IDs and every reconstruction field", "[graph][mst_variants]") {
	std::mt19937_64 rng(6);
	for (id n = 0; n < 50; ++n) {
		std::vector<g::arc<std::int64_t>> edges;
		if (n != 0)
			for (std::size_t i = 0; i < 1000; ++i)
				edges.push_back({id(rng() % n), id(rng() % n), std::int64_t(rng() % 21) - 10});
		check_all(n, edges);
		check_all(n, edges, std::greater<>{});
		std::ranges::sort(edges, {}, &g::arc<std::int64_t>::weight);
		check_all(n, edges);
		std::ranges::reverse(edges);
		check_all(n, edges);
		if (n > 1) {
			auto expected = g::kruskal<std::int64_t>(n, edges);
			auto actual = ex::kruskal_by_sorted_endpoints<ex::mst_order::pair_radix, std::int64_t>(n, edges);
			REQUIRE(actual.total == expected.total);
		}
	}
}

TEST_CASE("MST variants: full key widths, constant digits, crossover and disconnected roots", "[graph][mst_variants]") {
	std::mt19937_64 rng(61);
	for (std::size_t count : {255U, 256U, 524288U, 524289U}) {
		std::vector<g::arc<std::uint32_t>> edges;
		edges.reserve(count);
		for (std::size_t i = 0; i < count; ++i) edges.push_back({id(rng() % 500), id(rng() % 500), static_cast<std::uint32_t>(rng())});
		check_all(510, edges);
		check_all(510, edges, std::greater<>{});
	}
	std::vector<g::arc<std::int64_t>> edges;
	for (std::size_t i = 0; i < 3000; ++i) edges.push_back({id(rng() % 100), id(rng() % 100), std::bit_cast<std::int64_t>(rng())});
	edges.push_back({0, 1, (std::numeric_limits<std::int64_t>::lowest)()});
	edges.push_back({2, 3, (std::numeric_limits<std::int64_t>::max)()});
	check_all(110, edges);
	check_all(110, edges, std::greater<>{});
	for (auto &e : edges) e.weight = std::int64_t(rng() % 256) << 32;
	check_all(110, edges);
	for (auto &e : edges) e.weight = -7;
	check_all(110, edges);
	std::forward_list<g::arc<int>> forward{{0, 1, 2}, {2, 3, -1}, {3, 2, -1}, {1, 1, -9}};
	check_all(7, forward);
	std::vector<g::arc<double>> real{{0, 1, 2.5}, {1, 2, -1.5}, {0, 2, -1.5}};
	check_all(4, real, [](double a, double b) { return a > b; });
}

TEST_CASE("MST variants: Prim exact parents, optional costs and normalized ties", "[graph][mst_variants]") {
	std::mt19937 rng(62);
	for (id n = 0; n < 70; ++n) {
		std::vector<std::optional<int>> matrix(std::size_t(n) * n);
		for (auto &entry : matrix)
			if (rng() % 4 != 0) entry = int(rng() % 7) - 3;
		auto cost = [&](id a, id b) {
			REQUIRE(a < b);
			return matrix[std::size_t(a) * n + b];
		};
		check_dense(n, cost);
		check_dense(n, cost, std::greater<>{});
		check_dense(n, [](id, id) { return -1; });
		check_dense(n, [](id, id) -> std::optional<int> { return {}; });
	}
	check_dense(8, [](id, id) { return (std::numeric_limits<int>::max)(); });
	check_dense(8, [](id, id) { return (std::numeric_limits<int>::lowest)(); }, std::greater<>{});
	check_dense(8, [](id a, id b) -> std::optional<int> {
		if (a / 4 != b / 4) return {};
		return (std::numeric_limits<int>::max)();
	});
	check_dense(8, [](id a, id b) { return a == 0 ? (std::numeric_limits<int>::max)() : int((a + b) % 3); });
	check_dense(8, [](id a, id b) { return a == 0 ? (std::numeric_limits<int>::lowest)() : int((a + b) % 3); }, std::greater<>{});
	// Floating infinities are valid keys, not absence sentinels. No sum requested.
	auto infinite = [](id, id) { return std::numeric_limits<double>::infinity(); };
	REQUIRE(ex::dense_prim_by_two_scan<true>(8, infinite).parent == g::dense_prim(8, infinite).parent);
	// Cost invocation count and orientation must match the library, including absent pairs.
	for (bool equal_ties : {false, true}) {
		std::vector<unsigned> calls(20 * 20);
		auto cost = [&](id a, id b) -> std::optional<int> {
			REQUIRE(a < b);
			REQUIRE(++calls[std::size_t(a) * 20 + b] == 1);
			return (a + b) % 3 == 0 ? std::optional<int>{} : std::optional<int>{int(a % 2)};
		};
		if (equal_ties)
			ex::dense_prim_by_two_scan<true>(20, cost);
		else
			ex::dense_prim_by_two_scan<false>(20, cost);
		for (id a = 0; a < 20; ++a)
			for (id b = a + 1; b < 20; ++b) REQUIRE(calls[std::size_t(a) * 20 + b] == 1);
	}
}

namespace {
	struct nondefault_weight {
		int value;

		explicit nondefault_weight(int v) : value(v) {}

		auto operator<=>(nondefault_weight const &) const = default;

		explicit operator std::int64_t() const { return value; }
	};
}

TEST_CASE("MST variants: nondefault weights and custom weak orders", "[graph][mst_variants]") {
	std::vector<g::arc<nondefault_weight>> edges{{0, 1, nondefault_weight(7)}, {1, 2, nondefault_weight(-3)}, {2, 0, nondefault_weight(-3)}};
	check_all(5, edges);
	check_dense(9, [](id a, id b) -> std::optional<nondefault_weight> {
		if (a / 3 != b / 3) return {};
		return nondefault_weight(int((a + b) % 3) - 1);
	});
	auto bucket_order = [](int a, int b) { return a / 3 < b / 3; };
	check_dense(20, [](id a, id b) { return int((a * 3 + b) % 17); }, bucket_order);
	std::vector<g::arc<int>> tied{{0, 1, 1}, {1, 2, 0}, {2, 0, 2}, {3, 4, 3}};
	check_all(7, tied, bucket_order);
}
