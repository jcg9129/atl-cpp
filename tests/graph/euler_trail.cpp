#include <atl/experimental/graph/euler_trail_variants.hpp>
#include <atl/graph/csr.hpp>
#include <atl/graph/euler_trail.hpp>
#include <array>
#include <cstddef>
#include <forward_list>
#include <iterator>
#include <ranges>
#include <vector>
#include "../expect_abort.hpp"
#include "euler_trail_test_support.hpp"

namespace et = euler_test;
namespace g = atl::graph;

TEST_CASE("Euler trails: empty paths circuits loops and disconnected edges", "[graph][euler]") {
	for (auto n : {g::vertex_id(0), g::vertex_id(7)}) {
		et::Edges const empty;
		et::validate(n, empty, false, g::euler_trail(n, empty), true);
		et::validate(n, empty, true, g::euler_trail_undirected(n, empty), true);
	}
	for (et::Edges const &edges : {et::Edges{{2, 1}}, {{2, 1}, {1, 0}}, {{2, 1}, {1, 2}}, {{2, 2}}, {{2, 2}, {2, 2}, {2, 1}, {1, 2}}, {{1, 2}, {1, 2}}, {{1, 1}, {2, 2}}, {{0, 1}, {0, 2}, {0, 3}}, {{0, 1}, {1, 0}, {2, 3}}}) {
		for (bool is_undirected : {false, true}) {
			auto const is_expected = et::exists(5, edges, is_undirected);
			REQUIRE(is_expected == et::exhaustive(5, edges, is_undirected));
			auto const result = is_undirected ? g::euler_trail_undirected(5, edges) : g::euler_trail(5, edges);
			et::validate(5, edges, is_undirected, result, is_expected);
			auto const rows = et::adjacency(5, edges, is_undirected);
			et::validate(5, edges, is_undirected, is_undirected ? g::euler_trail_undirected(rows) : g::euler_trail(rows), is_expected);
		}
	}
}

TEST_CASE("Euler trails: million-edge depth and adversarial degrees", "[graph][euler]") {
	constexpr et::V n = 1'000'000;
	for (unsigned shape = 0; shape < 5; ++shape) {
		et::Edges edges;
		edges.reserve(n * 2);
		for (et::V u = 0; u < n; ++u) {
			if (shape == 0) edges.push_back({u, (u + 1) % n});
			if (shape == 1) edges.push_back({0, 0});
			if (shape == 2) {
				edges.push_back({0, u});
				edges.push_back({u, 0});
			}
			if (shape == 3 && u + 1 < n) {
				edges.push_back({u, u + 1});
				edges.push_back({u + 1, u});
			}
			if (shape == 4) edges.push_back({u % 2, 1 - u % 2});
		}
		for (bool is_undirected : {false, true})
			et::validate(n, edges, is_undirected, is_undirected ? g::euler_trail_undirected(n, edges) : g::euler_trail(n, edges), true);
	}
}

namespace {
	struct adapted_arc {
		int tail{}, head{};
	};
}

template<>
struct atl::graph::graph_traits<adapted_arc> {
	static constexpr int source(adapted_arc const &e) { return e.tail; }

	static constexpr int target(adapted_arc const &e) { return e.head; }
};

TEST_CASE("Euler trails: adapted forward noncommon and weighted ranges", "[graph][euler]") {
	std::forward_list<adapted_arc> const forward{{2, 1}, {1, 0}};
	auto const result = g::euler_trail(3, forward);
	REQUIRE(result.is_feasible);
	REQUIRE(result.start == 2);
	REQUIRE(result.edge_ids == std::vector<et::V>{0, 1});
	std::array<g::arc<double>, 2> const weighted{{{2, 1, 4.5}, {1, 0, -1}}};
	REQUIRE(g::euler_trail(3, weighted).edge_ids == result.edge_ids);
	auto const noncommon = std::ranges::subrange(std::counted_iterator(weighted.begin(), 2), std::default_sentinel);
	REQUIRE(g::euler_trail(3, noncommon).edge_ids == result.edge_ids);
	auto const rows = et::adjacency(3, {{2, 1}, {1, 0}}, false);
	std::vector<std::forward_list<et::indexed_edge>> forward_rows;
	for (auto const &row : rows) forward_rows.emplace_back(row.begin(), row.end());
	REQUIRE(g::euler_trail(forward_rows).edge_ids == result.edge_ids);
}

TEST_CASE("Euler trails: malformed identities and size preconditions assert", "[graph][euler]") {
	et::Edges const edges{{0, 2}};
	REQUIRE(atl_test::aborts([&] { (void)g::euler_trail(2, edges); }));
	REQUIRE(atl_test::aborts([&] { (void)g::euler_trail(std::size_t(1) << 31, et::Edges{}); }));
	auto const excessive = std::views::iota(atl::uint64(0), atl::uint64(1) << 31) | std::views::transform([](auto) { return g::arc<>{0, 0}; });
	REQUIRE(atl_test::aborts([&] { (void)g::euler_trail(1, excessive); }));
	using Rows = std::vector<std::vector<et::indexed_edge>>;
	for (Rows const &rows : {Rows{{{0, 1}}}, Rows{{{0, 0}, {0, 0}}}})
		REQUIRE(atl_test::aborts([&] { (void)g::euler_trail(rows); }));
	for (Rows const &rows : {Rows{{{0, 0}}}, Rows{{{1, 0}, {1, 0}}, {}}, Rows{{{0, 0}, {0, 0}, {0, 0}, {0, 1}}}})
		REQUIRE(atl_test::aborts([&] { (void)g::euler_trail_undirected(rows); }));
}

TEST_CASE("Euler trails: signed narrow and wide adjacency identities", "[graph][euler]") {
	struct signed_edge {
		et::V to{};
		atl::int64 id{};
	};

	std::vector<std::vector<signed_edge>> signed_rows{{{1, 0}}, {{0, 0}}};
	REQUIRE(g::euler_trail_undirected(signed_rows).is_feasible);
	signed_rows[0][0].id = -1;
	REQUIRE(atl_test::aborts([&] { (void)g::euler_trail_undirected(signed_rows); }));

	struct narrow_edge {
		et::V to{};
		short id{};
	};

	std::vector<std::vector<narrow_edge>> const narrow_rows{{{1, 0}}, {{0, 0}}};
	REQUIRE(g::euler_trail_undirected(narrow_rows).edge_ids == std::vector<et::V>{0});

	struct wide_edge {
		et::V to{};
		atl::uint64 id{};
	};

	std::vector<std::vector<wide_edge>> wide_rows{{{1, 0}}, {{0, 1}}};
	REQUIRE(g::euler_trail(wide_rows).is_feasible);
	wide_rows[0][0].id = atl::uint64(1) << 40;
	REQUIRE(atl_test::aborts([&] { (void)g::euler_trail(wide_rows); }));
	auto const excessive = std::views::iota(atl::uint64(0), atl::uint64(1) << 40) | std::views::transform([](auto) { return g::arc<>{0, 0}; });
	REQUIRE(atl_test::aborts([&] { (void)g::euler_trail_undirected(1, excessive); }));
}

namespace euler_iterator_checks {
	/** @brief Forward iterator over repeated self-loops with a narrow difference type. */
	template<typename Difference>
	struct loop_iterator {
		using value_type = g::arc<>;
		using difference_type = Difference;
		using iterator_concept = std::forward_iterator_tag;
		int i{};

		constexpr value_type operator*() const { return {0, 0}; }

		constexpr loop_iterator &operator++() {
			++i;
			return *this;
		}

		constexpr loop_iterator operator++(int) {
			auto old = *this;
			++*this;
			return old;
		}

		constexpr bool operator==(loop_iterator const &) const = default;
	};

	/** @brief Forward iterator whose comma operator with an id is deleted. */
	struct comma_iterator : loop_iterator<std::ptrdiff_t> {
		constexpr comma_iterator &operator++() {
			++i;
			return *this;
		}

		constexpr comma_iterator operator++(int) {
			auto old = *this;
			++*this;
			return old;
		}

		constexpr bool operator==(comma_iterator const &) const = default;
		friend void operator,(comma_iterator &, g::vertex_id &) = delete;
	};
}

TEST_CASE("Euler trails count unsized ranges in size_t and tolerate hostile comma operators", "[graph][euler]") {
	using namespace euler_iterator_checks;
	for (int count : {255, 256, 257, 300}) {
		auto const edges = std::ranges::subrange(loop_iterator<signed char>{}, loop_iterator<signed char>{count});
		static_assert(std::ranges::forward_range<decltype(edges)>);
		static_assert(!std::ranges::sized_range<decltype(edges)>);
		auto const directed = g::euler_trail(1, edges);
		REQUIRE(directed.is_feasible);
		REQUIRE(directed.edge_ids.size() == std::size_t(count));
		auto const undirected = g::euler_trail_undirected(1, edges);
		REQUIRE(undirected.is_feasible);
		REQUIRE(undirected.edge_ids.size() == std::size_t(count));
	}
	auto const pair = std::ranges::subrange(comma_iterator{}, comma_iterator{{2}});
	static_assert(std::forward_iterator<comma_iterator>);
	REQUIRE(g::euler_trail(1, pair).edge_ids.size() == 2);
	REQUIRE(g::euler_trail_undirected(1, pair).edge_ids.size() == 2);
	REQUIRE(atl::experimental::euler_trail_by_vector_rows(1, pair).edge_ids.size() == 2);
}
