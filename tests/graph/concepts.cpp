#include <atl/graph/concepts.hpp>
#include <atl/graph/csr.hpp>
#include <atl/graph/dijkstra.hpp>
#include <atl/graph/min_cost_flow.hpp>
#include <array>
#include <catch2/catch.hpp>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <ranges>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
#include "../expect_abort.hpp"

namespace g = atl::graph;

static_assert(g::adjacency_graph<std::vector<std::vector<int>>>);
static_assert(g::adjacency_graph<std::vector<std::vector<g::vertex_id>>>);
static_assert(g::adjacency_graph<std::vector<std::vector<g::edge<>>>>);
static_assert(g::adjacency_graph<std::vector<std::vector<g::edge<long long>>>>);
static_assert(g::weighted_adjacency_graph<std::vector<std::vector<g::edge<int>>>>);
static_assert(!g::weighted_adjacency_graph<std::vector<std::vector<int>>>);
static_assert(g::adjacency_graph<g::csr<g::vertex_id>>);
static_assert(g::weighted_adjacency_graph<g::csr<g::edge<int>>>);

// positional pairs deliberately do NOT model anything — no named access
static_assert(!g::adjacency_graph<std::vector<std::vector<std::pair<int, int>>>>);

static_assert(g::edge_list<std::vector<g::arc<>>>);
static_assert(g::weighted_edge_list<std::vector<g::arc<int>>>);
static_assert(!g::edge_list<std::vector<g::edge<int>>>); // no source

struct convention_edge {
	unsigned to;
	double weight;
};

static_assert(g::weighted_adjacency_graph<std::vector<std::vector<convention_edge>>>);

struct adapted_edge {
	int head;
	double cost;
};

template<>
struct atl::graph::graph_traits<adapted_edge> {
	static vertex_id target(adapted_edge const &e) { return vertex_id(e.head); }

	static double weight(adapted_edge const &e) { return e.cost; }
};

static_assert(g::weighted_adjacency_graph<std::vector<std::vector<adapted_edge>>>);

TEST_CASE("graph accessors: integral, member, trait tiers", "[graph]") {
	REQUIRE(g::target(7) == 7);
	REQUIRE(g::target(g::edge<int>{3, 5}) == 3);
	REQUIRE(g::weight(g::edge<int>{3, 5}) == 5);
	REQUIRE(g::source(g::arc<int>{1, 2, 9}) == 1);
	REQUIRE(g::target(adapted_edge{4, 2.5}) == 4);
	REQUIRE(g::weight(adapted_edge{4, 2.5}) == 2.5);
}

TEST_CASE("vertex_count / out_edges dispatch over plain containers", "[graph]") {
	std::vector<std::vector<g::edge<int>>> adj(4);
	adj[1].push_back({2, 10});
	adj[1].push_back({3, 20});
	REQUIRE(g::vertex_count(adj) == 4);
	REQUIRE(g::out_edges(adj, 1).size() == 2);
	REQUIRE(g::target(g::out_edges(adj, 1)[1]) == 3);
	REQUIRE(g::out_edges(adj, 0).empty());
}

TEST_CASE("csr: directed build preserves per-vertex input order", "[graph]") {
	std::vector<g::arc<int>> arcs{{0, 2, 5}, {1, 0, 7}, {0, 1, 3}, {2, 2, 1}};
	g::csr h(4, arcs);
	REQUIRE(h.vertex_count() == 4);
	REQUIRE(h.edge_count() == 4);
	REQUIRE(h.out_degree(0) == 2);
	auto const e0 = h.out_edges(0);
	REQUIRE(g::target(e0[0]) == 2);
	REQUIRE(g::weight(e0[0]) == 5);
	REQUIRE(g::target(e0[1]) == 1);
	REQUIRE(h.out_degree(3) == 0);
	auto const e2 = h.out_edges(2);
	REQUIRE(e2.size() == 1);
	REQUIRE(g::target(e2[0]) == 2);
}

TEST_CASE("csr: unweighted arcs compress to bare vertex ids", "[graph]") {
	std::vector<g::arc<>> arcs{{0, 1}, {1, 2}, {0, 2}};
	g::csr h(3, arcs);
	static_assert(std::is_same_v<decltype(h)::value_type, g::vertex_id>);
	REQUIRE(h.out_edges(0)[0] == 1);
	REQUIRE(h.out_edges(0)[1] == 2);
}

// a weighted stored element cannot be built from weightless arcs: rejected at
// the constraint, not inside the build
static_assert(!std::constructible_from<g::csr<g::edge<int>>, std::size_t, std::vector<g::arc<>>>);
static_assert(std::constructible_from<g::csr<g::edge<int>>, std::size_t, std::vector<g::arc<int>>>);

TEST_CASE("csr: out-of-range accessor vertex is asserted, including the wrap-prone ~0u", "[graph]") {
	std::vector<g::arc<>> arcs{{0, 1}};
	g::csr h(2, arcs);
	REQUIRE(atl_test::aborts([&] { (void)h.out_edges(2); }));
	REQUIRE(atl_test::aborts([&] { (void)h.out_edges(~0u); }));
	REQUIRE(atl_test::aborts([&] { (void)h.out_degree(~0u); }));
}

TEST_CASE("graph accessors: an integral id outside vertex_id is asserted, not wrapped", "[graph]") {
	REQUIRE(atl_test::aborts([] { (void)g::target(-1); }));
	REQUIRE(atl_test::aborts([] { (void)g::target(std::int64_t(1) << 32); }));
	// the largest id is accepted (a plain call: on Windows, aborts() calls before
	// a selected death test return true without running)
	REQUIRE(g::target(g::arc<>{0, (std::numeric_limits<g::vertex_id>::max)()}) == (std::numeric_limits<g::vertex_id>::max)());

	struct wide_arc {
		std::int64_t from, to;
	};

	REQUIRE(atl_test::aborts([] { (void)g::source(wide_arc{-1, 0}); }));
	REQUIRE(atl_test::aborts([] { (void)g::target(wide_arc{0, std::int64_t(1) << 32}); }));
}

TEST_CASE("implicit_graph: a vertex count beyond vertex_id is asserted", "[graph]") {
	auto const neighbors = [](g::vertex_id) { return std::vector<g::vertex_id>{}; };
	if constexpr (std::numeric_limits<std::size_t>::digits > 32) {
		REQUIRE(atl_test::aborts([&] { g::implicit_graph(static_cast<std::size_t>(atl::uint64(1) << 32), neighbors); }));
	}
	REQUIRE(g::implicit_graph((std::numeric_limits<g::vertex_id>::max)(), neighbors).vertex_count() == (std::numeric_limits<g::vertex_id>::max)());
}

TEST_CASE("csr: undirected build inserts both directions", "[graph]") {
	std::vector<g::arc<int>> arcs{{0, 1, 4}, {1, 2, 6}};
	auto h = g::undirected_csr(3, arcs);
	REQUIRE(h.edge_count() == 4);
	REQUIRE(h.out_degree(1) == 2);
	REQUIRE(g::target(h.out_edges(1)[0]) == 0);
	REQUIRE(g::weight(h.out_edges(1)[0]) == 4);
	REQUIRE(g::target(h.out_edges(2)[0]) == 1);
}

TEST_CASE("implicit_graph models adjacency_graph", "[graph]") {
	auto grid = g::implicit_graph(6, [](g::vertex_id u) {
		std::vector<g::vertex_id> out;
		if (u + 1 < 6) out.push_back(u + 1);
		return out;
	});
	static_assert(g::adjacency_graph<decltype(grid)>);
	REQUIRE(g::vertex_count(grid) == 6);
	REQUIRE(g::out_edges(grid, 5).empty());
	REQUIRE(g::target(g::out_edges(grid, 2)[0]) == 3);
}

static_assert(!g::adjacency_graph<std::vector<std::string>>);		// a char grid
static_assert(!g::adjacency_graph<std::vector<std::vector<bool>>>); // an adjacency matrix
static_assert(!g::adjacency_graph<std::vector<std::vector<char32_t>>>);
static_assert(!g::adjacency_edge<unsigned char>);

struct bool_edge {
	bool to; // must be `to`: the member tier of `target` reads `e.to`, and a bool there is what gets rejected
};

struct floating_arc {
	double from, to;
};

static_assert(!g::adjacency_edge<bool_edge>);
static_assert(!g::list_edge<floating_arc>);

static_assert(std::same_as<g::edge_weight_t<g::edge<long long>>, long long>);
static_assert(std::same_as<g::edge_weight_t<g::arc<short>>, short>);
static_assert(std::same_as<g::edge_capacity_t<g::flow_arc<int, double>>, int>);
static_assert(std::same_as<g::edge_cost_t<g::flow_arc<int, double>>, double>);
static_assert(std::same_as<g::weight_t<std::vector<std::vector<g::edge<double>>>>, double>);
static_assert(std::same_as<g::capacity_t<std::vector<g::bounded_flow_arc<long long>>>, long long>);
static_assert(std::same_as<g::cost_t<std::vector<g::flow_arc<int, short>>>, short>);

/** @brief A single-pass range of arcs (declarations only: never run). */
struct input_arcs {
	struct iterator {
		using value_type = g::arc<>;
		using difference_type = std::ptrdiff_t;
		g::arc<> operator*() const;
		iterator &operator++();
		void operator++(int);
		friend bool operator==(iterator const &, std::default_sentinel_t);
	};

	iterator begin() const;
	std::default_sentinel_t end() const;
};

static_assert(std::ranges::input_range<input_arcs> && !std::ranges::forward_range<input_arcs>);
static_assert(!g::edge_list<input_arcs>);
static_assert(!std::constructible_from<g::csr<g::vertex_id>, std::size_t, input_arcs>);
// a filter view is not const-iterable, so it cannot be walked through `R const &`
using filtered_arcs = decltype(std::declval<std::vector<g::arc<>> &>()
							   | std::views::filter([](g::arc<> const &) { return true; }));
static_assert(!g::edge_list<filtered_arcs>);

static_assert(std::constructible_from<g::csr<g::edge<>>, std::size_t, std::vector<g::arc<>>>);
static_assert(std::constructible_from<g::csr<g::edge<>>, std::size_t, std::vector<g::arc<int>>>);

TEST_CASE("csr: edge<> elements build from weightless and weighted arcs", "[graph]") {
	g::csr<g::edge<>> h(3, std::vector<g::arc<>>{{0, 1}, {0, 2}, {2, 1}});
	REQUIRE(h.out_degree(0) == 2);
	REQUIRE(h.out_edges(0)[1].to == 2);
	auto const u = g::csr<g::edge<>>::undirected(3, std::vector<g::arc<int>>{{0, 1, 9}, {1, 2, 4}});
	REQUIRE(u.edge_count() == 4);
	REQUIRE(u.out_edges(1)[0].to == 0);
	REQUIRE(u.out_edges(1)[1].to == 2);
}

struct packed_arc {
	unsigned endpoints[2];
	int length;
};

template<>
struct atl::graph::graph_traits<packed_arc> {
	static vertex_id source(packed_arc const &e) { return e.endpoints[0]; }

	static vertex_id target(packed_arc const &e) { return e.endpoints[1]; }

	static int weight(packed_arc const &e) { return e.length; }
};

TEST_CASE("csr: undirected build over a graph_traits-adapted edge type", "[graph]") {
	std::vector<packed_arc> const arcs{{{0, 1}, 5}, {{1, 2}, 7}};
	auto const h = g::undirected_csr(3, arcs);
	static_assert(std::same_as<std::remove_cvref_t<decltype(h)>, g::csr<g::edge<int>>>);
	REQUIRE(h.edge_count() == 4);
	REQUIRE(h.out_degree(1) == 2);
	REQUIRE(h.out_edges(1)[0].to == 0);
	REQUIRE(h.out_edges(1)[0].weight == 5);
	REQUIRE(h.out_edges(1)[1].to == 2);
	REQUIRE(h.out_edges(1)[1].weight == 7);
	REQUIRE(h.out_edges(2)[0].to == 1);
	REQUIRE(h.out_edges(2)[0].weight == 7);
}

struct wide_trait_arc {
	atl::uint64 from, to;
};

template<>
struct atl::graph::graph_traits<wide_trait_arc> {
	static atl::uint64 source(wide_trait_arc const &a) { return a.from; }

	static atl::uint64 target(wide_trait_arc const &a) { return a.to; }
};

TEST_CASE("graph traits: integral endpoints are checked prior to narrowing", "[graph]") {
	atl::uint64 const unrepresentable = atl::uint64(1) << 32;
	REQUIRE(atl_test::aborts([&] { (void)g::target(wide_trait_arc{0, unrepresentable}); }));
	REQUIRE(atl_test::aborts([&] { (void)g::source(wide_trait_arc{unrepresentable, 0}); }));
}

namespace concepts_audit {
	struct bit_edge {
		unsigned from, to;
		int weight : 5;
		int capacity : 5;
		int lower : 5;
		int cost : 5;
	};

	struct neighbors {
		std::array<double, 1> operator()(g::vertex_id &) const { return {0}; }

		std::array<unsigned, 1> operator()(g::vertex_id &&) const { return {0}; }
	};
}

TEST_CASE("graph accessors: bit-field arithmetic is returned by value", "[graph]") {
	using edge_type = concepts_audit::bit_edge;
	STATIC_REQUIRE_FALSE(std::is_reference_v<decltype(g::weight(std::declval<edge_type const &>()))>);
	STATIC_REQUIRE_FALSE(std::is_reference_v<decltype(g::capacity(std::declval<edge_type const &>()))>);
	STATIC_REQUIRE_FALSE(std::is_reference_v<decltype(g::lower(std::declval<edge_type const &>()))>);
	STATIC_REQUIRE_FALSE(std::is_reference_v<decltype(g::cost(std::declval<edge_type const &>()))>);
	edge_type edges[]{{0, 1, 7, 3, 1, 2}};
	g::csr graph(2, edges);
	REQUIRE(graph.out_edges(0)[0].weight == 7);
	std::vector<std::vector<edge_type>> rows{{edges[0]}, {}};
	auto shortest_paths = g::dijkstra(rows, 0);
	shortest_paths.finish();
	REQUIRE(shortest_paths.distance(1) == 7);
	auto result = g::min_cost_feasible_flow<int, int>(2, edges, {2, -2});
	REQUIRE(result);
	REQUIRE(result->edge_flow[0] == 2);
	REQUIRE(result->cost == 4);
}

TEST_CASE("implicit graph: row generation uses the constrained value category", "[graph]") {
	g::implicit_graph graph(1, concepts_audit::neighbors{});
	STATIC_REQUIRE(g::adjacency_graph<decltype(graph)>);
	REQUIRE(graph.out_edges(0)[0] == 0);
}

TEST_CASE("implicit graph: a moved callable leaves an empty source domain", "[graph]") {
	auto neighbors = []([[maybe_unused]] unsigned vertex) { return std::array<unsigned, 1>{0}; };
	g::implicit_graph source(1, neighbors);
	auto destination = std::move(source);
	REQUIRE(source.vertex_count() == 0);
	REQUIRE(destination.out_edges(0)[0] == 0);
	source = std::move(destination);
	REQUIRE(destination.vertex_count() == 0);
}

namespace concepts_audit {
	enum number : int { one = 1,
						two = 2,
						seven = 7 };

	struct enum_bit_edge {
		unsigned from, to;
		number weight : 4;
		number capacity : 4;
		number lower : 4;
		number cost : 4;
	};
#if ATL_HAS_INT128
	struct wide_bit_edge {
		unsigned from, to;
		atl::int128 weight : 8;
		atl::int128 capacity : 8;
		atl::int128 lower : 8;
		atl::int128 cost : 8;
	};
#endif
}

TEST_CASE("graph accessors: enum and extended integer bit-fields are values", "[graph]") {
	using enum_edge = concepts_audit::enum_bit_edge;
	STATIC_REQUIRE_FALSE(std::is_reference_v<decltype(g::weight(std::declval<enum_edge const &>()))>);
	STATIC_REQUIRE_FALSE(std::is_reference_v<decltype(g::capacity(std::declval<enum_edge const &>()))>);
	STATIC_REQUIRE_FALSE(std::is_reference_v<decltype(g::lower(std::declval<enum_edge const &>()))>);
	STATIC_REQUIRE_FALSE(std::is_reference_v<decltype(g::cost(std::declval<enum_edge const &>()))>);
	enum_edge edges[]{{0, 1, concepts_audit::seven, concepts_audit::two, concepts_audit::one, concepts_audit::two}};
	auto result = g::min_cost_feasible_flow<int, int>(2, edges, {2, -2});
	REQUIRE(result);
	REQUIRE(result->cost == 4);
#if ATL_HAS_INT128
	using wide_edge = concepts_audit::wide_bit_edge;
	STATIC_REQUIRE_FALSE(std::is_reference_v<decltype(g::weight(std::declval<wide_edge const &>()))>);
	STATIC_REQUIRE_FALSE(std::is_reference_v<decltype(g::capacity(std::declval<wide_edge const &>()))>);
	STATIC_REQUIRE_FALSE(std::is_reference_v<decltype(g::lower(std::declval<wide_edge const &>()))>);
	STATIC_REQUIRE_FALSE(std::is_reference_v<decltype(g::cost(std::declval<wide_edge const &>()))>);
	wide_edge wide_edges[]{{0, 1, 7, 2, 1, 2}};
	auto wide_result = g::min_cost_feasible_flow<int, int>(2, wide_edges, {2, -2});
	REQUIRE(wide_result);
	REQUIRE(wide_result->cost == 4);
#endif
}

namespace concepts_refix {
	struct rows {
		static inline bool fail_copy = false;
		g::vertex_id destination;

		explicit rows(g::vertex_id to) : destination(to) {}

		rows(rows const &other) : destination(other.destination) {
			if (fail_copy) throw 1;
		}

		rows(rows &&) = default;

		rows &operator=(rows const &) { throw 2; }

		rows &operator=(rows &&) = delete;

		std::array<g::vertex_id, 1> operator()(g::vertex_id) const { return {destination}; }
	};

	struct throwing_move_rows : rows {
		using rows::rows;
		throwing_move_rows(throwing_move_rows const &) = default;

		throwing_move_rows(throwing_move_rows &&other) noexcept(false) : rows(std::move(other)) {}
	};

	struct const_weighted_row {
		g::vertex_id plain[1]{0};
		g::edge<int> weighted[1]{{0, 7}};

		auto begin() { return plain; }

		auto end() { return plain + 1; }

		auto begin() const { return weighted; }

		auto end() const { return weighted + 1; }
	};
}

TEST_CASE("implicit graph: callable reconstruction commits the matching domain", "[graph]") {
	auto exercise = []<typename Rows>() {
		g::implicit_graph destination(2, Rows{1}), source(1, Rows{0});
		concepts_refix::rows::fail_copy = true;
		bool threw = false;
		try {
			destination = source;
		} catch (int) {
			threw = true;
		}
		concepts_refix::rows::fail_copy = false;
		REQUIRE(threw);
		REQUIRE(destination.vertex_count() == 2);
		REQUIRE(destination.out_edges(0)[0] == 1);
		destination = source;
		REQUIRE(destination.vertex_count() == 1);
		REQUIRE(destination.out_edges(0)[0] == 0);
		source = std::move(destination);
		REQUIRE(source.vertex_count() == 1);
		REQUIRE(source.out_edges(0)[0] == 0);
		REQUIRE(destination.vertex_count() == 0);
		destination = source;
		REQUIRE(destination.out_edges(0)[0] == 0);
	};
	exercise.operator()<concepts_refix::rows>();
	exercise.operator()<concepts_refix::throwing_move_rows>();

	auto neighbors = [to = 0U](g::vertex_id) { return std::array{to}; };
	g::implicit_graph source(1, neighbors), destination(2, neighbors);
	STATIC_REQUIRE(std::is_move_assignable_v<decltype(source)>);
	destination = std::move(source);
	REQUIRE(destination.vertex_count() == 1);
	REQUIRE(source.vertex_count() == 0);
}

TEST_CASE("graph concepts: edge types follow const row iteration", "[graph]") {
	using graph_type = std::array<concepts_refix::const_weighted_row, 1>;
	STATIC_REQUIRE(g::adjacency_graph<graph_type>);
	STATIC_REQUIRE(g::weighted_adjacency_graph<graph_type>);
	STATIC_REQUIRE(std::same_as<g::edge_t<graph_type>, g::edge<int>>);
	graph_type graph;
	auto reversed = g::reversed_csr(graph);
	REQUIRE(reversed.out_edges(0)[0].weight == 7);
}

TEST_CASE("vertex representability: comparisons retain the input width", "[graph]") {
#if defined(__SIZEOF_INT128__) && !defined(__STRICT_ANSI__) && !defined(ATL_NO_INT128)
	using wide = atl::uint128;
	STATIC_REQUIRE(std::integral<wide>);
	REQUIRE_FALSE(g::detail::fits_vertex_id(wide(1) << 64));
#endif
	REQUIRE(g::detail::fits_vertex_id(g::none));
	REQUIRE_FALSE(g::detail::fits_vertex_id(atl::uint64(1) << 32));
}

static_assert([] {
	auto neighbors = [to = 0U](g::vertex_id) { return std::array{to}; };
	g::implicit_graph source(1, neighbors), destination(2, neighbors);
	destination = source;
	if (destination.vertex_count() != 1 || destination.out_edges(0)[0] != 0) return false;
	source = std::move(destination);
	return source.vertex_count() == 1 && destination.vertex_count() == 0;
}());

namespace concepts_refix2 {
	struct destructive_rows {
		static inline bool fail = false;
		bool usable = true;
		destructive_rows() = default;

		destructive_rows(destructive_rows &&other) : usable(std::exchange(other.usable, false)) {
			if (fail) throw 1;
		}

		std::array<unsigned, 1> operator()(unsigned) const { return {usable ? 0U : 1U}; }
	};

	struct proxy {
		operator unsigned() const { return 0; }
	};

	struct proxy_iterator {
		using value_type = unsigned;
		using difference_type = std::ptrdiff_t;
		proxy const *position = nullptr;

		proxy const &operator*() const { return *position; }

		proxy_iterator &operator++() {
			++position;
			return *this;
		}

		proxy_iterator operator++(int) {
			auto old = *this;
			++*this;
			return old;
		}

		bool operator==(proxy_iterator const &) const = default;
	};

	struct proxy_rows {
		std::ranges::subrange<proxy_iterator> operator()(unsigned) const;
	};

	template<typename T>
	concept admitted = requires { typename g::implicit_graph<T>; };
}

static_assert(concepts_refix2::admitted<concepts_audit::neighbors>);
static_assert(!concepts_refix2::admitted<concepts_audit::neighbors const>);
static_assert(!concepts_refix2::admitted<concepts_audit::neighbors &>);
static_assert(!concepts_refix2::admitted<concepts_audit::neighbors const &>);
static_assert(std::ranges::input_range<std::invoke_result_t<concepts_refix2::proxy_rows const &, unsigned>>);
static_assert(!concepts_refix2::admitted<concepts_refix2::proxy_rows>);

TEST_CASE("implicit graph: a destructive throwing generator move empties both graphs", "[graph]") {
	using rows = concepts_refix2::destructive_rows;
	g::implicit_graph destination(1, rows{}), source(1, rows{});
	rows::fail = true;
	bool threw = false;
	try {
		destination = std::move(source);
	} catch (int) {
		threw = true;
	}
	rows::fail = false;
	REQUIRE(threw);
	REQUIRE(destination.vertex_count() == 0);
	REQUIRE(source.vertex_count() == 0);
	destination = g::implicit_graph(1, rows{});
	source = g::implicit_graph(1, rows{});
	REQUIRE(destination.out_edges(0)[0] == 0);
	REQUIRE(source.out_edges(0)[0] == 0);
}

TEST_CASE("out_edges: indexed rows preserve references and owning values", "[graph]") {
	std::array<std::array<int, 1>, 1> rows{{{0}}};
	STATIC_REQUIRE(std::same_as<decltype(g::out_edges(rows, 0)), std::array<int, 1> const &>);
	REQUIRE(std::addressof(g::out_edges(rows, 0)) == std::addressof(rows[0]));
	auto generated = std::views::iota(0, 1) | std::views::transform([](int) { return std::array<int, 1>{0}; });
	STATIC_REQUIRE(g::adjacency_graph<decltype(generated)>);
	STATIC_REQUIRE(std::same_as<decltype(g::out_edges(generated, 0)), std::array<int, 1>>);
	auto owned = g::out_edges(generated, 0);
	REQUIRE(owned[0] == 0);
}

namespace concepts_refix3 {
	using Row = std::array<int, 1>;

	struct indexed_rows {
		using value_type = Row;
		using difference_type = std::ptrdiff_t;
		using iterator_concept = std::random_access_iterator_tag;
		using D = difference_type;

		Row const *p{};

		Row const &operator*() const { return *p; }

		Row const &operator[](D i) const { return p[i]; }

		// A separate indexing convention for unsigned labels.
		Row const &operator[](g::vertex_id i) const {
			return p[i ^ 1u];
		}

		auto operator<=>(indexed_rows const &) const = default;

		indexed_rows &operator+=(D n) {
			p += n;
			return *this;
		}

		indexed_rows &operator-=(D n) {
			p -= n;
			return *this;
		}

		indexed_rows &operator++() { return *this += 1; }

		indexed_rows &operator--() { return *this -= 1; }

		indexed_rows operator++(int) {
			auto x = *this;
			++*this;
			return x;
		}

		indexed_rows operator--(int) {
			auto x = *this;
			--*this;
			return x;
		}

		friend indexed_rows operator+(indexed_rows i, D n) { return i += n; }

		friend indexed_rows operator+(D n, indexed_rows i) { return i += n; }

		friend indexed_rows operator-(indexed_rows i, D n) { return i -= n; }

		friend D operator-(indexed_rows a, indexed_rows b) { return a.p - b.p; }
	};
}

template<>
struct atl::graph::graph_traits<unsigned short> {
	static unsigned target(unsigned short e) { return unsigned(e) ^ 1U; }
};

TEST_CASE("graph accessors: integral traits override the plain endpoint interpretation", "[graph]") {
	auto graph = g::csr<unsigned short>::adopt({0, 1, 1}, {0});
	REQUIRE(g::target(graph.out_edges(0)[0]) == 1);
	REQUIRE(g::target(static_cast<unsigned short>(1)) == 0);
}

TEST_CASE("out_edges: range indexing uses the iterator difference type", "[graph]") {
	using iterator = concepts_refix3::indexed_rows;
	concepts_refix3::Row rows[]{{1}, {0}};
	auto graph = std::ranges::subrange(iterator{rows}, iterator{rows + 2});
	STATIC_REQUIRE(std::random_access_iterator<iterator>);
	STATIC_REQUIRE(g::adjacency_graph<decltype(graph)>);
	REQUIRE(g::out_edges(graph, 0)[0] == 1);
	REQUIRE(g::out_edges(graph, 1)[0] == 0);
}
