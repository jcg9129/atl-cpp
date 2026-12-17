#include <atl/experimental/graph/csr_variants.hpp>
#include <atl/graph/csr.hpp>
#include <catch2/catch.hpp>
#include <cstddef>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <type_traits>
#include <vector>
#include "../expect_abort.hpp"

namespace g = atl::graph;
namespace ex = atl::experimental;
using atl::int64;
using atl::uint32;
using atl::uint64;

namespace {
	/** @brief Every row of @p h equals the same row of the list-of-lists oracle. */
	template<g::adjacency_edge Edge>
	void same_rows(g::csr<Edge> const &h, std::vector<std::vector<Edge>> const &want) {
		REQUIRE(h.vertex_count() == want.size());
		std::size_t total = 0;
		for (uint32 u = 0; u < want.size(); ++u) {
			auto const row = h.out_edges(u);
			REQUIRE(h.out_degree(u) == want[u].size());
			REQUIRE(row.size() == want[u].size());
			for (std::size_t i = 0; i < row.size(); ++i) {
				REQUIRE(g::target(row[i]) == g::target(want[u][i]));
				if constexpr (g::weighted_adjacency_edge<Edge>) REQUIRE(g::weight(row[i]) == g::weight(want[u][i]));
			}
			total += row.size();
		}
		REQUIRE(h.edge_count() == total);
	}

	/** @brief The raw arrays of a variant build agree with the library class row by row. */
	template<g::weighted_adjacency_edge Edge>
	void same_arrays(ex::csr_arrays<Edge> const &a, g::csr<Edge> const &h) {
		REQUIRE(a.offset.size() == h.vertex_count() + 1);
		REQUIRE(a.offset.back() == h.edge_count());
		for (uint32 u = 0; u < h.vertex_count(); ++u) {
			auto const row = h.out_edges(u);
			REQUIRE(a.offset[u + 1] - a.offset[u] == row.size());
			for (std::size_t i = 0; i < row.size(); ++i) {
				REQUIRE(g::target(a.edges[a.offset[u] + i]) == g::target(row[i]));
				REQUIRE(g::weight(a.edges[a.offset[u] + i]) == g::weight(row[i]));
			}
		}
	}
}

TEST_CASE("csr: random edge lists against a vector<vector> oracle", "[graph]") {
	auto seed = GENERATE(take(20, random(uint64(0), ~uint64(0))));
	std::mt19937_64 rng(seed);
	std::size_t const n = std::size_t(rng() % 50); // n = 0 included
	std::size_t const m = n == 0 ? 0 : std::size_t(rng() % 200);
	std::vector<g::arc<int64>> arcs(m);
	for (auto &a : arcs) a = {uint32(rng() % n), uint32(rng() % n), int64(rng() % 1000) - 500};

	std::vector<std::vector<g::edge<int64>>> directed(n), both(n);
	std::vector<std::vector<g::vertex_id>> heads(n);
	for (auto const &a : arcs) {
		directed[a.from].push_back({a.to, a.weight});
		heads[a.from].push_back(a.to);
		both[a.from].push_back({a.to, a.weight});
		both[a.to].push_back({a.from, a.weight});
	}

	g::csr const weighted(n, arcs);
	same_rows(weighted, directed);
	auto const undirected = g::undirected_csr(n, arcs);
	same_rows(undirected, both);
	g::csr<g::vertex_id> const projected(n, arcs, [](g::arc<int64> const &a) { return a.to; });
	same_rows(projected, heads);

	same_arrays(ex::csr_by_cursor_copy<g::edge<int64>, false>(n, arcs), weighted);
	same_arrays(ex::csr_by_cursor_copy<g::edge<int64>, true>(n, arcs), undirected);
	same_arrays(ex::csr_by_bucket_gather<g::edge<int64>, false>(n, arcs), weighted);
	same_arrays(ex::csr_by_bucket_gather<g::edge<int64>, true>(n, arcs), undirected);
}

TEST_CASE("csr: empty graphs", "[graph]") {
	std::vector<g::arc<>> const none;
	g::csr const zero(0, none);
	REQUIRE(zero.vertex_count() == 0);
	REQUIRE(zero.edge_count() == 0);
	g::csr const isolated(5, none);
	REQUIRE(isolated.vertex_count() == 5);
	REQUIRE(isolated.edge_count() == 0);
	for (uint32 u = 0; u < 5; ++u) {
		REQUIRE(isolated.out_degree(u) == 0);
		REQUIRE(isolated.out_edges(u).empty());
	}
}

TEST_CASE("csr::adopt: takes ownership of prebuilt arrays", "[graph]") {
	std::mt19937 rng(5);
	for (int iter = 0; iter < 200; ++iter) {
		std::size_t const n = rng() % 20, m = n == 0 ? 0 : rng() % 60;
		std::vector<g::arc<int>> arcs;
		for (std::size_t i = 0; i < m; ++i) arcs.push_back({uint32(rng() % n), uint32(rng() % n), int(rng() % 100)});
		g::csr<g::edge<int>> const built(n, arcs);
		std::vector<uint32> offsets(n + 1, 0);
		for (auto const &a : arcs) ++offsets[a.from + 1];
		for (std::size_t u = 0; u < n; ++u) offsets[u + 1] += offsets[u];
		std::vector<g::edge<int>> edges(m);
		auto cursor = offsets;
		for (auto const &a : arcs) edges[cursor[a.from]++] = {a.to, a.weight};
		auto const adopted = g::csr<g::edge<int>>::adopt(std::move(offsets), std::move(edges));
		REQUIRE(adopted.vertex_count() == n);
		REQUIRE(adopted.edge_count() == m);
		for (uint32 u = 0; u < n; ++u) {
			auto const a = adopted.out_edges(u), b = built.out_edges(u);
			REQUIRE(a.size() == b.size());
			for (std::size_t i = 0; i < a.size(); ++i) REQUIRE((a[i].to == b[i].to && a[i].weight == b[i].weight));
		}
	}
	REQUIRE(g::csr<uint32>::adopt({0}, {}).vertex_count() == 0);
}

TEST_CASE("csr::adopt: broken invariants trip the asserts", "[graph]") {
	using csr_t = g::csr<uint32>;
	CHECK(atl_test::aborts([] { (void)csr_t::adopt({}, {}); }));
	CHECK(atl_test::aborts([] { (void)csr_t::adopt({1, 1}, {0}); }));		   // does not start at 0
	CHECK(atl_test::aborts([] { (void)csr_t::adopt({0, 1}, {0, 0}); }));	   // does not end at edges.size()
	CHECK(atl_test::aborts([] { (void)csr_t::adopt({0, 2, 1, 2}, {0, 1}); })); // decreasing
	CHECK(atl_test::aborts([] { (void)csr_t::adopt({0, 1}, {1}); }));		   // target out of range
}

TEST_CASE("csr: narrow stored targets are checked", "[graph]") {
	std::vector<g::arc<>> const arcs{{0, 40000}};
	REQUIRE(atl_test::aborts([&] { g::csr<short> const rows(40001, arcs); (void)rows; }));
}

namespace csr_audit {
	struct throwing_edge {
		unsigned to = 0;
		throwing_edge() = default;

		throwing_edge(throwing_edge const &) { throw 1; }

		throwing_edge &operator=(throwing_edge const &) { throw 1; }
	};

	struct conversion_base {
		virtual operator unsigned() const { return 0; }

		virtual ~conversion_base() = default;
	};

	struct conversion_derived : conversion_base {
		operator unsigned() const override { return 1; }
	};

	struct differing_list {
		g::arc<> plain{0, 1};
		g::arc<int> weighted{0, 1, 42};

		auto begin() { return &plain; }

		auto end() { return &plain + 1; }

		auto begin() const { return &weighted; }

		auto end() const { return &weighted + 1; }
	};
}

TEST_CASE("csr: preserve named endpoints and projection conversions", "[graph]") {
	g::arc<> arcs[]{{0, 1}};
	g::csr<g::arc<>> graph(2, arcs);
	REQUIRE(graph.out_edges(0)[0].from == 0);
	REQUIRE(graph.out_edges(0)[0].to == 1);
	auto both = g::csr<g::arc<>>::undirected(2, arcs);
	REQUIRE(both.out_edges(1)[0].from == 1);
	REQUIRE(both.out_edges(1)[0].to == 0);

	struct tagged_edge {
		int tag = 19;
		unsigned to = 0;
	};

	g::csr<tagged_edge> tagged(2, arcs, [](auto const &a) { return tagged_edge{19, a.to}; });
	REQUIRE(tagged.out_edges(0)[0].to == 1);
	REQUIRE(tagged.out_edges(0)[0].tag == 19);
	g::arc<int> weighted_arcs[]{{0, 1, 7}};
	auto weighted = g::csr<g::arc<int>>::undirected(2, weighted_arcs);
	REQUIRE(weighted.out_edges(1)[0].from == 1);
	REQUIRE(weighted.out_edges(1)[0].to == 0);
	REQUIRE(weighted.out_edges(1)[0].weight == 7);

	struct weight_first {
		int weight = 0;
		unsigned to = 0;
	};

	g::csr<weight_first> reordered(2, weighted_arcs, [](auto const &a) { return weight_first{a.weight, a.to}; });
	REQUIRE(reordered.out_edges(0)[0].to == 1);
	REQUIRE(reordered.out_edges(0)[0].weight == 7);
	csr_audit::conversion_derived derived;
	g::csr<unsigned> projected(2, arcs, [&](auto const &) -> csr_audit::conversion_base const & { return derived; });
	REQUIRE(projected.out_edges(0)[0] == 1);
}

TEST_CASE("csr: deduction follows the const edge list", "[graph]") {
	csr_audit::differing_list list;
	g::csr graph(2, list);
	STATIC_REQUIRE(g::weighted_adjacency_graph<decltype(graph)>);
	REQUIRE(graph.out_edges(0)[0].weight == 42);
}

TEST_CASE("csr: failed copy assignment preserves row consistency", "[graph]") {
	using graph_type = g::csr<csr_audit::throwing_edge>;
	auto destination = graph_type::adopt({0, 0}, {});
	auto source = graph_type::adopt({0, 1}, std::vector<csr_audit::throwing_edge>(1));
	REQUIRE_THROWS_AS(destination = source, int);
	REQUIRE(destination.vertex_count() == 1);
	REQUIRE(destination.out_degree(0) == destination.edge_count());
}

TEST_CASE("csr: moved sources and reversed empty graphs stay empty", "[graph]") {
	g::arc<> arcs[]{{0, 1}};
	g::csr<unsigned> source(2, arcs);
	auto destination = std::move(source);
	REQUIRE(source.vertex_count() == 0);
	REQUIRE(source.edge_count() == 0);
	REQUIRE(g::reversed_csr(source).vertex_count() == 0);
	source = std::move(destination);
	REQUIRE(destination.vertex_count() == 0);
	REQUIRE(destination.edge_count() == 0);
	REQUIRE(source.out_edges(0)[0] == 1);
}

namespace csr_audit {
	struct adapted_arc {
		unsigned origin = 0, destination = 0;
	};
}

template<>
struct atl::graph::graph_traits<csr_audit::adapted_arc> {
	static unsigned source(csr_audit::adapted_arc const &element) { return element.origin; }

	static unsigned target(csr_audit::adapted_arc const &element) { return element.destination; }
};

TEST_CASE("csr: adapted list-edge storage receives both endpoints", "[graph]") {
	g::arc<> arcs[]{{0, 1}};
	g::csr<csr_audit::adapted_arc> graph(2, arcs);
	REQUIRE(g::source(graph.out_edges(0)[0]) == 0);
	REQUIRE(g::target(graph.out_edges(0)[0]) == 1);
	auto both = g::csr<csr_audit::adapted_arc>::undirected(2, arcs);
	REQUIRE(g::source(both.out_edges(1)[0]) == 1);
	REQUIRE(g::target(both.out_edges(1)[0]) == 0);
}

TEST_CASE("csr: endpoint constructors must preserve the target", "[graph]") {
	struct narrow_edge {
		unsigned tag = 0;
		atl::uint16 to = 0;
		narrow_edge() = default;

		explicit narrow_edge(g::vertex_id target) : to(atl::uint16(target)) {}
	};

	g::arc<> arcs[]{{0, 1}};
	g::csr<narrow_edge> graph(2, arcs);
	REQUIRE(g::target(graph.out_edges(0)[0]) == 1);
	REQUIRE(atl_test::aborts([] {
		g::arc<> oversized[]{{0, 65536}};
		(void)g::csr<narrow_edge>(65537, oversized);
	}));
}

namespace csr_narrow_field {
	struct narrow_edge {
		unsigned to : 8;
	};
}

TEST_CASE("csr rejects a target that a narrow named field would truncate", "[graph][csr]") {
	std::vector<g::arc<>> const fits{{0, 255}};
	g::csr<csr_narrow_field::narrow_edge> const g(256, fits);
	REQUIRE(g::target(g.out_edges(0)[0]) == 255);
#ifdef ATL_ASSERT
	std::vector<g::arc<>> const truncated{{0, 256}};
	REQUIRE(atl_test::aborts([&] { (void)g::csr<csr_narrow_field::narrow_edge>(257, truncated); }));
#endif
}

namespace csr_refix {
	struct stored_weight {
		g::vertex_id to;
		int payload{};
		int weight{};
	};

	struct stored_source {
		g::vertex_id payload;
		g::vertex_id to;
		g::vertex_id from{};
	};

	struct move_only_edge {
		g::vertex_id to;
		std::unique_ptr<int> extra{};
	};

	struct mutable_endpoints {
		g::vertex_id from{}, to{};
		mutable_endpoints() = default;

		mutable_endpoints(g::vertex_id &u, g::vertex_id &v) : from(u), to(v) {}
	};

	struct mutable_weighted_endpoints {
		g::vertex_id from{}, to{};
		int weight{};
		mutable_weighted_endpoints() = default;

		mutable_weighted_endpoints(g::vertex_id &u, g::vertex_id &v, int w) : from(u), to(v), weight(w) {}
	};

	struct counted_arc {};

	inline unsigned endpoint_calls = 0;
}

template<>
struct atl::graph::graph_traits<csr_refix::stored_weight> {
	static int weight(csr_refix::stored_weight const &e) { return e.payload; }
};

template<>
struct atl::graph::graph_traits<csr_refix::stored_source> {
	static g::vertex_id source(csr_refix::stored_source const &e) { return e.payload; }
};

template<>
struct atl::graph::graph_traits<csr_refix::counted_arc> {
	static g::vertex_id source(csr_refix::counted_arc const &) {
		++csr_refix::endpoint_calls;
		return 0;
	}

	static g::vertex_id target(csr_refix::counted_arc const &) {
		++csr_refix::endpoint_calls;
		return 1;
	}
};

TEST_CASE("csr: list initialization preserves authoritative traits and movable edges", "[graph]") {
	g::arc<int> weighted[]{{0, 1, 7}};
	g::csr<csr_refix::stored_weight> weighted_graph(2, weighted);
	REQUIRE(g::weight(weighted_graph.out_edges(0)[0]) == 7);
	g::arc<> plain[]{{0, 1}};
	auto sources = g::csr<csr_refix::stored_source>::undirected(2, plain);
	REQUIRE(g::source(sources.out_edges(0)[0]) == 0);
	REQUIRE(g::source(sources.out_edges(1)[0]) == 1);
	REQUIRE(g::target(sources.out_edges(1)[0]) == 0);
	g::csr<csr_refix::move_only_edge> moved(2, plain);
	REQUIRE(moved.out_edges(0)[0].to == 1);
	REQUIRE_FALSE(moved.out_edges(0)[0].extra);
	STATIC_REQUIRE_FALSE(g::detail::adjacent_buildable<g::edge<unsigned short>, g::arc<int>>);
	STATIC_REQUIRE_FALSE(g::detail::adjacent_buildable<g::arc<unsigned short>, g::arc<int>>);
	STATIC_REQUIRE_FALSE(g::detail::adjacent_buildable<csr_refix::mutable_endpoints, g::arc<>>);
	STATIC_REQUIRE_FALSE(g::detail::adjacent_buildable<csr_refix::mutable_weighted_endpoints, g::arc<int>>);
}

TEST_CASE("csr: adjacency-only storage does not extract an unused source", "[graph]") {
	std::vector<csr_refix::counted_arc> arcs(16);
	csr_refix::endpoint_calls = 0;
	g::csr<g::vertex_id> integral(2, arcs);
	auto const directed_calls = csr_refix::endpoint_calls;
	csr_refix::endpoint_calls = 0;
	g::csr<g::edge<>> adjacent(2, arcs);
	REQUIRE(csr_refix::endpoint_calls == directed_calls);
	csr_refix::endpoint_calls = 0;
	auto integral_both = g::csr<g::vertex_id>::undirected(2, arcs);
	auto const undirected_calls = csr_refix::endpoint_calls;
	csr_refix::endpoint_calls = 0;
	auto adjacent_both = g::csr<g::edge<>>::undirected(2, arcs);
	REQUIRE(csr_refix::endpoint_calls == undirected_calls);
	REQUIRE(adjacent_both.edge_count() == integral_both.edge_count());
}

namespace csr_refix2 {
	inline g::vertex_id fallback = 0;

	struct borrowing_edge {
		std::reference_wrapper<g::vertex_id> to{fallback};
	};

	struct borrowing_arc {
		std::reference_wrapper<g::vertex_id> from{fallback}, to{fallback};
	};

	struct tagged_edge {
		g::vertex_id to;
		int tag = 19;
		int weight = 0;
	};

	struct tagged_arc {
		g::vertex_id from, to;
		int tag = 19;
		int weight = 0;
	};

	struct bit_edge {
		g::vertex_id to : 2;
		unsigned weight : 2;
	};

	struct bit_arc {
		g::vertex_id from : 2;
		g::vertex_id to : 2;
		unsigned weight : 2;
	};

	struct opaque_weight {
		int value = 0;
	};

	struct opaque_edge {
		g::vertex_id destination = 0;
		opaque_weight weight;
	};

	struct counted_arc {
		g::vertex_id from, to;
		int payload;
	};

	inline unsigned source_reads = 0, target_reads = 0, weight_reads = 0;
}

template<>
struct atl::graph::graph_traits<char16_t> {
	static unsigned target(char16_t value) { return unsigned(value) >> 1; }

	static unsigned weight(char16_t value) { return unsigned(value) & 1U; }
};

template<>
struct atl::graph::graph_traits<csr_refix2::opaque_edge> {
	static g::vertex_id target(csr_refix2::opaque_edge const &e) { return e.destination; }
};

template<>
struct atl::graph::graph_traits<csr_refix2::counted_arc> {
	static g::vertex_id source(csr_refix2::counted_arc const &a) {
		++csr_refix2::source_reads;
		return a.from;
	}

	static g::vertex_id target(csr_refix2::counted_arc const &a) {
		++csr_refix2::target_reads;
		return a.to;
	}

	static int weight(csr_refix2::counted_arc const &a) {
		++csr_refix2::weight_reads;
		return a.payload;
	}
};

static_assert(!std::constructible_from<g::csr<csr_refix2::borrowing_edge>, std::size_t, std::vector<g::arc<>> const &>);
static_assert(!std::constructible_from<g::csr<csr_refix2::borrowing_arc>, std::size_t, std::vector<g::arc<>> const &>);
static_assert(!std::constructible_from<g::csr<char16_t>, std::size_t, std::vector<g::arc<unsigned>> const &>);
static_assert(!std::is_copy_constructible_v<g::csr<csr_refix::move_only_edge>>);
static_assert(!std::is_copy_assignable_v<g::csr<csr_refix::move_only_edge>>);
static_assert(std::movable<g::csr<csr_refix::move_only_edge>>);
static_assert(std::constructible_from<g::csr<unsigned short>, std::size_t, std::vector<g::arc<>> const &>);

TEST_CASE("csr: named adjacency and list fields preserve intervening defaults", "[graph]") {
	g::arc<int> arcs[]{{0, 1, 7}};
	g::csr<csr_refix2::tagged_edge> graph(2, arcs);
	REQUIRE(graph.out_edges(0)[0].tag == 19);
	REQUIRE(graph.out_edges(0)[0].weight == 7);
	auto both = g::csr<csr_refix2::tagged_arc>::undirected(2, arcs);
	REQUIRE(both.out_edges(1)[0].from == 1);
	REQUIRE(both.out_edges(1)[0].to == 0);
	REQUIRE(both.out_edges(1)[0].tag == 19);
	REQUIRE(both.out_edges(1)[0].weight == 7);
}

TEST_CASE("csr: compact integral and member bit-field capacities are asserted", "[graph]") {
	g::arc<> compact[]{{0, 65535}};
	g::csr<unsigned short> graph(65536, compact);
	REQUIRE(graph.out_edges(0)[0] == 65535);
	g::arc<> overflowing[]{{0, 65536}};
	REQUIRE(atl_test::aborts([&] { (void)g::csr<unsigned short>(65537, overflowing); }));
	g::arc<unsigned> weights[]{{0, 1, 5}}, targets[]{{0, 5, 1}}, sources[]{{5, 0, 1}};
	REQUIRE(atl_test::aborts([&] { (void)g::csr<csr_refix2::bit_edge>(2, weights); }));
	REQUIRE(atl_test::aborts([&] { (void)g::csr<csr_refix2::bit_edge>(6, targets); }));
	REQUIRE(atl_test::aborts([&] { (void)g::csr<csr_refix2::bit_arc>(2, weights); }));
	REQUIRE(atl_test::aborts([&] { (void)g::csr<csr_refix2::bit_arc>(6, targets); }));
	REQUIRE(atl_test::aborts([&] { (void)g::csr<csr_refix2::bit_arc>(6, sources); }));
}

TEST_CASE("csr: equality is optional and input accessors are read once per conversion", "[graph]") {
	g::arc<csr_refix2::opaque_weight> opaque[]{{0, 1, {7}}};
	STATIC_REQUIRE(std::constructible_from<g::csr<csr_refix2::opaque_edge>, std::size_t, decltype(opaque) const &>);
	g::csr<csr_refix2::opaque_edge> graph(2, opaque);
	REQUIRE(graph.out_edges(0)[0].weight.value == 7);
	csr_refix2::counted_arc const input{0, 1, 7};
	csr_refix2::source_reads = csr_refix2::target_reads = csr_refix2::weight_reads = 0;
	auto const stored = g::detail::adjacent_from<g::arc<int>>(input);
	REQUIRE(stored.from == 0);
	REQUIRE(stored.to == 1);
	REQUIRE(stored.weight == 7);
	REQUIRE(csr_refix2::source_reads == 1);
	REQUIRE(csr_refix2::target_reads == 1);
	REQUIRE(csr_refix2::weight_reads == 1);
	csr_refix2::weight_reads = 0;
	auto const customized = g::detail::adjacent_from<csr_refix::stored_weight>(input);
	REQUIRE(g::weight(customized) == 7);
	REQUIRE(csr_refix2::weight_reads == 1);
}

namespace csr_refix3 {
	struct input {
		g::vertex_id from, to;
		unsigned payload;
	};

	struct output {
		g::vertex_id to;
		unsigned weight;
	};

	inline unsigned scratch = 0;

	union union_edge {
		g::vertex_id to;
		unsigned other;
	};

	struct explicit_copy_edge {
		g::vertex_id to{};
		explicit_copy_edge() = default;

		explicit explicit_copy_edge(g::vertex_id v) : to(v) {}

		explicit explicit_copy_edge(explicit_copy_edge const &) = default;
		explicit_copy_edge(explicit_copy_edge &&) = default;
		explicit_copy_edge &operator=(explicit_copy_edge &&) = default;
	};

	struct signed_to_unsigned_edge {
		g::vertex_id to{};
		unsigned weight{};
		signed_to_unsigned_edge() = default;

		signed_to_unsigned_edge(g::vertex_id v, int w) : to(v), weight(unsigned(w)) {}
	};

	template<typename T>
	concept admitted = requires { typename g::csr<T>; };
}

template<>
struct atl::graph::graph_traits<csr_refix3::input> {
	static unsigned const &weight(csr_refix3::input const &a) {
		csr_refix3::scratch = a.payload;
		return csr_refix3::scratch;
	}
};

template<>
struct atl::graph::graph_traits<csr_refix3::output> {
	static unsigned const &target(csr_refix3::output const &e) {
		csr_refix3::scratch = e.to;
		return csr_refix3::scratch;
	}
};

TEST_CASE("csr: scalar weight validation snapshots accessor scratch storage", "[graph]") {
	csr_refix3::input arcs[]{{0, 0, 7}};
	g::csr<csr_refix3::output> graph(1, arcs);
	REQUIRE(graph.out_edges(0)[0].weight == 7);
	auto both = g::csr<csr_refix3::output>::undirected(1, arcs);
	REQUIRE(both.out_edges(0).size() == 2);
	for (auto const &e : both.out_edges(0)) REQUIRE(e.weight == 7);
}

TEST_CASE("csr: union storage builds and boolean storage is rejected", "[graph]") {
	STATIC_REQUIRE_FALSE(g::adjacency_edge<bool>);
	STATIC_REQUIRE_FALSE(csr_refix3::admitted<bool>);
	g::arc<> arcs[]{{0, 1}};
	STATIC_REQUIRE(std::constructible_from<g::csr<csr_refix3::union_edge>, std::size_t, decltype(arcs) const &>);
	g::csr<csr_refix3::union_edge> graph(2, arcs);
	REQUIRE(graph.out_edges(0)[0].to == 1);
	auto both = g::csr<csr_refix3::union_edge>::undirected(2, arcs);
	REQUIRE(both.out_edges(1)[0].to == 0);
}

TEST_CASE("csr: non-scalar weights do not instantiate container equality", "[graph]") {
	using weight = std::vector<csr_refix2::opaque_weight>;
	g::arc<weight> arcs[]{{0, 0, weight{{7}}}};
	g::csr<g::edge<weight>> graph(1, arcs);
	REQUIRE(graph.out_edges(0)[0].weight[0].value == 7);
}

TEST_CASE("csr: explicit copy constructors support independent graph copies", "[graph]") {
	using edge = csr_refix3::explicit_copy_edge;
	STATIC_REQUIRE(std::is_copy_constructible_v<edge>);
	STATIC_REQUIRE_FALSE(std::copy_constructible<edge>);
	STATIC_REQUIRE(std::is_copy_constructible_v<g::csr<edge>>);
	STATIC_REQUIRE(std::is_copy_assignable_v<g::csr<edge>>);
	g::arc<> arcs[]{{0, 1}};
	g::csr<edge> source(2, arcs);
	auto copied = source;
	g::csr<edge> assigned(0, std::vector<g::arc<>>{});
	assigned = source;
	source = g::csr<edge>(0, std::vector<g::arc<>>{});
	REQUIRE(copied.vertex_count() == 2);
	REQUIRE(copied.out_edges(0)[0].to == 1);
	REQUIRE(assigned.vertex_count() == 2);
	REQUIRE(assigned.out_edges(0)[0].to == 1);
	REQUIRE(copied.out_edges(0).data() != assigned.out_edges(0).data());
}

TEST_CASE("csr: scalar diagnostics compare integral signs without conversions", "[graph]") {
	g::arc<int> positive[]{{0, 0, 7}}, negative[]{{0, 0, -1}};
	g::csr<csr_refix3::signed_to_unsigned_edge> graph(1, positive);
	REQUIRE(graph.out_edges(0)[0].weight == 7);
	REQUIRE(atl_test::aborts([&] { (void)g::csr<csr_refix3::signed_to_unsigned_edge>(1, negative); }));
}

TEST_CASE("csr: NaN weights are preserved in assert builds", "[graph]") {
	g::arc<double> arcs[]{{0, 0, std::numeric_limits<double>::quiet_NaN()}};
	g::csr<g::edge<double>> graph(1, arcs);
	double const w = graph.out_edges(0)[0].weight;
	REQUIRE(w != w);
}

TEST_CASE("csr: character enum pointer and boolean scalar weights remain usable", "[graph]") {
	enum class label { value = 7 };
	auto exercise = []<typename Weight>(Weight value) {
		g::arc<Weight> arcs[]{{0, 0, value}};
		g::csr<g::edge<Weight>> graph(1, arcs);
		REQUIRE(graph.out_edges(0)[0].weight == value);
	};
	exercise('a');
	exercise(char16_t(7));
	exercise(label::value);
	int value = 7;
	exercise(&value);
	exercise(true);
}

TEST_CASE("csr: storage must be an unqualified object type", "[graph]") {
	STATIC_REQUIRE_FALSE(csr_refix3::admitted<int const>);
	STATIC_REQUIRE_FALSE(csr_refix3::admitted<int volatile>);
	STATIC_REQUIRE_FALSE(csr_refix3::admitted<int &>);
	STATIC_REQUIRE_FALSE(csr_refix3::admitted<int &&>);
	STATIC_REQUIRE(csr_refix3::admitted<int>);
	STATIC_REQUIRE(csr_refix3::admitted<unsigned short>);
}

namespace csr_refix4 {
	enum class weight_type : int { seven = 7 };

	struct stored_edge {
		static inline int reads = 0;
		static inline int moves = 0;

		g::vertex_id to{};
		weight_type w{};

		stored_edge() = default;

		stored_edge(g::vertex_id v, int x) : to(v), w(weight_type(x)) {}

		stored_edge(stored_edge &&e) noexcept : to(e.to), w(e.w) {
			++moves;
		}

		stored_edge &operator=(stored_edge &&) = default;
	};

}

template<>
struct atl::graph::graph_traits<csr_refix4::stored_edge> {
	static csr_refix4::weight_type weight(csr_refix4::stored_edge const &e) {
		++csr_refix4::stored_edge::reads;
		return e.w;
	}
};

TEST_CASE("csr: incomparable scalar weights skip stored access and add at most one move", "[graph]") {
	using edge = csr_refix4::stored_edge;
	for (int n : {1, 8, 64}) {
		std::vector<g::arc<int>> arcs(std::size_t(n), {0, 0, 7});
		edge::reads = edge::moves = 0;
		g::csr<edge> graph(1, arcs);
		REQUIRE(graph.edge_count() == std::size_t(n));
		REQUIRE(edge::reads == 0);
		REQUIRE(edge::moves <= n);
		REQUIRE(arcs[0].weight == 7);
		REQUIRE(graph.out_edges(0)[0].w == csr_refix4::weight_type::seven);
	}
}
