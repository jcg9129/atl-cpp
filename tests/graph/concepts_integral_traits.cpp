#include <atl/graph/csr.hpp>
#include <atl/graph/topological_order.hpp>
#include <catch2/catch.hpp>

namespace g = atl::graph;

template<>
struct atl::graph::graph_traits<unsigned short> {
	static unsigned target(unsigned short e) { return unsigned(e) ^ 1U; }

	static unsigned source(unsigned short e) { return unsigned(e); }

	static int weight(unsigned short) { return 1; }
};

template<>
struct atl::graph::graph_traits<unsigned long long> : atl::graph::graph_traits<void> {
	static unsigned target(unsigned long long) { return 0; }
};

template<>
struct atl::graph::graph_traits<unsigned long const> {};

template<>
struct atl::graph::graph_traits<char32_t> {
	static unsigned target(char32_t e) { return unsigned(e); }
};

template<typename T>
concept has_target = requires(T const &e) { g::target(e); };
template<typename T>
concept has_source = requires(T const &e) { g::source(e); };
template<typename T>
concept has_weight = requires(T const &e) { g::weight(e); };

TEST_CASE("graph accessors: plain integral vertices reject traits specializations", "[graph]") {
	STATIC_REQUIRE_FALSE(has_target<unsigned short>);
	STATIC_REQUIRE_FALSE(has_source<unsigned short>);
	STATIC_REQUIRE_FALSE(has_weight<unsigned short>);
	STATIC_REQUIRE_FALSE(g::adjacency_edge<unsigned short>);
	STATIC_REQUIRE_FALSE(g::adjacency_edge<unsigned short const &>);
	STATIC_REQUIRE_FALSE(g::adjacency_edge<unsigned long long>);
	STATIC_REQUIRE_FALSE(g::adjacency_edge<unsigned long const>);
	STATIC_REQUIRE(g::adjacency_edge<char32_t>);
	REQUIRE(g::target(char32_t(7)) == 7);
}

template<>
struct atl::graph::graph_traits<bool> {
	static unsigned target(bool e) { return unsigned(e); }
};

TEST_CASE("csr: customized boolean adjacency cannot back contiguous storage", "[graph]") {
	STATIC_REQUIRE(g::adjacency_edge<bool>);
	STATIC_REQUIRE_FALSE(g::detail::csr_edge<bool>);
}

namespace {
	struct rvalue_vertex {
		operator g::vertex_id() && { return 1; } // NOLINT(google-explicit-constructor): test requires implicit conversion
	};

	struct lvalue_vertex {
		operator g::vertex_id() & { return 1; } // NOLINT(google-explicit-constructor): test requires implicit conversion
	};

	static_assert(!g::vertex_range<rvalue_vertex[1]>);
	static_assert(g::vertex_range<lvalue_vertex[1]>);
}
