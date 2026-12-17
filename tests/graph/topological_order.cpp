#include <atl/graph/csr.hpp>
#include <atl/graph/topological_order.hpp>
#include <algorithm>
#include <array>
#include <catch2/catch.hpp>
#include <functional>
#include <limits>
#include <list>
#include <numeric>
#include <random>
#include <ranges>
#include <set>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>
#include "../expect_abort.hpp"

namespace g = atl::graph;

namespace {
	using rows = std::vector<std::vector<g::vertex_id>>;

	bool valid(rows const &net, std::vector<g::vertex_id> const &order) {
		if (order.size() != net.size()) return false;
		std::vector<std::size_t> pos(net.size(), net.size());
		for (std::size_t i = 0; i < order.size(); ++i) {
			if (order[i] >= net.size() || pos[order[i]] != net.size()) return false;
			pos[order[i]] = i;
		}
		for (g::vertex_id u = 0; u < net.size(); ++u)
			for (auto v : net[u])
				if (pos[u] >= pos[v]) return false;
		return true;
	}

	void check(rows const &net, g::topological_order_result const &r, bool is_dag) {
		REQUIRE(bool(r) == is_dag);
		if (is_dag) {
			REQUIRE(r.cycle.empty());
			REQUIRE(valid(net, r.order));
		} else {
			REQUIRE(r.order.empty());
			REQUIRE(!r.cycle.empty());
			REQUIRE(std::set(r.cycle.begin(), r.cycle.end()).size() == r.cycle.size());
			for (std::size_t i = 0; i < r.cycle.size(); ++i) {
				auto u = r.cycle[i], v = r.cycle[(i + 1) % r.cycle.size()];
				REQUIRE(u < net.size());
				REQUIRE(std::ranges::find(net[u], v) != net[u].end());
			}
		}
	}

	template<typename Compare>
	std::vector<g::vertex_id> reference(rows const &net, Compare cmp) {
		std::vector<std::size_t> degree(net.size());
		for (auto const &row : net)
			for (auto v : row) ++degree[v];
		std::vector<bool> used(net.size());
		std::vector<g::vertex_id> order;
		for (std::size_t i = 0; i < net.size(); ++i) {
			g::vertex_id best = g::none;
			for (g::vertex_id v = 0; v < net.size(); ++v)
				if (!used[v] && degree[v] == 0 && (best == g::none || cmp(v, best))) best = v;
			if (best == g::none) return {};
			used[best] = true;
			order.push_back(best);
			for (auto v : net[best]) --degree[v];
		}
		return order;
	}
}

TEST_CASE("topological_order: random graphs and DAGs against enumeration and scan reference", "[graph]") {
	std::mt19937 rng(752);
	for (unsigned trial = 0; trial < 240; ++trial) {
		rows net(rng() % 8);
		for (g::vertex_id u = 0; u < net.size(); ++u)
			for (g::vertex_id v = 0; v < net.size(); ++v)
				if ((trial % 2 == 0 || u < v) && rng() % 5 == 0) {
					net[u].push_back(v);
					if (rng() % 3 == 0) net[u].push_back(v);
				}
		std::vector<g::vertex_id> permutation(net.size());
		std::iota(permutation.begin(), permutation.end(), 0U);
		bool is_dag = false;
		do {
			if (valid(net, permutation)) {
				is_dag = true;
				break;
			}
		} while (std::ranges::next_permutation(permutation).found);
		check(net, g::topological_order(net), is_dag);
		auto test_cmp = [&](auto cmp) {
			auto const result = g::lexicographic_topological_order(net, cmp);
			check(net, result, is_dag);
			if (is_dag) REQUIRE(result.order == reference(net, cmp));
		};
		test_cmp(std::less<>{});
		test_cmp(std::greater<>{});
		test_cmp([](auto a, auto b) { return std::pair(a % 3, a) < std::pair(b % 3, b); });
		auto tied = [](auto a, auto b) { return a % 3 < b % 3; };
		auto const tied_result = g::lexicographic_topological_order(net, tied);
		check(net, tied_result, is_dag);
		if (is_dag) {
			// Recompute the ready set at each step: ties may change which
			// vertices become ready next, so compare locally, not to one order.
			std::vector<std::size_t> deg(net.size());
			for (auto const &row : net)
				for (auto v : row) ++deg[v];
			std::vector<bool> used(net.size());
			for (auto v : tied_result.order) {
				for (g::vertex_id w = 0; w < net.size(); ++w)
					if (!used[w] && deg[w] == 0) REQUIRE(!tied(w, v));
				used[v] = true;
				for (auto w : net[v]) --deg[w];
			}
		}
	}
}

TEST_CASE("topological_order: boundary shapes and million-vertex path", "[graph]") {
	check({}, g::topological_order(rows{}), true);
	g::csr<g::vertex_id> const empty_csr(0, std::vector<g::arc<>>{});
	REQUIRE(bool(g::topological_order(empty_csr)));
	REQUIRE(g::lexicographic_topological_order(empty_csr, std::less<>{}).order.empty());
	check({{}}, g::topological_order(rows{{}}), true);
	check({{0}}, g::topological_order(rows{{0}}), false);
	check({{1, 1}, {}}, g::topological_order(rows{{1, 1}, {}}), true);
	check({{1}, {2}, {1, 3}, {}}, g::topological_order(rows{{1}, {2}, {1, 3}, {}}), false);
	std::vector<g::arc<>> arcs;
	for (g::vertex_id v = 0; v + 1 < 1'000'000; ++v) arcs.push_back({v, v + 1});
	g::csr const path(1'000'000, arcs);
	auto const r = g::topological_order(path);
	REQUIRE(bool(r));
	REQUIRE(r.order.size() == 1'000'000);
	REQUIRE(std::ranges::is_sorted(r.order));
	arcs.push_back({999'999, 0});
	auto const cycle = g::topological_order(g::csr(1'000'000, arcs));
	REQUIRE(!cycle);
	REQUIRE(cycle.cycle.size() == 1'000'000);
	for (std::size_t i = 0; i < cycle.cycle.size(); ++i)
		REQUIRE((cycle.cycle[i] + 1) % 1'000'000 == cycle.cycle[(i + 1) % cycle.cycle.size()]);
}

TEST_CASE("topological_order: forward rows, generated rows and positions recipe", "[graph]") {
	std::vector<std::list<int>> const lists{{}, {}, {0}};
	REQUIRE(g::lexicographic_topological_order(lists, std::less<>{}).order == std::vector<g::vertex_id>{1, 2, 0});
	g::implicit_graph generated(3, [](g::vertex_id u) { return u == 2 ? std::vector<int>{0} : std::vector<int>{}; });
	REQUIRE(g::lexicographic_topological_order(generated, std::less<>{}).order == std::vector<g::vertex_id>{1, 2, 0});
	auto r = g::lexicographic_topological_order(g::reversed_csr(generated), std::greater<>{});
	std::ranges::reverse(r.order);
	REQUIRE(r.order == std::vector<g::vertex_id>{2, 0, 1});
	REQUIRE(atl_test::aborts([] { (void)g::topological_order(rows{{1}}); }));
}

TEST_CASE("topological_order: full ready buffer and heap/output boundary", "[graph]") {
	constexpr g::vertex_id n = 4096;
	rows net(n);
	std::vector<g::vertex_id> ascending(n);
	std::iota(ascending.begin(), ascending.end(), g::vertex_id{0});
	REQUIRE(g::topological_order(net).order == ascending);
	REQUIRE(g::topological_order(g::csr<g::vertex_id>(n, std::vector<g::arc<>>{})).order == ascending);
	REQUIRE(g::lexicographic_topological_order(net, std::less<>{}).order == ascending);
	REQUIRE(g::lexicographic_topological_order(net).order == ascending);
	auto descending = ascending;
	std::ranges::reverse(descending);
	REQUIRE(g::lexicographic_topological_order(net, std::greater<>{}).order == descending);

	// Removing the only source makes every other vertex ready at once.
	net[n - 1].assign(descending.begin() + 1, descending.end());
	REQUIRE(g::topological_order(net).order == descending);
	auto expected = ascending;
	expected.pop_back();
	expected.insert(expected.begin(), n - 1);
	REQUIRE(g::lexicographic_topological_order(net, std::less<>{}).order == expected);
	REQUIRE(g::lexicographic_topological_order(net, std::greater<>{}).order == descending);

	// An enqueue after a pop can refill the ready region right up to the output.
	net.assign(n, {});
	net[0].push_back(n - 1);
	REQUIRE(g::lexicographic_topological_order(net, std::less<>{}).order == ascending);
}

TEST_CASE("topological_order: degree width boundary and wide residual kernel", "[graph]") {
	struct counted_graph {
		atl::uint64 count; ///< Arc count, independent of allocation size for the selector test.

		constexpr std::size_t vertex_count() const { return 3; }

		constexpr atl::uint64 edge_count() const { return count; }

		constexpr auto out_edges(g::vertex_id u) const {
			return std::views::repeat(g::vertex_id{2}, u == 0 ? count / 2 : u == 1 ? count - count / 2
																				   : atl::uint64{0});
		}
	};

	auto constexpr limit = (std::numeric_limits<atl::uint32>::max)();
	STATIC_REQUIRE(g::detail::topological_order_small_degrees(counted_graph{limit}));
	STATIC_REQUIRE(!g::detail::topological_order_small_degrees(counted_graph{atl::uint64(limit) + 1}));
	// Counting sized rows without edge_count must not narrow or wrap the sum.
	auto const huge = std::vector{std::views::repeat(g::vertex_id{1}, atl::uint64(limit)),
								  std::views::repeat(g::vertex_id{0}, atl::uint64{1})};
	REQUIRE(!g::detail::topological_order_small_degrees(huge));
	for (rows const &net : {rows{{1, 1}, {2}, {}}, rows{{1, 1}, {2}, {1, 3}, {}}}) {
		auto const narrow = g::topological_order(net);
		g::topological_order_result wide;
		std::vector<atl::uint64> degree(net.size());
		g::detail::topological_order_run<false>(net, std::less<>{}, degree, wide);
		REQUIRE(wide.order == narrow.order);
		REQUIRE(wide.cycle == narrow.cycle);
		check(net, wide, bool(narrow));
		g::topological_order_result wide_heap;
		std::ranges::fill(degree, 0);
		g::detail::topological_order_run<true>(net, std::greater<>{}, degree, wide_heap);
		REQUIRE(wide_heap.order == g::lexicographic_topological_order(net, std::greater<>{}).order);
		check(net, wide_heap, bool(narrow));
	}
}

TEST_CASE("topological_order: row-major grid keeps exact FIFO order", "[graph]") {
	constexpr g::vertex_id side = 80;
	rows net(side * side);
	for (g::vertex_id y = 0; y < side; ++y)
		for (g::vertex_id x = 0; x < side; ++x) {
			auto u = y * side + x;
			if (x + 1 < side) net[u].push_back(u + 1);
			if (y + 1 < side) net[u].push_back(u + side);
		}
	std::vector<g::vertex_id> expected;
	for (g::vertex_id diagonal = 0; diagonal < 2 * side - 1; ++diagonal)
		for (g::vertex_id y = 0; y < side; ++y)
			if (diagonal >= y && diagonal - y < side) expected.push_back(y * side + diagonal - y);
	REQUIRE(g::topological_order(net).order == expected);
	std::vector<g::arc<>> arcs;
	for (g::vertex_id u = 0; u < net.size(); ++u)
		for (auto v : net[u]) arcs.push_back({u, v});
	REQUIRE(g::topological_order(g::csr(net.size(), arcs)).order == expected);
	arcs.push_back({side * side - 1, side * side - 1});
	auto const cyclic = g::topological_order(g::csr(net.size(), arcs));
	REQUIRE(!cyclic);
	REQUIRE(cyclic.order.empty());
	REQUIRE(cyclic.cycle == std::vector<g::vertex_id>{side * side - 1});
	g::implicit_graph generated(side * side, [&](g::vertex_id u) { return net[u]; });
	REQUIRE(g::topological_order(generated).order == expected);
	std::vector<g::vertex_id> ascending(side * side);
	std::iota(ascending.begin(), ascending.end(), g::vertex_id{0});
	REQUIRE(g::lexicographic_topological_order(net, std::less<>{}).order == ascending);
}

TEST_CASE("topological_order: unrelated edge_count members are not graph requirements", "[graph]") {
	struct custom_graph {
		/** @brief Vertex count for the generic degree-width selector. */
		std::size_t vertex_count() const { return 8192; }

		/** @brief Empty stable adjacency. */
		std::span<g::vertex_id const> out_edges(g::vertex_id) const { return {}; }

		/** @brief An unrelated optional member that this algorithm must not call. */
		std::size_t edge_count() const { throw std::logic_error("not an adjacency arc count"); }
	};

	auto const answer = g::topological_order(custom_graph{});
	REQUIRE(bool(answer));
	REQUIRE(answer.order.size() == 8192);
	REQUIRE(std::ranges::is_sorted(answer.order));
}

namespace topological_audit {
	struct answer {
		virtual operator bool() const { return false; }

		virtual ~answer() = default;
	};

	struct yes : answer {
		operator bool() const override { return true; }
	};

	struct compare {
		bool descending;

		answer const &operator()(g::vertex_id a, g::vertex_id b) const {
			static answer no;
			static yes affirmative;
			return (descending ? a > b : a < b) ? static_cast<answer const &>(affirmative) : no;
		}
	};

	struct rvalue_compare {
		bool operator()(g::vertex_id &&a, g::vertex_id &&b) const { return a < b; }
	};

	struct immovable_compare {
		immovable_compare() = default;
		immovable_compare(immovable_compare const &) = delete;
		immovable_compare(immovable_compare &&) = delete;

		bool operator()(g::vertex_id a, g::vertex_id b) const { return a < b; }
	};

	struct adl_compare {
		bool operator()(g::vertex_id a, g::vertex_id b) const { return a < b; }
	};

	[[maybe_unused]] void lexicographic_topological_order(std::vector<std::vector<g::vertex_id>> const &, adl_compare, g::topological_order_result &) {}
}

TEST_CASE("topological order: comparator conversions and operand categories are preserved", "[graph]") {
	std::vector<std::vector<g::vertex_id>> graph(2);
	REQUIRE(g::lexicographic_topological_order(graph, topological_audit::compare{false}).order[0] == 0);
	REQUIRE(g::lexicographic_topological_order(graph, topological_audit::compare{true}).order[0] == 1);
	REQUIRE(g::lexicographic_topological_order(graph, topological_audit::rvalue_compare{}).order[0] == 0);
	REQUIRE(g::lexicographic_topological_order(graph, topological_audit::immovable_compare{}).order[0] == 0);
	REQUIRE(g::lexicographic_topological_order(graph, topological_audit::adl_compare{}).order.size() == 2);
}

namespace topological_order_adl_audit {
	struct graph {
		std::size_t vertex_count() const { return 1; }

		std::span<unsigned const> out_edges([[maybe_unused]] unsigned u) const { return {}; }
	};

	[[maybe_unused]] void topological_order(graph const &, atl::graph::topological_order_result &) {}

}

TEST_CASE("topological_order: owning calls ignore unrelated ADL overloads", "[graph]") {
	topological_order_adl_audit::graph net;
	REQUIRE(atl::graph::topological_order(net).order.size() == 1);
}

namespace topological_count_audit {
	struct row {
		struct iterator {
			using value_type = unsigned;
			using difference_type = atl::int16;
			using iterator_concept = std::forward_iterator_tag;
			unsigned position = 0;

			unsigned operator*() const { return 0; }

			iterator &operator++() {
				++position;
				return *this;
			}

			iterator operator++(int) {
				auto old = *this;
				++*this;
				return old;
			}

			bool operator==(iterator const &) const = default;
		};

		iterator begin() const { return {0}; }

		iterator end() const { return {65536}; }
	};
}

TEST_CASE("topological order: unsized row counts do not wrap the iterator difference type", "[graph]") {
	topological_count_audit::row edges;
	STATIC_REQUIRE_FALSE(std::ranges::sized_range<decltype(edges)>);
	REQUIRE(g::detail::topological_order_row_size(edges) == 65536);
	std::vector<topological_count_audit::row> graph(1);
	REQUIRE(g::detail::topological_order_small_degrees(graph));
}

namespace topological_refix {
	struct sentinel {
		unsigned const *p;

		friend bool operator==(unsigned const *it, sentinel const &last) { return it == last.p; }
	};

	struct row {
		unsigned const *first;
		unsigned const *last;
		static inline unsigned end_calls = 0;

		auto begin() const { return first; }

		auto end() const {
			++end_calls;
			return sentinel{last};
		}
	};
}

TEST_CASE("topological order: unsized precount obtains the sentinel once", "[graph]") {
	unsigned edges[1024]{};
	for (unsigned count : {0U, 1U, 16U, 1024U}) {
		topological_refix::row row{edges, edges + count};
		topological_refix::row::end_calls = 0;
		REQUIRE(atl::graph::detail::topological_order_row_size(row) == count);
		REQUIRE(topological_refix::row::end_calls == 1);
	}
}
