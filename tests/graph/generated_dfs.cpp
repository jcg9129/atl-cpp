#include <atl/ds/static_vector.hpp>
#include <atl/graph/biconnected_components.hpp>
#include <atl/graph/scc.hpp>
#include <atl/graph/traversal.hpp>
#include <atl/graph/two_edge_connected_components.hpp>
#include <algorithm>
#include <array>
#include <catch2/catch.hpp>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <random>
#include <ranges>
#include <type_traits>
#include <utility>
#include <vector>
#include "copy_failure_test_support.hpp"

namespace g = atl::graph;

template<>
struct atl::graph::graph_traits<std::unique_ptr<int>> {
	static vertex_id target(std::unique_ptr<int> const &value) { return static_cast<vertex_id>(*value); }
};

namespace clone_links {
	/** @brief An edge pointing into its own row: copying the row would alias the original. */
	struct linked_edge {
		atl::uint32 destination;
		atl::uint32 const *link;
	};

	inline atl::uint32 const *observed = nullptr;
}

template<>
struct atl::graph::graph_traits<clone_links::linked_edge> {
	static vertex_id target(clone_links::linked_edge const &e) {
		clone_links::observed = e.link;
		return *e.link;
	}
};

namespace {
	using rows_type = std::vector<std::vector<g::vertex_id>>;
	using record = std::array<atl::uint32, 4>;

	struct pooled_small_row : atl::static_vector<g::vertex_id, 2> {
		~pooled_small_row() {}
	};

	struct pooled_identity {
		~pooled_identity() {}

		g::vertex_id operator()(g::vertex_id target) const { return target; }
	};

	struct counted_neighbors {
		rows_type const *rows;
		std::size_t *calls;
		std::size_t *entries;

		auto operator()(g::vertex_id v) const {
			++*calls;
			*entries += (*rows)[v].size();
			return (*rows)[v];
		}
	};

	template<typename Graph>
	auto preorder(Graph const &graph) {
		std::vector<record> result;
		for (auto node : g::dfs(graph, 0)) result.push_back({node.vertex, node.parent, node.depth, 0});
		return result;
	}

	template<typename Graph>
	auto events(Graph const &graph) {
		std::vector<record> result;
		g::dfs_visit(graph, 0, [&](auto v, auto p, auto k, auto d) { result.push_back({v, p, k, d}); }, [&](auto u, auto k, auto v) { result.push_back({u, k, v, g::none}); }, [&](auto v, auto p) { result.push_back({v, p, g::none, g::none}); });
		return result;
	}

	template<typename Graph>
	auto fold(Graph const &graph) {
		return g::dfs_fold(graph, 0, [](g::visit node) { return std::uint64_t(node.vertex) + 31 * std::uint64_t(node.parent) + 997 * std::uint64_t(node.depth); }, [](auto &acc, auto child, g::visit, g::visit, auto edge) { acc += child + 17 * std::uint64_t(edge); }, [](auto &acc, g::visit node) { acc += 7 * std::uint64_t(node.vertex); });
	}

	template<typename Graph>
	auto bridge_list(Graph const &graph) {
		std::vector<std::array<g::vertex_id, 2>> result;
		for (auto edge : g::bridges(graph)) result.push_back({edge.from, edge.to});
		return result;
	}
}

TEST_CASE("generated DFS rows: star and path generation is linear in every engine", "[graph][generated]") {
	auto const n = GENERATE(std::size_t(33), std::size_t(258), std::size_t(4097));
	auto const path = GENERATE(false, true);
	auto const engine = GENERATE(0, 1, 2, 3, 4, 5, 6);
	CAPTURE(n, path, engine);
	rows_type rows(n);
	for (g::vertex_id v = 1; v < n; ++v) {
		auto const parent = path ? v - 1 : 0;
		rows[parent].push_back(v);
		rows[v].push_back(parent); // Also forces SCC past its terminal-singleton shortcut.
	}
	std::size_t calls = 0, entries = 0;
	g::implicit_graph const graph(n, counted_neighbors{&rows, &calls, &entries});
	switch (engine) {
	case 0:
		REQUIRE(preorder(graph) == preorder(rows));
		break;
	case 1:
		REQUIRE(events(graph) == events(rows));
		break;
	case 2:
		REQUIRE(fold(graph) == fold(rows));
		break;
	case 3:
		REQUIRE(g::scc(graph).component == g::scc(rows).component);
		break;
	case 4: {
		auto const actual = g::biconnected_components(graph);
		auto const expected = g::biconnected_components(rows);
		REQUIRE(actual.block == expected.block);
		REQUIRE(actual.top_vertices == expected.top_vertices);
		break;
	}
	case 5:
		REQUIRE(g::two_edge_connected_components(graph).component == g::two_edge_connected_components(rows).component);
		break;
	case 6:
		REQUIRE(bridge_list(graph) == bridge_list(rows));
		break;
	}
	// SCC may inspect the final row once before starting the DFS; the other engines generate each row once.
	REQUIRE(calls <= n + 1);
	REQUIRE(entries <= 2 * (n - 1) + 2);
}

TEST_CASE("generated DFS rows: random graphs match stored rows", "[graph][generated]") {
	std::mt19937 rng(1729);
	for (unsigned trial = 0; trial < 50; ++trial) {
		auto const n = std::size_t(1 + rng() % 60);
		rows_type rows(n);
		for (std::size_t k = 0; k < 4 * n; ++k) rows[rng() % n].push_back(static_cast<g::vertex_id>(rng() % n));
		std::size_t calls = 0, entries = 0;
		g::implicit_graph const graph(n, counted_neighbors{&rows, &calls, &entries});
		REQUIRE(preorder(graph) == preorder(rows));
		REQUIRE(events(graph) == events(rows));
		REQUIRE(fold(graph) == fold(rows));
		REQUIRE(g::scc(graph).component == g::scc(rows).component);
		// Symmetrize in place, retaining self-loops, parallel edges and disconnected components.
		auto symmetric = rows;
		for (g::vertex_id u = 0; u < n; ++u)
			for (auto v : rows[u]) symmetric[v].push_back(u);
		g::implicit_graph const undirected(n, counted_neighbors{&symmetric, &calls, &entries});
		auto const blocks = g::biconnected_components(symmetric);
		auto const generated_blocks = g::biconnected_components(undirected);
		REQUIRE(generated_blocks.block == blocks.block);
		REQUIRE(generated_blocks.top_vertices == blocks.top_vertices);
		REQUIRE(g::two_edge_connected_components(undirected).component == g::two_edge_connected_components(symmetric).component);
		REQUIRE(bridge_list(undirected) == bridge_list(symmetric));
	}
}

TEST_CASE("generated DFS rows: paused parents survive clones, moves, restart and shared cursors", "[graph][generated]") {
	rows_type const rows{{1, 2, 3}, {4}, {5}, {}, {}, {}};
	std::size_t calls = 0, entries = 0;
	g::implicit_graph const graph(rows.size(), counted_neighbors{&rows, &calls, &entries});
	auto view = g::dfs(graph, 0);
	{
		auto cursor = view.begin();
		++cursor;
		++cursor;
		REQUIRE((*cursor).vertex == 4);
	}
	auto const before = calls;
	auto snapshot = view.clone();
	REQUIRE(calls == before + 3); // clone regenerates the path rows of 0, 1 and 4
	auto moved = std::move(snapshot);
	REQUIRE(calls == before + 3);
	{
		auto cursor = view.rest().begin();
		auto shared = cursor;
		++shared;
		REQUIRE((*cursor).vertex == 2);
	}
	view.finish();
	REQUIRE(calls == rows.size() + 3);
	moved.finish();
	REQUIRE(calls == rows.size() + 6); // Only the previously undiscovered rows are generated in the clone.
	view.restart(0);
	view.finish();
	REQUIRE(calls == 2 * rows.size() + 6);
}

namespace {
	/** @brief Inline owned rows must not leave iterators into moved frame storage. */
	constexpr bool inline_generated_dfs() {
		g::implicit_graph const graph(5, [](g::vertex_id v) {
			atl::static_vector<g::vertex_id, 4> row;
			if (v == 0)
				for (g::vertex_id w = 1; w < 5; ++w) row.push_back(w);
			else
				row.push_back(0);
			return row;
		});
		auto view = g::dfs(graph, 0);
		{
			auto cursor = view.begin();
			++cursor;
		}
		auto snapshot = view.clone();
		auto moved = std::move(snapshot);
		view.finish();
		moved.finish();
		return view.reachable(4) && moved.reachable(4)
			&& g::scc(graph).count() == 1 && g::biconnected_components(graph).count() == 4
			&& g::two_edge_connected_components(graph).count() == 5 && g::bridges(graph).size() == 4
			&& g::dfs_fold(graph, 0, [](g::visit) { return 1; }, [](int &a, int b, auto...) { a += b; }) == 5;
	}

	// Match the existing traversal tests: MSVC runs dfs_fold checks at runtime.
#if !defined(_MSC_VER) || defined(__clang__)
	static_assert(inline_generated_dfs());
#endif
}

TEST_CASE("generated DFS rows: inline storage constant evaluates", "[graph][generated]") {
	REQUIRE(inline_generated_dfs());
}

TEST_CASE("generated DFS rows: non-movable rows retain the regeneration fallback", "[graph][generated]") {
	struct row {
		std::array<g::vertex_id, 4> edges{};
		std::size_t length = 0;
		row() = default;

		explicit row(g::vertex_id v) : edges{1, 2, 3, 4}, length(v == 0 ? 4 : 1) {
			if (v != 0) edges[0] = 0;
		}

		row(row &&) = delete;
		row(row const &) = delete;

		row &operator=(row &&other) {
			edges = other.edges;
			length = other.length;
			return *this;
		}

		auto begin() const { return edges.begin(); }

		auto end() const { return edges.begin() + static_cast<std::ptrdiff_t>(length); }

		auto size() const { return length; }
	};

	std::size_t calls = 0;
	g::implicit_graph const graph(5, [&](g::vertex_id v) { ++calls; return row(v); });
	static_assert(!g::detail::retains_dfs_rows<decltype(graph)>);
	REQUIRE(preorder(graph).size() == 5);
	REQUIRE(calls == 9);
	REQUIRE(events(graph).size() == 14);
	REQUIRE(g::dfs_fold(graph, 0, [](g::visit) { return 1; }, [](int &a, int b, auto...) { a += b; }) == 5);
	REQUIRE(g::scc(graph).count() == 1);
	REQUIRE(g::biconnected_components(graph).count() == 4);
	REQUIRE(g::two_edge_connected_components(graph).count() == 5);
	REQUIRE(g::bridges(graph).size() == 4);
}

namespace {
	struct row_lifetime {
		unsigned live = 0;
		unsigned peak = 0;
		bool fail = false;
	};

	struct tracked_row {
		std::array<g::vertex_id, 8> edges{};
		std::size_t length = 0;
		row_lifetime *lifetime = nullptr;
		tracked_row() = default;

		tracked_row(g::vertex_id v, row_lifetime &counts) : lifetime(&counts) {
			if (counts.fail) throw 7;
			++counts.live;
			counts.peak = (std::max)(counts.peak, counts.live);
			if (v == 0) {
				length = edges.size();
				for (g::vertex_id i = 0; i < edges.size(); ++i) edges[i] = i + 1;
			}
		}

		tracked_row(tracked_row const &) = delete;
		tracked_row &operator=(tracked_row const &) = delete;

		tracked_row(tracked_row &&) { throw 8; }

		tracked_row &operator=(tracked_row &&) { throw 8; }

		~tracked_row() {
			if (lifetime) --lifetime->live;
		}

		auto begin() const { return edges.begin(); }

		auto end() const { return edges.begin() + static_cast<std::ptrdiff_t>(length); }

		auto size() const { return length; }
	};
}

TEST_CASE("generated DFS rows: owners release finished rows and never move their inline storage", "[graph][generated]") {
	row_lifetime counts;
	g::implicit_graph const graph(9, [&](g::vertex_id v) { return tracked_row(v, counts); });
	{
		auto view = g::dfs(graph, 0);
		{
			auto cursor = view.begin();
			++cursor;
			REQUIRE(counts.live == 2);
		}
		auto moved = std::move(view);
		moved.finish();
		REQUIRE(counts.live == 0);
		REQUIRE(counts.peak == 2);
		moved.restart(0);
		{
			auto cursor = moved.rest().begin();
			counts.fail = true;
			REQUIRE_THROWS_AS(++cursor, int);
		}
		counts.fail = false;
		moved.restart(0);
		moved.finish();
		REQUIRE(counts.live == 0);
		counts.fail = true;
		REQUIRE_THROWS_AS(moved.restart(0), int);
		counts.fail = false;
		moved.restart(0);
		moved.finish();
	}
	REQUIRE(counts.live == 0);
	g::dfs_visit(graph, 0, g::skip, g::skip, g::skip);
	REQUIRE(counts.live == 0);
	REQUIRE(g::dfs_fold(graph, 0, [](g::visit) { return 1; }, [](int &a, int b, auto...) { a += b; }) == 9);
	REQUIRE(counts.live == 0);
}

TEST_CASE("generated DFS rows: transform adjacency and successive source trees", "[graph][generated]") {
	rows_type const rows{{1, 2}, {3}, {}, {}, {5, 6}, {}, {}};
	std::array<std::size_t, 7> calls{};
	auto graph = std::views::iota(g::vertex_id(0), g::vertex_id(rows.size()))
			   | std::views::transform([&](g::vertex_id v) { ++calls[v]; return rows[v]; });
	auto const sources = std::array<g::vertex_id, 4>{0, 0, 4, 1};
	auto view = g::dfs(graph, sources);
	std::vector<g::vertex_id> visited;
	for (auto node : view) visited.push_back(node.vertex);
	REQUIRE(visited == std::vector<g::vertex_id>{0, 1, 3, 2, 4, 5, 6});
	REQUIRE(calls == std::array<std::size_t, 7>{1, 1, 1, 1, 1, 1, 1});
	calls.fill(0);
	std::vector<g::vertex_id> events_order;
	g::dfs_visit(graph, [&](auto v, auto, auto, auto) { events_order.push_back(v); }, g::skip, g::skip);
	REQUIRE(events_order == visited);
	REQUIRE(calls == std::array<std::size_t, 7>{1, 1, 1, 1, 1, 1, 1});
}

TEST_CASE("generated DFS rows: allocation failures during growth, restart and clone allow a fresh run", "[graph][generated]") {
	// A large domain with a short path exercises sparse touched-id bookkeeping before dense reset.
	g::implicit_graph const graph(4096, [](g::vertex_id v) {
		atl::static_vector<g::vertex_id, 2> row;
		if (v + 1 < 32) row.push_back(v + 1);
		return row;
	});
	for (std::size_t fail_after = 0; fail_after < 48; ++fail_after) {
		auto view = g::dfs(graph, 0);
		{
			[[maybe_unused]] auto cursor = view.begin();
		}
		graph_copy_test::allocations_before_failure = fail_after;
		try {
			view.finish();
		} catch (std::bad_alloc const &) {
		}
		graph_copy_test::allocations_before_failure = static_cast<std::size_t>(-1);
		view.restart(0).finish();
		for (g::vertex_id v = 0; v < 32; ++v) REQUIRE(view.reachable(v));

		view.restart(0);
		{
			auto cursor = view.rest().begin();
			for (unsigned depth = 0; depth < 7; ++depth) ++cursor;
		}
		graph_copy_test::allocations_before_failure = fail_after;
		try {
			[[maybe_unused]] auto copy = view.clone();
		} catch (std::bad_alloc const &) {
		}
		graph_copy_test::allocations_before_failure = static_cast<std::size_t>(-1);
		REQUIRE((*view.rest().begin()).vertex == 7);
		view.finish();
		REQUIRE(view.reachable(31));

		graph_copy_test::allocations_before_failure = fail_after;
		try {
			view.restart(0);
		} catch (std::bad_alloc const &) {
		}
		graph_copy_test::allocations_before_failure = static_cast<std::size_t>(-1);
		view.restart(0).finish();
		REQUIRE(view.reachable(31));
	}
}

TEST_CASE("generated DFS rows: cloning regenerates rows without row assignment", "[graph][generated]") {
	struct row {
		std::array<g::vertex_id, 2> edges{};
		std::size_t length = 0;
		row() = default;

		explicit row(g::vertex_id v) {
			if (v == 0) {
				edges = {1, 2};
				length = 2;
			} else if (v == 1) {
				edges[0] = 3;
				length = 1;
			}
		}

		row(row &) = delete;
		row(row const &) = default;
		row(row &&) = default;
		row &operator=(row const &) = delete;

		row &operator=(row &&other) {
			edges = other.edges;
			length = other.length;
			return *this;
		}

		auto begin() const { return edges.begin(); }

		auto end() const { return edges.begin() + static_cast<std::ptrdiff_t>(length); }

		auto size() const { return length; }
	};

	static_assert(std::is_copy_constructible_v<row>);
	static_assert(!std::is_trivially_copyable_v<row>);
	std::size_t calls = 0;
	g::implicit_graph const graph(4, [&](g::vertex_id v) { ++calls; return row(v); });
	auto view = g::dfs(graph, 0);
	{
		auto cursor = view.begin();
		++cursor;
	}
	auto copy = view.clone();
	view = copy.clone();
	REQUIRE(calls == 6); // each clone regenerates the path rows of 0 and 1
	view.finish();
	copy.finish();
	REQUIRE(calls == 10);
	REQUIRE(view.reachable(3));
	REQUIRE(copy.reachable(3));
}

namespace {
	struct private_allocation_row : std::array<g::vertex_id, 2> {
		~private_allocation_row() {}

		static void *operator new(std::size_t) noexcept { return nullptr; }

		static void operator delete(void *) noexcept {}
	};

	// The range's value type is copyable, but the auxiliary storage is not.
	struct auxiliary_move_only_row : std::array<g::vertex_id, 1> {
		std::vector<std::unique_ptr<int>> auxiliary;
	};

	struct move_only_edge {
		g::vertex_id to;
		std::unique_ptr<int> payload;
	};
}

TEST_CASE("generated DFS rows: library storage bypasses class allocation functions", "[graph][generated]") {
	g::implicit_graph const graph(3, [](g::vertex_id v) {
		private_allocation_row row{};
		if (v == 0) {
			row[0] = 1;
			row[1] = 2;
		}
		return row;
	});
	auto view = g::dfs(graph, 0);
	{
		auto cursor = view.begin();
		++cursor;
	}
	auto copy = view.clone();
	copy.finish();
	view.finish();
	REQUIRE(view.reachable(2));
	REQUIRE(copy.reachable(2));
	REQUIRE(events(graph) == events(rows_type{{1, 2}, {0, 0}, {0, 0}}));
	REQUIRE(g::scc(graph).count() == 1);
}

TEST_CASE("generated DFS rows: clone regenerates rows with move-only storage", "[graph][generated]") {
	auto check = [](auto const &graph) {
		auto view = g::dfs(graph, 0);
		{
			auto cursor = view.begin();
			++cursor;
		}
		auto copy = view.clone();
		view.finish();
		copy.finish();
		REQUIRE(view.reachable(2));
		REQUIRE(copy.reachable(2));
	};
	g::implicit_graph const auxiliary(3, [](g::vertex_id v) {
		auxiliary_move_only_row row{};
		row[0] = v == 2 ? 0 : v + 1;
		row.auxiliary.push_back(std::make_unique<int>(42));
		return row;
	});
	check(auxiliary);
	g::implicit_graph const elements(3, [](g::vertex_id v) {
		std::vector<move_only_edge> row;
		row.push_back({v == 2 ? 0 : v + 1, std::make_unique<int>(42)});
		return row;
	});
	check(elements);
	g::implicit_graph const pointers(3, [](g::vertex_id v) {
		std::vector<std::unique_ptr<int>> row;
		row.push_back(std::make_unique<int>(static_cast<int>(v == 2 ? 0 : v + 1)));
		return row;
	});
	check(pointers);
}

TEST_CASE("generated DFS rows: pool allocations depend on depth and warmed runs allocate nothing", "[graph][generated]") {
	// Count allocation attempts by using the existing one-shot failure hook: after
	// a successful run, the remaining budget tells how many allocations occurred.
	g::implicit_graph const graph(4096, [](g::vertex_id v) {
		pooled_small_row row;
		row.push_back(v + 1 < 4096 ? v + 1 : 0);
		row.push_back(0);
		return row;
	});
	// A separate shallow star verifies that siblings reuse the same slots.
	g::implicit_graph const star(4096, [](g::vertex_id v) {
		return std::views::iota(g::vertex_id(v == 0 ? 1 : 0), g::vertex_id(v == 0 ? 4096 : 1))
			 | std::views::transform(pooled_identity{});
	});
	auto check = [](auto const &net, std::size_t bound) {
		auto view = g::dfs(net, 0);
		graph_copy_test::allocations_before_failure = 128;
		view.finish();
		auto const allocations = 128 - graph_copy_test::allocations_before_failure;
		graph_copy_test::allocations_before_failure = static_cast<std::size_t>(-1);
		REQUIRE(allocations <= bound);
		REQUIRE(view.reachable(4095));
		graph_copy_test::allocations_before_failure = 128;
		view.restart(0).finish();
		auto const remaining = graph_copy_test::allocations_before_failure;
		graph_copy_test::allocations_before_failure = static_cast<std::size_t>(-1);
		REQUIRE(remaining == 128);
	};
	static_assert(g::detail::retains_dfs_rows<decltype(graph)>);
	static_assert(g::detail::retains_dfs_rows<decltype(star)>);
	check(graph, 45);
	check(star, 12);
}

TEST_CASE("generated DFS rows: eager engines reuse slots across disconnected trees", "[graph][generated]") {
	auto const engine = GENERATE(0, 1, 2, 3, 4);
	g::implicit_graph const graph(4096, [](g::vertex_id v) {
		pooled_small_row row;
		row.push_back(v ^ 1u);
		return row;
	});
	graph_copy_test::allocations_before_failure = 128;
	try {
		switch (engine) {
		case 0:
			g::dfs_visit(graph, g::skip, g::skip, g::skip);
			break;
		case 1:
			(void)g::scc(graph);
			break;
		case 2:
			(void)g::biconnected_components(graph);
			break;
		case 3:
			(void)g::two_edge_connected_components(graph);
			break;
		case 4:
			(void)g::bridges(graph);
			break;
		}
	} catch (...) {
		graph_copy_test::allocations_before_failure = static_cast<std::size_t>(-1);
		throw;
	}
	auto const remaining = graph_copy_test::allocations_before_failure;
	graph_copy_test::allocations_before_failure = static_cast<std::size_t>(-1);
	REQUIRE(128 - remaining < 64);
}

TEST_CASE("generated DFS rows: trivial arrays regenerate and vectors retain their rows", "[graph][generated]") {
	auto const engine = GENERATE(0, 1, 2, 3, 4, 5, 6);
	CAPTURE(engine);
	auto run = [&](auto const &graph) {
		switch (engine) {
		case 0:
			REQUIRE(preorder(graph).size() == 5);
			break;
		case 1:
			REQUIRE(events(graph).size() == 26);
			break;
		case 2:
			REQUIRE(g::dfs_fold(graph, 0, [](g::visit) { return 1; }, [](int &acc, int child, auto...) { acc += child; }) == 5);
			break;
		case 3:
			REQUIRE(g::scc(graph).count() == 1);
			break;
		case 4:
			REQUIRE(g::biconnected_components(graph).count() == 4);
			break;
		case 5:
			REQUIRE(g::two_edge_connected_components(graph).count() == 5);
			break;
		case 6:
			REQUIRE(g::bridges(graph).size() == 4);
			break;
		}
	};
	std::size_t calls = 0;
	auto neighbors = [&](g::vertex_id v) {
		++calls;
		return v == 0 ? std::array<g::vertex_id, 4>{1, 2, 3, 4} : std::array<g::vertex_id, 4>{0, v, v, v};
	};
	g::implicit_graph const arrays(5, neighbors);
	static_assert(!g::detail::retains_dfs_rows<decltype(arrays)>);
	run(arrays);
	REQUIRE(calls == (engine == 3 ? std::size_t(10) : std::size_t(9)));
	calls = 0;
	g::implicit_graph const vectors(5, [&](g::vertex_id v) {
		auto const row = neighbors(v);
		return std::vector<g::vertex_id>(row.begin(), row.end());
	});
	static_assert(g::detail::retains_dfs_rows<decltype(vectors)>);
	run(vectors);
	REQUIRE(calls == (engine == 3 ? std::size_t(6) : std::size_t(5)));
}

TEST_CASE("generated dfs: clone regenerates rows instead of aliasing the original", "[graph]") {
	using clone_links::linked_edge;
	g::implicit_graph const net(2, [](g::vertex_id v) {
		std::vector<linked_edge> row(v == 0 ? 1 : 0);
		if (v == 0) row[0] = {1, nullptr};
		for (auto &e : row) e.link = std::addressof(e.destination);
		return row;
	});
	auto original = g::dfs(net, 0);
	original.restart(0);
	auto copy = original.clone();
	{
		auto it = original.rest().begin();
		++it;
	}
	auto const first = clone_links::observed;
	original.finish(); // destroys the original's rows
	auto it = copy.rest().begin();
	++it;
	REQUIRE(clone_links::observed != first);
	REQUIRE((*it).vertex == 1);
}

namespace {
	/** @brief A forward iterator counting copies made after it has advanced. */
	struct counted_forward_iterator {
		using value_type = g::vertex_id;
		using difference_type = std::ptrdiff_t;
		using iterator_concept = std::forward_iterator_tag;

		static inline unsigned copies = 0;
		g::vertex_id const *p = nullptr;
		bool advanced = false;

		counted_forward_iterator() = default;

		explicit counted_forward_iterator(g::vertex_id const *q) : p(q) {}

		counted_forward_iterator(counted_forward_iterator const &other) noexcept : p(other.p), advanced(other.advanced) {
			copies += advanced ? 1U : 0U;
		}

		counted_forward_iterator &operator=(counted_forward_iterator const &) = default;

		g::vertex_id const &operator*() const { return *p; }

		counted_forward_iterator &operator++() {
			++p;
			advanced = true;
			return *this;
		}

		counted_forward_iterator operator++(int) {
			auto old = *this;
			++*this;
			return old;
		}

		friend bool operator==(counted_forward_iterator const &a, counted_forward_iterator const &b) { return a.p == b.p; }
	};

	struct counted_row {
		g::vertex_id next;

		counted_forward_iterator begin() const { return counted_forward_iterator(&next); }

		counted_forward_iterator end() const { return counted_forward_iterator(&next + 1); }
	};
}

TEST_CASE("generated dfs: stored forward rows descend without extra iterator copies", "[graph]") {
	static_assert(std::forward_iterator<counted_forward_iterator>);
	for (unsigned n = 2; n <= 16; n *= 2) {
		std::vector<counted_row> net(n);
		for (g::vertex_id v = 0; v < n; ++v) net[v].next = (v + 1) % n;
		auto view = g::dfs(net, 0);
		auto it = view.begin();
		counted_forward_iterator::copies = 0;
		for (unsigned k = 1; k < n; ++k) ++it;
		CAPTURE(n);
		REQUIRE(counted_forward_iterator::copies == 0);
	}
}
