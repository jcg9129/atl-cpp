#include <atl/ds/static_vector.hpp>
#include <atl/graph/csr.hpp>
#include <atl/graph/traversal.hpp>
#include <array>
#include <catch2/catch.hpp>
#include <concepts>
#include <limits>
#include <map>
#include <memory>
#include <new>
#include <queue>
#include <random>
#include <ranges>
#include <set>
#include <utility>
#include <vector>
#include "../expect_abort.hpp"
#include "copy_failure_test_support.hpp"
#include "search_view_test_access.hpp"

namespace g = atl::graph;
using atl::uint32;
using atl::uint64;

namespace {
	constexpr atl::uint32 none = (std::numeric_limits<atl::uint32>::max)();

	/** @brief Reference BFS distances over a plain adjacency structure. */
	std::vector<atl::uint32> brute_dist(std::vector<std::vector<g::vertex_id>> const &adj, g::vertex_id s) {
		std::vector<atl::uint32> dist(adj.size(), none);
		std::queue<g::vertex_id> q;
		dist[s] = 0;
		q.push(s);
		while (!q.empty()) {
			auto const u = q.front();
			q.pop();
			for (auto const v : adj[u])
				if (dist[v] == none) {
					dist[v] = dist[u] + 1;
					q.push(v);
				}
		}
		return dist;
	}
}

using traversal_rows_type = g::csr<g::vertex_id>;
static_assert(std::same_as<std::ranges::range_reference_t<g::bfs_view<traversal_rows_type>>, g::visit>);
static_assert(std::same_as<std::ranges::range_reference_t<g::dfs_view<traversal_rows_type>>, g::visit>);
static_assert(std::same_as<std::ranges::range_reference_t<g::bfs_view<traversal_rows_type, g::epoch_marker>>, g::visit>);
static_assert(std::same_as<std::ranges::range_reference_t<g::dfs_view<traversal_rows_type, g::epoch_marker>>, g::visit>);

namespace {
	struct unsized_traversal_end {
		g::vertex_id const *at{};

		friend constexpr bool operator==(g::vertex_id const *it, unsized_traversal_end last) { return it == last.at; }
	};
}

TEST_CASE("traversal accepts contiguous rows with unsized sentinels", "[graph]") {
	using row = std::ranges::subrange<g::vertex_id const *, unsized_traversal_end>;
	static_assert(std::ranges::contiguous_range<row const>);
	static_assert(!std::ranges::sized_range<row const>);
	std::array<g::vertex_id, 3> const targets{1, 2, 3};
	auto const *data = targets.data();
	std::vector<row> const rows{{data, {data + 2}}, {data + 2, {data + 3}}, {data, {data}}, {data, {data}}};
	std::vector<g::vertex_id> breadth, depth;
	for (auto node : g::bfs(rows, 0)) breadth.push_back(node.vertex);
	for (auto node : g::dfs(rows, 0)) depth.push_back(node.vertex);
	REQUIRE(breadth == std::vector<g::vertex_id>{0, 1, 2, 3});
	REQUIRE(depth == std::vector<g::vertex_id>{0, 1, 3, 2});
}

TEST_CASE("traversal visits are independent values", "[graph]") {
	std::vector<std::vector<g::vertex_id>> const rows{{1, 2}, {3}, {}, {}};
	auto check = [](auto view) {
		auto cursor = view.begin();
		auto const &root = *cursor;
		++cursor;
		REQUIRE(root.vertex == 0);
		REQUIRE(root.parent == 0);
		REQUIRE(root.depth == 0);
		auto child = *cursor;
		REQUIRE(child.vertex == 1);
		REQUIRE(child.parent == 0);
		REQUIRE(child.depth == 1);
		++cursor;
		REQUIRE(child.vertex == 1);
	};
	check(g::bfs(rows, 0));
	check(g::dfs(rows, 0));
}

TEST_CASE("bfs view: visits once, in depth order, with true distances", "[graph]") {
	auto seed = GENERATE(take(6, random(uint64(0), (std::numeric_limits<uint64>::max)())));
	std::mt19937_64 rng(seed);
	std::size_t const n = 1 + std::size_t(rng() % 60);
	std::size_t const m = std::size_t(rng() % (3 * n));
	std::vector<std::vector<g::vertex_id>> adj(n);
	std::vector<g::arc<>> arcs;
	for (std::size_t i = 0; i < m; ++i) {
		auto const a = g::vertex_id(rng() % n), b = g::vertex_id(rng() % n);
		adj[a].push_back(b);
		arcs.push_back({a, b});
	}
	auto const s = g::vertex_id(rng() % n);
	auto const want = brute_dist(adj, s);

	auto check = [&]<g::adjacency_graph Graph>(Graph const &graph) {
		std::vector<atl::uint32> seen_at(n, none);
		atl::uint32 last_depth = 0;
		for (auto const &[v, parent, depth] : g::bfs(graph, s)) {
			REQUIRE(seen_at[v] == none);
			seen_at[v] = depth;
			REQUIRE(depth >= last_depth);
			last_depth = depth;
			REQUIRE(want[v] == depth);
			if (v != s) {
				REQUIRE(seen_at[parent] != none);
				REQUIRE(seen_at[parent] + 1 == depth);
			}
		}
		for (std::size_t v = 0; v < n; ++v) REQUIRE(seen_at[v] == want[v]);
	};
	check(adj);
	check(g::csr(n, arcs));
}

TEST_CASE("dfs view: preorder over every reachable vertex", "[graph]") {
	auto seed = GENERATE(take(6, random(uint64(0), (std::numeric_limits<uint64>::max)())));
	std::mt19937_64 rng(seed);
	std::size_t const n = 1 + std::size_t(rng() % 60);
	std::size_t const m = std::size_t(rng() % (3 * n));
	std::vector<std::vector<g::vertex_id>> adj(n);
	for (std::size_t i = 0; i < m; ++i) adj[std::size_t(rng() % n)].push_back(g::vertex_id(rng() % n));
	auto const s = g::vertex_id(rng() % n);
	auto const reach = brute_dist(adj, s);

	std::vector<atl::uint32> depth_of(n, none);
	for (auto const &[v, parent, depth] : g::dfs(adj, s)) {
		REQUIRE(depth_of[v] == none);
		REQUIRE(reach[v] != none);
		if (v != s) {
			REQUIRE(depth_of[parent] != none);
			REQUIRE(depth_of[parent] + 1 == depth);
		}
		depth_of[v] = depth;
	}
	for (std::size_t v = 0; v < n; ++v) REQUIRE((depth_of[v] != none) == (reach[v] != none));
}

TEST_CASE("traversal over an implicit grid graph", "[graph]") {
	// 4-neighbor grid, never materialized; BFS depths must be Manhattan-like
	constexpr int W = 7, H = 5;
	auto grid = g::implicit_graph(W * H, [](g::vertex_id u) {
		atl::static_vector<g::vertex_id, 4> out;
		int const x = int(u) % W, y = int(u) / W;
		if (x > 0) out.push_back(u - 1);
		if (x + 1 < W) out.push_back(u + 1);
		if (y > 0) out.push_back(u - W);
		if (y + 1 < H) out.push_back(u + W);
		return out;
	});

	std::size_t visited = 0;
	for (auto const &[v, parent, depth] : g::bfs(grid, 0)) {
		REQUIRE(depth == atl::uint32(int(v) % W + int(v) / W)); // Manhattan distance from (0,0)
		++visited;
	}
	REQUIRE(visited == W * H);

	std::size_t dfs_visited = 0;
	for ([[maybe_unused]] auto const &v : g::dfs(grid, 0)) ++dfs_visited;
	REQUIRE(dfs_visited == W * H);
}

TEST_CASE("bfs preserves const vertex arguments to custom markers", "[graph]") {
	struct marker {
		std::array<bool, 4> seen{};
		std::size_t mutable_calls = 0;

		bool try_visit(g::vertex_id const &v) { return !std::exchange(seen[v], true); }

		bool try_visit(g::vertex_id &) {
			++mutable_calls;
			return false;
		}
	};

	std::vector<std::vector<g::vertex_id>> const rows{{0, 1, 2}, {3}, {3}, {}};
	auto check = [&](auto const &graph) {
		marker marks;
		std::vector<g::vertex_id> vertices;
		for (auto node : g::bfs(graph, 0, marks)) vertices.push_back(node.vertex);
		REQUIRE(vertices == std::vector<g::vertex_id>{0, 1, 2, 3});
		REQUIRE(marks.mutable_calls == 0);
	};
	check(rows);
	check(g::implicit_graph(rows.size(), [&](g::vertex_id u) { return rows[u]; }));
}

TEST_CASE("bfs retains generated rows across yields and cursor copies", "[graph]") {
	std::array<std::size_t, 6> generated{};
	auto graph = g::implicit_graph(generated.size(), [&](g::vertex_id u) {
		++generated[u];
		using row = atl::static_vector<g::vertex_id, 4>;
		switch (u) {
		case 0:
			return row{0, 1, 1, 2};
		case 1:
			return row{0, 3};
		case 2:
			return row{3, 4};
		case 3:
			return row{5};
		default:
			return row{};
		}
	});
	auto view = g::bfs(graph, 0);
	auto cursor = view.begin();
	++cursor;
	REQUIRE((*cursor).vertex == 1);
	auto copied = cursor;
	auto moved = std::move(cursor);
	++copied;
	// Both cursors observe the view's shared current position.
	REQUIRE((*copied).vertex == 2);
	REQUIRE((*moved).vertex == 2);
	REQUIRE(generated == std::array<std::size_t, 6>{1, 0, 0, 0, 0, 0});

	std::vector<g::visit> remaining;
	while (++moved != std::default_sentinel) remaining.push_back(*moved);
	REQUIRE(remaining.size() == 3);
	REQUIRE(remaining[0].vertex == 3);
	REQUIRE(remaining[0].parent == 1);
	REQUIRE(remaining[0].depth == 2);
	REQUIRE(remaining[1].vertex == 4);
	REQUIRE(remaining[1].parent == 2);
	REQUIRE(remaining[1].depth == 2);
	REQUIRE(remaining[2].vertex == 5);
	REQUIRE(remaining[2].parent == 3);
	REQUIRE(remaining[2].depth == 3);
	REQUIRE(generated == std::array<std::size_t, 6>{1, 1, 1, 1, 1, 1});
}

TEST_CASE("BFS direct generated-row construction remains valid after generator exceptions", "[graph]") {
	bool fail = true;
	auto graph = g::implicit_graph(4, [&](g::vertex_id u) {
		if (std::exchange(fail, false)) throw 7;
		atl::static_vector<g::vertex_id, 4> row;
		if (u + 1 < 4) row.push_back(u + 1);
		return row;
	});
	auto check = [&](auto view, auto reset_marks) {
		fail = true;
		REQUIRE_THROWS_AS(view.begin(), int);
		reset_marks();
		{
			auto cursor = view.begin();
			++cursor;
			REQUIRE((*cursor).vertex == 1);
			fail = true;
			REQUIRE_THROWS_AS(++cursor, int);
			REQUIRE_FALSE(fail);
		}
		// A failed replacement still leaves a live, destructible row; a fresh
		// run reuses the retained state and generates every row normally.
		reset_marks();
		std::vector<g::vertex_id> vertices;
		for (auto node : view) vertices.push_back(node.vertex);
		REQUIRE(vertices == std::vector<g::vertex_id>{0, 1, 2, 3});
	};
	check(g::bfs(graph, 0), [] {});
	g::epoch_marker marks(4);
	check(g::bfs(graph, 0, marks), [&] { marks.next_run(); });
}

namespace {
	constexpr bool byte_bfs_seed_metadata() {
		struct marker {
			std::array<unsigned char, 4> seen{};

			constexpr bool try_visit(g::vertex_id v) { return std::exchange(seen[v], static_cast<unsigned char>(1)) == 0; }
		};

		std::array<std::array<g::vertex_id, 1>, 4> const rows{{{1}, {2}, {3}, {3}}};
		auto is = [](g::visit node, g::vertex_id v, g::vertex_id parent, uint32 depth) {
			return node.vertex == v && node.parent == parent && node.depth == depth;
		};
		marker marks;
		auto view = g::bfs(rows, 0, marks);
		{
			auto cursor = view.begin();
			if (!is(*cursor, 0, 0, 0)) return false;
			auto shared = cursor;
			if (!is(*shared, 0, 0, 0)) return false;
			++shared;
			if (!is(*cursor, 1, 0, 1)) return false;
		}
		{
			auto cursor = view.rest().begin();
			if (!is(*cursor, 1, 0, 1)) return false;
			++cursor;
			if (!is(*cursor, 2, 1, 2)) return false;
		}
		marker skipped;
		skipped.seen[0] = skipped.seen[1] = 1;
		auto suffix = g::bfs(rows, std::array{0, 1, 2}, skipped);
		{
			auto cursor = suffix.begin();
			if (!is(*cursor, 2, 2, 0)) return false;
			++cursor;
			if (!is(*cursor, 3, 2, 1)) return false;
		}
		marker multiple;
		auto seeds = g::bfs(rows, std::array{0, 2}, multiple);
		{
			auto cursor = seeds.begin();
			if (!is(*cursor, 0, 0, 0)) return false;
			++cursor;
			if (!is(*cursor, 2, 2, 0)) return false;
			++cursor;
			if (!is(*cursor, 1, 0, 1)) return false;
			++cursor;
			if (!is(*cursor, 3, 2, 1)) return false;
		}
		marker isolated;
		auto single = g::bfs(rows, 3, isolated);
		{
			auto cursor = single.begin();
			if (!is(*cursor, 3, 3, 0)) return false;
			if (++cursor != std::default_sentinel) return false;
		}
		return single.begin() == std::default_sentinel;
	}

	static_assert(byte_bfs_seed_metadata());
}

TEST_CASE("BFS caller byte markers retain seed metadata across cursor modes", "[graph]") {
	REQUIRE(byte_bfs_seed_metadata());
}

TEST_CASE("bfs view composes with range adaptors", "[graph]") {
	std::vector<std::vector<g::vertex_id>> adj{{1, 2}, {3}, {3}, {}};
	auto got = g::bfs(adj, 0) | std::views::transform([](g::visit const &v) { return v.depth; })
			 | std::ranges::to<std::vector>();
	REQUIRE(got == std::vector<atl::uint32>{0, 1, 1, 2});
}

namespace traversal_fixture {
	/** @brief Random-access edge range whose dereferences are counted. */
	struct counted_edges {
		g::vertex_id const *data;
		std::size_t count;
		std::size_t *reads;

		struct iterator {
			using value_type = g::vertex_id;
			using difference_type = std::ptrdiff_t;

			g::vertex_id const *p = nullptr;
			std::size_t *reads = nullptr;

			g::vertex_id operator*() const {
				++*reads;
				return *p;
			}

			g::vertex_id operator[](difference_type k) const {
				++*reads;
				return p[k];
			}

			iterator &operator++() { return ++p, *this; }

			iterator operator++(int) { return {p++, reads}; }

			iterator &operator--() { return --p, *this; }

			iterator operator--(int) { return {p--, reads}; }

			iterator &operator+=(difference_type k) { return p += k, *this; }

			iterator &operator-=(difference_type k) { return p -= k, *this; }

			friend iterator operator+(iterator a, difference_type k) { return {a.p + k, a.reads}; }

			friend iterator operator+(difference_type k, iterator a) { return {a.p + k, a.reads}; }

			friend iterator operator-(iterator a, difference_type k) { return {a.p - k, a.reads}; }

			friend difference_type operator-(iterator a, iterator b) { return a.p - b.p; }

			friend bool operator==(iterator a, iterator b) { return a.p == b.p; }

			friend auto operator<=>(iterator a, iterator b) { return a.p <=> b.p; }
		};

		iterator begin() const { return {data, reads}; }

		iterator end() const { return {data + count, reads}; }

		std::size_t size() const { return count; }
	};

	static_assert(std::ranges::random_access_range<counted_edges>);

	/** @brief A star: vertex 0 points at every leaf; edge reads are observable. */
	struct counted_star {
		std::vector<g::vertex_id> leaves;
		mutable std::size_t reads = 0;

		std::size_t vertex_count() const { return leaves.size() + 1; }

		counted_edges out_edges(g::vertex_id u) const {
			return u == 0 ? counted_edges{leaves.data(), leaves.size(), &reads}
						  : counted_edges{nullptr, 0, &reads};
		}
	};
}

using traversal_fixture::counted_star;

TEST_CASE("traversal views examine only the edges they need", "[graph]") {
	counted_star star;
	for (g::vertex_id v = 1; v <= 100'000; ++v) star.leaves.push_back(v);

	std::size_t taken = 0;
	for (auto const &v : g::bfs(star, 0) | std::views::take(3)) ++taken, (void)v;
	REQUIRE(taken == 3);
	REQUIRE(star.reads <= 8); // discovering 2 leaves must not scan the other 99'998

	star.reads = 0;
	taken = 0;
	for (auto const &v : g::dfs(star, 0) | std::views::take(3)) ++taken, (void)v;
	REQUIRE(taken == 3);
	REQUIRE(star.reads <= 8);

	star.reads = 0; // full traversal still reads every edge exactly once
	std::size_t visited = 0;
	for ([[maybe_unused]] auto const &v : g::bfs(star, 0)) ++visited;
	REQUIRE(visited == 100'001);
	REQUIRE(star.reads == 100'000);
}

namespace {
	/** @brief Reference recursive DFS computing preorder intervals and parents. */
	struct brute_dfs {
		std::vector<std::vector<g::vertex_id>> const &adj;
		std::vector<atl::uint32> pos, end, parent;
		atl::uint32 timer = 0;

		explicit brute_dfs(std::vector<std::vector<g::vertex_id>> const &a)
			: adj(a), pos(a.size(), g::none), end(a.size(), g::none), parent(a.size(), g::none) {
			for (g::vertex_id v = 0; v < adj.size(); ++v)
				if (pos[v] == g::none) {
					parent[v] = v;
					run(v);
				}
		}

		void run(g::vertex_id v) {
			pos[v] = timer++;
			for (auto const w : adj[v])
				if (pos[w] == g::none) {
					parent[w] = v;
					run(w);
				}
			end[v] = timer;
		}
	};
}

TEST_CASE("dfs_visit: enter/exit events reproduce recursive preorder intervals", "[graph]") {
	auto seed = GENERATE(take(6, random(uint64(0), (std::numeric_limits<uint64>::max)())));
	std::mt19937_64 rng(seed);
	std::size_t const n = 1 + std::size_t(rng() % 60);
	std::vector<std::vector<g::vertex_id>> adj(n);
	for (std::size_t i = 0, m = std::size_t(rng() % (3 * n)); i < m; ++i)
		adj[std::size_t(rng() % n)].push_back(g::vertex_id(rng() % n));
	brute_dfs const want(adj);

	std::vector<atl::uint32> pos(n, g::none), end(n, g::none), parent(n, g::none);
	atl::uint32 timer = 0;
	std::size_t seen_edges = 0;
	g::dfs_visit(
		adj,
		[&](g::vertex_id v, g::vertex_id p, atl::uint32 k, atl::uint32) {
			parent[v] = p;
			pos[v] = timer++;
			if (p != v) REQUIRE(adj[p][k] == v);
		},
		[&](g::vertex_id u, atl::uint32 k, g::vertex_id v) {
			REQUIRE(adj[u][k] == v);
			++seen_edges;
		},
		[&](g::vertex_id v, g::vertex_id) { end[v] = timer; });

	REQUIRE(pos == want.pos);
	REQUIRE(end == want.end);
	REQUIRE(parent == want.parent);
	std::size_t total_edges = 0, roots = 0;
	for (auto const &es : adj) total_edges += es.size();
	for (g::vertex_id v = 0; v < n; ++v) roots += parent[v] == v;
	// every edge fires exactly one event: tree edges enter, the rest seen_edge
	REQUIRE(seen_edges == total_edges - (n - roots));
}

TEST_CASE("dfs_visit: subtree sums via a single exit lambda", "[graph]") {
	// star + chain: subtree sizes are easy to state
	std::vector<std::vector<g::vertex_id>> adj{{1, 2}, {3, 4}, {}, {}, {}};
	std::vector<int> size(5, 1);
	g::dfs_visit(adj, 0, g::skip, g::skip, [&](g::vertex_id v, g::vertex_id p) {
		if (p != v) size[p] += size[v];
	});
	REQUIRE(size == std::vector<int>{5, 3, 1, 1, 1});
}

TEST_CASE("events adapter: roles inferred from arity, any order, gaps skipped", "[graph]") {
	std::vector<std::vector<g::vertex_id>> adj{{1}, {2}, {}};
	std::vector<g::vertex_id> pre, post;
	auto enter = [&](g::vertex_id v, g::vertex_id, atl::uint32, atl::uint32) { pre.push_back(v); };
	auto exit = [&](g::vertex_id v, g::vertex_id) { post.push_back(v); };

	g::dfs_visit(adj, 0, g::events(exit, enter));
	REQUIRE(pre == std::vector<g::vertex_id>{0, 1, 2});
	REQUIRE(post == std::vector<g::vertex_id>{2, 1, 0});

	pre.clear();
	g::dfs_visit(adj, 0, g::events(enter));
	REQUIRE(pre.size() == 3);

	// compile-time rejections: no matching role, ambiguous catch-alls, and
	// duplicate roles (checked through a template so failure is SFINAE, not
	// a hard error)
	auto constexpr accepts = []<typename... Fs>(Fs... fs) { return requires { g::events(fs...); }; };
	static_assert(!accepts([](int *) {}));
	static_assert(!accepts([](auto &&...) {}));
	static_assert(!accepts([](g::vertex_id, g::vertex_id) {}, [](g::vertex_id, g::vertex_id) {}));
	static_assert(accepts([](g::vertex_id, g::vertex_id) {}));
}

TEST_CASE("bfs view: multi-source shares one frontier", "[graph]") {
	// path 0-1-2-3-4-5, sources {0, 5}: depths are distance to nearest source
	std::vector<std::vector<g::vertex_id>> adj(6);
	for (g::vertex_id v = 0; v + 1 < 6; ++v) {
		adj[v].push_back(v + 1);
		adj[v + 1].push_back(v);
	}
	std::vector<atl::uint32> depth(6, g::none), root(6, g::none);
	for (auto const &[v, parent, d] : g::bfs(adj, std::vector<g::vertex_id>{0, 5})) {
		depth[v] = d;
		root[v] = parent == v ? v : root[parent];
	}
	REQUIRE(depth == std::vector<atl::uint32>{0, 1, 2, 2, 1, 0});
	REQUIRE(root[1] == 0);
	REQUIRE(root[4] == 5);
}

template<>
struct atl::graph::graph_traits<std::pair<atl::graph::vertex_id const, int>> {
	static vertex_id target(std::pair<vertex_id const, int> const &e) { return e.first; }

	static int weight(std::pair<vertex_id const, int> const &e) { return e.second; }
};

TEST_CASE("bfs seeds stay lazy across duplicates and level boundaries", "[graph]") {
	std::vector<std::vector<g::vertex_id>> const rows{{1}, {3}, {4}, {}, {}};
	std::array<g::vertex_id, 4> const sources{0, 0, 2, 2};
	g::epoch_marker marks(rows.size());
	auto view = g::bfs(rows, sources, marks);
	auto cursor = view.begin();
	REQUIRE((*cursor).vertex == 0);
	REQUIRE_FALSE(marks.visited(2));
	++cursor;
	auto const seed = *cursor;
	REQUIRE(seed.vertex == 2);
	REQUIRE(seed.parent == 2);
	REQUIRE(seed.depth == 0);
	REQUIRE_FALSE(marks.visited(1));
	std::vector<g::visit> remaining;
	while (++cursor != std::default_sentinel) remaining.push_back(*cursor);
	REQUIRE(remaining.size() == 3);
	REQUIRE(remaining[0].vertex == 1);
	REQUIRE(remaining[0].parent == 0);
	REQUIRE(remaining[0].depth == 1);
	REQUIRE(remaining[1].vertex == 4);
	REQUIRE(remaining[1].parent == 2);
	REQUIRE(remaining[1].depth == 1);
	REQUIRE(remaining[2].vertex == 3);
	REQUIRE(remaining[2].parent == 1);
	REQUIRE(remaining[2].depth == 2);
	REQUIRE(seed.vertex == 2);
}

TEST_CASE("set- and map-backed adjacency traverse via stable iterators", "[graph]") {
	auto seed = GENERATE(take(4, random(uint64(0), (std::numeric_limits<uint64>::max)())));
	std::mt19937_64 rng(seed);
	std::size_t const n = 1 + std::size_t(rng() % 50);
	std::vector<std::set<g::vertex_id>> adj(n);
	for (std::size_t i = 0, m = std::size_t(rng() % (3 * n)); i < m; ++i)
		adj[std::size_t(rng() % n)].insert(g::vertex_id(rng() % n));

	// Preserve the set's iteration order so the traversal orders are comparable.
	std::vector<std::vector<g::vertex_id>> flat(n);
	for (std::size_t v = 0; v < n; ++v) flat[v].assign(adj[v].begin(), adj[v].end());

	std::vector<g::vertex_id> pre_set, pre_flat;
	std::size_t seen_set = 0, seen_flat = 0;
	g::dfs_visit(adj, [&](g::vertex_id v, g::vertex_id, atl::uint32, atl::uint32) { pre_set.push_back(v); }, [&](g::vertex_id, atl::uint32, g::vertex_id) { ++seen_set; }, g::skip);
	g::dfs_visit(flat, [&](g::vertex_id v, g::vertex_id, atl::uint32, atl::uint32) { pre_flat.push_back(v); }, [&](g::vertex_id, atl::uint32, g::vertex_id) { ++seen_flat; }, g::skip);
	REQUIRE(pre_set == pre_flat);
	REQUIRE(seen_set == seen_flat);

	auto const want = brute_dist(flat, 0);
	std::vector<atl::uint32> got(n, none);
	for (auto const &[v, parent, depth] : g::bfs(adj, 0)) got[v] = depth;
	REQUIRE(got == want);
}

TEST_CASE("map-backed weighted adjacency via graph_traits", "[graph]") {
	std::vector<std::map<g::vertex_id, int>> adj(4);
	adj[0][1] = 10;
	adj[0][2] = 20;
	adj[1][3] = 30;
	static_assert(g::weighted_adjacency_graph<decltype(adj)>);

	std::size_t visited = 0;
	int weight_sum = 0;
	for (auto const &[v, parent, depth] : g::dfs(adj, 0)) ++visited, (void)v;
	REQUIRE(visited == 4);
	g::dfs_visit(adj, 0, [&](g::vertex_id v, g::vertex_id p, atl::uint32 k, atl::uint32) {
					 if (p != v) weight_sum += g::weight(*std::next(adj[p].begin(), k)); }, g::skip, g::skip);
	REQUIRE(weight_sum == 60); // every tree edge's weight, resolved via its k
}

TEST_CASE("epoch markers: the small-side component race", "[graph]") {
	// two components: A = tiny cycle (5), B = long path (10'000). Race BFS
	// from one vertex of each in lockstep; the tiny side exhausts first after
	// O(min) steps — with reused markers, no O(n) work per race.
	std::size_t const nA = 5, nB = 10'000, n = nA + nB;
	std::vector<std::vector<g::vertex_id>> adj(n);
	for (g::vertex_id v = 0; v < nA; ++v) {
		adj[v].push_back((v + 1) % nA);
		adj[(v + 1) % nA].push_back(v);
	}
	for (g::vertex_id v = nA; v + 1 < n; ++v) {
		adj[v].push_back(v + 1);
		adj[v + 1].push_back(v);
	}

	g::epoch_marker marks_a(n), marks_b(n);
	for (int race = 0; race < 1000; ++race) {
		marks_a.next_run();
		marks_b.next_run();
		auto va = g::bfs(adj, 0, marks_a);
		auto vb = g::bfs(adj, g::vertex_id(nA), marks_b);
		auto a = va.begin();
		auto b = vb.begin();
		std::size_t steps = 0;
		for (;;) { // lockstep: one step each; first exhausted side is smaller
			if (a == std::default_sentinel) break;
			if (b == std::default_sentinel) break;
			++a;
			++b;
			++steps;
		}
		REQUIRE(a == std::default_sentinel); // A (size 5) always loses the race
		REQUIRE(b != std::default_sentinel);
		REQUIRE(steps <= nA + 1); // O(min component), not O(n)
	}
}

TEST_CASE("hash marker: implicit graph far too large for dense flags", "[graph]") {
	// 2^32 - 1 states, the whole vertex_id range; component around the source
	// is 6 vertices. dense bit flags would need 512 MiB — hash marks need O(6).
	auto huge = g::implicit_graph((std::numeric_limits<g::vertex_id>::max)(), [](g::vertex_id u) {
		atl::static_vector<g::vertex_id, 2> out;
		if (u % 8 != 5) out.push_back(u + 1);
		if (u % 8 != 0) out.push_back(u - 1);
		return out;
	});
	g::hash_marker marks;
	std::size_t visited = 0;
	for (auto const &[v, parent, depth] : g::bfs(huge, 8, marks)) {
		REQUIRE(v >= 8);
		REQUIRE(v <= 13);
		++visited;
	}
	REQUIRE(visited == 6);

	marks.clear();
	std::size_t dfs_visited = 0;
	g::dfs_visit(huge, 8, marks, [&](g::vertex_id, g::vertex_id, atl::uint32, atl::uint32) { ++dfs_visited; }, g::skip, g::skip);
	REQUIRE(dfs_visited == 6);
}

TEST_CASE("bfs: an out-of-range source is asserted, whatever the marker", "[graph]") {
	std::vector<std::vector<g::vertex_id>> const adj{{1}, {0}};
	g::hash_marker marks;
	REQUIRE(atl_test::aborts([&] { (void)g::bfs(adj, 2, marks).begin(); }));
	REQUIRE(atl_test::aborts([&] { (void)g::bfs(adj, std::vector<g::vertex_id>{0, 5}).begin(); }));
}

TEST_CASE("shared marker across runs: component labelling", "[graph]") {
	// three components; one dense marker shared across dfs_visit calls makes
	// later calls skip what earlier ones claimed
	std::vector<std::vector<g::vertex_id>> adj(7);
	adj[0] = {1};
	adj[1] = {0};
	adj[2] = {3, 4};
	adj[3] = {2};
	adj[4] = {2};
	// 5, 6 isolated except 5 -> 6
	adj[5] = {6};
	g::dense_marker marks(7);
	std::vector<int> component(7, -1);
	int c = 0;
	for (g::vertex_id s = 0; s < 7; ++s) {
		bool has_root = false;
		g::dfs_visit(adj, s, marks, [&](g::vertex_id v, g::vertex_id, atl::uint32, atl::uint32) {
						 component[v] = c;
						 has_root = true; }, g::skip, g::skip);
		if (has_root) ++c; // sources already claimed produce no events at all
	}
	REQUIRE(c == 3);
	REQUIRE(component == std::vector<int>{0, 0, 1, 1, 1, 2, 2});
}

namespace {
	// recursive reference for dfs_fold: returns {sum of w over subtree, size},
	// and accumulates cross-subtree ordered-pair count through each vertex.
	std::array<atl::int64, 2> fold_ref(std::vector<std::vector<uint32>> const &adj, std::vector<int> const &w, uint32 u,
									   uint32 p, atl::int64 &pairs) {
		std::array<atl::int64, 2> acc{w[u], 1};
		for (uint32 c : adj[u]) {
			if (c == p) continue;
			auto ch = fold_ref(adj, w, c, u, pairs);
			pairs += ch[1] * acc[1];
			acc[0] += ch[0];
			acc[1] += ch[1];
		}
		return acc;
	}
}

TEST_CASE("dfs_fold: matches a recursive DFS on random trees", "[graph]") {
	auto seed = GENERATE(take(12, random(uint64(0), (std::numeric_limits<uint64>::max)())));
	std::mt19937_64 rng(seed);
	std::size_t const n = 1 + std::size_t(rng() % 50);
	std::vector<std::vector<uint32>> adj(n);
	for (uint32 v = 1; v < n; ++v) {
		uint32 const p = uint32(rng() % v);
		adj[p].push_back(v);
		adj[v].push_back(p);
	}
	std::vector<int> w(n);
	for (auto &x : w) x = int(rng() % 20) - 5;

	atl::int64 ref_pairs = 0;
	auto const ref = fold_ref(adj, w, 0, g::none, ref_pairs);

	using Acc = std::array<atl::int64, 2>;
	atl::int64 pairs = 0;
	auto const got = g::dfs_fold(
		adj, 0, [&](g::visit u) { return Acc{w[u.vertex], 1}; },
		[&](Acc &acc, Acc child, g::visit, g::visit, uint32 const &) {
			pairs += child[1] * acc[1];
			acc[0] += child[0];
			acc[1] += child[1];
		});
	REQUIRE(got == ref);
	REQUIRE(pairs == ref_pairs);
	REQUIRE(got[1] == atl::int64(n));
}

TEST_CASE("dfs_fold: edge elements, finalize, depth, deep trees", "[graph]") {
	// weighted root-distance sum via the edge element (element, not index, so
	// this also exercises a weighted adjacency)
	std::vector<std::vector<g::edge<int>>> wt(5);
	auto link = [&](uint32 a, uint32 b, int c) {
		wt[a].push_back({b, c});
		wt[b].push_back({a, c});
	};
	link(0, 1, 3);
	link(0, 2, 5);
	link(1, 3, 2);
	link(1, 4, 4); // dists 0,3,5,5,7 -> sum 20
	using A = std::pair<atl::int64, atl::int64>;
	auto const r = g::dfs_fold(
		wt, 0, [](g::visit) { return A{0, 1}; },
		[](A &acc, A child, g::visit, g::visit, g::edge<int> const &e) {
			acc.first += child.first + atl::int64(e.weight) * child.second;
			acc.second += child.second;
		});
	REQUIRE(r.first == 20);
	REQUIRE(r.second == 5);

	std::vector<std::vector<uint32>> star(4);
	for (uint32 v = 1; v < 4; ++v) {
		star[0].push_back(v);
		star[v].push_back(0);
	}
	int finals = 0;
	uint32 max_depth = 0;
	(void)g::dfs_fold(
		star, 0, [](g::visit) { return 0; },
		[](int &, int, g::visit, g::visit, uint32 const &) {},
		[&](int &, g::visit u) {
			++finals;
			max_depth = (std::max)(max_depth, u.depth);
		});
	REQUIRE(finals == 4);
	REQUIRE(max_depth == 1);

	// a long path folds iteratively (would overflow a recursive DFS)
	std::size_t const deep = 100000;
	std::vector<std::vector<uint32>> path(deep);
	for (uint32 v = 1; v < deep; ++v) {
		path[v - 1].push_back(v);
		path[v].push_back(v - 1);
	}
	auto const size = g::dfs_fold(
		path, 0, [](g::visit) { return atl::int64(1); },
		[](atl::int64 &a, atl::int64 c, g::visit, g::visit, uint32 const &) { a += c; });
	REQUIRE(size == atl::int64(deep));
}

TEST_CASE("dfs_fold: single vertex", "[graph]") {
	std::vector<std::vector<uint32>> one(1);
	int folds = 0, finals = 0;
	auto const r = g::dfs_fold(
		one, 0, [](g::visit u) { return int(u.vertex) + 100; },
		[&](int &, int, g::visit, g::visit, uint32 const &) { ++folds; },
		[&](int &, g::visit) { ++finals; });
	REQUIRE(r == 100);
	REQUIRE(folds == 0);
	REQUIRE(finals == 1);
}

namespace {
	struct exit_probe {
		int *copies, *moves;

		exit_probe(int *c, int *m) : copies(c), moves(m) {}

		exit_probe(exit_probe const &o) : copies(o.copies), moves(o.moves) { ++*copies; }

		exit_probe(exit_probe &&o) noexcept : copies(o.copies), moves(o.moves) { ++*moves; }

		void operator()(g::vertex_id, g::vertex_id) const {}
	};
}

TEST_CASE("events: rvalue callables are moved into the bundle, lvalues copied once", "[graph]") {
	std::vector<std::vector<uint32>> adj(2);
	adj[0] = {1};
	adj[1] = {0};

	int copies = 0, moves = 0;
	g::dfs_visit(adj, 0, g::events(exit_probe(&copies, &moves)));
	REQUIRE(copies == 0);

	copies = moves = 0;
	exit_probe kept(&copies, &moves);
	g::dfs_visit(adj, 0, g::events(kept));
	REQUIRE(copies == 1);
}

TEST_CASE("traversal: sentinel sources and out-of-range marker queries are asserted", "[graph]") {
	std::vector<std::vector<g::vertex_id>> const rows(1);
	g::epoch_marker marker(1);
	REQUIRE(atl_test::aborts([&] { (void)g::bfs(rows, g::none).begin(); }));
	REQUIRE(atl_test::aborts([&] { (void)g::bfs(rows, g::none, marker).begin(); }));
	REQUIRE(atl_test::aborts([&] { (void)marker.visited(1); }));
	g::dense_marker dense(1);
	REQUIRE(atl_test::aborts([&] { (void)dense.visited(1); }));
}

TEST_CASE("search traversals restart, resume and finish in retained storage", "[graph]") {
	std::vector<std::vector<g::vertex_id>> const rows{{1, 2, 1}, {3}, {3}, {}, {5}, {}};
	auto collect = [](auto &&range) {
		std::vector<std::array<g::vertex_id, 3>> result;
		for (auto [v, p, d] : range) result.push_back({v, p, d});
		return result;
	};
	auto check = [&](auto make) {
		auto view = make(0);
		REQUIRE_FALSE(view.reachable(0));
		auto expected = collect(view);
		REQUIRE(collect(view) == expected);
		REQUIRE(view.reachable(3));
		REQUIRE_FALSE(view.reachable(4));
		for (auto node : view)
			if (node.vertex == 1) break;
		REQUIRE(view.reachable(1));
		REQUIRE_FALSE(view.reachable(3));
		auto remaining = collect(view.rest());
		REQUIRE(remaining == std::vector(expected.begin() + 1, expected.end()));
		auto cursor = view.begin();
		++cursor;
		auto copy = cursor;
		++cursor;
		REQUIRE((*copy).vertex == expected[2][0]);
		REQUIRE(&view.finish() == &view);
		REQUIRE(view.rest().empty());
		REQUIRE(view.reachable(3));
		for (bool is_partial : {true, false}) {
			view.restart(0);
			if (is_partial)
				(void)view.begin();
			else
				view.finish();
			view.restart(4);
			REQUIRE_FALSE(view.reachable(0));
			REQUIRE(collect(view) == collect(make(4)));
			std::array<g::vertex_id, 3> sources{4, 0, 4};
			view.restart(sources);
			REQUIRE(collect(view) == collect(make(sources)));
		}
		using view_type = decltype(view);
		static_assert(std::same_as<decltype(make(0).finish()), view_type>);
		static_assert(std::same_as<decltype(view.finish()), view_type &>);
		auto moved = make(0).finish();
		REQUIRE(moved.reachable(3));
		REQUIRE(moved.rest().empty());
		REQUIRE(collect(moved) == expected);
	};
	check([&](auto source) { return g::bfs(rows, source); });
	check([&](auto source) { return g::dfs(rows, source); });
}

TEST_CASE("DFS caller marker can replace its byte storage between discoveries", "[graph]") {
	struct byte_marker {
		std::vector<unsigned char> bytes;

		bool try_visit(g::vertex_id v) {
			if (bytes[v]) return false;
			bytes[v] = 1;
			return true;
		}

		bool visited(g::vertex_id v) const { return bytes[v] != 0; }
	};

	g::csr<g::vertex_id> const rows(4, std::vector<g::arc<>>{{0, 1}, {1, 2}, {2, 3}});
	byte_marker marks{std::vector<unsigned char>(4)};
	auto view = g::dfs(rows, 0, marks);
	{
		auto cursor = view.begin();
		for (g::vertex_id v = 0; v < 4; ++v) {
			REQUIRE((*cursor).vertex == v);
			REQUIRE(view.reachable(v));
			// Allocate while the old buffer is live, then free it before advancing.
			marks.bytes = std::vector<unsigned char>(marks.bytes);
			++cursor;
		}
		REQUIRE(cursor == view.end());
	}
	view.restart(0).finish();
	REQUIRE(std::ranges::all_of(marks.bytes, [](auto mark) { return mark == 1; }));
}

TEST_CASE("search traversal restart preserves external markers and supports epochs", "[graph]") {
	std::vector<std::vector<g::vertex_id>> const rows{{1}, {2}, {}, {4}, {}};
	auto check = [&](auto make) {
		g::dense_marker marks(rows.size());
		marks.try_visit(4);
		auto view = make(0, marks);
		(void)view.begin();
		view.restart(3).finish();
		REQUIRE(marks.visited(0));
		REQUIRE(marks.visited(3));
		REQUIRE(marks.visited(4));
		REQUIRE_FALSE(marks.visited(1));
		view.restart(0);
		REQUIRE(view.begin() == view.end());
		REQUIRE(view.reachable(4));
		g::epoch_marker epochs(rows.size());
		auto repeated = make(0, epochs);
		repeated.finish();
		epochs.next_run();
		repeated.restart(std::array{g::vertex_id(3), g::vertex_id(0)}).finish();
		for (g::vertex_id v = 0; v < rows.size(); ++v) REQUIRE(repeated.reachable(v));
		epochs.next_run();
		repeated.restart(3);
		REQUIRE_FALSE(repeated.reachable(0));
		repeated.finish();
		REQUIRE(repeated.reachable(4));
	};
	check([&](auto source, auto &marks) { return g::bfs(rows, source, marks); });
	check([&](auto source, auto &marks) { return g::dfs(rows, source, marks); });
}

TEST_CASE("traversal reset tracks vertices once and retains capacity", "[graph]") {
	std::vector<std::vector<g::vertex_id>> rows(4096);
	rows[0] = {0, 1, 1, 1};
	rows[1] = {0, 2, 2};
	auto check = [&](auto view) {
		using access = g::detail::search_view_test_access;
		REQUIRE(access::touched_size(view) == 0);
		view.finish();
		REQUIRE(access::touched_size(view) == 3);
		auto const storage = access::storage(view);
		view.restart(900).finish();
		REQUIRE(access::touched_size(view) == 1);
		REQUIRE(access::storage(view) == storage);
		REQUIRE_FALSE(view.reachable(0));
		view.restart(0).finish();
		REQUIRE(access::touched_size(view) == 3);
		REQUIRE(access::storage(view) == storage);
	};
	check(g::bfs(rows, 0));
	check(g::dfs(rows, 0));
}

TEST_CASE("DFS forest skips premarked roots and preserves source order", "[graph]") {
	std::vector<std::vector<g::vertex_id>> const rows{{1}, {}, {3}, {}, {}};
	g::dense_marker marks(rows.size());
	marks.try_visit(4);
	auto view = g::dfs(rows, std::array{4, 2, 2, 0}, marks);
	std::vector<g::vertex_id> found;
	for (auto node : view) found.push_back(node.vertex);
	REQUIRE(found == std::vector<g::vertex_id>{2, 3, 0, 1});
	view.restart(std::array<int, 0>{});
	REQUIRE(view.rest().empty());
	REQUIRE(view.reachable(4));
}

TEST_CASE("DFS dense reset falls back to sparse bookkeeping on the next run", "[graph]") {
	using access = g::detail::search_view_test_access;
	std::vector<std::vector<g::vertex_id>> rows(5120);
	for (g::vertex_id v = 0; v < 127; ++v) rows[v] = {v + 1, v + 1};
	rows[1000] = {1001};
	auto collect = [](auto &&view) {
		std::vector<std::tuple<g::vertex_id, g::vertex_id, atl::uint32>> result;
		for (auto [v, p, d] : view) result.emplace_back(v, p, d);
		return result;
	};
	auto view = g::dfs(rows, 0);
	for (bool partial : {false, true}) {
		view.restart(0);
		if (partial) {
			auto cursor = view.begin();
			for (int i = 0; i < 8; ++i) ++cursor;
		} else
			view.finish();
		REQUIRE(access::dense_run(view));
		REQUIRE(access::touched_size(view) == rows.size() / 1024);
		REQUIRE(access::touched_capacity(view) <= rows.size() / 1024);
		view.restart(1000);
		REQUIRE(collect(view) == collect(g::dfs(rows, 1000)));
		REQUIRE_FALSE(access::dense_run(view));
		REQUIRE(access::touched_size(view) == 2);
		for (g::vertex_id v = 0; v < rows.size(); ++v) REQUIRE(view.reachable(v) == (v == 1000 || v == 1001));
		view.restart(0);
		REQUIRE(collect(view) == collect(g::dfs(rows, 0)));
	}
	g::epoch_marker marks(rows.size());
	auto external = g::dfs(rows, 0, marks);
	external.finish();
	REQUIRE(access::touched_capacity(external) == 0);
}

TEST_CASE("BFS word reset and queue reset agree with fresh searches", "[graph]") {
	std::vector<std::vector<g::vertex_id>> rows(4096);
	for (g::vertex_id v = 1; v < 130; ++v) rows[0].push_back(v);
	rows[1000] = {1001};
	auto collect = [](auto &&view) {
		std::vector<std::tuple<g::vertex_id, g::vertex_id, uint32>> result;
		for (auto [v, p, d] : view) result.emplace_back(v, p, d);
		return result;
	};
	auto view = g::bfs(rows, 0);
	for (bool partial : {false, true}) {
		view.restart(0);
		if (partial) {
			auto cursor = view.begin();
			for (int i = 0; i < 70; ++i) ++cursor;
		} else
			view.finish();
		view.restart(1000);
		REQUIRE(collect(view) == collect(g::bfs(rows, 1000)));
		for (g::vertex_id v = 0; v < rows.size(); ++v) REQUIRE(view.reachable(v) == (v == 1000 || v == 1001));
		view.restart(0);
		REQUIRE(collect(view) == collect(g::bfs(rows, 0)));
	}
}

TEST_CASE("BFS private cursor writes back on break, return and exceptions", "[graph]") {
	std::vector<std::vector<g::vertex_id>> const rows{{1, 2}, {3}, {4}, {}, {}};
	auto collect = [](auto &&range) {
		std::vector<std::array<g::vertex_id, 3>> values;
		for (auto node : range) values.push_back({node.vertex, node.parent, node.depth});
		return values;
	};
	auto view = g::bfs(rows, 0);
	auto const expected = collect(view);
	for (auto node : view) {
		REQUIRE(view.reachable(node.vertex));
		if (node.vertex == 2) break;
	}
	REQUIRE(collect(view.rest()) == std::vector(expected.begin() + 2, expected.end()));
	for (auto node : view)
		if (node.vertex == 1) break;
	REQUIRE(collect(view) == expected);
	auto stop = [&] {
		for (auto node : view)
			if (node.vertex == 2) return;
	};
	stop();
	REQUIRE(collect(view.rest()) == std::vector(expected.begin() + 2, expected.end()));
	try {
		for (auto node : view)
			if (node.vertex == 1) throw 7;
	} catch (int) {
	}
	REQUIRE(collect(view.rest()) == std::vector(expected.begin() + 1, expected.end()));
	for (auto node : view)
		if (node.vertex == 1) break;
	view.finish();
	REQUIRE(view.reachable(4));
	REQUIRE(view.rest().empty());
	auto copy = view.clone();
	REQUIRE(collect(copy) == expected);
	auto moved = std::move(copy);
	REQUIRE(collect(moved) == expected);
}

TEST_CASE("BFS copies share across assignment, moves and owner destruction", "[graph]") {
	std::vector<std::vector<g::vertex_id>> const rows{{1, 2}, {3}, {}, {}};
	auto view = g::bfs(rows, 0);
	using iterator = decltype(view.begin());
	static_assert(std::copyable<iterator>);
	iterator survivor;
	{
		auto owner = view.begin();
		++owner;
		survivor = owner;
		++survivor;
		REQUIRE((*owner).vertex == 2);
		auto const copied = owner;
		++owner;
		REQUIRE((*copied).vertex == 3);
		auto &alias = survivor;
		survivor = alias;
		REQUIRE((*survivor).vertex == 3);
	}
	REQUIRE((*survivor).vertex == 3);
	++survivor;
	REQUIRE(survivor == view.end());
	{
		auto owner = view.begin();
		++owner;
		auto moved = std::move(owner);
		REQUIRE(owner == view.end());
		REQUIRE((*moved).vertex == 1);
		survivor = std::move(moved);
		REQUIRE(moved == view.end());
		++survivor;
		REQUIRE((*survivor).vertex == 2);
	}
	survivor = iterator{};
	REQUIRE((*view.rest().begin()).vertex == 2);
}

TEST_CASE("BFS assignment from an unstarted view safely invalidates shared iterators", "[graph][constexpr]") {
	auto check = []() constexpr {
		std::vector<std::vector<g::vertex_id>> const rows{{1}, {2}, {}};
		for (bool move : {false, true}) {
			for (bool begin_again : {false, true}) {
				auto view = g::bfs(rows, 0);
				// Repeat replacement so the generation must survive every re-emplacement.
				for (int repetition = 0; repetition < 3; ++repetition) {
					auto stale = view.begin();
					auto shared = stale;
					auto unstarted = g::bfs(rows, 0);
					if (move)
						view = std::move(unstarted);
					else
						view = unstarted.clone();
					if (begin_again) {
						auto fresh = view.begin();
						++fresh;
						stale = {};
						shared = {};
						if (!std::is_constant_evaluated()
							&& !atl_test::aborts([&] { (void)view.rest(); })) return false;
						if ((*fresh).vertex != 1) return false;
					}
				}
				if (begin_again && (*view.rest().begin()).vertex != 1) return false;
			}
		}
		return true;
	};
	STATIC_REQUIRE(check());
	REQUIRE(check());
}

TEST_CASE("BFS pending seeds survive partial loops and shared nested finish", "[graph]") {
	std::vector<std::vector<g::vertex_id>> const rows{{1}, {3}, {4}, {}, {}};
	std::array<g::vertex_id, 5> const sources{0, 0, 2, 2, 3};
	g::epoch_marker marks(rows.size());
	auto view = g::bfs(rows, sources, marks);
	for (auto node : view) {
		REQUIRE(node.vertex == 0);
		break;
	}
	REQUIRE_FALSE(marks.visited(2));
	std::vector<g::vertex_id> remaining;
	for (auto node : view.rest()) remaining.push_back(node.vertex);
	REQUIRE(remaining == std::vector<g::vertex_id>{0, 2, 3, 1, 4});
	marks.next_run();
	view.restart(sources);
	auto owner = view.begin();
	auto shared = owner;
	++shared;
	REQUIRE((*owner).vertex == 2);
	REQUIRE((*view.rest().begin()).vertex == 2);
	view.finish();
	REQUIRE(owner == view.end());
	REQUIRE(shared == view.end());
	for (g::vertex_id v = 0; v < rows.size(); ++v) REQUIRE(marks.visited(v));
}

namespace {
	constexpr bool bfs_cursor_roundtrip() {
		std::vector<std::vector<g::vertex_id>> const rows{{1}, {2}, {3}, {4}, {5}, {}};
		auto view = g::bfs(rows, 0);
		{
			auto stale = view.begin();
			++stale;
			++stale;			 // Advance the private cursor before publishing it.
			auto shared = stale; // Restart requires publishing the private cursor first.
			{
				auto fresh = view.begin(); // Invalidates stale, including its old buffer pointer.
				++fresh;
				stale = {}; // Destroying an invalidated iterator cannot release fresh's private cursor.
				if ((*fresh).vertex != 1) return false;
			}
		}
		if ((*view.rest().begin()).vertex != 1) return false;
		{
			auto cursor = view.begin();
			++cursor;
			auto moved = std::move(cursor);
			if (cursor != view.end() || (*moved).vertex != 1) return false;
			auto copy = moved;
			++copy;
			if ((*moved).vertex != 2 || (*copy).parent != 1 || (*copy).depth != 2) return false;
			view.restart(4); // Invalidates shared copies as well.
			copy = {};
			moved = {};
		}
		if ((*view.rest().begin()).vertex != 4) return false;
		view.finish();
		auto copied_view = view.clone();
		if (!copied_view.rest().empty() || !copied_view.reachable(5)) return false;
		copied_view.restart(0).finish();
		return copied_view.reachable(3) && !view.reachable(3);
	}

	static_assert(bfs_cursor_roundtrip());

	constexpr bool bfs_shared_view_copies() {
		std::vector<std::vector<g::vertex_id>> const rows{{1}, {2}, {3}, {4}, {5}, {}};
		auto view = g::bfs(rows, 0);
		auto cursor = view.begin();
		++cursor;
		++cursor;
		auto shared = cursor;
		auto copied = view.clone();
		if ((*copied.rest().begin()).vertex != 2 || (*cursor).vertex != 2) return false;
		copied.finish();
		if (!copied.reachable(5) || view.reachable(5)) return false;
		auto moved = std::move(view);
		cursor = {}; // Moving the view invalidates the old shared iterator.
		if ((*moved.rest().begin()).vertex != 2) return false;
		auto target = g::bfs(rows, 4);
		auto old = target.begin();
		auto old_copy = old;
		target = moved.clone();
		old = {}; // Assignment invalidates the destination's shared iterator.
		if ((*target.rest().begin()).vertex != 2) return false;
		auto live = moved.rest().begin();
		++live;
		auto live_copy = live;
		target = std::move(moved);
		live = {};
		return (*target.rest().begin()).vertex == 3;
	}

	static_assert(bfs_shared_view_copies());

}

TEST_CASE("BFS private cursors publish, share, move and invalidate safely", "[graph][constexpr]") {
	REQUIRE(bfs_cursor_roundtrip());
	REQUIRE(bfs_shared_view_copies());
}

TEST_CASE("BFS asserts private view operations and allows marker queries", "[graph]") {
	std::vector<std::vector<g::vertex_id>> const rows{{1}, {2}, {}};
	auto check = [&](auto action) {
		REQUIRE(atl_test::aborts([&] {
			auto view = g::bfs(rows, 0);
			auto cursor = view.begin();
			++cursor;
			REQUIRE(view.reachable(1));
			action(view);
		}));
	};
	check([](auto &view) { (void)view.rest(); });
	check([](auto &view) { view.finish(); });
	check([](auto &view) { std::move(view).finish(); });
	check([](auto &view) { (void)view.begin(); });
	check([](auto &view) { view.restart(1); });
	check([](auto &view) { view.restart(std::array<g::vertex_id, 2>{1, 2}); });
	check([](auto &view) { auto copy = view.clone(); });
	check([](auto &view) { auto moved = std::move(view); });
	check([&](auto &view) { auto target = g::bfs(rows, 0); target = view.clone(); });
	check([&](auto &view) { auto target = g::bfs(rows, 0); target = std::move(view); });
	check([&](auto &view) { auto source = g::bfs(rows, 0); view = source.clone(); });
	check([&](auto &view) { auto source = g::bfs(rows, 0); view = std::move(source); });
	check([&](auto &view) { auto source = g::bfs(rows, 0); source.finish(); view = source.clone(); });
	check([&](auto &view) { auto source = g::bfs(rows, 0); source.finish(); view = std::move(source); });
	check([](auto &view) { auto &alias = view; view = alias.clone(); });
	check([](auto &view) { auto &alias = view; view = std::move(alias); });
}

TEST_CASE("BFS rejects use of iterators invalidated by begin or restart", "[graph]") {
	std::vector<std::vector<g::vertex_id>> const rows{{1}, {2}, {}};
	for (bool restart : {false, true}) {
		auto check = [&](auto action) {
			REQUIRE(atl_test::aborts([&] {
				auto view = g::bfs(rows, 0);
				auto stale = view.begin();
				auto shared = stale;
				if (restart)
					view.restart(1);
				else
					(void)view.begin();
				action(stale);
			}));
		};
		check([](auto &cursor) { (void)*cursor; });
		check([](auto &cursor) { ++cursor; });
		check([](auto &cursor) { (void)(cursor == std::default_sentinel); });
		check([](auto &cursor) { auto copy = cursor; });
	}
}

TEST_CASE("BFS transfers move-only generated rows without regeneration", "[graph]") {
	struct row {
		std::unique_ptr<g::vertex_id[]> values;
		std::size_t length = 0;
		row() = default;

		explicit row(g::vertex_id v) : length(v < 3 ? 1 : 0) {
			if (length) {
				values = std::make_unique<g::vertex_id[]>(1);
				values[0] = v + 1;
			}
		}

		g::vertex_id const *begin() const { return values.get(); }

		g::vertex_id const *end() const { return length ? values.get() + length : values.get(); }

		std::size_t size() const { return length; }
	};

	std::array<unsigned, 4> generated{};
	auto graph = g::implicit_graph(4, [&](g::vertex_id v) { ++generated[v]; return row(v); });
	auto view = g::bfs(graph, 0);
	static_assert(std::ranges::input_range<decltype(view)>);
	static_assert(!std::copy_constructible<decltype(view)>);
	{
		auto owner = view.begin();
		++owner;
		auto copy = owner;
		++copy;
		REQUIRE((*owner).vertex == 2);
	}
	std::vector<g::vertex_id> remaining;
	for (auto node : view.rest()) remaining.push_back(node.vertex);
	REQUIRE(remaining == std::vector<g::vertex_id>{2, 3});
	REQUIRE(generated == std::array<unsigned, 4>{1, 1, 1, 1});
}

TEST_CASE("BFS keeps potentially throwing row transfers out of cursor destruction", "[graph]") {
	struct row {
		std::vector<g::vertex_id> values;
		row() = default;

		explicit row(g::vertex_id v) {
			if (v < 3) values.push_back(v + 1);
		}

		row(row &&) = default;

		row &operator=(row &&other) noexcept(false) {
			values = std::move(other.values);
			return *this;
		}

		auto begin() const { return values.begin(); }

		auto end() const { return values.end(); }

		std::size_t size() const { return values.size(); }
	};

	auto graph = g::implicit_graph(4, [](g::vertex_id v) { return row(v); });
	auto view = g::bfs(graph, 0);
	{
		auto cursor = view.begin();
		++cursor;
		REQUIRE((*cursor).vertex == 1);
	}
	std::vector<g::vertex_id> remaining;
	for (auto node : view.rest()) remaining.push_back(node.vertex);
	REQUIRE(remaining == std::vector<g::vertex_id>{1, 2, 3});
}

TEST_CASE("BFS clones views with copy-constructible rows without copy assignment", "[graph]") {
	struct row {
		std::vector<g::vertex_id> values;
		row() = default;

		explicit row(g::vertex_id v) {
			if (v < 3) values.push_back(v + 1);
		}

		row(row const &) = default;
		row(row &&) = default;
		row &operator=(row const &) = delete;
		row &operator=(row &&) = default;

		auto begin() const { return values.begin(); }

		auto end() const { return values.end(); }

		std::size_t size() const { return values.size(); }
	};

	auto graph = g::implicit_graph(4, [](g::vertex_id v) { return row(v); });
	auto view = g::bfs(graph, 0);
	static_assert(!std::copyable<decltype(view)>);
	for (auto node : view)
		if (node.vertex == 1) break;
	auto copy = view.clone();
	view = copy.clone();
	std::vector<g::vertex_id> remaining;
	for (auto node : copy.rest()) remaining.push_back(node.vertex);
	REQUIRE(remaining == std::vector<g::vertex_id>{1, 2, 3});
	REQUIRE((*view.rest().begin()).vertex == 1);
}

TEST_CASE("BFS owned queue fills its reservation across levels and duplicate seeds", "[graph]") {
	constexpr g::vertex_id n = 129;
	std::vector<g::arc<>> arcs;
	for (g::vertex_id v = 0; v < n; ++v) {
		arcs.push_back({v, v});
		arcs.push_back({v, (v + 1) % n});
		arcs.push_back({v, (v + 1) % n});
	}
	g::csr<g::vertex_id> const graph(n, arcs);
	auto view = g::bfs(graph, 0);
	for (int run = 0; run < 3; ++run) {
		g::vertex_id count = 0;
		for (auto node : view) {
			REQUIRE(node.vertex == count);
			REQUIRE(node.parent == (count ? count - 1 : 0));
			REQUIRE(node.depth == count);
			if (++count == 65 && run == 0) break;
		}
		REQUIRE(count == (run == 0 ? 65 : n));
	}
	std::vector<g::vertex_id> sources;
	for (g::vertex_id v = 0; v < n; ++v) {
		sources.push_back(v);
		sources.push_back(v);
	}
	view.restart(sources);
	g::vertex_id count = 0;
	for (auto node : view) {
		REQUIRE(node.vertex == count++);
		REQUIRE(node.parent == node.vertex);
		REQUIRE(node.depth == 0);
	}
	REQUIRE(count == n);
	REQUIRE(view.rest().empty());
}

TEST_CASE("BFS generated scans survive view clones and moves mid-row", "[graph]") {
	std::array<unsigned, 9> generated{};
	auto graph = g::implicit_graph(9, [&](g::vertex_id u) {
		++generated[u];
		atl::static_vector<g::vertex_id, 4> row;
		row.push_back(u);
		if (u + 1 < 9) row.push_back(u + 1);
		if (u + 3 < 9) row.push_back(u + 3);
		row.push_back(u);
		return row;
	});
	auto view = g::bfs(graph, 0);
	{
		auto cursor = view.begin();
		++cursor;
		REQUIRE((*cursor).vertex == 1);
	}
	auto const before_copy = generated;
	auto copy = view.clone();
	auto moved = std::move(copy);
	auto assigned = g::bfs(graph, 8);
	assigned = moved.clone();
	auto move_assigned = g::bfs(graph, 8);
	move_assigned = std::move(assigned);
	REQUIRE(generated == before_copy);

	auto suffix = [](auto &remaining) {
		std::vector<std::array<g::vertex_id, 3>> nodes;
		for (auto node : remaining.rest()) nodes.push_back({node.vertex, node.parent, node.depth});
		return nodes;
	};
	auto const expected = suffix(view);
	REQUIRE(suffix(moved) == expected);
	REQUIRE(suffix(move_assigned) == expected);
	REQUIRE(expected.front() == std::array<g::vertex_id, 3>{1, 0, 1});
	REQUIRE(expected[1] == std::array<g::vertex_id, 3>{3, 0, 1});
	REQUIRE(generated[0] == 1); // The partially scanned row was copied, never regenerated.

	// Completed and unseeded scans also have valid copy/move representations.
	auto completed = view.clone();
	auto completed_move = std::move(completed);
	REQUIRE(completed_move.rest().empty());
	std::array<g::vertex_id, 0> sources{};
	auto empty = g::bfs(graph, sources);
	empty.finish();
	auto empty_copy = empty.clone();
	auto empty_move = std::move(empty_copy);
	REQUIRE(empty_move.rest().empty());
}

namespace {
	constexpr bool generated_bfs_view_transfer() {
		auto graph = g::implicit_graph(5, [](g::vertex_id v) {
			atl::static_vector<g::vertex_id, 4> row;
			row.push_back(v);
			if (v + 1 < 5) row.push_back(v + 1);
			if (v + 2 < 5) row.push_back(v + 2);
			return row;
		});
		auto view = g::bfs(graph, 0);
		{
			auto cursor = view.begin();
			++cursor;
		}
		auto copy = view.clone();
		auto moved = std::move(copy);
		auto assigned = g::bfs(graph, 4);
		assigned = moved.clone();
		view = std::move(assigned);
		g::vertex_id expected = 1;
		for (auto node : view.rest()) {
			if (node.vertex != expected++) return false;
			if (node.depth != (node.vertex + 1) / 2) return false;
		}
		return expected == 5;
	}

	static_assert(generated_bfs_view_transfer());
}

namespace {
	constexpr bool dfs_cursor_roundtrip() {
		std::vector<std::vector<g::vertex_id>> const rows{{1, 4}, {2}, {3}, {}, {5}, {}};
		auto view = g::dfs(rows, 0);
		{
			auto stale = view.begin();
			++stale;
			++stale;			 // The private path allocation has grown twice.
			auto shared = stale; // Restart requires publishing the private cursor first.
			{
				auto fresh = view.begin(); // Invalidates stale, including its old buffer pointer.
				++fresh;
				stale = {}; // Destroying an invalidated iterator cannot release fresh's private cursor.
				if ((*fresh).vertex != 1) return false;
			}
		}
		if ((*view.rest().begin()).vertex != 1) return false;
		{
			auto cursor = view.begin();
			++cursor;
			auto moved = std::move(cursor);
			if (cursor != view.end() || (*moved).vertex != 1) return false;
			auto copy = moved;
			++copy;
			if ((*moved).vertex != 2 || (*copy).parent != 1 || (*copy).depth != 2) return false;
			view.restart(4); // Invalidates shared copies as well.
			copy = {};
			moved = {};
		}
		if ((*view.rest().begin()).vertex != 4) return false;
		view.finish();
		auto copied_view = view.clone();
		if (!copied_view.rest().empty() || !copied_view.reachable(5)) return false;
		copied_view.restart(0).finish();
		return copied_view.reachable(3) && !view.reachable(3);
	}

	static_assert(dfs_cursor_roundtrip());

	constexpr bool dfs_shared_view_copies() {
		std::vector<std::vector<g::vertex_id>> const rows{{1, 4}, {2}, {3}, {}, {5}, {}};
		auto view = g::dfs(rows, 0);
		auto cursor = view.begin();
		++cursor;
		++cursor;
		auto shared = cursor;
		auto copied = view.clone();
		if ((*copied.rest().begin()).vertex != 2 || (*cursor).vertex != 2) return false;
		copied.finish();
		if (!copied.reachable(5) || view.reachable(5)) return false;
		auto moved = std::move(view);
		cursor = {}; // Moving the view invalidates the old shared iterator.
		if ((*moved.rest().begin()).vertex != 2) return false;
		auto target = g::dfs(rows, 4);
		auto old = target.begin();
		auto old_copy = old;
		target = moved.clone();
		old = {}; // Assignment invalidates the destination's shared iterator.
		if ((*target.rest().begin()).vertex != 2) return false;
		auto live = moved.rest().begin();
		++live;
		auto live_copy = live;
		target = std::move(moved);
		live = {};
		return (*target.rest().begin()).vertex == 3;
	}

	static_assert(dfs_shared_view_copies());

}

TEST_CASE("DFS private cursors publish, share, move and invalidate safely", "[graph][constexpr]") {
	REQUIRE(dfs_cursor_roundtrip());
	REQUIRE(dfs_shared_view_copies());
}

TEST_CASE("DFS asserts private view operations and allows marker queries", "[graph]") {
	std::vector<std::vector<g::vertex_id>> const rows{{1}, {2}, {}};
	auto check = [&](auto action) {
		REQUIRE(atl_test::aborts([&] {
			auto view = g::dfs(rows, 0);
			auto cursor = view.begin();
			++cursor;
			REQUIRE(view.reachable(1));
			action(view);
		}));
	};
	check([](auto &view) { (void)view.rest(); });
	check([](auto &view) { view.finish(); });
	check([](auto &view) { std::move(view).finish(); });
	check([](auto &view) { (void)view.begin(); });
	check([](auto &view) { view.restart(1); });
	check([](auto &view) { view.restart(std::array<g::vertex_id, 2>{1, 2}); });
	check([](auto &view) { auto copy = view.clone(); });
	check([](auto &view) { auto moved = std::move(view); });
	check([&](auto &view) { auto target = g::dfs(rows, 0); target = view.clone(); });
	check([&](auto &view) { auto target = g::dfs(rows, 0); target = std::move(view); });
	check([&](auto &view) { auto source = g::dfs(rows, 0); view = source.clone(); });
	check([&](auto &view) { auto source = g::dfs(rows, 0); view = std::move(source); });
	check([&](auto &view) { auto source = g::dfs(rows, 0); source.finish(); view = source.clone(); });
	check([&](auto &view) { auto source = g::dfs(rows, 0); source.finish(); view = std::move(source); });
	check([](auto &view) { auto &alias = view; view = alias.clone(); });
	check([](auto &view) { auto &alias = view; view = std::move(alias); });
}

TEST_CASE("DFS generated rows stay stable through yields and shared cursor copies", "[graph]") {
	struct move_only_row {
		std::array<g::vertex_id, 3> edges{};
		move_only_row() = default;

		explicit move_only_row(g::vertex_id v) : edges{v, (v + 1) % 6, (v + 2) % 6} {}

		move_only_row(move_only_row const &) = delete;
		move_only_row &operator=(move_only_row const &) = delete;
		move_only_row(move_only_row &&) = default;
		move_only_row &operator=(move_only_row &&) = default;

		auto begin() const { return edges.begin(); }

		auto end() const { return edges.end(); }

		auto size() const { return edges.size(); }
	};

	auto generated = g::implicit_graph(6, [](g::vertex_id v) { return move_only_row(v); });
	auto view = g::dfs(generated, 0);
	{
		auto cursor = view.begin();
		++cursor;
		auto copy = cursor;
		++copy;
		REQUIRE((*cursor).vertex == 2);
		REQUIRE((*cursor).parent == 1);
		REQUIRE((*cursor).depth == 2);
		auto snapshot = view.clone(); // Rebuild a deterministic generated row for the explicit snapshot.
		REQUIRE((*snapshot.rest().begin()).vertex == 2);
		snapshot.finish();
		REQUIRE(snapshot.reachable(5));
		REQUIRE_FALSE(view.reachable(5));
	}
	std::vector<g::vertex_id> rest;
	for (auto node : view.rest()) rest.push_back(node.vertex);
	REQUIRE(rest == std::vector<g::vertex_id>{2, 3, 4, 5});
}

namespace {
	bool dfs_fail_array = false;

	struct dfs_allocation_failure {};
}

// DFS frames use array new; Catch2 and the graph's vectors use scalar new.
void *operator new[](std::size_t size) {
	if (dfs_fail_array) {
		dfs_fail_array = false;
		throw dfs_allocation_failure{};
	}
	return ::operator new(size);
}

void operator delete[](void *data) noexcept { ::operator delete(data); }

void operator delete[](void *data, std::size_t) noexcept { ::operator delete(data); }

TEST_CASE("DFS frame growth failure preserves ownership and ends external traversal", "[graph]") {
	std::vector<std::vector<g::vertex_id>> rows(70);
	for (g::vertex_id v = 0; v + 1 < rows.size(); ++v) rows[v] = {v, v + 1, v + 1};
	for (bool shared : {false, true}) {
		g::epoch_marker marks(rows.size());
		auto view = g::dfs(rows, 0, marks);
		{
			auto cursor = view.begin();
			for (int i = 0; i < 15; ++i) ++cursor;
			auto run = [&](auto &it) {
				dfs_fail_array = true;
				REQUIRE_THROWS_AS(++it, dfs_allocation_failure);
				REQUIRE_FALSE(dfs_fail_array);
				REQUIRE(it == view.end());
				REQUIRE(view.reachable(16)); // Caller marks survive the failed frame allocation.
				if (!shared) REQUIRE(atl_test::aborts([&] { (void)view.rest(); }));
				auto copy = it;
				REQUIRE(copy == view.end());
				REQUIRE(view.rest().empty());
			};
			if (shared) {
				auto copy = cursor;
				run(copy);
			} else
				run(cursor);
		}
		REQUIRE(view.rest().empty());
		marks.next_run();
		std::size_t count = 0;
		for (auto node : view) {
			REQUIRE(node.vertex == count);
			REQUIRE(node.parent == (count ? count - 1 : 0));
			REQUIRE(node.depth == count);
			++count;
		}
		REQUIRE(count == rows.size());
	}
	// The failing cursor can also unwind immediately, publishing the parent scan.
	auto owned = g::dfs(rows, 0);
	REQUIRE_THROWS_AS(([&] { auto cursor = owned.begin(); dfs_fail_array = true; ++cursor; }()), dfs_allocation_failure);
	REQUIRE((*owned.rest().begin()).vertex == 0);
	owned.restart(0).finish();
	REQUIRE(owned.reachable(69));
}

TEST_CASE("DFS throwing generated row can unwind and restart", "[graph]") {
	bool fail = false;
	auto graph = g::implicit_graph(5, [&](g::vertex_id v) {
		if (fail && v == 2) throw v;
		return std::array{v, v == 4 ? v : v + 1};
	});
	auto view = g::dfs(graph, 0);
	REQUIRE_THROWS_AS(([&] { auto cursor = view.begin(); ++cursor; fail = true; ++cursor; }()), g::vertex_id);
	fail = false;
	view.restart(0).finish();
	for (g::vertex_id v = 0; v < 5; ++v) REQUIRE(view.reachable(v));
}

TEST_CASE("DFS assignment from an unstarted view safely invalidates shared iterators", "[graph][constexpr]") {
	auto check = []() constexpr {
		std::vector<std::vector<g::vertex_id>> const rows{{1}, {2}, {}};
		for (bool move : {false, true}) {
			for (bool begin_again : {false, true}) {
				auto view = g::dfs(rows, 0);
				// Repeat replacement so the generation must survive every re-emplacement.
				for (int repetition = 0; repetition < 3; ++repetition) {
					auto stale = view.begin();
					auto shared = stale;
					auto unstarted = g::dfs(rows, 0);
					if (move)
						view = std::move(unstarted);
					else
						view = unstarted.clone();
					if (begin_again) {
						auto fresh = view.begin();
						++fresh;
						stale = {};
						shared = {};
						if (!std::is_constant_evaluated()
							&& !atl_test::aborts([&] { (void)view.rest(); })) return false;
						if ((*fresh).vertex != 1) return false;
					}
				}
				if (begin_again && (*view.rest().begin()).vertex != 1) return false;
			}
		}
		return true;
	};
	STATIC_REQUIRE(check());
	REQUIRE(check());
}

TEST_CASE("DFS initial frame failure rolls back retained state and preserves external marks", "[graph]") {
	namespace g = atl::graph;
	std::array<std::array<g::vertex_id, 1>, 3> const rows{{{1}, {2}, {2}}};
	for (bool use_rest : {false, true}) {
		for (bool clear_marks : {false, true}) {
			g::epoch_marker marks(rows.size());
			auto view = g::dfs(rows, 0, marks);
			dfs_fail_array = true;
			REQUIRE_THROWS_AS(view.begin(), dfs_allocation_failure);
			REQUIRE_FALSE(dfs_fail_array);
			REQUIRE(marks.visited(0));
			REQUIRE(view.reachable(0));
			REQUIRE_FALSE(marks.visited(1));
			if (clear_marks) marks.next_run();
			std::vector<g::vertex_id> visited;
			auto consume = [&](auto &&range) {
				for (auto node : range) visited.push_back(node.vertex);
			};
			if (use_rest)
				consume(view.rest());
			else
				consume(view);
			if (clear_marks)
				REQUIRE(visited == std::vector<g::vertex_id>{0, 1, 2});
			else
				REQUIRE(visited.empty());
		}
	}
}

TEST_CASE("DFS initial owned frame failure discards marks and permits retry", "[graph]") {
	namespace g = atl::graph;
	std::array<std::array<g::vertex_id, 1>, 3> const rows{{{1}, {2}, {2}}};
	auto view = g::dfs(rows, 0);
	dfs_fail_array = true;
	REQUIRE_THROWS_AS(view.begin(), dfs_allocation_failure);
	REQUIRE_FALSE(dfs_fail_array);
	REQUIRE_FALSE(view.reachable(0));
	std::vector<g::vertex_id> visited;
	for (auto node : view) visited.push_back(node.vertex);
	REQUIRE(visited == std::vector<g::vertex_id>{0, 1, 2});
}

TEST_CASE("DFS rejects use of iterators invalidated by begin or restart", "[graph]") {
	std::vector<std::vector<g::vertex_id>> const rows{{1}, {2}, {}};
	for (bool restart : {false, true}) {
		auto check = [&](auto action) {
			REQUIRE(atl_test::aborts([&] {
				auto view = g::dfs(rows, 0);
				auto stale = view.begin();
				auto shared = stale;
				if (restart)
					view.restart(1);
				else
					(void)view.begin();
				action(stale);
			}));
		};
		check([](auto &cursor) { (void)*cursor; });
		check([](auto &cursor) { ++cursor; });
		check([](auto &cursor) { (void)(cursor == std::default_sentinel); });
		check([](auto &cursor) { auto copy = cursor; });
	}
}

namespace {
	struct audit_throwing_marker {
		bool marked = true;
		bool fail = false;

		bool try_visit(g::vertex_id) {
			if (std::exchange(fail, false)) throw 42;
			return !std::exchange(marked, true);
		}
	};

	struct audit_bool {
		bool fresh;

		operator bool() const { return fresh; }

		bool operator!() const { return fresh; }
	};

	struct audit_marker {
		bool seen = false;
		audit_marker *redirect = nullptr;

		audit_marker *operator&() { return redirect; }

		audit_bool try_visit(g::vertex_id) { return {!std::exchange(seen, true)}; }

		audit_bool visited(g::vertex_id) const { return {seen}; }
	};

	struct audit_mutable_marker {
		bool try_visit(g::vertex_id &) { return true; }
	};

	struct audit_conflicting_marker {
		void try_visit(g::vertex_id &) {}

		bool try_visit(g::vertex_id const &) { return true; }
	};

	struct audit_bad_query {
		bool try_visit(g::vertex_id) { return true; }

		void visited(g::vertex_id) const {}
	};

	template<typename T>
	concept audit_has_reachable = requires(T const &view) { view.reachable(g::vertex_id{}); };

	struct audit_immovable_init {
		audit_immovable_init() = default;
		audit_immovable_init(audit_immovable_init const &) = default;
		audit_immovable_init(audit_immovable_init &&) = delete;

		int operator()(g::visit) const { return 1; }
	};

	struct audit_fold {
		void operator()(int &parent, int child, g::visit, g::visit, g::vertex_id const &) const { parent += child; }
	};

	template<typename Init, typename Fold>
	concept audit_can_fold = requires(std::vector<std::vector<g::vertex_id>> const &rows, Init &init, Fold &fold) {
		g::dfs_fold(rows, 0, init, fold);
	};

	void audit_completed(g::vertex_id, g::vertex_id) {}

	struct audit_throwing_end {
		static inline bool armed = false;
		audit_throwing_end() = default;

		audit_throwing_end(audit_throwing_end const &) {
			if (armed) throw 42;
		}

		audit_throwing_end(audit_throwing_end &&) noexcept = default;
		audit_throwing_end &operator=(audit_throwing_end const &) noexcept = default;
		audit_throwing_end &operator=(audit_throwing_end &&) noexcept = default;

		friend bool operator==(g::vertex_id const *it, audit_throwing_end const &) { return it == nullptr; }
	};

	struct audit_unsized_row {
		g::vertex_id const *begin() const { return nullptr; }

		audit_throwing_end end() const { return {}; }
	};
}

TEST_CASE("traversal restart recovers from a throwing external marker", "[graph]") {
	std::vector<std::vector<g::vertex_id>> rows(1);
	auto check = [](auto view, auto &marks) {
		view.restart(0);
		marks.marked = false;
		marks.fail = true;
		REQUIRE_THROWS_AS(view.restart(0), int);
		{
			auto cursor = view.begin();
			REQUIRE(cursor != view.end());
			REQUIRE((*cursor).vertex == 0);
		}
		marks.marked = false;
		view.restart(0).finish();
		REQUIRE(marks.marked);
	};
	audit_throwing_marker bfs_marks, dfs_marks;
	check(g::bfs(rows, 0, bfs_marks), bfs_marks);
	check(g::dfs(rows, 0, dfs_marks), dfs_marks);
}

TEST_CASE("traversal owned marks survive allocation failures on reseeding and growth", "[graph]") {
	std::vector<std::vector<g::vertex_id>> rows(2048);
	rows[0] = {1};
	auto breadth = g::bfs(rows, std::array<g::vertex_id, 0>{});
	breadth.finish();
	dfs_fail_array = true;
	REQUIRE_THROWS_AS(breadth.restart(0), dfs_allocation_failure);
	std::size_t count = 0;
	for ([[maybe_unused]] auto node : breadth.restart(0)) ++count;
	REQUIRE(count == 2);
	auto depth = g::dfs(rows, 0);
	{
		auto cursor = depth.begin();
		dfs_fail_array = true;
		REQUIRE_THROWS_AS(++cursor, dfs_allocation_failure);
	}
	count = 0;
	for ([[maybe_unused]] auto node : depth.restart(0)) ++count;
	REQUIRE(count == 2);
}

TEST_CASE("traversal views are move-only with independent explicit clones and empty moved sources", "[graph]") {
	std::vector<std::vector<g::vertex_id>> rows{{1}, {2}, {}};
	auto check = [](auto view) {
		static_assert(std::ranges::view<decltype(view)>);
		static_assert(!std::copy_constructible<decltype(view)>);
		static_assert(!std::is_copy_assignable_v<decltype(view)>);
		{
			auto cursor = view.begin();
			++cursor;
		}
		auto snapshot = view.clone();
		snapshot.finish();
		REQUIRE(snapshot.reachable(2));
		REQUIRE_FALSE(view.reachable(2));
		auto moved = std::move(view);
		REQUIRE(view.begin() == view.end());
		view.restart(0).finish();
		REQUIRE(view.reachable(2));
		view = std::move(moved);
		REQUIRE(moved.begin() == moved.end());
		moved.restart(std::array<g::vertex_id, 1>{1}).finish();
		REQUIRE(moved.reachable(2));
		REQUIRE_FALSE(moved.reachable(0));
		auto pipeline = view.clone() | std::views::take(1);
		REQUIRE(std::ranges::distance(pipeline) == 1);
	};
	check(g::bfs(rows, 0));
	check(g::dfs(rows, 0));
	g::dense_marker marks(64);
	marks.try_visit(63);
	auto moved_marks = std::move(marks);
	REQUIRE(g::detail::search_view_test_access::marker_size(marks) == 0);
	marks.reset();
	marks = g::dense_marker(1);
	REQUIRE(marks.try_visit(0));
	REQUIRE(moved_marks.visited(63));
	marks = std::move(moved_marks);
	REQUIRE(g::detail::search_view_test_access::marker_size(moved_marks) == 0);
	REQUIRE(marks.visited(63));
}

TEST_CASE("traversals use actual object addresses and boolean conversions", "[graph]") {
	struct graph : std::vector<std::vector<g::vertex_id>> {
		graph() : std::vector<std::vector<g::vertex_id>>(1) {}

		graph const *operator&() const { return nullptr; }
	} rows;

	auto check = [&](auto make) {
		audit_marker marks, redirected;
		marks.redirect = std::addressof(redirected);
		auto view = make(rows, marks);
		view.finish();
		REQUIRE(view.reachable(0));
		REQUIRE(marks.seen);
		REQUIRE_FALSE(redirected.seen);
	};
	check([](auto const &net, auto &marks) { return g::bfs(net, 0, marks); });
	check([](auto const &net, auto &marks) { return g::dfs(net, 0, marks); });
	audit_marker marks;
	int entered = 0;
	g::dfs_visit(rows, 0, marks, [&](g::vertex_id, uint32, g::vertex_id, uint32) { ++entered; }, g::skip, g::skip);
	REQUIRE(entered == 1);

	struct vertex_marker {
		std::array<bool, 2> seen{};

		audit_bool try_visit(g::vertex_id v) { return {!std::exchange(seen[v], true)}; }
	};

	std::vector<std::vector<g::vertex_id>> edges{{1}, {}};
	std::array<g::vertex_id, 2> roots{0, 1};
	vertex_marker breadth_marks, depth_marks, event_marks;
	std::size_t count = 0;
	for ([[maybe_unused]] auto node : g::bfs(edges, roots, breadth_marks)) ++count;
	REQUIRE(count == 2);
	count = 0;
	for ([[maybe_unused]] auto node : g::dfs(edges, roots, depth_marks)) ++count;
	REQUIRE(count == 2);
	entered = 0;
	g::dfs_visit(edges, 0, event_marks, [&](g::vertex_id, uint32, g::vertex_id, uint32) { ++entered; }, g::skip, g::skip);
	REQUIRE(entered == 2);
}

TEST_CASE("traversal constraints match marker queries and forwarded callbacks", "[graph]") {
	using rows_type = std::vector<std::vector<g::vertex_id>>;
	STATIC_REQUIRE_FALSE(g::visit_marker<audit_mutable_marker>);
	STATIC_REQUIRE_FALSE(g::visit_marker<audit_conflicting_marker>);
	STATIC_REQUIRE_FALSE(audit_has_reachable<g::bfs_view<rows_type, audit_bad_query>>);
	STATIC_REQUIRE_FALSE(audit_has_reachable<g::dfs_view<rows_type, audit_bad_query>>);
	STATIC_REQUIRE_FALSE(audit_can_fold<audit_immovable_init, audit_fold>);
	rows_type rows(1);
	g::dfs_visit(rows, 0, g::events(audit_completed));
	g::dfs_visit(rows, 0, g::events(&audit_completed));
}

TEST_CASE("DFS handles a sentinel whose copy constructor can throw", "[graph]") {
	std::vector<audit_unsized_row> rows(2);
	auto view = g::dfs(rows, std::array<g::vertex_id, 2>{0, 1});
	auto cursor = view.begin();
	audit_throwing_end::armed = true;
	// The shared path does not need to copy-construct its scan.
	REQUIRE_NOTHROW(++cursor);
	REQUIRE((*cursor).vertex == 1);
	audit_throwing_end::armed = false;
}

TEST_CASE("traversal iterator generations cross the 32-bit boundary", "[graph]") {
	std::vector<std::vector<g::vertex_id>> rows(1);
	auto check = [](auto view) {
		using access = g::detail::search_view_test_access;
		{
			auto cursor = view.begin();
			auto shared = cursor;
			access::before_32bit_wrap(view);
			(void)view.begin();
		}
		REQUIRE(access::cursor_count(view) == 0);
		REQUIRE(access::generation(view) == (uint64(1) << 32));
	};
	check(g::bfs(rows, 0));
	check(g::dfs(rows, 0));
}

TEST_CASE("DFS scans every supplied source including duplicates", "[graph]") {
	struct marker {
		std::size_t calls = 0;

		bool try_visit(g::vertex_id) { return ++calls == 1; }
	} marks;

	std::vector<std::vector<g::vertex_id>> rows(1);
	std::vector<g::vertex_id> sources(1024, 0);
	g::dfs(rows, sources, marks).finish();
	REQUIRE(marks.calls == sources.size());
}

TEST_CASE("owned epoch and hash markers remain empty and usable after moves", "[graph]") {
	g::epoch_marker epochs(2);
	epochs.try_visit(1);
	auto moved_epochs = std::move(epochs);
	REQUIRE(g::detail::search_view_test_access::marker_size(epochs) == 0);
	epochs.next_run();
	epochs = g::epoch_marker(2);
	epochs = std::move(moved_epochs);
	REQUIRE(g::detail::search_view_test_access::marker_size(moved_epochs) == 0);
	REQUIRE(epochs.visited(1));
	g::hash_marker hashed;
	hashed.try_visit(1);
	auto moved_hash = std::move(hashed);
	REQUIRE(g::detail::search_view_test_access::marker_size(hashed) == 0);
	REQUIRE(hashed.try_visit(1));
	hashed = std::move(moved_hash);
	REQUIRE(g::detail::search_view_test_access::marker_size(moved_hash) == 0);
	REQUIRE(moved_hash.try_visit(2));
	REQUIRE(hashed.visited(1));
}

TEST_CASE("traversal views keep borrowed marker semantics across clones and moves", "[graph]") {
	std::vector<std::vector<g::vertex_id>> rows{{1}, {}};
	auto check = [&](auto make) {
		g::epoch_marker marks(rows.size());
		auto view = make(marks);
		auto snapshot = view.clone();
		snapshot.finish();
		REQUIRE(view.reachable(1));
		auto moved = std::move(view);
		REQUIRE(view.begin() == view.end());
		REQUIRE(view.reachable(1));
		marks.next_run();
		REQUIRE_FALSE(view.reachable(1));
		view.restart(0).finish();
		REQUIRE(view.reachable(1));
	};
	check([&](auto &marks) { return g::bfs(rows, 0, marks); });
	check([&](auto &marks) { return g::dfs(rows, 0, marks); });
}

TEST_CASE("a traversal view must outlive its private cursor", "[graph]") {
	REQUIRE(atl_test::aborts([] {
		std::vector<std::vector<g::vertex_id>> rows(1);
		auto cursor = g::bfs(rows, 0).begin();
		(void)cursor;
	}));
}

TEST_CASE("traversal clones keep an independent multi-source list", "[graph]") {
	std::vector<std::vector<g::vertex_id>> rows(3);
	std::vector<g::vertex_id> roots(4096, 0);
	roots.back() = 2;
	auto check = [](auto view) {
		{
			auto cursor = view.begin();
			REQUIRE((*cursor).vertex == 0);
		}
		auto snapshot = view.clone();
		view.restart(1).finish();
		snapshot.finish();
		REQUIRE(snapshot.reachable(0));
		REQUIRE(snapshot.reachable(2));
		REQUIRE_FALSE(snapshot.reachable(1));
		REQUIRE(view.reachable(1));
		REQUIRE_FALSE(view.reachable(2));
	};
	check(g::bfs(rows, roots));
	check(g::dfs(rows, roots));
}

// Re-audit 3-1.8.
namespace reaudit_traversal_8 {

	namespace ag = atl::graph;
	using V = decltype(ag::visit::vertex);
	using G = std::vector<std::vector<V>>;
	using N = std::remove_cv_t<decltype(ag::skip)>;

	namespace user {
		int calls = 0;

		struct Enter {
			void operator()(V, V, V, V) const { ++calls; }
		};

		void dfs_visit(G const &, V, ag::dense_marker &,
					   Enter, N, N) {}

		void dfs_visit(G const &, V, Enter, N, N) {}

		void dfs_visit(G const &, ag::dense_marker &, Enter, N, N) {}

		void dfs_visit(G const &, Enter, N, N) {}

		struct Init {
			int operator()(ag::visit) const { return 1; }
		};

		struct Fold {
			void operator()(int &, int, ag::visit,
							ag::visit, V const &) const {}
		};

		int dfs_fold(G const &, V, Init, Fold,
					 ag::detail::fold_no_finalize) {
			return -1;
		}
	}

}

TEST_CASE("DFS event and fold forwarding resists ADL", "[graph][reaudit]") {
	using namespace reaudit_traversal_8;

	G rows(1);
	user::calls = 0;
	ag::dfs_visit(rows, V{0}, user::Enter{}, ag::skip, ag::skip);
	int result = ag::dfs_fold(rows, V{0}, user::Init{}, user::Fold{});

	REQUIRE(user::calls == 1);
	REQUIRE(result == 1);
	ag::dfs_visit(rows, user::Enter{}, ag::skip, ag::skip);
	ag::dfs_visit(rows, V{0}, ag::events(user::Enter{}));
	ag::dense_marker marks(1);
	ag::dfs_visit(rows, V{0}, marks, ag::events(user::Enter{}));
	ag::dfs_visit(rows, ag::events(user::Enter{}));
	marks.reset();
	ag::dfs_visit(rows, marks, ag::events(user::Enter{}));
	REQUIRE(user::calls == 6);
}

// Re-audit 3-1.14.
namespace reaudit_traversal_14 {

	namespace ag = atl::graph;
	using V = decltype(ag::visit::vertex);

	struct Init {
		Init() = default;
		explicit Init(Init &&) = default;
		Init(Init const &) = delete;

		int operator()(ag::visit) const { return 1; }
	};

	static_assert(std::constructible_from<Init, Init &&>);

}

TEST_CASE("DFS folds forward explicitly movable callbacks", "[graph][reaudit]") {
	using namespace reaudit_traversal_14;

	std::vector<std::vector<V>> rows(1);

	auto fold = [](int &, int, ag::visit,
				   ag::visit, V const &) {};

	int x = ag::dfs_fold(rows, V{0}, Init{}, fold);
	REQUIRE(x == 1);
}

// Re-audit 3-1.15.
namespace reaudit_traversal_15 {

	namespace ag = atl::graph;
	using V = decltype(ag::visit::vertex);

	struct Marker {
		bool try_visit(V) { return false; }

		bool visited(V) const { return true; }

		bool visited(V) = delete;
	};

	static_assert(ag::visit_marker<Marker>);

}

TEST_CASE("traversal reachability calls const marker queries", "[graph][reaudit]") {
	using namespace reaudit_traversal_15;

	std::vector<std::vector<V>> rows(1);
	Marker m;
	auto s = ag::bfs(rows, V{0}, m);

	static_assert(requires { s.reachable(0); });
	REQUIRE(s.reachable(0));
	auto d = ag::dfs(rows, V{0}, m);
	REQUIRE(d.reachable(0));
	s.finish();
	d.finish();
	REQUIRE(s.reachable(0));
	REQUIRE(d.reachable(0));
}

namespace traversal_reaudit {
	using V = g::vertex_id;

	// Standard ranges access rejects these member iterators and uses the ADL range.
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

	static_assert(std::ranges::input_range<roots const>);

	struct marker : g::dense_marker {
		marker() : g::dense_marker(3) {}
	};

	using graph = std::vector<std::vector<V>>;
	using breadth = g::bfs_view<graph, marker>;
	using depth = g::dfs_view<graph, marker>;
	inline breadth *fake_breadth = nullptr;
	inline depth *fake_depth = nullptr;

	breadth *operator&(breadth &) { return fake_breadth; }

	depth *operator&(depth &) { return fake_depth; }

	struct row : std::array<V, 1> {
		row() = default;
		row(row &&) = delete;
		row &operator=(row &&) = default;
	};

	struct generated {
		std::size_t vertex_count() const { return 1; }

		row out_edges(V) const { return {}; }
	};
}

TEST_CASE("traversal source range failures leave consecutive starts empty", "[graph][reaudit]") {
	std::vector<std::vector<g::vertex_id>> rows(3);
	auto bad = std::views::iota(g::vertex_id(1), g::vertex_id(3))
			 | std::views::transform([](g::vertex_id v) { if (v == 2) throw 7; return v; });
	auto check = [&](auto make) {
		for (bool started : {false, true}) {
			auto view = make();
			if (started) view.finish();
			REQUIRE_THROWS_AS(view.restart(bad), int);
			for (int attempt = 0; attempt < 2; ++attempt) {
				REQUIRE(view.begin() == view.end());
				for (g::vertex_id v = 0; v < rows.size(); ++v) REQUIRE_FALSE(view.reachable(v));
			}
			REQUIRE(view.rest().empty());
			view.restart(std::array<g::vertex_id, 1>{2}).finish();
			REQUIRE(view.reachable(2));
			view.restart(0).finish();
			REQUIRE(view.reachable(0));
		}
	};
	check([&] { return g::bfs(rows, 0); });
	check([&] { return g::dfs(rows, std::array<g::vertex_id, 1>{0}); });
	auto check_external = [&](auto make) {
		g::dense_marker marks(rows.size());
		auto view = make(marks);
		view.finish();
		REQUIRE_THROWS_AS(view.restart(bad), int);
		for (int attempt = 0; attempt < 2; ++attempt) {
			REQUIRE(view.begin() == view.end());
			for (g::vertex_id v = 0; v < rows.size(); ++v) {
				REQUIRE(marks.visited(v) == (v == 0));
				REQUIRE(view.reachable(v) == marks.visited(v));
			}
		}
		view.restart(2).finish();
		REQUIRE(marks.visited(2));
	};
	check_external([&](auto &marks) { return g::bfs(rows, 0, marks); });
	check_external([&](auto &marks) { return g::dfs(rows, 0, marks); });
}

TEST_CASE("traversal sources follow standard range access in constructors and restarts", "[graph][reaudit]") {
	traversal_reaudit::graph rows(3);
	traversal_reaudit::roots sources;
	auto check = [&](auto view) {
		{
			auto cursor = view.begin();
			REQUIRE((*cursor).vertex == 1);
		}
		view.restart(sources);
		REQUIRE((*view.begin()).vertex == 1);
	};
	check(g::bfs(rows, sources));
	check(g::dfs(rows, sources));
	g::epoch_marker breadth_marks(3), depth_marks(3);
	auto check_external = [&](auto view, auto &marks) {
		{
			auto cursor = view.begin();
			REQUIRE((*cursor).vertex == 1);
		}
		marks.next_run();
		view.restart(sources);
		REQUIRE((*view.begin()).vertex == 1);
	};
	check_external(g::bfs(rows, sources, breadth_marks), breadth_marks);
	check_external(g::dfs(rows, sources, depth_marks), depth_marks);
}

TEST_CASE("traversal address-of overloads cannot intercept view or iterator operations", "[graph][reaudit]") {
	traversal_reaudit::graph rows(3);
	traversal_reaudit::marker breadth_marks, depth_marks;
	auto check = [](auto &a, auto &b, auto &fake) {
		fake = std::addressof(a);
		a = std::move(b);
		fake = nullptr;
		{
			auto cursor = a.begin();
			REQUIRE((*cursor).vertex == 1);
			auto moved = std::move(cursor);
			auto copied = moved;
			cursor = copied;
			moved = std::move(cursor);
			REQUIRE((*moved).vertex == 1);
		}
		fake = nullptr;
	};
	auto breadth = g::bfs(rows, 0, breadth_marks);
	auto other_breadth = g::bfs(rows, 1, breadth_marks);
	check(breadth, other_breadth, traversal_reaudit::fake_breadth);
	auto depth = g::dfs(rows, 0, depth_marks);
	auto other_depth = g::dfs(rows, 1, depth_marks);
	check(depth, other_depth, traversal_reaudit::fake_depth);
}

TEST_CASE("DFS moves a retained row with a deleted move constructor", "[graph][reaudit]") {
	traversal_reaudit::generated graph;
	auto view = g::dfs(graph, 0);
	view.restart(0);
	auto moved = std::move(view);
	REQUIRE(moved.reachable(0));
	moved.finish();
	REQUIRE(moved.reachable(0));
	view = std::move(moved);
	view.finish();
	REQUIRE(view.reachable(0));
}

TEST_CASE("BFS failed external queue growth abandons a coherent run", "[graph][reaudit]") {
	std::vector<std::vector<g::vertex_id>> rows{{1}, {}};
	for (bool shared : {false, true}) {
		g::dense_marker marks(2);
		auto view = g::bfs(rows, 0, marks);
		{
			auto cursor = view.begin();
			auto fail = [&](auto &position) {
				dfs_fail_array = true;
				REQUIRE_THROWS_AS(++position, dfs_allocation_failure);
				REQUIRE(position == view.end());
			};
			if (shared) {
				auto copy = cursor;
				fail(copy);
			} else
				fail(cursor);
		}
		REQUIRE(view.rest().empty());
		REQUIRE(marks.visited(0));
		REQUIRE(marks.visited(1));
		marks.reset();
		std::vector<g::vertex_id> order;
		for (auto node : view) order.push_back(node.vertex);
		REQUIRE(order == std::vector<g::vertex_id>{0, 1});
	}
}

TEST_CASE("DFS growth failure leaves no orphaned owned discovery", "[graph][reaudit]") {
	std::vector<std::vector<g::vertex_id>> rows{{1}, {2}, {}};
	for (bool shared : {false, true}) {
		auto view = g::dfs(rows, 0);
		{
			auto cursor = view.begin();
			auto fail = [&](auto &position) {
				dfs_fail_array = true;
				REQUIRE_THROWS_AS(++position, dfs_allocation_failure);
				REQUIRE_FALSE(view.reachable(1));
			};
			if (shared) {
				auto copy = cursor;
				fail(copy);
			} else
				fail(cursor);
		}
		view.finish();
		REQUIRE(view.reachable(1));
		REQUIRE(view.reachable(2));
		std::vector<g::vertex_id> order;
		for (auto node : view) order.push_back(node.vertex);
		REQUIRE(order == std::vector<g::vertex_id>{0, 1, 2});
	}
}

TEST_CASE("DFS initializes owned marks on a large sparsely reached domain", "[graph][reaudit]") {
	auto graph = g::implicit_graph(1048576, [](g::vertex_id) { return std::array<g::vertex_id, 0>{}; });
	auto view = g::dfs(graph, 0);
	view.finish();
	REQUIRE(view.reachable(0));
	REQUIRE_FALSE(view.reachable(1048575));
	std::size_t count = 0;
	for ([[maybe_unused]] auto node : view) ++count;
	REQUIRE(count == 1);
}

TEST_CASE("traversal source collection allocation failures empty the saved search", "[graph][reaudit]") {
	std::vector<std::vector<g::vertex_id>> rows(4);
	std::array<g::vertex_id, 3> sources{1, 2, 3};
	auto check = [&](auto make) {
		for (std::size_t allocation = 0; allocation < 3; ++allocation) {
			auto view = make();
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
				for (g::vertex_id v = 0; v < rows.size(); ++v) REQUIRE_FALSE(view.reachable(v));
			}
			view.restart(sources).finish();
			REQUIRE(view.reachable(3));
		}
	};
	check([&] { return g::bfs(rows, 0); });
	check([&] { return g::dfs(rows, 0); });
}

TEST_CASE("traversal source allocation failures preserve caller marks", "[graph][reaudit]") {
	std::vector<std::vector<g::vertex_id>> rows(4);
	std::array<g::vertex_id, 3> sources{1, 2, 3};
	auto check = [&](auto make) {
		for (std::size_t allocation = 0; allocation < 3; ++allocation) {
			g::dense_marker marks(rows.size());
			auto view = make(marks);
			view.finish();
			REQUIRE_THROWS_AS(([&] {
								  graph_copy_test::allocations_before_failure = allocation;
								  view.restart(sources);
							  }()),
							  std::bad_alloc);
			for (int attempt = 0; attempt < 2; ++attempt) {
				REQUIRE(view.begin() == view.end());
				for (g::vertex_id v = 0; v < rows.size(); ++v) {
					REQUIRE(marks.visited(v) == (v == 0));
					REQUIRE(view.reachable(v) == marks.visited(v));
				}
			}
			view.restart(sources).finish();
			REQUIRE(marks.visited(3));
		}
	};
	check([&](auto &marks) { return g::bfs(rows, 0, marks); });
	check([&](auto &marks) { return g::dfs(rows, 0, marks); });
}

TEST_CASE("DFS marked neighbours do not prepare another stack frame", "[graph][reaudit-b3]") {
	for (g::vertex_id n : {2u, 4u, 8u, 16u, 1024u, 65536u}) {
		std::vector<std::vector<g::vertex_id>> rows(n);
		for (g::vertex_id v = 0; v + 1 < n; ++v) rows[v].push_back(v + 1);
		for (g::vertex_id v = 1; v < n; ++v) rows[v].push_back(v - 1);
		g::dense_marker marks(n);
		auto view = g::dfs(rows, 0, marks);
		auto cursor = view.begin();
		for (g::vertex_id v = 1; v < n; ++v) ++cursor;
		dfs_fail_array = true;
		++cursor;
		bool const unused = std::exchange(dfs_fail_array, false);
		REQUIRE(unused);
		REQUIRE(cursor == view.end());
	}
}

TEST_CASE("DFS next root recording failure rolls back its owned mark", "[graph][reaudit-b3]") {
	std::vector<std::vector<g::vertex_id>> rows(2048);
	for (bool shared : {false, true}) {
		auto view = g::dfs(rows, std::array<g::vertex_id, 2>{0, 1});
		{
			auto cursor = view.begin();
			auto fail = [&](auto &position) {
				REQUIRE_THROWS_AS(([&] {
									  graph_copy_test::allocations_before_failure = 0;
									  ++position;
								  }()),
								  std::bad_alloc);
				REQUIRE(position == view.end());
				REQUIRE(view.reachable(0));
				REQUIRE_FALSE(view.reachable(1));
				[[maybe_unused]] auto copy = position;
				REQUIRE(view.rest().empty());
			};
			if (shared) {
				auto copy = cursor;
				fail(copy);
			} else
				fail(cursor);
		}
		REQUIRE(view.rest().empty());
		for (int repeat = 0; repeat < 2; ++repeat) {
			std::vector<g::vertex_id> order;
			for (auto node : view) order.push_back(node.vertex);
			REQUIRE(order == std::vector<g::vertex_id>{0, 1});
		}
	}
}

namespace {
	struct advancing_throwing_marker {
		std::vector<unsigned char> seen = std::vector<unsigned char>(3);
		bool fail = true;
		g::vertex_id fail_on = 2;

		bool try_visit(g::vertex_id v) {
			if (v == fail_on && std::exchange(fail, false)) throw std::bad_alloc{};
			return !std::exchange(seen[v], 1);
		}

		bool visited(g::vertex_id v) const { return seen[v] != 0; }
	};
}

TEST_CASE("BFS marker and scan failures leave a restartable view", "[graph][reaudit-b3]") {
	// After an exception the interrupted run is unspecified; begin()/restart() must give a correct search.
	std::vector<std::vector<g::vertex_id>> rows{{1, 2}, {}, {}};
	for (bool shared : {false, true}) {
		advancing_throwing_marker marks;
		auto view = g::bfs(rows, 0, marks);
		{
			auto cursor = view.begin();
			auto fail = [&](auto &position) {
				++position;
				REQUIRE((*position).vertex == 1);
				REQUIRE_THROWS_AS(++position, std::bad_alloc);
			};
			if (shared) {
				auto copy = cursor;
				fail(copy);
			} else
				fail(cursor);
		}
		marks.seen.assign(3, 0);
		std::vector<g::vertex_id> order;
		for (auto node : view.restart(0)) order.push_back(node.vertex);
		REQUIRE(order == std::vector<g::vertex_id>{0, 1, 2});
	}

	for (bool shared : {false, true}) {
		bool fail = false;
		auto graph = g::implicit_graph(3, [&](g::vertex_id v) {
			if (v == 1 && std::exchange(fail, false)) throw 42;
			return v == 0 ? std::vector<g::vertex_id>{1} : std::vector<g::vertex_id>{};
		});
		auto view = g::bfs(graph, 0);
		{
			auto cursor = view.begin();
			++cursor;
			fail = true;
			auto check = [&](auto &position) { REQUIRE_THROWS_AS(++position, int); };
			if (shared) {
				auto copy = cursor;
				check(copy);
			} else
				check(cursor);
		}
		view.restart(0).finish();
		REQUIRE(view.reachable(1));
		REQUIRE_FALSE(view.reachable(2));
	}
}

TEST_CASE("traversal replacement sources can be materialized before restart", "[graph][reaudit-b3]") {
	std::vector<std::vector<g::vertex_id>> rows(3);
	auto check = [&](auto view) {
		auto ids = std::ranges::ref_view(view) | std::views::transform([](g::visit node) { return node.vertex; });
		std::vector<g::vertex_id> sources;
		for (auto v : ids) sources.push_back(v);
		REQUIRE(sources == std::vector<g::vertex_id>{0, 1});
		view.restart(sources);
		std::vector<g::vertex_id> order;
		for (auto node : view) order.push_back(node.vertex);
		REQUIRE(order == sources);
	};
	check(g::bfs(rows, std::array<g::vertex_id, 2>{0, 1}));
	check(g::dfs(rows, std::array<g::vertex_id, 2>{0, 1}));
}

TEST_CASE("BFS first child marker failure leaves a restartable view", "[graph][reaudit-b3]") {
	std::vector<std::vector<g::vertex_id>> rows{{1}, {}};
	for (bool shared : {false, true}) {
		advancing_throwing_marker marks;
		marks.fail_on = 1;
		auto view = g::bfs(rows, 0, marks);
		{
			auto cursor = view.begin();
			REQUIRE((*cursor).vertex == 0);
			REQUIRE((*cursor).parent == 0);
			REQUIRE((*cursor).depth == 0);
			auto check = [&](auto &position) {
				REQUIRE_THROWS_AS(++position, std::bad_alloc);
			};
			if (shared) {
				auto copy = cursor;
				check(copy);
			} else
				check(cursor);
		}
		marks.seen.assign(3, 0);
		view.restart(0).finish();
		REQUIRE(view.reachable(1));
	}
}

TEST_CASE("DFS generated child failures roll back owned marks before committing a frame", "[graph][generated][reaudit]") {
	struct row {
		std::array<g::vertex_id, 2> edges{};
		bool *fail_size = nullptr;

		~row() {}

		auto begin() const { return edges.begin(); }

		auto end() const { return edges.end(); }

		auto size() const {
			if (fail_size && std::exchange(*fail_size, false)) throw std::bad_alloc{};
			return edges.size();
		}
	};

	for (bool shared : {false, true})
		for (bool size_failure : {false, true}) {
			bool fail = false;
			g::implicit_graph const graph(3, [&](g::vertex_id v) {
				if (!size_failure && v == 1 && std::exchange(fail, false)) throw std::bad_alloc{};
				return row{{v == 0 ? 1u : 0u, v == 0 ? 2u : 0u}, size_failure && v == 1 ? &fail : nullptr};
			});
			auto view = g::dfs(graph, 0);
			{
				auto cursor = view.begin();
				auto check = [&](auto &position) {
					fail = true;
					REQUIRE_THROWS_AS(++position, std::bad_alloc);
					REQUIRE_FALSE(view.reachable(1));
				};
				if (shared) {
					auto copy = cursor;
					check(copy);
				} else
					check(cursor);
			}
			view.finish();
			REQUIRE(view.reachable(1));
			REQUIRE(view.reachable(2));
			std::vector<g::vertex_id> order;
			for (auto node : view.restart(0)) order.push_back(node.vertex);
			REQUIRE(order == std::vector<g::vertex_id>{0, 1, 2});
		}
}

TEST_CASE("DFS failed generated row construction leaves caller marks and an empty frontier", "[graph][generated][reaudit]") {
	for (bool shared : {false, true}) {
		// Fail generation after discovery to isolate the row transaction.
		bool fail = false;
		g::implicit_graph const graph(3, [&](g::vertex_id v) {
			if (fail && v == 1) throw std::bad_alloc{};
			return std::vector<g::vertex_id>{v == 2 ? 0 : v + 1};
		});
		g::dense_marker marks(3);
		auto view = g::dfs(graph, 0, marks);
		{
			auto cursor = view.begin();
			auto check = [&](auto &position) {
				fail = true;
				REQUIRE_THROWS_AS(++position, std::bad_alloc);
				REQUIRE(position == view.end());
			};
			if (shared) {
				auto copy = cursor;
				check(copy);
			} else
				check(cursor);
		}
		REQUIRE(marks.visited(0));
		REQUIRE(marks.visited(1));
		REQUIRE(view.rest().empty());
		fail = false;
		marks.reset();
		view.restart(0).finish();
		REQUIRE(marks.visited(2));
	}
}

TEST_CASE("DFS pooled row allocation failure is transactional", "[graph][generated][reaudit]") {
	for (bool shared : {false, true}) {
		auto check = [&](auto view, auto &&marked, auto &&clear_marks) {
			{
				auto cursor = view.begin();
				++cursor;
				++cursor;
				auto fail = [&](auto &position) {
					// Three frames fit in capacity four. Row depth three starts a new pool block.
					dfs_fail_array = true;
					REQUIRE_THROWS_AS(++position, dfs_allocation_failure);
					REQUIRE_FALSE(dfs_fail_array);
					marked(view, position);
				};
				if (shared) {
					auto copy = cursor;
					fail(copy);
				} else
					fail(cursor);
			}
			clear_marks();
			view.restart(0).finish();
			REQUIRE(view.reachable(3));
		};
		g::implicit_graph const graph(4, [](g::vertex_id v) { return std::vector<g::vertex_id>{v == 3 ? 0 : v + 1}; });
		check(g::dfs(graph, 0), [](auto &view, auto &) { REQUIRE_FALSE(view.reachable(3)); }, [] {});
		g::dense_marker marks(4);
		check(g::dfs(graph, 0, marks), [&](auto &view, auto &position) {
			REQUIRE(marks.visited(3));
			REQUIRE(position == view.end()); }, [&] { marks.reset(); });
	}
}
