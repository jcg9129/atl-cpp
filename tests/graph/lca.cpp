#include <atl/ds/lazy_segment_tree.hpp>
#include <atl/experimental/graph/lca_variants.hpp>
#include <atl/graph/lca.hpp>
#include <algorithm>
#include <array>
#include <catch2/catch.hpp>
#include <concepts>
#include <cstddef>
#include <iterator>
#include <limits>
#include <random>
#include <ranges>
#include <tuple>
#include <utility>
#include <vector>
#include "../expect_abort.hpp"
#include "copy_failure_test_support.hpp"

namespace g = atl::graph;
namespace ex = atl::experimental;
using atl::int64;
using atl::uint32;
using atl::uint64;

namespace {
	// Recursively doubled subtrees with unary wrappers, then a new root and
	// query leaf per step. Selecting the next endpoint rotates the auxiliary
	// left/right links; it never changes the actual tree edges.
	struct adversarial_lca_batch {
		std::vector<uint32> left, right, parent;
		std::vector<std::vector<uint32>> adj;
		std::vector<std::pair<uint32, uint32>> queries;

		uint32 add(uint32 a = g::none, uint32 b = g::none) {
			uint32 const v = uint32(parent.size());
			left.push_back(a);
			right.push_back(b);
			parent.push_back(g::none);
			if (a != g::none) parent[a] = v;
			if (b != g::none) parent[b] = v;
			return v;
		}

		uint32 tree(unsigned height) {
			if (height == 0) return add();
			uint32 const a = tree(height - 1), b = tree(height - 1);
			return add(a, add(b));
		}

		explicit adversarial_lca_batch(unsigned height) {
			uint32 root = tree(height);
			for (uint32 j = 0; j < (1u << height); ++j) {
				uint32 const leaf = add();
				root = add(root, leaf);
				uint32 x = root;
				for (unsigned level = 0; level < height; ++level) {
					uint32 const a = left[x], b = right[a];
					left[x] = b;
					right[x] = a;
					x = b;
				}
				queries.emplace_back(x, leaf);
			}
			// Put the root at zero without changing the DFS adjacency order, so
			// rooted and rootless calls see exactly the same adversarial batch.
			auto const relabel = [root](uint32 v) { return v == root ? 0u : v == 0 ? root
																				   : v; };
			adj.resize(parent.size());
			for (uint32 v = 0; v < parent.size(); ++v)
				if (parent[v] != g::none) {
					uint32 const a = relabel(v), b = relabel(parent[v]);
					adj[a].push_back(b);
					adj[b].push_back(a);
				}
			for (auto &[u, v] : queries) {
				u = relabel(u);
				v = relabel(v);
			}
		}
	};

	struct brute {
		std::vector<uint32> parent, depth, root;

		explicit brute(std::vector<uint32> const &par) : parent(par) {
			depth.assign(par.size(), 0);
			root.resize(par.size());
			for (uint32 v = 0; v < par.size(); ++v) root[v] = v;
			for (uint32 v = 1; v < par.size(); ++v)
				if (par[v] != g::none) {
					depth[v] = depth[par[v]] + 1;
					root[v] = root[par[v]];
				}
		}

		uint32 lca(uint32 u, uint32 v) const {
			if (root[u] != root[v]) return g::none;
			while (u != v) {
				if (depth[u] < depth[v]) std::swap(u, v);
				u = parent[u];
			}
			return u;
		}
	};

	std::vector<std::vector<uint32>> adjacency(std::vector<uint32> const &parent) {
		std::vector<std::vector<uint32>> adj(parent.size());
		for (uint32 v = 0; v < parent.size(); ++v)
			if (parent[v] != g::none) {
				adj[parent[v]].push_back(v);
				adj[v].push_back(parent[v]);
			}
		return adj;
	}
}

static_assert(g::path_segment_event<decltype([](uint32, uint32, bool) {})>);
static_assert(!g::path_segment_event<decltype([](uint32, uint32) {})>);
static_assert(g::vertex_range<std::vector<uint32>>);
static_assert(g::vertex_range<std::vector<int>>);
static_assert(!g::vertex_range<std::vector<std::pair<uint32, uint32>>>);
static_assert(g::vertex_pair_range<std::vector<std::pair<uint32, uint32>>>);
static_assert(g::vertex_pair_range<std::vector<std::array<uint32, 2>>>);
static_assert(!g::vertex_pair_range<std::vector<uint32>>);
static_assert(!g::vertex_pair_range<std::vector<std::tuple<uint32, uint32, uint32>>>);

TEST_CASE("lca: random forests, every query type against a brute", "[graph]") {
	auto seed = GENERATE(take(12, random(uint64(0), (std::numeric_limits<uint64>::max)())));
	std::mt19937_64 rng(seed);
	std::size_t const n = 1 + rng() % 40;
	std::vector<uint32> parent(n, g::none);
	for (uint32 v = 1; v < n; ++v)
		if (rng() % 5) parent[v] = uint32(rng() % v);
	auto const adj = adjacency(parent);
	brute const b(parent);

	g::lca anc(adj);
	g::lca from_parents(parent);
	std::vector<std::pair<uint32, uint32>> queries;
	for (int q = 0; q < 60; ++q) {
		uint32 const u = uint32(rng() % n), v = uint32(rng() % n);
		queries.push_back({u, v});
		uint32 const want = b.lca(u, v);
		REQUIRE(anc(u, v) == want);
		REQUIRE(from_parents(u, v) == want);
		REQUIRE(anc.depth(u) == b.depth[u]);
		REQUIRE(anc.is_ancestor(u, v) == (want == u));
		REQUIRE(anc.distance(u, v)
				== (want == g::none ? g::none : b.depth[u] + b.depth[v] - 2 * b.depth[want]));
		uint32 const k = uint32(rng() % 6);
		uint32 climbed = u;
		for (uint32 i = 0; i < k && climbed != g::none; ++i) climbed = parent[climbed];
		REQUIRE(anc.ancestor(u, k) == (k > b.depth[u] ? g::none : climbed));
		REQUIRE(anc.parent(u) == parent[u]);
		REQUIRE(from_parents.parent(u) == parent[u]);
		REQUIRE(anc.root(u) == b.root[u]);
		if (want == g::none) REQUIRE(anc.path_vertex(u, v, 0) == g::none);
	}
	auto const offline = g::offline_lca(adj, 0, queries);
	for (std::size_t i = 0; i < queries.size(); ++i) {
		auto const [u, v] = queries[i];
		bool const reachable = b.root[u] == b.root[0] && b.root[v] == b.root[0];
		REQUIRE(offline[i] == (reachable ? b.lca(u, v) : g::none));
	}
	// the rootless form roots every tree at its smallest vertex, as the brute
	// (parents precede children) and the rootless lca do: full agreement
	auto const forest = g::offline_lca(adj, queries);
	for (std::size_t i = 0; i < queries.size(); ++i) REQUIRE(forest[i] == b.lca(queries[i].first, queries[i].second));
}

TEST_CASE("lca: experimental engines agree with the brute on trees", "[graph]") {
	auto seed = GENERATE(take(12, random(uint64(0), (std::numeric_limits<uint64>::max)())));
	std::mt19937_64 rng(seed);
	// sizes from a single vertex up to a few hundred, so FCB's blocks and
	// direct_rmq's 64-wide words are crossed
	std::size_t const n = 1 + rng() % (rng() % 2 ? 8 : 400);
	std::vector<uint32> parent(n, g::none);
	bool const is_path = rng() % 4 == 0;
	for (uint32 v = 1; v < n; ++v) parent[v] = is_path ? v - 1 : uint32(rng() % v);
	auto const adj = adjacency(parent);
	brute const b(parent);

	ex::lca_by_binary_lifting bl(adj, 0);
	ex::lca_by_head_jumping hld(adj, 0);
	ex::lca_by_euler_sparse_table es(adj, 0);
	ex::lca_by_euler_direct_rmq er_source(adj, 0);
	ex::lca_by_euler_direct_rmq const er = std::move(er_source); // the rmq view must follow the buffer
	ex::lca_by_preorder_sparse_table ps(adj, 0);
	ex::lca_by_preorder_direct_rmq pr_source(adj, 0);
	ex::lca_by_preorder_direct_rmq const pr = std::move(pr_source);
	ex::lca_by_adjacency_preorder sv(adj, 0);
	ex::lca_by_farach_colton_bender fcb(adj, 0);
	for (int q = 0; q < 300; ++q) {
		uint32 const u = uint32(rng() % n), v = uint32(rng() % n);
		uint32 const want = b.lca(u, v);
		REQUIRE(bl(u, v) == want);
		REQUIRE(hld(u, v) == want);
		REQUIRE(es(u, v) == want);
		REQUIRE(er(u, v) == want);
		REQUIRE(ps(u, v) == want);
		REQUIRE(pr(u, v) == want);
		REQUIRE(sv(u, v) == want);
		REQUIRE(fcb(u, v) == want);
	}
	for (uint32 v = 0; v < n; ++v) {
		uint32 const want = b.depth[v];
		REQUIRE(bl.depth(v) == want);
		REQUIRE(hld.depth(v) == want);
		REQUIRE(es.depth(v) == want);
		REQUIRE(er.depth(v) == want);
		REQUIRE(ps.depth(v) == want);
		REQUIRE(pr.depth(v) == want);
		REQUIRE(sv.depth(v) == want);
		REQUIRE(fcb.depth(v) == want);
	}
}

TEST_CASE("lca: canonical", "[graph]") {
	//        0
	//       / \.
	//      1   2
	//     / \   \.
	//    3   4   5
	std::vector<uint32> parent{g::none, 0, 0, 1, 1, 2};
	g::lca anc(parent);
	REQUIRE(anc(3, 4) == 1);
	REQUIRE(anc(3, 5) == 0);
	REQUIRE(anc(3, 3) == 3);
	REQUIRE(anc(1, 3) == 1);
	REQUIRE(anc.distance(3, 5) == 4);
	REQUIRE(anc.is_ancestor(0, 5));
	REQUIRE(!anc.is_ancestor(1, 5));
	REQUIRE(anc.ancestor(3, 2) == 0);
	REQUIRE(anc.ancestor(3, 3) == g::none);
	REQUIRE(anc.path_vertex(3, 5, 0) == 3);
	REQUIRE(anc.path_vertex(3, 5, 2) == 0);
	REQUIRE(anc.path_vertex(3, 5, 4) == 5);
	REQUIRE(anc.path_vertex(3, 5, 5) == g::none);
	REQUIRE(anc.exit_time(1) - anc.entry_time(1) == 3); // subtree sizes via the preorder
	REQUIRE(anc.exit_time(0) - anc.entry_time(0) == 6);

	// two components
	std::vector<uint32> two{g::none, 0, g::none, 2};
	g::lca forest(two);
	REQUIRE(forest(1, 3) == g::none);
	REQUIRE(forest.distance(1, 3) == g::none);
	REQUIRE(forest(1, 0) == 0);
	REQUIRE(forest.root(3) == 2);

	// single vertex
	g::lca one(std::vector<uint32>{g::none});
	REQUIRE(one(0, 0) == 0);
	REQUIRE(one.ancestor(0, 0) == 0);
	REQUIRE(one.ancestor(0, 1) == g::none);
}

TEST_CASE("lca: path decomposition and path_vertex reconstruct the exact path", "[graph]") {
	auto seed = GENERATE(take(10, random(uint64(0), (std::numeric_limits<uint64>::max)())));
	std::mt19937_64 rng(seed);
	std::size_t const n = 1 + rng() % 60;
	bool const is_forest = rng() % 2;
	std::vector<uint32> parent(n, g::none);
	for (uint32 v = 1; v < n; ++v)
		if (!is_forest || rng() % 5) parent[v] = uint32(rng() % v);
	brute const b(parent);
	g::lca anc(parent);
	g::lca const from_graph(adjacency(parent));

	for (int q = 0; q < 80; ++q) {
		uint32 const u = uint32(rng() % n), v = uint32(rng() % n);
		uint32 const w = b.lca(u, v);
		if (w == g::none) {
			REQUIRE(anc.path_vertex(u, v, 0) == g::none);
			continue;
		}
		std::vector<uint32> want;
		for (uint32 x = u; x != w; x = parent[x]) want.push_back(x);
		want.push_back(w);
		std::vector<uint32> tail;
		for (uint32 x = v; x != w; x = parent[x]) tail.push_back(x);
		want.insert(want.end(), tail.rbegin(), tail.rend());
		for (uint32 k = 0; k < want.size(); ++k) {
			REQUIRE(anc.path_vertex(u, v, k) == want[k]);
			REQUIRE(from_graph.path_vertex(u, v, k) == want[k]);
		}
		REQUIRE(anc.path_vertex(u, v, uint32(want.size())) == g::none);

		// segments in path order + reversed flag => the exact vertex list
		std::vector<uint32> got;
		anc.path(u, v, [&](uint32 l, uint32 r, bool reversed) {
			REQUIRE(l < r);
			if (reversed)
				for (uint32 i = r; i-- > l;) got.push_back(anc.order()[i]);
			else
				for (uint32 i = l; i < r; ++i) got.push_back(anc.order()[i]);
		});
		REQUIRE(got == want);

		// includes_top = false drops exactly the LCA
		got.clear();
		anc.path(
			u, v,
			[&](uint32 l, uint32 r, bool reversed) {
				if (reversed)
					for (uint32 i = r; i-- > l;) got.push_back(anc.order()[i]);
				else
					for (uint32 i = l; i < r; ++i) got.push_back(anc.order()[i]);
			},
			false);
		std::vector<uint32> want_edges = want;
		want_edges.erase(std::ranges::find(want_edges, w));
		REQUIRE(got == want_edges);
	}
}

TEST_CASE("lca: path/subtree composition over a lazy segment tree", "[graph]") {
	// range add over a sum monoid needs width-aware items
	struct item {
		int64 sum;
		uint32 width;
	};

	auto const op = [](item x, item y) { return item{x.sum + y.sum, x.width + y.width}; };
	auto const map = [](int64 f, item s) { return item{s.sum + f * s.width, s.width}; };
	auto const compose = [](int64 f, int64 g) { return f + g; };

	auto seed = GENERATE(take(6, random(uint64(0), (std::numeric_limits<uint64>::max)())));
	std::mt19937_64 rng(seed);
	std::size_t const n = 2 + rng() % 40;
	std::vector<uint32> parent(n, g::none);
	for (uint32 v = 1; v < n; ++v) parent[v] = uint32(rng() % v);
	brute const b(parent);
	g::lca anc(parent);

	// value[v] lives at preorder slot entry_time(v): path add + path sum + subtree
	// sum all on ONE structure — the point of the heavy-first order
	std::vector<int64> value(n, 0);
	std::vector<item> slots(n, item{0, 1});
	atl::lazy_segment_tree seg(slots, item{0, 0}, int64(0), op, map, compose);

	auto const on_path = [&]<typename Callback>(uint32 u, uint32 v, Callback const &per_vertex)
		requires std::invocable<Callback const &, uint32>
	{
		uint32 const w = b.lca(u, v);
		for (uint32 x = u; x != w; x = parent[x]) per_vertex(x);
		per_vertex(w);
		for (uint32 x = v; x != w; x = parent[x]) per_vertex(x);
	};
	for (int step = 0; step < 300; ++step) {
		uint32 const u = uint32(rng() % n), v = uint32(rng() % n);
		if (rng() % 2) { // path += delta
			int64 const delta = int64(rng() % 20) - 10;
			anc.path(u, v, [&](uint32 l, uint32 r, bool) { seg.apply(l, r, delta); });
			on_path(u, v, [&](uint32 x) { value[x] += delta; });
		} else if (rng() % 2) { // path sum
			int64 sum = 0;
			anc.path(u, v, [&](uint32 l, uint32 r, bool) { sum += seg.fold(l, r).sum; });
			int64 want = 0;
			on_path(u, v, [&](uint32 x) { want += value[x]; });
			REQUIRE(sum == want);
		} else { // subtree sum via [entry_time, exit_time) on the same structure
			int64 want = 0;
			for (uint32 x = 0; x < n; ++x)
				if (anc.is_ancestor(u, x)) want += value[x];
			REQUIRE(seg.fold(anc.entry_time(u), anc.exit_time(u)).sum == want);
		}
	}
}

TEST_CASE("lca: a rooted build covers every component of a forest", "[graph]") {
	// regression: lca(g, root) documented forests as supported but left the
	// vertices outside root's component without a parent or a root, which
	// read out of bounds while building
	auto seed = GENERATE(take(30, random(uint64(0), ~uint64(0))));
	std::mt19937_64 rng(seed);
	uint32 const n = uint32(2 + rng() % 40);
	std::vector<std::vector<uint32>> adj(n);
	for (uint32 v = 1; v < n; ++v)
		if (rng() % 4 != 0) { // otherwise v starts a new component
			uint32 const u = uint32(rng() % v);
			adj[u].push_back(v);
			adj[v].push_back(u);
		}
	uint32 const root = uint32(rng() % n);
	// oracle: root's component hangs from root, every other from its smallest vertex
	std::vector<uint32> parent(n, g::none), depth(n, 0), top(n, g::none);
	auto const hang = [&](uint32 const from) {
		std::vector<uint32> queue{from};
		top[from] = from;
		for (std::size_t head = 0; head < queue.size(); ++head)
			for (uint32 const w : adj[queue[head]])
				if (top[w] == g::none) {
					top[w] = from;
					parent[w] = queue[head];
					depth[w] = depth[queue[head]] + 1;
					queue.push_back(w);
				}
	};
	hang(root);
	for (uint32 v = 0; v < n; ++v)
		if (top[v] == g::none) hang(v);
	g::lca const anc(adj, root);
	for (uint32 u = 0; u < n; ++u)
		for (uint32 v = 0; v < n; ++v) {
			uint32 expected = g::none;
			if (top[u] == top[v]) {
				uint32 a = u, b = v;
				while (depth[a] > depth[b]) a = parent[a];
				while (depth[b] > depth[a]) b = parent[b];
				while (a != b) a = parent[a], b = parent[b];
				expected = a;
			}
			REQUIRE(anc(u, v) == expected);
		}
}

TEST_CASE("lca asserts vertex domains and parent-forest structure", "[graph]") {
	REQUIRE(atl_test::aborts([] { g::lca tree{std::vector<uint32>{}}; (void)tree; }));
	REQUIRE(atl_test::aborts([] { g::lca tree{std::array<uint32, 2>{1, 0}}; (void)tree; }));
	REQUIRE(atl_test::aborts([] {
		g::lca const tree{std::array<uint32, 1>{g::none}};
		(void)tree.depth(1);
	}));
	REQUIRE(atl_test::aborts([] {
		g::lca const tree{std::array<uint32, 2>{g::none, g::none}};
		tree.path(0, 1, [](uint32, uint32, bool) {});
	}));
}

namespace lca_audit {
	struct id {
		g::vertex_id value;

		operator g::vertex_id() && { return value; }

		operator g::vertex_id() & { return 0; }
	};
}

TEST_CASE("lca: parent proxies retain their conversion category", "[graph]") {
	auto parents = std::views::iota(0U, 2U) | std::views::transform([](unsigned v) { return lca_audit::id{v}; });
	g::lca tree(parents);
	REQUIRE(tree.root(1) == 1);
}

TEST_CASE("lca: failed copy assignment preserves complete preprocessing", "[graph]") {
	g::lca destination(std::vector<g::vertex_id>{0, 0, 1});
	g::lca source(std::vector<g::vertex_id>{0, 0, 1, 2, 3, 4});
	graph_copy_test::allocations_before_failure = 1;
	bool threw = false;
	try {
		destination = source;
	} catch (std::bad_alloc const &) {
		threw = true;
	}
	graph_copy_test::allocations_before_failure = static_cast<std::size_t>(-1);
	REQUIRE(threw);
	REQUIRE(destination.size() == 3);
	REQUIRE(destination.ancestor(2, 2) == 0);
	REQUIRE(destination(1, 2) == 1);
	destination = source;
	REQUIRE(destination.size() == 6);
	auto moved = std::move(destination);
	REQUIRE(destination.size() == 0);
	REQUIRE(destination.order().empty());
	REQUIRE(moved.ancestor(5, 4) == 1);
}

namespace lca_refix {
	struct query : std::pair<unsigned, unsigned> {};

	// Deliberately disagree with std::get: the graph protocol specifies the latter.
	template<std::size_t I>
	unsigned const &get(query const &q) { return q.second; }

	enum id : unsigned { zero,
						 one };

	template<std::size_t I>
	constexpr id const &get(std::pair<id, id> const &q) { return q.first; }

	struct sentinel {
		static inline unsigned copies = 0;
		unsigned const *p{};
		sentinel() = default;

		explicit sentinel(unsigned const *q) : p(q) {}

		sentinel(sentinel const &other) : p(other.p) { ++copies; }

		sentinel &operator=(sentinel const &) = default;

		friend bool operator==(unsigned const *it, sentinel const &last) { return it == last.p; }
	};

	struct parents {
		unsigned data[4]{0, 0, 1, 1};

		auto begin() const { return data; }

		auto end() const { return sentinel(data + 4); }

		std::size_t size() const { return 4; }
	};
}

template<>
struct std::tuple_size<lca_refix::query> : std::tuple_size<std::pair<unsigned, unsigned>> {};

template<std::size_t I>
struct std::tuple_element<I, lca_refix::query> : std::tuple_element<I, std::pair<unsigned, unsigned>> {};

TEST_CASE("offline lca: both query passes use qualified tuple access", "[graph]") {
	std::vector<std::vector<unsigned>> graph{{1}, {0}, {}};
	std::array queries{lca_refix::query{{0U, 1U}}, lca_refix::query{{0U, 2U}}};
	REQUIRE(g::offline_lca(graph, 0, queries) == std::vector<g::vertex_id>{0, g::none});
	REQUIRE(g::offline_lca(graph, queries) == std::vector<g::vertex_id>{0, g::none});
	std::array enum_queries{std::pair{lca_refix::one, lca_refix::zero}};
	REQUIRE(g::offline_lca(graph, 0, enum_queries) == std::vector<g::vertex_id>{0});
	REQUIRE(g::offline_lca(graph, enum_queries) == std::vector<g::vertex_id>{0});
}

TEST_CASE("lca: parent ingestion does not copy sentinels", "[graph]") {
	lca_refix::parents parents;
	lca_refix::sentinel::copies = 0;
	g::lca index(parents);
	REQUIRE(lca_refix::sentinel::copies == 0);
	REQUIRE(index.size() == 4);
	REQUIRE(index(2, 3) == 1);
}

TEST_CASE("offline lca: adversarial directed-union query order remains correct", "[graph]") {
	for (unsigned height : {0U, 4U, 8U}) {
		unsigned const count = 1U << height;
		std::vector<std::vector<unsigned>> graph;
		std::vector<unsigned> leaves(count), expected;
		std::vector<std::pair<unsigned, unsigned>> queries;
		auto node = [&] {
			auto const vertex = unsigned(graph.size());
			graph.emplace_back();
			return vertex;
		};
		auto link = [&](unsigned u, unsigned v) {
			graph[u].push_back(v);
			graph[v].push_back(u);
		};
		auto build = [&](auto &&self, unsigned level, unsigned i, unsigned stride) -> unsigned {
			auto const root = node(), child = node();
			link(root, child);
			if (level == 0)
				leaves[i] = child;
			else {
				link(child, self(self, level - 1, i, 2 * stride));
				link(root, self(self, level - 1, i + stride, 2 * stride));
			}
			return root;
		};
		auto root = build(build, height, 0, 1);
		for (unsigned i = 0; i < count; ++i) {
			auto const ancestor = node(), sibling = node();
			link(ancestor, root);
			link(ancestor, sibling);
			root = ancestor;
			queries.emplace_back(leaves[i], sibling);
			expected.push_back(ancestor);
		}
		REQUIRE(g::offline_lca(graph, root, queries) == expected);
	}
}

namespace lca_refix2 {
	using vertex_pair = std::pair<unsigned, unsigned>;

	struct pair_proxy {
		unsigned first, second;

		operator vertex_pair() const {
			return {first, second};
		}
	};

	struct pair_iterator {
		using value_type = vertex_pair;
		using difference_type = std::ptrdiff_t;
		using iterator_concept = std::forward_iterator_tag;

		pair_proxy const *p{};

		pair_proxy const &operator*() const { return *p; }

		pair_iterator &operator++() {
			++p;
			return *this;
		}

		pair_iterator operator++(int) {
			auto x = *this;
			++*this;
			return x;
		}

		bool operator==(pair_iterator const &) const = default;
	};

	using proxy_pairs = std::ranges::subrange<
		pair_iterator, pair_iterator, std::ranges::subrange_kind::sized>;

}

static_assert(std::ranges::forward_range<lca_refix2::proxy_pairs const>);
static_assert(!g::vertex_pair_range<lca_refix2::proxy_pairs>);
static_assert(!g::vertex_pair_range<lca_refix2::proxy_pairs const>);
static_assert(g::vertex_pair_range<std::array<std::pair<unsigned, unsigned>, 1>>);

TEST_CASE("offline lca: adversarial batches", "[graph]") {
	for (unsigned height : {8u, 12u, 16u}) {
		adversarial_lca_batch batch(height);
		uint32 const n = uint32(batch.adj.size());
		// Another nontrivial component, with both internal and cross-tree queries.
		batch.adj.resize(std::size_t(n) + 2);
		batch.adj[n].push_back(n + 1);
		batch.adj[n + 1].push_back(n);
		batch.queries.emplace_back(n, n + 1);
		batch.queries.emplace_back(0, n + 1);
		batch.queries.emplace_back(n + 1, n + 1);
		batch.queries.emplace_back(0, 0);
		g::lca const online(batch.adj);
		auto const rooted = g::offline_lca(batch.adj, 0, batch.queries);
		auto const rootless = g::offline_lca(batch.adj, batch.queries);
		for (std::size_t i = 0; i < batch.queries.size(); ++i) {
			auto const [u, v] = batch.queries[i];
			REQUIRE(rooted[i] == (u < n && v < n ? online(u, v) : g::none));
			REQUIRE(rootless[i] == online(u, v));
		}
	}
}

TEST_CASE("offline lca: empty forests and empty batches", "[graph]") {
	std::vector<std::vector<uint32>> adj;
	std::vector<std::pair<uint32, uint32>> const queries;
	REQUIRE(g::offline_lca(adj, queries).empty());
	adj.resize(3);
	adj[0].push_back(1);
	adj[1].push_back(0);
	REQUIRE(g::offline_lca(adj, queries).empty());
	REQUIRE(g::offline_lca(adj, 1, queries).empty());
}

TEST_CASE("offline lca: empty batches allocate nothing and never inspect adjacency", "[graph]") {
	struct observed_forest {
		mutable unsigned row_reads = 0;

		std::size_t vertex_count() const { return 3; }

		std::vector<uint32> out_edges(uint32) const {
			++row_reads;
			return {};
		}
	};

	observed_forest const graph;
	std::vector<std::pair<uint32, uint32>> const queries;
#if defined(_ITERATOR_DEBUG_LEVEL) && _ITERATOR_DEBUG_LEVEL != 0
	// Debug iterators allocate a container proxy even for empty vectors.
	auto const rooted = g::offline_lca(graph, 1, queries);
	auto const rootless = g::offline_lca(graph, queries);
#else
	// The existing allocation-failure hook makes even one allocation fail.
	graph_copy_test::allocations_before_failure = 0;
	auto const rooted = g::offline_lca(graph, 1, queries);
	auto const rootless = g::offline_lca(graph, queries);
	graph_copy_test::allocations_before_failure = static_cast<std::size_t>(-1);
#endif
	REQUIRE(rooted.empty());
	REQUIRE(rootless.empty());
	REQUIRE(graph.row_reads == 0);
}

TEST_CASE("offline lca: paths, stars and random forests", "[graph]") {
	std::mt19937 rng(179);
	for (unsigned shape = 0; shape < 4; ++shape) {
		uint32 const n = 93 + uint32(shape);
		std::vector<uint32> parent(n, g::none);
		for (uint32 v = 1; v < n; ++v) {
			if (shape == 0) parent[v] = v - 1;
			if (shape == 1) parent[v] = 0;
			if (shape == 2 || (shape == 3 && v % 13 != 0)) parent[v] = uint32(rng() % v);
		}
		auto const adj = adjacency(parent);
		brute const oracle(parent);
		std::vector<std::pair<uint32, uint32>> queries;
		for (uint32 u = 0; u < n; ++u)
			for (uint32 v = 0; v < n; ++v) queries.emplace_back(u, v);
		// Include repeated self-queries and duplicate/reversed ordinary queries.
		queries.insert(queries.end(), {{0, 0}, {n - 1, n - 1}, {1, n - 1}, {n - 1, 1}});
		auto const rooted = g::offline_lca(adj, 0, queries);
		auto const rootless = g::offline_lca(adj, queries);
		for (std::size_t i = 0; i < queries.size(); ++i) {
			auto const [u, v] = queries[i];
			uint32 const expected = oracle.lca(u, v);
			REQUIRE(rootless[i] == expected);
			REQUIRE(rooted[i] == (oracle.root[u] == 0 && oracle.root[v] == 0 ? expected : g::none));
		}
	}
}

TEST_CASE("offline lca: queries across completed components", "[graph]") {
	std::vector<std::vector<uint32>> const adj{{1}, {0}, {3}, {2}, {}};
	std::vector<std::pair<uint32, uint32>> queries(1000, {1, 3});
	queries.insert(queries.end(), {{1, 1}, {3, 3}, {4, 4}, {0, 1}, {2, 3}, {1, 4}, {4, 1}});
	auto const answers = g::offline_lca(adj, queries);
	for (std::size_t i = 0; i < 1000; ++i) REQUIRE(answers[i] == g::none);
	REQUIRE(std::vector<uint32>(answers.begin() + 1000, answers.end()) == std::vector<uint32>{1, 3, 4, 0, 2, g::none, g::none});
	auto const rooted = g::offline_lca(adj, 2, queries);
	REQUIRE(rooted.at(1000) == g::none);
	REQUIRE(rooted.at(1001) == 3);
	REQUIRE(rooted.at(1002) == g::none);
}

static_assert([] {
	std::vector<std::vector<uint32>> const adj{{1}, {0, 2}, {1}, {}, {}};
	std::array<std::pair<uint32, uint32>, 4> const queries{{{0, 0}, {2, 1}, {2, 3}, {4, 4}}};
	return g::offline_lca(adj, 0, queries) == std::vector<uint32>{0, 1, g::none, g::none}
		&& g::offline_lca(adj, queries) == std::vector<uint32>{0, 1, g::none, 4};
}());

TEST_CASE("lca: chain boundaries on singleton, path, star and binary trees", "[graph][lca]") {
	std::vector<uint32> reused(2048, g::none);
	auto const *storage = reused.data();
	auto const capacity = reused.capacity();
	for (int shape = 0; shape < 4; ++shape) {
		uint32 const n = shape == 0 ? 1u : shape == 3 ? 1023u
													  : 65u;
		std::vector<uint32> parents(n, g::none);
		for (uint32 v = 1; v < n; ++v) parents[v] = shape == 1 ? v - 1 : shape == 2 ? 0
																					: (v - 1) / 2;
		auto const rows = adjacency(parents);
		for (g::lca const &index : {g::lca(parents), g::lca(rows, 0)}) {
			auto const ends = index.chain_ends();
			index.chain_ends(reused);
			REQUIRE(reused == ends);
			REQUIRE(reused.data() == storage);
			REQUIRE(reused.capacity() == capacity);
			REQUIRE(ends.size() == n);
			for (uint32 v = 0; v < n; ++v) {
				uint32 const h = index.head(v), end = ends[v];
				REQUIRE(index.head(h) == h);
				REQUIRE(index.entry_time(h) <= index.entry_time(v));
				REQUIRE(index.entry_time(v) < end);
				for (uint32 i = index.entry_time(h); i < end; ++i) {
					uint32 const w = index.order()[i];
					REQUIRE(index.head(w) == h);
					REQUIRE(ends[w] == end);
					if (i != index.entry_time(h)) REQUIRE(index.parent(w) == index.order()[i - 1]);
				}
				uint32 const bottom = index.order()[end - 1];
				REQUIRE(index.exit_time(bottom) == end);
			}
			for (auto const &[u, v] : std::array<std::pair<uint32, uint32>, 5>{{{0, 0}, {n - 1, n - 1}, {0, n - 1}, {n - 1, 0}, {n - 1, n / 2}}}) {
				uint32 const top = index(u, v);
				std::vector<uint32> expected, tail;
				for (uint32 w = u; w != top; w = parents[w]) expected.push_back(w);
				expected.push_back(top);
				for (uint32 w = v; w != top; w = parents[w]) tail.push_back(w);
				for (auto it = tail.rbegin(); it != tail.rend(); ++it) expected.push_back(*it);
				for (bool includes_top : {true, false}) {
					std::vector<uint32> actual;
					index.path(u, v, [&](uint32 lower, uint32 upper, bool reversed) {
						REQUIRE(lower < upper);
						if (reversed)
							for (uint32 i = upper; i-- > lower;) actual.push_back(index.order()[i]);
						else
							for (uint32 i = lower; i < upper; ++i) actual.push_back(index.order()[i]); }, includes_top);
					auto wanted = expected;
					if (!includes_top) std::erase(wanted, top);
					REQUIRE(actual == wanted);
				}
			}
		}
	}
}
