#include <atl/graph/csr.hpp>
#include <atl/graph/traversal.hpp>
#include <algorithm>
#include <array>
#include <list>
#include <numeric>
#include <span>
#include <tuple>
#include <vector>
#include "../graph_fuzz_support.hpp"
#include "search_view_test_access.hpp"

namespace {
	namespace g = atl::graph;
	namespace f = atl_test::fuzz;
	namespace gf = atl_test::graph_fuzz;
	using gf::Rows;
	using gf::V;
	using Record = std::array<V, 3>;
	using Records = std::vector<Record>;
	using Event = std::array<V, 5>;

	/** @brief Queue BFS and recursive adjacency-order DFS, independent of atl scans and markers. */
	Records reference(Rows const &rows, std::vector<V> const &sources, bool breadth, std::vector<bool> seen = {}) {
		if (seen.empty()) seen.resize(rows.size());
		Records result;
		auto dfs = [&](auto &&self, V v, V parent, V depth) -> void {
			seen[v] = true;
			result.push_back({v, parent, depth});
			for (auto u : rows[v])
				if (!seen[u]) self(self, u, v, depth + 1);
		};
		for (auto s : sources)
			if (!seen[s]) {
				if (breadth) {
					seen[s] = true;
					result.push_back({s, s, 0});
				} else
					dfs(dfs, s, s, 0);
			}
		if (breadth)
			for (std::size_t head = 0; head < result.size(); ++head) {
				auto const [v, parent, depth] = result[head];
				(void)parent;
				for (auto u : rows[v])
					if (!seen[u]) {
						seen[u] = true;
						result.push_back({u, v, depth + 1});
					}
			}
		return result;
	}

	template<typename Range>
	Records collect(Range &&range) {
		Records result;
		for (auto node : range) result.push_back({node.vertex, node.parent, node.depth});
		return result;
	}

	template<typename View>
	void check_reachable(View const &view, std::size_t n, Records const &expected) {
		std::vector<bool> seen(n);
		for (auto node : expected) seen[node[0]] = true;
		for (V v = 0; v < n; ++v) REQUIRE(view.reachable(v) == seen[v]);
	}

	template<typename View>
	void exercise(View view, Rows const &rows, std::vector<V> const &sources, bool breadth, std::size_t cut) {
		auto const expected = reference(rows, sources, breadth);
		Records actual;
		for (auto node : view) {
			REQUIRE(view.reachable(node.vertex));
			actual.push_back({node.vertex, node.parent, node.depth});
		}
		REQUIRE(actual == expected);
		check_reachable(view, rows.size(), expected);
		REQUIRE(collect(view) == expected);
		view.restart(sources);
		Records prefix;
		{
			auto cursor = view.begin();
			for (std::size_t i = 0; i < cut && cursor != view.end(); ++i, ++cursor) {
				auto const node = *cursor;
				prefix.push_back({node.vertex, node.parent, node.depth});
			}
		}
		// The private cursor has published its position before cloning or resuming.
		auto copy = view.clone();
		auto const suffix = collect(view.rest());
		REQUIRE(collect(copy.rest()) == suffix);
		prefix.insert(prefix.end(), suffix.begin(), suffix.end());
		REQUIRE(prefix == expected);
		check_reachable(copy, rows.size(), expected);
		view.finish();
		check_reachable(view, rows.size(), expected);
		auto moved = std::move(view);
		REQUIRE(collect(view).empty());
		view = std::move(moved);
		view.restart(sources).finish();
		check_reachable(view, rows.size(), expected);
		if (!rows.empty()) {
			view.restart(V(rows.size() - 1)).finish();
			check_reachable(view, rows.size(), reference(rows, {V(rows.size() - 1)}, breadth));
			view.restart(sources).finish();
			check_reachable(view, rows.size(), expected);
		}
	}

	/** @brief Exact enter, non-tree edge and exit trace of recursive DFS. */
	std::vector<Event> reference_events(Rows const &rows, std::vector<V> const &roots) {
		std::vector<bool> seen(rows.size());
		std::vector<Event> trace;
		auto visit = [&](auto &&self, V v, V parent, V edge, V depth) -> void {
			seen[v] = true;
			trace.push_back({0, v, parent, edge, depth});
			for (V k = 0; k < rows[v].size(); ++k) {
				auto const u = rows[v][k];
				if (seen[u])
					trace.push_back({1, v, k, u, 0});
				else
					self(self, u, v, k, depth + 1);
			}
			trace.push_back({2, v, parent, 0, 0});
		};
		for (auto v : roots)
			if (!seen[v]) visit(visit, v, v, g::none, 0);
		return trace;
	}

	template<typename Graph>
	void check_events(Graph const &graph, Rows const &rows) {
		std::vector<V> all(rows.size());
		std::iota(all.begin(), all.end(), V(0));
		std::vector<Event> trace;
		auto enter = f::reentrant_callback([&] { return rows.size(); }, [&](V v, V p, V k, V d) {
			if (p != v) REQUIRE(rows[p][k] == v);
			trace.push_back({0, v, p, k, d}); });
		auto seen = f::reentrant_callback([&] { return rows.size(); }, [&](V u, V k, V v) {
			REQUIRE(rows[u][k] == v);
			trace.push_back({1, u, k, v, 0}); });
		auto exit = f::reentrant_callback([&] { return rows.size(); }, [&](V v, V p) { trace.push_back({2, v, p, 0, 0}); });
		g::dfs_visit(graph, enter, seen, exit);
		REQUIRE(trace == reference_events(rows, all));
		trace.clear();
		g::dense_marker marks(rows.size());
		g::dfs_visit(graph, marks, g::events([&](V v, V p) { exit(v, p); }, [&](V v, V p, V k, V d) { enter(v, p, k, d); }, [&](V u, V k, V v) { seen(u, k, v); }));
		REQUIRE(trace == reference_events(rows, all));
		if (rows.empty()) return;
		trace.clear();
		g::dfs_visit(graph, V(0), g::events([&](V v, V p, V k, V d) { enter(v, p, k, d); }, [&](V u, V k, V v) { seen(u, k, v); }, [&](V v, V p) { exit(v, p); }));
		REQUIRE(trace == reference_events(rows, {0}));
		trace.clear();
		marks.reset();
		g::dfs_visit(graph, V(0), marks, enter, seen, exit);
		REQUIRE(trace == reference_events(rows, {0}));
		// A noncommutative concatenation fold exposes reversed child/finalize order.
		auto init = [](g::visit node) { return std::vector<V>{node.vertex}; };
		auto fold = [&](std::vector<V> &acc, std::vector<V> child, g::visit parent, g::visit node, auto edge) {
			REQUIRE(g::target(edge) == node.vertex);
			REQUIRE(node.parent == parent.vertex);
			acc.insert(acc.end(), child.begin(), child.end());
		};
		std::vector<V> pre;
		for (auto node : reference(rows, {0}, false)) pre.push_back(node[0]);
		REQUIRE(g::dfs_fold(graph, 0, init, fold) == pre);
		std::vector<V> trace_fold;
		auto finalize = [&](auto &, g::visit node) { trace_fold.push_back(node.vertex); };
		REQUIRE(g::dfs_fold(graph, 0, init, fold, finalize) == pre);
		std::vector<V> exits;
		for (auto event : reference_events(rows, {0}))
			if (event[0] == 2) exits.push_back(event[1]);
		REQUIRE(trace_fold == exits);
	}
}

TEST_CASE("traversal fuzz: stored and generated searches against queue and recursive models", "[graph][fuzz][traversal]") {
	f::sequence([](auto &random, auto step) {
		auto const rows = gf::shaped_rows(random, step);
		std::vector<V> sources;
		if (!rows.empty()) {
			for (std::size_t k = 0, count = std::size_t(random() % 5); k < count; ++k) sources.push_back(V(random() % rows.size()));
		}
		auto const reach = gf::reachability(rows);
		for (bool breadth : {false, true}) {
			auto const expected = reference(rows, sources, breadth);
			for (V v = 0; v < rows.size(); ++v) {
				bool reached = false;
				for (auto s : sources) reached = reached || reach[s][v];
				REQUIRE(reached == (std::ranges::find(expected, v, [](auto r) { return r[0]; }) != expected.end()));
			}
		}
		auto exercise_graph = [&](auto const &graph) {
			auto const cut = std::size_t(random() % (rows.size() + 1));
			exercise(g::bfs(graph, sources), rows, sources, true, cut);
			exercise(g::dfs(graph, sources), rows, sources, false, cut);
			check_events(graph, rows);
			if (!rows.empty()) {
				REQUIRE(collect(g::bfs(graph, V(0))) == reference(rows, {0}, true));
				REQUIRE(collect(g::dfs(graph, V(0))) == reference(rows, {0}, false));
			}
		};
		exercise_graph(rows);
		auto const generated = g::implicit_graph(rows.size(), [&](V u) { return rows[u]; });
		exercise_graph(generated);
		auto const spans = g::implicit_graph(rows.size(), [&](V u) { return std::span<V const>(rows[u]); });
		REQUIRE(collect(g::bfs(spans, std::span<V const>(sources))) == reference(rows, sources, true));
		REQUIRE(collect(g::dfs(spans, sources | std::views::transform([](V v) { return v; }))) == reference(rows, sources, false));
		auto const csr = g::csr<V>(rows.size(), gf::numbered_arcs(rows));
		REQUIRE(collect(g::bfs(csr, gf::InputOnly<V>{{sources}})) == reference(rows, sources, true));
		REQUIRE(collect(g::dfs(csr, gf::InputOnly<V>{{sources}})) == reference(rows, sources, false));
		std::vector<std::list<V>> forward;
		for (auto const &row : rows) forward.emplace_back(row.begin(), row.end());
		REQUIRE(collect(g::dfs(forward, sources)) == reference(rows, sources, false));
		REQUIRE(collect(g::bfs(forward, sources)) == reference(rows, sources, true));
	});
}

TEST_CASE("traversal fuzz: caller markers block vertices and retain marks", "[graph][fuzz][traversal]") {
	f::sequence([](auto &random, auto step) {
		auto const rows = gf::shaped_rows(random, step);
		std::vector<V> sources(rows.size());
		std::iota(sources.begin(), sources.end(), V(0));
		std::ranges::shuffle(sources, random);
		std::vector<bool> blocked(rows.size());
		for (std::size_t v = 0; v < rows.size(); ++v) blocked[v] = random() % 4 == 0;
		auto check = [&](auto &marks, auto reset) {
			for (bool breadth : {false, true}) {
				reset();
				for (V v = 0; v < rows.size(); ++v)
					if (blocked[v]) marks.try_visit(v);
				auto run = [&](auto view) {
					REQUIRE(collect(view) == reference(rows, sources, breadth, blocked));
					for (V v = 0; v < rows.size(); ++v) {
						REQUIRE(marks.visited(v));
						REQUIRE(view.reachable(v));
					}
					REQUIRE(collect(view).empty());
					reset();
					view.restart(sources);
					REQUIRE(collect(view) == reference(rows, sources, breadth));
				};
				if (breadth)
					run(g::bfs(rows, sources, marks));
				else
					run(g::dfs(rows, sources, marks));
			}
		};
		g::dense_marker dense(rows.size());
		check(dense, [&] { dense.reset(); });
		g::epoch_marker epoch(rows.size());
		check(epoch, [&] { epoch.next_run(); });
		g::hash_marker hash;
		check(hash, [&] { hash.clear(); });
	});
}

TEST_CASE("traversal fuzz: allocation sweeps retry lazy state and generated rows", "[graph][fuzz][allocation]") {
	Rows rows(96);
	for (V v = 0; v + 1 < rows.size(); ++v) rows[v] = {v, v + 1, v + 1};
	std::vector<V> const sources{0, 95, 0};
	auto const generated = g::implicit_graph(rows.size(), [&](V u) { return rows[u]; });
	auto sweep = [&](auto make, bool breadth) {
		auto const expected = reference(rows, sources, breadth);
		for (int operation = 0; operation < 6; ++operation) {
			f::allocation_sweep(make, [&](auto &view) {
					if (operation == 0) { for ([[maybe_unused]] auto node : view) {} }
					if (operation == 1) view.finish();
					if (operation == 2) view.restart(sources).finish();
					if (operation == 3) { auto copy = view.clone(); copy.finish(); }
					if (operation == 4) { { auto it = view.begin(); ++it; } auto copy = view.clone(); copy.finish(); }
					if (operation == 5) { auto fresh = make(); fresh.finish(); } }, [&](auto &view, bool) {
					view.restart(sources);
					REQUIRE(collect(view) == expected);
					check_reachable(view, rows.size(), expected); });
		}
	};
	sweep([&] { return g::bfs(rows, V(0)); }, true);
	sweep([&] { return g::dfs(rows, V(0)); }, false);
	sweep([&] { return g::bfs(generated, sources); }, true);
	sweep([&] { return g::dfs(generated, sources); }, false);
	for (bool breadth : {false, true}) {
		auto marker_sweep = [&](auto &marks, auto reset) {
			auto external = [&](auto make) {
				for (int operation = 0; operation < 4; ++operation) {
					f::allocation_sweep([&] { reset(); return make(); },
										[&](auto &view) {
											if (operation == 0) view.finish();
											if (operation == 1) {
												auto fresh = make();
												fresh.finish();
											}
											if (operation == 2) view.restart(sources).finish();
											if (operation == 3) {
												auto copy = view.clone();
												copy.finish();
											}
										},
										[&](auto &view, bool) {
											reset();
											view.restart(sources);
											REQUIRE(collect(view) == reference(rows, sources, breadth));
										});
				}
			};
			if (breadth)
				external([&] { return g::bfs(generated, sources, marks); });
			else
				external([&] { return g::dfs(generated, sources, marks); });
		};
		g::epoch_marker epoch(rows.size());
		marker_sweep(epoch, [&] { epoch.next_run(); });
		g::hash_marker hash;
		marker_sweep(hash, [&] { hash.clear(); });
	}
	for (int operation = 0; operation < 4; ++operation) {
		f::allocation_sweep([] { return 0; }, [&](auto &) {
			if (operation == 0) g::dfs_visit(generated, V(0), g::skip, g::skip, g::skip);
			if (operation == 1) g::dfs_visit(generated, g::events([](V, V) {}));
			if (operation == 2) (void)g::dfs_fold(generated, 0, [](g::visit) { return 1; }, [](int &a, int b, auto...) { a += b; });
			if (operation == 3) (void)g::dfs_fold(generated, 0, [](g::visit) { return 1; }, [](int &a, int b, auto...) { a += b; }, [](int &, g::visit) {}); }, [&](auto &, bool) { check_events(generated, rows); });
	}
}

TEST_CASE("traversal fuzz: sparse high vertex ids and iterator generation boundaries", "[graph][fuzz][limits]") {
	V const first = g::none - 4;
	auto graph = g::implicit_graph(std::size_t(g::none), [=](V v) {
		return v >= first && v + 1 < g::none ? std::vector<V>{v + 1} : std::vector<V>{};
	});
	g::hash_marker marks;
	auto check = [&](auto view) {
		auto expected = first;
		for (auto node : view) {
			REQUIRE(node.vertex == expected++);
			REQUIRE(node.depth == node.vertex - first);
		}
		REQUIRE(expected == g::none);
	};
	check(g::bfs(graph, first, marks));
	marks.clear();
	check(g::dfs(graph, first, marks));
	Rows const rows{{1}, {2}, {}};
	auto boundary = [&](auto view) {
		g::detail::search_view_test_access::before_32bit_wrap(view);
		REQUIRE(collect(view) == reference(rows, {0}, true));
		view.restart(0);
		REQUIRE(collect(view) == reference(rows, {0}, true));
	};
	boundary(g::bfs(rows, V(0)));
	boundary(g::dfs(rows, V(0)));
}

TEST_CASE("traversal fuzz: move assignment replaces larger domains and moved sources restart", "[graph][fuzz][reuse]") {
	Rows large(130), small{{0}}, empty;
	for (V v = 0; v + 1 < large.size(); ++v) large[v].push_back(v + 1);
	std::vector<V> const roots{0};
	auto replace = [&](auto make) {
		auto view = make(large, roots);
		view.finish();
		view = make(small, roots);
		REQUIRE(collect(view) == Records{{0, 0, 0}});
		view = make(empty, std::vector<V>{});
		REQUIRE(collect(view).empty());
		view = make(large, roots);
		auto moved = std::move(view);
		view.restart(0).finish();
		REQUIRE(view.reachable(129));
		REQUIRE(collect(moved).size() == large.size());
	};
	replace([](auto const &rows, auto const &sources) { return g::bfs(rows, sources); });
	replace([](auto const &rows, auto const &sources) { return g::dfs(rows, sources); });
}
