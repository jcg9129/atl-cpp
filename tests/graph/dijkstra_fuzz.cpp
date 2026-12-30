#include <atl/ds/indexed_d_ary_heap.hpp>
#include <atl/ds/radix_heap.hpp>
#include <atl/graph/csr.hpp>
#include <atl/graph/dijkstra.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <list>
#include <optional>
#include <span>
#include <tuple>
#include <vector>
#include "../graph_fuzz_support.hpp"

namespace dijkstra_fuzz_fixture {
	struct ReadEdge {
		atl::graph::vertex_id to;
		unsigned value;
		std::function<unsigned(unsigned)> const *read;
	};
}

template<>
struct atl::graph::graph_traits<dijkstra_fuzz_fixture::ReadEdge> {
	static auto target(dijkstra_fuzz_fixture::ReadEdge const &e) { return e.to; }

	static auto weight(dijkstra_fuzz_fixture::ReadEdge const &e) { return (*e.read)(e.value); }
};

namespace {
	namespace g = atl::graph;
	namespace f = atl_test::fuzz;
	namespace gf = atl_test::graph_fuzz;
	using gf::V;
	template<typename D>
	using Rows = std::vector<std::vector<g::edge<D>>>;

	/** @brief Synchronous Bellman-Ford: each pass considers paths with one more edge. */
	template<typename D, typename W>
	std::vector<D> bellman_ford(Rows<W> const &rows, std::vector<V> const &sources) {
		D const infinity = (std::numeric_limits<D>::max)();
		std::vector<D> distance(rows.size(), infinity);
		for (auto s : sources) distance[s] = 0;
		for (std::size_t pass = 1; pass < rows.size(); ++pass) {
			auto next = distance;
			for (V u = 0; u < rows.size(); ++u)
				if (distance[u] != infinity)
					for (auto const &edge : rows[u]) next[edge.to] = (std::min)(next[edge.to], D(distance[u] + D(edge.weight)));
			distance = std::move(next);
		}
		return distance;
	}

	template<typename View, typename W, typename D>
	void check(View const &view, Rows<W> const &rows, std::vector<V> const &sources, std::vector<D> const &distance,
			   std::vector<bool> const &visible) {
		D const infinity = (std::numeric_limits<D>::max)();
		for (V v = 0; v < rows.size(); ++v) {
			CAPTURE(v);
			REQUIRE(view.reachable(v) == visible[v]);
			REQUIRE(view.distance(v) == (visible[v] ? distance[v] : infinity));
			auto const path = view.path_to(v);
			auto const edges = view.edges_to(v);
			if (!visible[v]) {
				REQUIRE(view.parent(v) == g::none);
				REQUIRE(path.empty());
				REQUIRE(std::ranges::empty(edges));
				continue;
			}
			REQUIRE_FALSE(path.empty());
			REQUIRE(path.size() <= rows.size());
			REQUIRE(path.back() == v);
			REQUIRE(std::ranges::find(sources, path.front()) != sources.end());
			std::vector<bool> seen(rows.size());
			D length = 0;
			std::size_t index = 1;
			for (auto const &edge : edges) {
				REQUIRE(index < path.size());
				REQUIRE(g::target(edge) == path[index]);
				REQUIRE(std::ranges::any_of(rows[path[index - 1]], [&](auto const &e) { return e.to == path[index] && e.weight == g::weight(edge); }));
				REQUIRE(view.parent(path[index]) == path[index - 1]);
				REQUIRE(g::target(view.edge_to(path[index])) == path[index]);
				REQUIRE(g::weight(view.edge_to(path[index])) == g::weight(edge));
				length = D(length + D(g::weight(edge)));
				++index;
			}
			REQUIRE(index == path.size());
			REQUIRE(length == distance[v]);
			for (auto u : path) {
				REQUIRE(u < rows.size());
				REQUIRE(visible[u]);
				REQUIRE_FALSE(seen[u]);
				seen[u] = true;
			}
			if (std::ranges::find(sources, v) != sources.end())
				REQUIRE(view.parent(v) == v);
			else {
				auto const p = view.parent(v);
				REQUIRE(p != v);
				REQUIRE(D(distance[p] + D(g::weight(view.edge_to(v)))) == distance[v]);
			}
		}
	}

	template<typename View, typename W, typename D>
	void check_finished(View const &view, Rows<W> const &rows, std::vector<V> const &sources, std::vector<D> const &distance) {
		std::vector<bool> visible(rows.size());
		for (std::size_t v = 0; v < rows.size(); ++v) visible[v] = distance[v] != (std::numeric_limits<D>::max)();
		check(view, rows, sources, distance, visible);
	}

	template<typename View>
	auto settlements(View &&view) {
		using D = decltype(view.distance(0));
		std::vector<std::tuple<V, V, D>> result;
		for (auto node : view) result.emplace_back(node.vertex, node.parent, node.distance);
		return result;
	}

	template<typename View>
	void exercise(View view, Rows<int> const &rows, std::vector<V> const &sources, std::size_t cut) {
		auto const expected = bellman_ford<int>(rows, sources);
		std::vector<bool> visible(rows.size());
		check(view, rows, sources, expected, visible);
		int previous = 0;
		auto stop = f::reentrant_callback([&] { return rows.size(); }, [&](auto const &node) {
			REQUIRE(node.distance == expected[node.vertex]);
			REQUIRE(rows[node.vertex].size() == g::out_edges(rows, node.vertex).size());
			return std::size_t(std::ranges::count(visible, true)) >= cut; });
		for (auto node : view) {
			REQUIRE_FALSE(visible[node.vertex]);
			visible[node.vertex] = true;
			REQUIRE(node.distance >= previous);
			previous = node.distance;
			REQUIRE(view.parent(node.vertex) == node.parent);
			check(view, rows, sources, expected, visible);
			if (stop(node)) break;
		}
		auto copy = view.clone();
		check(copy, rows, sources, expected, visible);
		view.finish();
		check_finished(view, rows, sources, expected);
		copy.finish();
		check_finished(copy, rows, sources, expected);
		auto const order = settlements(view);
		REQUIRE(settlements(view) == order);
		check_finished(view, rows, sources, expected);
		view.restart(sources).finish();
		check_finished(view, rows, sources, expected);
		auto moved = std::move(view);
		REQUIRE(settlements(view).empty());
		view = std::move(moved);
		check_finished(view, rows, sources, expected);
		if (!rows.empty()) {
			V const source = V(rows.size() - 1);
			view.restart(source).finish();
			check_finished(view, rows, {source}, bellman_ford<int>(rows, {source}));
			view.restart(sources);
			for ([[maybe_unused]] auto node : view.rest()) {
			}
			check_finished(view, rows, sources, expected);
		}
	}
}

TEST_CASE("Dijkstra fuzz: all factories, heaps, early stop, paths and restart", "[graph][fuzz][dijkstra]") {
	f::sequence([](auto &random, auto step) {
		auto const plain = gf::shaped_rows(random, step, 6);
		Rows<int> rows(plain.size());
		std::vector<g::arc<int>> arcs;
		for (V u = 0; u < rows.size(); ++u)
			for (auto v : plain[u]) {
				int const w = step % 5 == 0 ? 0 : step % 5 == 1 ? 1
																: int(random() % 5);
				rows[u].push_back({v, w});
				arcs.push_back({u, v, w});
			}
		std::vector<V> sources;
		for (std::size_t i = 0, count = rows.empty() ? 0 : std::size_t(random() % 4); i < count; ++i) sources.push_back(V(random() % rows.size()));
		auto graph_check = [&](auto const &graph) {
			auto const cut = std::size_t(random() % (rows.size() + 1));
			exercise(g::dijkstra(graph, sources), rows, sources, cut);
			exercise(g::dijkstra<int>(graph, sources, atl::indexed_d_ary_heap<int>{}), rows, sources, cut);
			atl::radix_heap<int, V> heap;
			exercise(g::dijkstra(graph, sources, heap), rows, sources, cut);
			if (!rows.empty()) {
				V const source = V(random() % rows.size());
				exercise(g::dijkstra<int>(graph, source), rows, {source}, cut);
				exercise(g::dijkstra(graph, source, atl::indexed_d_ary_heap<int, 2>{}), rows, {source}, cut);
				atl::indexed_d_ary_heap<int> borrowed;
				exercise(g::dijkstra<int>(graph, source, borrowed), rows, {source}, cut);
			}
		};
		graph_check(rows);
		auto const graph = g::csr(rows.size(), arcs);
		// Generated owning rows force predecessor copies; stored rows borrow exact edges.
		auto generated = g::implicit_graph(rows.size(), [&](V u) { return rows[u]; });
		if (step % 2 == 0)
			graph_check(graph);
		else
			graph_check(generated);
		auto const expected = bellman_ford<int>(rows, sources);
		auto const inputs = gf::InputOnly<V>{{sources}};
		auto direct = g::dijkstra_view(graph, inputs, atl::radix_heap<int, V>{});
		direct.finish();
		check_finished(direct, rows, sources, expected);
		auto const spans = g::implicit_graph(rows.size(), [&](V u) { return std::span<g::edge<int> const>(rows[u]); });
		auto span_view = g::dijkstra(spans, std::span<V const>(sources)).finish();
		check_finished(span_view, rows, sources, expected);
		std::vector<std::list<g::edge<int>>> forward;
		for (auto const &row : rows) forward.emplace_back(row.begin(), row.end());
		auto const forward_view = g::dijkstra(forward, sources | std::views::transform([](V v) { return v; })).finish();
		check_finished(forward_view, rows, sources, expected);
	});
}

TEMPLATE_TEST_CASE("Dijkstra fuzz: accepted arithmetic weights and reserved maximum", "[graph][fuzz][weights]",
				   int, unsigned, signed char, unsigned char, char, wchar_t, char8_t, char16_t, char32_t,
				   short, unsigned short, long, unsigned long, long long, unsigned long long, float, double, long double) {
	using D = TestType;
	f::sequence([](auto &random, auto step) {
		auto const plain = gf::shaped_rows(random, step, 6);
		Rows<D> rows(plain.size());
		for (V u = 0; u < rows.size(); ++u)
			for (auto v : plain[u]) {
				D weight = D(random() % 4);
				if constexpr (std::floating_point<D>) weight = D(weight / D(4));
				rows[u].push_back({v, weight});
			}
		std::vector<V> const sources = rows.empty() ? std::vector<V>{} : std::vector<V>{0, V(random() % rows.size()), 0};
		auto const expected = bellman_ford<D>(rows, sources);
		auto const view = g::dijkstra(rows, sources).finish();
		check_finished(view, rows, sources, expected);
		auto const indexed = g::dijkstra<D>(rows, sources, atl::indexed_d_ary_heap<D>{}).finish();
		check_finished(indexed, rows, sources, expected);
	});
	D const maximum = (std::numeric_limits<D>::max)();
	D const near = [&] {
		if constexpr (std::floating_point<D>)
			return std::nextafter(maximum, D(0));
		else
			return D(maximum - 1);
	}();
	Rows<D> const boundary{{{1, near}}, {}, {}};
	auto const view = g::dijkstra(boundary, V(0)).finish();
	check_finished(view, boundary, {0}, bellman_ford<D>(boundary, {0}));
	REQUIRE(view.distance(1) == near);
	REQUIRE(view.distance(2) == maximum);
}

TEST_CASE("Dijkstra fuzz: wide sums and graph-reading weight accessors", "[graph][fuzz][dijkstra]") {
	Rows<unsigned> const rows{{{1, (std::numeric_limits<unsigned>::max)() - 1}}, {{2, 99}}, {}};
	auto const expected = bellman_ford<atl::uint64>(rows, {0});
	auto const wide = g::dijkstra<atl::uint64>(rows, V(0)).finish();
	check_finished(wide, rows, {0}, expected);
	auto accessor = f::reentrant_callback([&] { return rows.size(); }, [&](g::edge<unsigned> const &edge) {
		REQUIRE(edge.to < rows.size());
		return g::edge<atl::uint64>{edge.to, edge.weight}; });
	auto generated = g::implicit_graph(rows.size(), [&](V u) { return rows[u] | std::views::transform(std::ref(accessor)) | std::ranges::to<std::vector>(); });
	auto const read = g::dijkstra(generated, V(0)).finish();
	check_finished(read, rows, {0}, expected);
	std::function<unsigned(unsigned)> read_weight = f::reentrant_callback([&] { return rows.size(); }, [&](unsigned w) {
		REQUIRE(rows[0][0].to == 1);
		return w; });
	std::vector<std::vector<dijkstra_fuzz_fixture::ReadEdge>> adapted(rows.size());
	for (V u = 0; u < rows.size(); ++u)
		for (auto const &e : rows[u]) adapted[u].push_back({e.to, e.weight, &read_weight});
	auto const adapted_view = g::dijkstra<atl::uint64>(adapted, V(0)).finish();
	check_finished(adapted_view, rows, {0}, expected);
	atl::radix_heap<atl::uint64, V> heap;
	auto const borrowed = g::dijkstra<atl::uint64>(rows, std::array<V, 1>{0}, heap).finish();
	check_finished(borrowed, rows, {0}, expected);
}

TEST_CASE("Dijkstra fuzz: allocation sweeps for constructors, lazy runs and path queries", "[graph][fuzz][allocation]") {
	Rows<int> rows(130);
	for (V v = 0; v + 1 < 20; ++v) rows[v] = {{v, 0}, {v + 1, 4}, {v + 1, 1}};
	std::vector<V> const sources{0, 129, 0};
	auto const expected = bellman_ford<int>(rows, sources);
	auto const generated = g::implicit_graph(rows.size(), [&](V u) { return rows[u]; });
	auto sweep = [&](auto make, bool borrowed = false) {
		for (int operation = 0; operation < 8; ++operation) {
			f::allocation_sweep(make, [&](auto &view) {
				if (operation == 0) {
					if (borrowed) view.restart(V(0)).finish();
					else { auto fresh = make(); fresh.finish(); }
				}
				if (operation == 1) view.finish();
				if (operation == 2) { for ([[maybe_unused]] auto node : view) {} }
				if (operation == 3) view.restart(sources).finish();
				if (operation == 4) { auto copy = view.clone(); copy.finish(); }
				if (operation == 5) { view.finish(); (void)view.path_to(19); }
				if (operation == 6) { view.finish(); (void)view.edges_to(19); }
				if (operation == 7) { auto it = view.begin(); ++it; auto copy = view.clone(); copy.finish(); } }, [&](auto &view, bool) {
				view.restart(sources).finish();
				check_finished(view, rows, sources, expected);
				view.restart(V(129)).finish();
				check_finished(view, rows, {129}, bellman_ford<int>(rows, {129})); });
		}
	};
	sweep([&] { return g::dijkstra(rows, sources); });
	sweep([&] { return g::dijkstra(generated, sources, atl::indexed_d_ary_heap<int>{}); });
	atl::radix_heap<int, V> heap;
	sweep([&] { return g::dijkstra(generated, V(0), heap); }, true);
	// No live search borrows the queue while a constructor is being retried.
	auto constructors = [&](auto &queue) {
		auto run = [&](auto make, std::vector<V> const &roots) {
			using View = decltype(make());
			f::allocation_sweep([&] {
				queue = std::remove_reference_t<decltype(queue)>{};
				return std::optional<View>{}; },
								[&](auto &view) { view.emplace(make()); view->finish(); },
								[&](auto &view, bool) {
									if (view)
										view->restart(roots);
									else
										view.emplace(make());
									view->finish();
									check_finished(*view, rows, roots, bellman_ford<int>(rows, roots));
								});
		};
		run([&] { return g::dijkstra(generated, V(0), queue); }, {0});
		run([&] { return g::dijkstra<int>(generated, sources, queue); }, sources);
	};
	constructors(heap);
	atl::indexed_d_ary_heap<int> indexed;
	constructors(indexed);
}

TEST_CASE("Dijkstra fuzz: move assignment replaces domains and moved sources restart", "[graph][fuzz][reuse]") {
	Rows<int> large(130), small{{{0, 0}}}, empty;
	for (V v = 0; v + 1 < large.size(); ++v) large[v].push_back({v + 1, 1});
	auto view = g::dijkstra(large, V(0)).finish();
	view = g::dijkstra(small, V(0)).finish();
	check_finished(view, small, {0}, bellman_ford<int>(small, {0}));
	view = g::dijkstra(empty, std::vector<V>{}).finish();
	REQUIRE(settlements(view).empty());
	view = g::dijkstra(large, V(0));
	auto moved = std::move(view);
	view.restart(0).finish();
	check_finished(view, large, {0}, bellman_ford<int>(large, {0}));
	moved.finish();
	check_finished(moved, large, {0}, bellman_ford<int>(large, {0}));
}
