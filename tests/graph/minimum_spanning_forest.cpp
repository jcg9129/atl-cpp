#include <atl/graph/boruvka.hpp>
#include <atl/graph/dense_prim.hpp>
#include <atl/graph/kruskal.hpp>
#include <atl/graph/kruskal_reconstruction_forest.hpp>
#include <algorithm>
#include <array>
#include <catch2/catch.hpp>
#include <compare>
#include <cstdint>
#include <forward_list>
#include <functional>
#include <iterator>
#include <limits>
#include <optional>
#include <random>
#include <ranges>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>
#include "../expect_abort.hpp"

struct mst_record {
	atl::graph::vertex_id start;
	atl::graph::vertex_id finish;
	int cost;
};

namespace atl::graph {
	template<>
	struct graph_traits<mst_record> {
		static vertex_id source(mst_record const &e) { return e.start; }

		static vertex_id target(mst_record const &e) { return e.finish; }

		static int weight(mst_record const &e) { return e.cost; }
	};
}

namespace g = atl::graph;

namespace {
	using id = g::vertex_id;
	using edge = g::arc<int>;
	using edges = std::vector<edge>;

	struct partition {
		std::vector<id> label;
		id count;

		explicit partition(id n) : label(n), count(n) {
			for (id v = 0; v < n; ++v) label[v] = v;
		}

		bool unite(id a, id b) {
			auto old = label[b], replacement = label[a];
			if (old == replacement) return false;
			for (auto &v : label)
				if (v == old) v = replacement;
			--count;
			return true;
		}
	};

	template<typename Compare = std::less<>>
	auto list_oracle(edges const &list, Compare = {}) {
		return [&list](std::span<id const> component, std::span<std::optional<g::cut_edge<int>>> best, auto const &comp) {
			id previous = 0;
			std::vector<bool> seen(best.size());
			for (auto c : component) {
				REQUIRE(c < best.size());
				if (!seen[c]) {
					REQUIRE(c == previous++);
					seen[c] = true;
				}
			}
			for (auto const &entry : best) REQUIRE(!entry);
			for (id i = 0; i < list.size(); ++i) {
				auto const &e = list[i];
				auto a = component[e.from], b = component[e.to];
				if (a == b) continue;
				for (auto c : {a, b})
					if (!best[c] || comp(e.weight, best[c]->e.weight)) best[c] = g::cut_edge<int>{e, i};
			}
		};
	}

	template<typename Compare>
	std::vector<id> acceptance(id n, edges const &list, Compare comp) {
		partition sets(n);
		std::vector<bool> scanned(list.size());
		std::vector<id> result;
		for (std::size_t step = 0; step < list.size(); ++step) {
			id chosen = g::none;
			for (id i = 0; i < list.size(); ++i)
				if (!scanned[i] && (chosen == g::none || comp(list[i].weight, list[chosen].weight))) chosen = i;
			scanned[chosen] = true;
			auto const &e = list[chosen];
			if (sets.unite(e.from, e.to)) result.push_back(chosen);
		}
		return result;
	}

	std::pair<id, std::int64_t> brute(id n, edges const &list) {
		partition all(n);
		for (auto const &e : list) all.unite(e.from, e.to);
		std::int64_t optimum = (std::numeric_limits<std::int64_t>::max)();
		for (std::uint64_t mask = 0; mask < (std::uint64_t(1) << list.size()); ++mask) {
			partition sets(n);
			std::int64_t total = 0;
			bool forest = true;
			for (std::size_t i = 0; i < list.size(); ++i)
				if ((mask >> i) & 1U) {
					auto const &e = list[i];
					if (!sets.unite(e.from, e.to)) {
						forest = false;
						break;
					}
					total += e.weight;
				}
			if (forest && sets.count == all.count) optimum = (std::min)(optimum, total);
		}
		return {all.count, optimum};
	}

	void verify(id n, edges const &list, bool exhaustive) {
		auto result = g::kruskal<std::int64_t>(n, list);
		if (exhaustive) {
			auto [components, total] = brute(n, list);
			REQUIRE(result.components == components);
			REQUIRE(result.total == total);
		}
		REQUIRE(result.edge_ids == acceptance(n, list, std::less<>{}));
		partition selected(n);
		std::int64_t sum = 0;
		for (auto i : result.edge_ids) {
			REQUIRE(i < list.size());
			REQUIRE(selected.unite(list[i].from, list[i].to));
			sum += list[i].weight;
		}
		REQUIRE(selected.count == result.components);
		REQUIRE(sum == result.total);
		REQUIRE(result.edge_ids.size() == n - result.components);

		std::vector<unsigned> calls(std::size_t(n) * n);
		auto cost = [&](id u, id v) -> std::optional<int> {
			REQUIRE(u < v);
			REQUIRE(++calls[std::size_t(u) * n + v] == 1);
			std::optional<int> value;
			for (auto const &e : list)
				if (((e.from == u && e.to == v) || (e.from == v && e.to == u)) && (!value || e.weight < *value)) value = e.weight;
			return value;
		};
		auto dense = g::dense_prim<std::int64_t>(n, cost);
		REQUIRE(dense.components == result.components);
		REQUIRE(dense.total == result.total);
		partition dense_sets(n);
		id roots = 0;
		sum = 0;
		for (id v = 0; v < n; ++v) {
			auto p = dense.parent[v];
			if (p == g::none) {
				++roots;
				continue;
			}
			REQUIRE(p < n);
			REQUIRE(dense_sets.unite(p, v));
			std::optional<int> value;
			for (auto const &e : list)
				if (((e.from == p && e.to == v) || (e.from == v && e.to == p)) && (!value || e.weight < *value)) value = e.weight;
			REQUIRE(value);
			if (value) sum += *value;
		}
		REQUIRE(roots == dense.components);
		REQUIRE(sum == dense.total);
		for (id v = 0; v < n; ++v)
			if (dense.parent[v] == g::none)
				for (id u = 0; u < v; ++u) REQUIRE(dense_sets.label[u] != dense_sets.label[v]);
		for (id u = 0; u < n; ++u)
			for (id v = u + 1; v < n; ++v) REQUIRE(calls[std::size_t(u) * n + v] == 1);

		auto oracle = list_oracle(list);
		auto implicit = g::boruvka<int, std::int64_t>(n, oracle);
		REQUIRE(implicit.components == result.components);
		REQUIRE(implicit.total == result.total);
		partition implicit_sets(n);
		sum = 0;
		for (auto const &e : implicit.edges) {
			REQUIRE(e.from < e.to);
			REQUIRE(e.id < list.size());
			REQUIRE(implicit_sets.unite(e.from, e.to));
			REQUIRE((std::min)(list[e.id].from, list[e.id].to) == e.from);
			REQUIRE((std::max)(list[e.id].from, list[e.id].to) == e.to);
			sum += list[e.id].weight;
		}
		REQUIRE(sum == result.total);
		REQUIRE(implicit_sets.count == result.components);
	}

	template<typename T>
	concept has_total = requires(T const &value) { value.total; };
	static_assert(!has_total<g::kruskal_result<>> && !has_total<g::dense_prim_result<>> && !has_total<g::boruvka_result<>>);
	static_assert(std::is_aggregate_v<g::kruskal_result<>> && std::is_aggregate_v<g::kruskal_result<double>>);
	static_assert(std::is_aggregate_v<g::dense_prim_result<>> && std::is_aggregate_v<g::dense_prim_result<double>>);
	static_assert(std::is_aggregate_v<g::boruvka_result<>> && std::is_aggregate_v<g::boruvka_result<double>>);

	constexpr bool constant_forest() {
		std::array<edge, 4> list{{{0, 1, -2}, {1, 2, 3}, {0, 2, 5}, {1, 1, -9}}};
		auto k = g::kruskal<int>(3, list);
		auto p = g::dense_prim<int>(3, [](id u, id v) { return int(u + v); });
		auto b = g::boruvka<int, int>(2, [](auto, auto best, auto const &) { best[0] = g::cut_edge<int>{{0, 1, 7}}; });
		auto r = g::kruskal_reconstruction_forest(3, list);
		return k.total == 1 && k.edge_ids == std::vector<id>{0, 1} && p.total == 3 && b.total == 7 && r.roots == std::vector<id>{4};
	}

	static_assert(constant_forest());
}

TEST_CASE("spanning forests: exhaustive bounded multigraphs through five vertices", "[graph]") {
	// Every multiset of at most four records, including loops and parallel edges,
	// with weights {-1,0,1}, for n<=5. Input permutations are exercised randomly below.
	for (id n = 0; n <= 5; ++n) {
		edges vocabulary;
		for (id u = 0; u < n; ++u)
			for (id v = u; v < n; ++v)
				for (int w = -1; w <= 1; ++w) vocabulary.push_back({u, v, w});
		edges list;
		auto enumerate = [&](auto &&self, std::size_t first, unsigned remaining) -> void {
			verify(n, list, true);
			if (remaining == 0) return;
			for (std::size_t i = first; i < vocabulary.size(); ++i) {
				list.push_back(vocabulary[i]);
				self(self, i, remaining - 1);
				list.pop_back();
			}
		};
		enumerate(enumerate, 0, 4);
	}
}

TEST_CASE("spanning forests: exhaustive simple four-vertex weighted graphs", "[graph]") {
	for (unsigned code = 0; code < 4096; ++code) {
		unsigned state = code;
		edges list;
		for (id u = 0; u < 4; ++u)
			for (id v = u + 1; v < 4; ++v) {
				auto digit = state % 4;
				state /= 4;
				if (digit != 0) list.push_back({u, v, int(digit) - 2});
			}
		verify(4, list, true);
	}
}

TEST_CASE("spanning forests: random ranges comparators reuse and reconstruction minimax", "[graph]") {
	std::mt19937 random(19022); // NOLINT(bugprone-random-generator-seed): reproducible test cases.
	for (unsigned trial = 0; trial < 180; ++trial) {
		id n = id(2 + random() % 40);
		edges list;
		for (unsigned i = 0; i < 350; ++i) list.push_back({id(random() % n), id(random() % n), int(random() % 301) - 150});
		verify(n, list, false);
		auto expected = g::kruskal<std::int64_t>(n, list);
		auto comparison = g::kruskal<std::int64_t>(n, list, [](int a, int b) { return a < b; });
		REQUIRE(comparison.edge_ids == expected.edge_ids);
		REQUIRE(comparison.total == expected.total);
		std::forward_list<edge> forward(list.begin(), list.end());
		REQUIRE(g::kruskal<std::int64_t>(n, forward).edge_ids == expected.edge_ids);
		auto descending = g::kruskal<std::int64_t>(n, list, std::greater<>{});
		REQUIRE(descending.edge_ids == acceptance(n, list, std::greater<>{}));
		REQUIRE(g::kruskal(n, list, [](int a, int b) { return a > b; }).edge_ids == descending.edge_ids);
		auto oracle = list_oracle(list);
		REQUIRE((g::boruvka<int, std::int64_t>(n, oracle, std::greater<>{}).total == descending.total));

		std::vector<id> buffer(100, 42);
		buffer.reserve(200);
		auto const capacity = buffer.capacity();
		auto const *storage = buffer.data();
		auto info = g::kruskal<std::int64_t>(n, list, buffer);
		REQUIRE(info.total == expected.total);
		REQUIRE(info.components == expected.components);
		REQUIRE(buffer == expected.edge_ids);
		REQUIRE(buffer.capacity() == capacity);
		REQUIRE(buffer.data() == storage);
		REQUIRE(g::kruskal(n, forward, buffer).components == expected.components);
		REQUIRE(buffer == expected.edge_ids);

		auto cost = [&](id u, id v) -> std::optional<int> {
			std::optional<int> best;
			for (auto const &e : list)
				if (((e.from == u && e.to == v) || (e.from == v && e.to == u)) && (!best || e.weight < *best)) best = e.weight;
			return best;
		};
		auto dense = g::dense_prim<double>(n, cost);
		auto dense_info = g::dense_prim<double>(n, cost, buffer);
		REQUIRE(dense_info.total == dense.total);
		REQUIRE(dense_info.components == dense.components);
		REQUIRE(buffer == dense.parent);
		REQUIRE(buffer.data() == storage);
		REQUIRE(g::dense_prim(n, cost).parent == dense.parent);
		REQUIRE(g::dense_prim(n, cost, buffer).components == dense.components);
		auto maximum_cost = [&](id u, id v) -> std::optional<int> {
			std::optional<int> best;
			for (auto const &e : list)
				if (((e.from == u && e.to == v) || (e.from == v && e.to == u)) && (!best || e.weight > *best)) best = e.weight;
			return best;
		};
		REQUIRE(g::dense_prim<std::int64_t>(n, maximum_cost, std::greater<>{}).total == descending.total);

		std::vector<g::selected_edge> selected(90);
		selected.reserve(200);
		auto const *selected_storage = selected.data();
		auto implicit = g::boruvka<int, double>(n, oracle);
		auto implicit_info = g::boruvka<int, double>(n, oracle, selected);
		REQUIRE(implicit_info.total == implicit.total);
		REQUIRE(implicit_info.components == implicit.components);
		REQUIRE(selected.size() == implicit.edges.size());
		for (std::size_t i = 0; i < selected.size(); ++i) {
			REQUIRE(selected[i].id == implicit.edges[i].id);
			REQUIRE(selected[i].from == implicit.edges[i].from);
			REQUIRE(selected[i].to == implicit.edges[i].to);
		}
		REQUIRE(selected.data() == selected_storage);
		REQUIRE(g::boruvka<int>(n, oracle, selected).components == expected.components);
		REQUIRE(g::boruvka<int>(n, oracle).edges.size() == selected.size());

		auto hierarchy = g::kruskal_reconstruction_forest(n, forward);
		REQUIRE(hierarchy.merges.size() == expected.edge_ids.size());
		REQUIRE(hierarchy.roots.size() == expected.components);
		REQUIRE(std::ranges::is_sorted(hierarchy.roots));
		std::vector<id> parent(n + hierarchy.merges.size(), g::none);
		for (std::size_t i = 0; i < hierarchy.merges.size(); ++i) {
			auto const &merge = hierarchy.merges[i];
			REQUIRE(merge.left < merge.right);
			REQUIRE(merge.right < n + i);
			REQUIRE(merge.id == expected.edge_ids[i]);
			REQUIRE(merge.weight == list[merge.id].weight);
			REQUIRE(parent[merge.left] == g::none);
			REQUIRE(parent[merge.right] == g::none);
			parent[merge.left] = parent[merge.right] = id(n + i);
		}
		std::vector<id> actual_roots;
		for (id v = 0; v < parent.size(); ++v)
			if (parent[v] == g::none) actual_roots.push_back(v);
		REQUIRE(actual_roots == hierarchy.roots);
		// Independent minimax Floyd-Warshall, including negative edges.
		constexpr int unreachable = 1000000;
		std::vector<std::vector<int>> distance(n, std::vector<int>(n, unreachable));
		for (id v = 0; v < n; ++v) distance[v][v] = (std::numeric_limits<int>::lowest)();
		for (auto const &e : list)
			if (e.from != e.to) distance[e.from][e.to] = distance[e.to][e.from] = (std::min)(distance[e.from][e.to], e.weight);
		for (id k = 0; k < n; ++k)
			for (id u = 0; u < n; ++u)
				for (id v = 0; v < n; ++v)
					distance[u][v] = (std::min)(distance[u][v], (std::max)(distance[u][k], distance[k][v]));
		for (id u = 0; u < n; ++u)
			for (id v = u + 1; v < n; ++v) {
				std::vector<bool> ancestor(parent.size());
				for (id node = u; node != g::none; node = parent[node]) ancestor[node] = true;
				id lca = v;
				while (lca != g::none && !ancestor[lca]) lca = parent[lca];
				if (lca == g::none)
					REQUIRE(distance[u][v] == unreachable);
				else {
					REQUIRE(lca >= n);
					REQUIRE(hierarchy.merges[lca - n].weight == distance[u][v]);
				}
			}
	}
}

TEST_CASE("spanning forests: frozen-cut adversarial cycle and termination", "[graph]") {
	unsigned phases = 0;
	auto cyclic = [&](auto component, auto best, auto const &) {
		++phases;
		REQUIRE(component.size() == 4);
		if (phases == 1) {
			best[0] = g::cut_edge<int>{{0, 1, -1}};
			best[1] = g::cut_edge<int>{{1, 2, -1}};
			best[2] = g::cut_edge<int>{{2, 0, -1}};
		} else {
			REQUIRE(component[0] == 0);
			REQUIRE(component[1] == 0);
			REQUIRE(component[2] == 0);
			REQUIRE(component[3] == 1);
		}
	};
	auto result = g::boruvka<int, int>(4, cyclic);
	REQUIRE(phases == 2);
	REQUIRE(result.components == 2);
	REQUIRE(result.total == -2);
	REQUIRE(result.edges.size() == 2);
	REQUIRE(result.edges[0].from == 0);
	REQUIRE(result.edges[0].to == 1);
	REQUIRE(result.edges[1].from == 1);
	REQUIRE(result.edges[1].to == 2);
	REQUIRE(result.edges[0].id == g::none);
	unsigned connected_phases = 0;
	auto connected = [&](auto, auto best, auto const &) { ++connected_phases; best[0] = g::cut_edge<int>{{1, 0, 3}, 9}; };
	REQUIRE(g::boruvka<int>(2, connected).components == 1);
	REQUIRE(connected_phases == 1);
}

TEST_CASE("spanning forests: empty singleton isolated ties wide sums and weight domains", "[graph]") {
	for (id n : {id(0), id(1), id(7)}) verify(n, {}, true);
	verify(6, {{0, 0, -4}, {1, 1, 3}, {0, 2, -3}, {2, 0, -3}, {2, 3, 1}}, true);
	auto no_cost = [](id, id) -> int { CHECK(false); return 0; };
	auto no_oracle = [](auto, auto, auto const &) { FAIL("empty and singleton must not call oracle"); };
	for (id n : {id(0), id(1)}) {
		REQUIRE(g::dense_prim<int>(n, no_cost).total == 0);
		REQUIRE((g::boruvka<int, int>(n, no_oracle).total == 0));
		REQUIRE(g::kruskal<int>(n, edges{}).total == 0);
		auto hierarchy = g::kruskal_reconstruction_forest(n, edges{});
		REQUIRE(hierarchy.merges.empty());
		REQUIRE(hierarchy.roots.size() == n);
	}
	auto tie = g::dense_prim<int>(5, [](id, id) { return -1; });
	REQUIRE(tie.parent == std::vector<id>{g::none, 0, 0, 0, 0});
	REQUIRE(tie.total == -4);
	auto distant_tie = g::dense_prim(4, [](id u, id v) { return u == 0 && v == 3 ? -1 : 0; });
	REQUIRE(distant_tie.parent == std::vector<id>{g::none, 0, 0, 0});
	edges extremes{{0, 1, (std::numeric_limits<int>::lowest)()}, {1, 2, (std::numeric_limits<int>::lowest)()}, {2, 3, (std::numeric_limits<int>::max)()}};
	REQUIRE(g::kruskal<std::int64_t>(4, extremes).total == -2147483649LL);
	REQUIRE(g::kruskal<double>(4, extremes).total == -2147483649.0);
	std::vector<g::arc<double>> floating{{0, 1, -0.5}, {1, 2, 0.25}, {0, 2, 1.0}};
	REQUIRE(g::kruskal<double>(3, floating).total == -0.25);
	std::vector<g::arc<double>> infinity{{0, 1, (std::numeric_limits<double>::infinity)()}};
	REQUIRE(g::kruskal(2, infinity).edge_ids == std::vector<id>{0});
	REQUIRE(g::dense_prim(2, [](id, id) { return -(std::numeric_limits<double>::infinity)(); }).parent == std::vector<id>{g::none, 0});

	struct key {
		int value;
	}; // No default infinity or arithmetic needed.

	std::vector<g::arc<key>> keys{{0, 1, {2}}, {1, 2, {1}}};
	auto compare = [](key a, key b) { return a.value < b.value; };
	REQUIRE(g::kruskal(3, keys, compare).edge_ids == std::vector<id>{1, 0});
	REQUIRE(g::dense_prim(3, [](id u, id v) { return key{int(u + v)}; }, compare).components == 1);
	std::vector<id> reused(10, 0);
	reused.reserve(20);
	REQUIRE(g::kruskal(0, edges{}, reused).components == 0);
	REQUIRE(reused.empty());
	REQUIRE(g::dense_prim(0, no_cost, reused).components == 0);
	REQUIRE(reused.empty());
	std::vector<g::selected_edge> selected(10);
	REQUIRE(g::boruvka<int>(0, no_oracle, selected).components == 0);
	REQUIRE(selected.empty());
}

TEST_CASE("spanning forests: all integral byte widths and signs", "[graph]") {
	std::mt19937_64 random(822); // NOLINT(bugprone-random-generator-seed): reproducible test cases.
	auto exercise = [&]<typename W>() {
		std::vector<g::arc<W>> list;
		list.reserve(530002);
		for (unsigned i = 0; i < 530000; ++i) list.push_back({id(i), id(i + 1), static_cast<W>(random())});
		list.push_back({0, 1, (std::numeric_limits<W>::lowest)()});
		list.push_back({1, 2, (std::numeric_limits<W>::max)()});
		auto less = [](W a, W b) { return a < b; };
		auto greater = [](W a, W b) { return a > b; };
		auto prefix = std::span<g::arc<W> const>(list).first(70000);
		REQUIRE(g::kruskal(70001, prefix).edge_ids == g::kruskal(70001, prefix, less).edge_ids);
		REQUIRE(g::kruskal(70001, prefix, std::greater<>{}).edge_ids == g::kruskal(70001, prefix, greater).edge_ids);
		REQUIRE(g::kruskal(530001, list).edge_ids == g::kruskal(530001, list, less).edge_ids);
		REQUIRE(g::kruskal(530001, list, std::greater<>{}).edge_ids == g::kruskal(530001, list, greater).edge_ids);
		for (auto &e : list) e.weight = static_cast<W>(7);
		REQUIRE(g::kruskal(530001, list).edge_ids == g::kruskal(530001, list, less).edge_ids);
	};
	exercise.operator()<std::int8_t>();
	exercise.operator()<std::uint8_t>();
	exercise.operator()<std::int16_t>();
	exercise.operator()<std::uint16_t>();
	exercise.operator()<std::int32_t>();
	exercise.operator()<std::uint32_t>();
	exercise.operator()<std::int64_t>();
	exercise.operator()<std::uint64_t>();
}

TEST_CASE("spanning forests: assertions include endpoints beyond early stop", "[graph]") {
	REQUIRE(atl_test::aborts([] { static_cast<void>(g::kruskal(2, edges{{0, 1, 0}, {0, 2, 99}})); }));
	REQUIRE(atl_test::aborts([] { static_cast<void>(g::kruskal(0, edges{{0, 0, 0}})); }));
	REQUIRE(atl_test::aborts([] { static_cast<void>(g::kruskal_reconstruction_forest(2, edges{{0, 1, 0}, {0, 2, 99}})); }));
	REQUIRE(atl_test::aborts([] {
		auto oracle = [](auto, auto best, auto const &) { best[0] = g::cut_edge<int>{{0, 0, 0}}; };
		static_cast<void>(g::boruvka<int>(2, oracle));
	}));
	REQUIRE(atl_test::aborts([] {
		auto oracle = [](auto, auto best, auto const &) { best[0] = g::cut_edge<int>{{1, 2, 0}}; };
		static_cast<void>(g::boruvka<int>(3, oracle));
	}));
	REQUIRE(atl_test::aborts([] {
		auto oracle = [](auto, auto best, auto const &) { best[0] = g::cut_edge<int>{{0, 2, 0}}; };
		static_cast<void>(g::boruvka<int>(2, oracle));
	}));
}

TEST_CASE("spanning forests: adapted edges prvalue ranges and forward materialization", "[graph]") {
	std::vector<mst_record> adapted{{0, 1, 9}, {1, 2, -3}, {2, 0, 1}};
	REQUIRE(g::kruskal<int>(3, adapted).total == -2);
	REQUIRE(g::kruskal(3, adapted).edge_ids == std::vector<id>{1, 2});
	REQUIRE(g::kruskal_reconstruction_forest(3, adapted).merges[1].id == 2);

	struct ordered_key {
		int value;
		ordered_key() = delete;

		explicit ordered_key(int x) : value(x) {}
	};

	auto comp = [](ordered_key const &a, ordered_key const &b) { return a.value < b.value; };
	std::vector<id> indices{0, 1, 2, 3};
	auto generated = indices | std::views::transform([](id i) { return g::arc<ordered_key>{i % 3, (i + 1) % 3, ordered_key{int(i)}}; });
	REQUIRE(g::kruskal(3, generated, comp).edge_ids == std::vector<id>{0, 1});
	REQUIRE(g::kruskal_reconstruction_forest(3, generated, comp).merges.size() == 2);
	REQUIRE(g::dense_prim(3, [](id u, id v) { return ordered_key{int(u + v)}; }, comp).components == 1);
	std::forward_list<edge> source{{0, 1, 3}, {1, 2, -1}, {0, 2, 9}, {2, 2, -9}};
	unsigned reads = 0;
	auto forward = source | std::views::transform([&](edge const &e) { ++reads; return e; });
	REQUIRE(g::kruskal(3, forward).edge_ids == std::vector<id>{1, 0});
	REQUIRE(reads == 4);
	reads = 0;
	REQUIRE(g::kruskal_reconstruction_forest(3, forward).merges.size() == 2);
	REQUIRE(reads == 4);

	struct trace {
		std::vector<int> values;
		trace() = default;

		explicit trace(int w) : values{w} {}

		trace &operator+=(trace const &other) {
			values.insert(values.end(), other.values.begin(), other.values.end());
			return *this;
		}
	};

	edges list{{0, 1, 4}, {1, 2, -3}, {2, 3, 2}, {0, 3, 10}};
	REQUIRE(g::kruskal<trace>(4, list).total.values == std::vector<int>{-3, 2, 4});
	REQUIRE(g::dense_prim<trace>(3, [](id u, id v) { return int(u + v); }).total.values == std::vector<int>{1, 2});
	REQUIRE((g::boruvka<int, trace>(4, list_oracle(list)).total.values == std::vector<int>{4, -3, 2}));
}

TEST_CASE("spanning forests: edge count is checked before allocating IDs", "[graph]") {
	REQUIRE(atl_test::aborts([] {
		auto oversized = std::views::iota(std::uint64_t(0), std::uint64_t(g::none) + 1)
					   | std::views::transform([](auto) { return edge{0, 0, 0}; });
		static_cast<void>(g::kruskal(1, oversized));
	}));
}

TEST_CASE("spanning forests: disconnected reconstruction and maximum merge order", "[graph]") {
	edges list{{0, 1, -2}, {2, 3, 4}, {3, 3, -9}};
	auto forest = g::kruskal_reconstruction_forest(6, list);
	REQUIRE(forest.roots == std::vector<id>{4, 5, 6, 7});
	REQUIRE(forest.merges.size() == 2);
	REQUIRE(forest.merges[0].left == 0);
	REQUIRE(forest.merges[0].right == 1);
	REQUIRE(forest.merges[1].left == 2);
	REQUIRE(forest.merges[1].right == 3);
	auto reverse = g::kruskal_reconstruction_forest(6, list, std::greater<>{});
	REQUIRE(reverse.merges[0].id == 1);
	REQUIRE(reverse.merges[1].id == 0);
	REQUIRE(reverse.roots == std::vector<id>{4, 5, 6, 7});
}

namespace mst_review {
	using namespace atl::graph;

	struct less : std::less<> {};

	template<typename Sum>
	forest_info<Sum> kruskal(vertex_id n, std::vector<arc<int>> const &, std::vector<vertex_id> &, less) { return {n}; }

	template<typename Sum, typename F>
	forest_info<Sum> dense_prim(vertex_id n, F &&, std::vector<vertex_id> &, less) { return {n}; }

	template<typename W, typename Sum, typename O>
	forest_info<Sum> boruvka(vertex_id n, O &&, std::vector<selected_edge> &, less) { return {n}; }
}

namespace {
	struct narrow_iterator {
		using value_type = g::arc<int>;
		using difference_type = signed char;
		using iterator_concept = std::random_access_iterator_tag;

		int p = 0;

		value_type operator*() const { return {0, 1, 1}; }

		value_type operator[](difference_type) const { return **this; }

		narrow_iterator &operator++() {
			++p;
			return *this;
		}

		narrow_iterator operator++(int) {
			auto z = *this;
			++*this;
			return z;
		}

		narrow_iterator &operator--() {
			--p;
			return *this;
		}

		narrow_iterator operator--(int) {
			auto z = *this;
			--*this;
			return z;
		}

		narrow_iterator &operator+=(difference_type d) {
			p += d;
			return *this;
		}

		narrow_iterator &operator-=(difference_type d) {
			p -= d;
			return *this;
		}

		[[maybe_unused]] friend narrow_iterator operator+(narrow_iterator i, difference_type d) { return i += d; }

		[[maybe_unused]] friend narrow_iterator operator+(difference_type d, narrow_iterator i) { return i += d; }

		[[maybe_unused]] friend narrow_iterator operator-(narrow_iterator i, difference_type d) { return i -= d; }

		[[maybe_unused]] friend difference_type operator-(narrow_iterator a, narrow_iterator b) {
			return static_cast<difference_type>(a.p - b.p);
		}

		bool operator==(narrow_iterator const &) const = default;
		auto operator<=>(narrow_iterator const &) const = default;

		friend bool operator==(narrow_iterator i, std::default_sentinel_t) {
			return i.p == 256;
		}
	};

	struct sized_narrow_range {
		std::uint64_t count = std::uint64_t(g::none) + 1;

		narrow_iterator begin() const { return {}; }

		std::default_sentinel_t end() const { return {}; }

		std::uint64_t size() const { return count; }
	};

	struct immobile_less : std::less<> {
		immobile_less() = default;
		immobile_less(immobile_less const &) = delete;
		immobile_less(immobile_less &&) = delete;
	};

	struct explicit_total {
		int value;

		explicit explicit_total(int x = 17) : value(x) {}

		explicit_total &operator+=(explicit_total const &x) {
			value += x.value;
			return *this;
		}
	};

	static_assert(std::default_initializable<explicit_total> && std::movable<explicit_total>);

	struct lookup_range {
		std::forward_list<edge> values{{0, 1, 3}};

		auto begin() { return values.begin(); }

		auto end() { return values.end(); }
	};

	auto begin(lookup_range const &r) { return r.values.begin(); }

	auto end(lookup_range const &r) { return r.values.end(); }

	static_assert(std::ranges::forward_range<lookup_range const>);

	struct category_cost {
		static int value(id a, id b) { return a ? 2 : (b == 1 ? 10 : 1); }

		int operator()(id &&a, id &&b) const { return value(a, b); }

		double operator()(id const &a, id const &b) const { return value(a, b) / 20.0; }
	};

	struct decision {
		bool value;

		// NOLINTNEXTLINE(google-explicit-constructor): boolean-testable requires implicit conversion.
		operator bool() const & { return value; }

		// NOLINTNEXTLINE(google-explicit-constructor): boolean-testable requires implicit conversion.
		operator bool() && { return false; }
	};

	struct reference_less {
		decision yes{true}, no{false};

		decision const &operator()(int const &a, int const &b) const { return a < b ? yes : no; }
	};

	static_assert(std::strict_weak_order<reference_less const &, int const &, int const &>);

	struct category_less {
		bool operator()(int const &a, int const &b) const { return a < b; }

		bool operator()(int &a, int &b) const { return a > b; }
	};
}

TEST_CASE("spanning forests: review callback categories and comparison references", "[graph]") {
	auto p = g::dense_prim<int>(3, category_cost{});
	REQUIRE(g::dense_prim<int>(3, [](id a, id b) { return a == 0 && b == 1; }).total == 0);
	REQUIRE(p.parent == std::vector<id>{g::none, 2, 0});
	REQUIRE(p.total == 3);
	REQUIRE(g::dense_prim(3, [](id &&a, id &&b) { return category_cost::value(a, b); }).parent == p.parent);
	REQUIRE(g::dense_prim<int>(3, category_cost{}, reference_less{}).total == 3);
	edges list{{0, 1, 1}, {0, 1, 2}};
	REQUIRE(g::kruskal(2, std::span{list}, category_less{}).edge_ids == std::vector<id>{0});
	REQUIRE(g::kruskal(2, list, reference_less{}).edge_ids == std::vector<id>{0});
	auto oracle = [](auto &component, auto &best, auto const &) {
		REQUIRE(component.size() == 2);
		best[0] = g::cut_edge<int>{{0, 1, 3}};
		best[1] = g::cut_edge<int>{{0, 1, 3}};
	};
	REQUIRE(g::boruvka<int>(2, oracle).components == 1);
}

TEST_CASE("spanning forests: review checked wide counts and ranges lookup", "[graph]") {
	auto range = std::ranges::subrange(narrow_iterator{}, std::default_sentinel);
	static_assert(std::ranges::random_access_range<decltype(range) const>);
	static_assert(!std::ranges::sized_range<decltype(range) const>);
	REQUIRE(g::kruskal(2, range).edge_ids == std::vector<id>{0});
	REQUIRE(g::kruskal(2, sized_narrow_range{256}).edge_ids == std::vector<id>{0});
	REQUIRE(g::kruskal_reconstruction_forest(2, range).merges.size() == 1);
	REQUIRE(atl_test::aborts([] { static_cast<void>(g::kruskal(2, sized_narrow_range{})); }));
	REQUIRE(g::kruskal(2, lookup_range{}).edge_ids == std::vector<id>{0});
	REQUIRE(g::kruskal_reconstruction_forest(2, lookup_range{}).merges.size() == 1);
}

TEST_CASE("spanning forests: ordered radix input keeps equivalent IDs stable", "[graph]") {
	edges list;
	for (id i = 0; i < 1024; ++i) list.push_back({i % 19, (i * 7 + 1) % 19, int(i % 13) - 6});
	std::ranges::sort(list, {}, &edge::weight);
	for (unsigned pass = 0; pass < 2; ++pass) {
		REQUIRE(g::kruskal(19, list).edge_ids == acceptance(19, list, std::less<>{}));
		REQUIRE(g::kruskal(19, list, std::greater<>{}).edge_ids == acceptance(19, list, std::greater<>{}));
		std::ranges::reverse(list);
	}
}

TEST_CASE("spanning forests: review qualified shared bodies and explicit totals", "[graph]") {
	edges list{{0, 1, 3}};
	auto cost = [](id, id) { return 3; };
	auto oracle = [](auto &, auto &best, auto const &) { best[0] = g::cut_edge<int>{{0, 1, 3}}; };
	REQUIRE(g::kruskal(2, list, mst_review::less{}).components == 1);
	REQUIRE(g::dense_prim(2, cost, mst_review::less{}).components == 1);
	REQUIRE(g::boruvka<int>(2, oracle, mst_review::less{}).components == 1);
	REQUIRE(g::kruskal(2, list, immobile_less{}).components == 1);
	REQUIRE(g::dense_prim(2, cost, immobile_less{}).components == 1);
	REQUIRE(g::boruvka<int>(2, oracle, immobile_less{}).components == 1);
	REQUIRE(g::kruskal_reconstruction_forest(2, list, immobile_less{}).merges.size() == 1);
	REQUIRE(g::kruskal<explicit_total>(2, list).total.value == 20);
	REQUIRE(g::dense_prim<explicit_total>(2, cost).total.value == 20);
	REQUIRE((g::boruvka<int, explicit_total>(2, oracle).total.value == 20));
	REQUIRE(g::kruskal<explicit_total>(0, edges{}).total.value == 17);
	REQUIRE(g::kruskal<explicit_total>(3, edges{}).total.value == 17);
	REQUIRE(g::dense_prim<explicit_total>(0, cost).total.value == 17);
	REQUIRE((g::boruvka<int, explicit_total>(0, oracle).total.value == 17));
	std::vector<id> out;
	REQUIRE(g::kruskal<explicit_total>(2, list, out, immobile_less{}).total.value == 20);
	REQUIRE(g::dense_prim<explicit_total>(2, cost, out, immobile_less{}).total.value == 20);
	std::vector<g::selected_edge> selected;
	REQUIRE((g::boruvka<int, explicit_total>(2, oracle, selected, immobile_less{}).total.value == 20));
}

TEST_CASE("spanning forests: review reconstruction roots and full-domain DSU representation", "[graph]") {
	auto result = g::kruskal_reconstruction_forest(id(1) << 18, edges{});
	REQUIRE(result.roots.size() == (id(1) << 18));
	for (std::size_t i = 0; i < result.roots.size(); ++i) REQUIRE(result.roots[i] == id(i));
	g::detail::forest_dsu<false> sets(8);
	REQUIRE(sets.unite(7, 6));
	REQUIRE(sets.unite(5, 4));
	REQUIRE(sets.unite(7, 5));
	REQUIRE(sets.find(4) == sets.find(6));
	REQUIRE_FALSE(sets.unite(4, 6));
}

TEST_CASE("spanning forests: single active radix byte preserves ID ties", "[graph]") {
	std::vector<g::arc<std::int64_t>> list;
	for (id i = 0; i < 70000; ++i)
		list.push_back({i, i + 1, (std::int64_t((i * 73U) % 251U) << 32) - (std::int64_t(1) << 50)});
	auto less = [](auto a, auto b) { return a < b; };
	auto greater = [](auto a, auto b) { return a > b; };
	REQUIRE(g::kruskal(70001, list).edge_ids == g::kruskal(70001, list, less).edge_ids);
	REQUIRE(g::kruskal(70001, list, std::greater<>{}).edge_ids == g::kruskal(70001, list, greater).edge_ids);
	auto reconstructed = g::kruskal_reconstruction_forest(70001, list);
	auto selected = g::kruskal(70001, list).edge_ids;
	REQUIRE(reconstructed.merges.size() == selected.size());
	for (std::size_t i = 0; i < selected.size(); ++i) REQUIRE(reconstructed.merges[i].id == selected[i]);
}

namespace {
	struct counting_sorter {
		unsigned calls = 0;

		counting_sorter() = default;
		counting_sorter(counting_sorter const &) = delete;
		counting_sorter(counting_sorter &&) = delete;
		counting_sorter &operator=(counting_sorter const &) = delete;
		counting_sorter &operator=(counting_sorter &&) = delete;

		template<typename Less>
		void operator()(std::span<id> ids, Less const &less) & {
			static_assert(std::strict_weak_order<Less const &, id, id>);
			++calls;
			for (std::size_t i = 0; i < ids.size(); ++i) REQUIRE(ids[i] == id(i));
			std::ranges::sort(ids, less);
		}
	};

	struct rvalue_sorter {
		template<typename Less>
		void operator()(std::span<id>, Less) && {}
	};

	static_assert(g::detail::kruskal_sorter<counting_sorter>);
	static_assert(g::detail::kruskal_sorter<counting_sorter &>);
	static_assert(!g::detail::kruskal_sorter<rvalue_sorter>);
	static_assert(!g::detail::kruskal_sorter<int>);
	static_assert(!g::detail::kruskal_sorter<std::less<>>);
	static_assert(requires(edges const &list, std::vector<id> &out, counting_sorter &sorter) {
		{ g::kruskal(3, list) } -> std::same_as<g::kruskal_result<>>;
		{ g::kruskal(3, list, std::less<>{}) } -> std::same_as<g::kruskal_result<>>;
		{ g::kruskal(3, list, out) } -> std::same_as<g::forest_info<>>;
		{ g::kruskal(3, list, out, std::less<>{}) } -> std::same_as<g::forest_info<>>;
		{ g::kruskal(3, list, std::less<>{}, sorter) } -> std::same_as<g::kruskal_result<>>;
		{ g::kruskal(3, list, out, std::less<>{}, sorter) } -> std::same_as<g::forest_info<>>;
		{ g::kruskal<int>(3, list, std::less<>{}, sorter) } -> std::same_as<g::kruskal_result<int>>;
		{ g::kruskal<int>(3, list, out, std::less<>{}, sorter) } -> std::same_as<g::forest_info<int>>;
		{ g::kruskal_reconstruction_forest(3, list, std::less<>{}, sorter) } -> std::same_as<g::kruskal_reconstruction_result<int>>;
	});

	template<typename R, typename Compare>
	void verify_sorter(id n, R const &list, Compare comp) {
		auto expected = g::kruskal<std::int64_t>(n, list, comp);
		counting_sorter sorter;
		auto const expected_calls = list.empty() ? 0U : 1U;
		auto result = g::kruskal<std::int64_t>(n, list, comp, sorter);
		REQUIRE(sorter.calls == expected_calls);
		REQUIRE(result.edge_ids == expected.edge_ids);
		REQUIRE(result.total == expected.total);
		REQUIRE(result.components == expected.components);
		std::vector<id> out(10, g::none);
		out.reserve(512);
		auto const capacity = out.capacity();
		auto info = g::kruskal<std::int64_t>(n, list, out, comp, sorter);
		REQUIRE(sorter.calls == 2 * expected_calls);
		REQUIRE(out == expected.edge_ids);
		REQUIRE(out.capacity() == capacity);
		REQUIRE(info.total == expected.total);
		REQUIRE(info.components == expected.components);
		auto hierarchy = g::kruskal_reconstruction_forest(n, list, comp, sorter);
		REQUIRE(sorter.calls == 3 * expected_calls);
		auto reference = g::kruskal_reconstruction_forest(n, list, comp);
		REQUIRE(hierarchy.roots == reference.roots);
		REQUIRE(hierarchy.merges.size() == reference.merges.size());
		for (std::size_t i = 0; i < reference.merges.size(); ++i) {
			auto const &actual = hierarchy.merges[i];
			auto const &wanted = reference.merges[i];
			REQUIRE(actual.left == wanted.left);
			REQUIRE(actual.right == wanted.right);
			REQUIRE(actual.id == wanted.id);
			REQUIRE(actual.weight == wanted.weight);
		}
	}

	constexpr bool constant_sorter_forest() {
		std::array<edge, 3> list{{{0, 1, 4}, {0, 2, -2}, {1, 2, 3}}};
		auto sorter = [](auto ids, auto less) { std::ranges::sort(ids, less); };
		auto result = g::kruskal<int>(3, list, std::less<>{}, sorter);
		std::vector<id> out;
		auto info = g::kruskal<int>(3, list, out, std::less<>{}, sorter);
		auto hierarchy = g::kruskal_reconstruction_forest(3, list, std::less<>{}, sorter);
		return result.total == 1 && info.total == 1 && out == result.edge_ids && hierarchy.merges[0].id == 1 && hierarchy.merges[1].id == 2;
	}

	static_assert(constant_sorter_forest());
}

TEST_CASE("spanning forests: caller sorters match built-in order on random and forward ranges", "[graph]") {
	std::mt19937 random(4704); // NOLINT(bugprone-random-generator-seed): reproducible test cases.
	for (unsigned trial = 0; trial < 50; ++trial) {
		auto n = id(2 + random() % 40);
		edges list;
		auto count = random() % 401;
		for (unsigned i = 0; i < count; ++i) list.push_back({id(random() % n), id(random() % n), int(random() % 21) - 10});
		std::forward_list<edge> forward(list.begin(), list.end());
		auto custom = [](int a, int b) { return a / 3 < b / 3; };
		verify_sorter(n, list, std::less<>{});
		verify_sorter(n, list, std::greater<>{});
		verify_sorter(n, list, custom);
		verify_sorter(n, forward, std::less<>{});
		verify_sorter(n, forward, std::greater<>{});
		verify_sorter(n, forward, custom);
	}
}

TEST_CASE("spanning forests: caller sorter can reuse a precomputed order", "[graph]") {
	edges list{{0, 1, 8}, {1, 2, -3}, {2, 3, 4}, {0, 3, -3}, {1, 1, 0}, {3, 4, 4}};
	std::vector<id> order{1, 3, 4, 2, 5, 0};
	unsigned calls = 0;
	auto sorter = [&](auto ids, auto const &) {
		++calls;
		std::ranges::copy(order, ids.begin());
	};
	auto expected = g::kruskal<int>(6, list);
	auto result = g::kruskal<int>(6, list, std::less<>{}, sorter);
	REQUIRE(result.edge_ids == expected.edge_ids);
	REQUIRE(result.total == expected.total);
	REQUIRE(result.components == expected.components);
	std::vector<id> out;
	auto info = g::kruskal<int>(6, list, out, std::less<>{}, sorter);
	REQUIRE(out == expected.edge_ids);
	REQUIRE(info.total == expected.total);
	REQUIRE(info.components == expected.components);
	auto hierarchy = g::kruskal_reconstruction_forest(6, list, std::less<>{}, sorter);
	REQUIRE(hierarchy.roots == g::kruskal_reconstruction_forest(6, list).roots);
	REQUIRE(hierarchy.merges.size() == expected.edge_ids.size());
	for (std::size_t i = 0; i < hierarchy.merges.size(); ++i) REQUIRE(hierarchy.merges[i].id == expected.edge_ids[i]);
	REQUIRE(calls == 3);
	REQUIRE(g::kruskal(6, list, std::less<>{}, sorter).edge_ids == expected.edge_ids);
	REQUIRE(g::kruskal(6, list, out, std::less<>{}, sorter).components == expected.components);
	REQUIRE(out == expected.edge_ids);
}

TEST_CASE("spanning forests: caller sorter invocation and trivial forests", "[graph]") {
	counting_sorter sorter;
	for (id n : {0U, 1U, 5U}) {
		std::vector<id> out{g::none};
		auto result = g::kruskal<int>(n, edges{}, std::less<>{}, sorter);
		REQUIRE(result.components == n);
		REQUIRE(result.total == 0);
		REQUIRE(result.edge_ids.empty());
		REQUIRE(g::kruskal(n, edges{}, out, std::less<>{}, sorter).components == n);
		REQUIRE(out.empty());
		REQUIRE(g::kruskal_reconstruction_forest(n, edges{}, std::less<>{}, sorter).roots.size() == n);
	}
	edges loops{{0, 0, -1}, {0, 0, -2}};
	REQUIRE(g::kruskal(1, loops, std::less<>{}, sorter).edge_ids.empty());
	std::vector<id> out{g::none};
	REQUIRE(g::kruskal(1, loops, out, std::less<>{}, sorter).components == 1);
	REQUIRE(out.empty());
	REQUIRE(g::kruskal_reconstruction_forest(1, loops, std::less<>{}, sorter).roots == std::vector<id>{0});
	REQUIRE(sorter.calls == 0);
	REQUIRE(g::kruskal(2, edges{{0, 1, 3}}, std::less<>{}, sorter).edge_ids == std::vector<id>{0});
	REQUIRE(sorter.calls == 1);
	REQUIRE(g::kruskal(2, edges{{0, 0, 3}}, std::less<>{}, counting_sorter{}).components == 2);
	REQUIRE(g::kruskal(2, edges{{0, 1, 3}}, immobile_less{}, sorter).components == 1);
	REQUIRE(g::kruskal_reconstruction_forest(2, edges{{0, 1, 3}}, immobile_less{}, counting_sorter{}).merges.size() == 1);
}

TEST_CASE("spanning forests: invalid caller sorter orders and permutations abort", "[graph]") {
	edges list{{0, 1, 3}, {1, 2, 1}, {0, 2, 2}};
	auto wrong_order = [](auto, auto) {};
	auto duplicate = [](auto ids, auto less) {
		std::ranges::sort(ids, less);
		ids[1] = ids[0]; // Still nondecreasing; only the permutation check catches this.
	};
	auto out_of_range = [](auto ids, auto) { ids[0] = g::none; };
	auto reversed_ties = [](auto ids, auto) { std::ranges::reverse(ids); };
	REQUIRE(atl_test::aborts([&] { static_cast<void>(g::kruskal(3, edges{{0, 1, 1}, {1, 2, 1}}, std::less<>{}, reversed_ties)); }));
	REQUIRE(atl_test::aborts([&] { static_cast<void>(g::kruskal(3, list, std::less<>{}, wrong_order)); }));
	REQUIRE(atl_test::aborts([&] { static_cast<void>(g::kruskal_reconstruction_forest(3, list, std::less<>{}, wrong_order)); }));
	REQUIRE(atl_test::aborts([&] { static_cast<void>(g::kruskal(3, list, std::less<>{}, duplicate)); }));
	REQUIRE(atl_test::aborts([&] { static_cast<void>(g::kruskal_reconstruction_forest(3, list, std::less<>{}, duplicate)); }));
	REQUIRE(atl_test::aborts([&] { static_cast<void>(g::kruskal(3, list, std::less<>{}, out_of_range)); }));
	std::vector<id> out;
	REQUIRE(atl_test::aborts([&] { static_cast<void>(g::kruskal(3, list, out, std::less<>{}, duplicate)); }));
	REQUIRE(atl_test::aborts([&] { static_cast<void>(g::kruskal(0, edges{{0, 0, 0}}, std::less<>{}, wrong_order)); }));
}
