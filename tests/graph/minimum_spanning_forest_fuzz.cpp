// GCC 15 at -O3 reports maybe-uninitialized reads of dense_prim keys for the __int128 and optional-payload
// instantiations below. dense_prim reads a key only after setting parent[v], which is where the key is stored;
// GCC loses that link through std::optional (GCC PR80635), so the warning is a false positive here.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif
#include <atl/graph/boruvka.hpp>
#include <atl/graph/dense_prim.hpp>
#include <atl/graph/kruskal.hpp>
#include <array>
#include <compare>
#include <forward_list>
#include <tuple>
#include "../graph_fuzz_support.hpp"

namespace {
	namespace g = atl::graph;
	namespace gf = atl_test::graph_fuzz;
	namespace fuzz = atl_test::fuzz;
	using gf::V;
	using Wide = gf::W;

	/** @brief Removing each tree edge gives its fundamental cut; BFS gives every fundamental cycle. */
	template<typename Weight, typename Compare>
	void certify(V n, std::vector<g::arc<Weight>> const &edges, std::vector<V> const &ids, gf::forest_answer const &expected, Compare comp) {
		gf::forest_labels selected(n);
		Wide total = 0;
		std::vector<bool> included(edges.size());
		for (auto i : ids) {
			REQUIRE(i < edges.size());
			REQUIRE_FALSE(included[i]);
			included[i] = true;
			REQUIRE(selected.join(edges[i].from, edges[i].to));
			total += Wide(edges[i].weight);
		}
		REQUIRE(selected.count == expected.components);
		REQUIRE(total == expected.total);
		REQUIRE(ids.size() == std::size_t(n - expected.components));
		bool cuts = true, cycles = true;
		for (auto removed : ids) {
			gf::forest_labels cut(n);
			for (auto i : ids)
				if (i != removed) cut.join(edges[i].from, edges[i].to);
			for (auto const &e : edges)
				if (cut.label[e.from] != cut.label[e.to]) cuts &= !comp(e.weight, edges[removed].weight);
		}
		for (V source = 0; source < n; ++source) {
			std::vector<V> parent(n, g::none), via(n, g::none), queue{source};
			parent[source] = source;
			for (std::size_t head = 0; head < queue.size(); ++head)
				for (auto i : ids) {
					auto const &e = edges[i];
					V const v = e.from == queue[head] ? e.to : e.to == queue[head] ? e.from
																				   : g::none;
					if (v != g::none && parent[v] == g::none) {
						parent[v] = queue[head];
						via[v] = i;
						queue.push_back(v);
					}
				}
			for (std::size_t i = 0; i < edges.size(); ++i) {
				auto const &e = edges[i];
				if (e.from != source || included[i] || e.from == e.to) continue;
				REQUIRE(parent[e.to] != g::none); // Spans every original component.
				for (V v = e.to; v != source; v = parent[v]) cycles &= !comp(e.weight, edges[via[v]].weight);
			}
		}
		REQUIRE(cuts);
		REQUIRE(cycles);
	}

	template<typename Weight, typename Compare>
	auto dense_table(V n, std::vector<g::arc<Weight>> const &edges, Compare comp) {
		std::vector<std::vector<std::optional<Weight>>> table(n, std::vector<std::optional<Weight>>(n));
		for (auto const &e : edges) {
			if (e.from == e.to) continue;
			auto &cell = table[(std::min)(e.from, e.to)][(std::max)(e.from, e.to)];
			if (!cell || comp(e.weight, *cell)) cell = e.weight;
		}
		return table;
	}

	/** @brief Rescan the entire frontier, ordering crossing edges by weight then normalized pair. */
	template<typename Weight, typename Compare>
	std::vector<V> frontier_prim(V n, std::vector<g::arc<Weight>> const &edges, Compare comp) {
		std::vector<bool> used(n);
		std::vector<V> parent(n, g::none);
		for (V step = 0; step < n; ++step) {
			V best = g::none;
			for (V i = 0; i < edges.size(); ++i) {
				auto const &e = edges[i];
				if (used[e.from] == used[e.to]) continue;
				auto pair_of = [&](V j) { return std::pair{(std::min)(edges[j].from, edges[j].to), (std::max)(edges[j].from, edges[j].to)}; };
				if (best == g::none || comp(e.weight, edges[best].weight) || (!comp(edges[best].weight, e.weight) && pair_of(i) < pair_of(best))) best = i;
			}
			if (best == g::none) {
				V root = 0;
				while (used[root]) ++root;
				used[root] = true;
			} else {
				auto const &e = edges[best];
				V const child = used[e.from] ? e.to : e.from;
				parent[child] = used[e.from] ? e.from : e.to;
				used[child] = true;
			}
		}
		return parent;
	}

	/** @brief Deterministic cheapest-cut oracle: lowest input ID among equivalent weights. */
	template<typename Weight>
	auto edge_oracle(std::vector<g::arc<Weight>> const &edges) {
		return [&edges](std::span<V const> component, std::span<std::optional<g::cut_edge<Weight>>> best, auto const &comp) {
			for (V i = 0; i < edges.size(); ++i) {
				auto const &e = edges[i];
				if (component[e.from] == component[e.to]) continue;
				for (auto c : {component[e.from], component[e.to]})
					if (!best[c] || comp(e.weight, best[c]->e.weight)) best[c] = g::cut_edge<Weight>{e, i};
			}
		};
	}

	/** @brief Freeze sets, search each cut separately, then accept in smallest-member component order. */
	template<typename Weight, typename Compare>
	std::vector<V> phase_boruvka(V n, std::vector<g::arc<Weight>> const &edges, Compare comp) {
		gf::forest_labels labels(n);
		std::vector<V> result;
		for (;;) {
			std::vector<V> proposals;
			for (V v = 0; v < n; ++v) {
				bool first = true;
				for (V u = 0; u < v; ++u) first &= labels.label[u] != labels.label[v];
				if (!first) continue;
				V best = g::none;
				for (V i = 0; i < edges.size(); ++i) {
					auto const &e = edges[i];
					if ((labels.label[e.from] == labels.label[v]) == (labels.label[e.to] == labels.label[v])) continue;
					if (best == g::none || comp(e.weight, edges[best].weight)) best = i;
				}
				if (best != g::none) proposals.push_back(best);
			}
			V const before = labels.count;
			for (auto i : proposals)
				if (labels.join(edges[i].from, edges[i].to)) result.push_back(i);
			if (before == labels.count || labels.count <= 1) return result;
		}
	}

	template<typename Weight>
	std::vector<V> selected_ids(std::vector<g::arc<Weight>> const &edges, std::vector<g::selected_edge> const &selected) {
		std::vector<V> ids;
		for (auto const &e : selected) {
			REQUIRE(e.id < edges.size());
			REQUIRE(e.from == (std::min)(edges[e.id].from, edges[e.id].to));
			REQUIRE(e.to == (std::max)(edges[e.id].from, edges[e.id].to));
			REQUIRE(e.from < e.to);
			ids.push_back(e.id);
		}
		return ids;
	}

	template<typename Weight, typename Compare>
	void compare_all(gf::weighted_sample<Weight> const &sample, Compare comp, bool exhaustive) {
		auto const &[n, edges] = sample;
		auto const expected = gf::label_kruskal(n, edges, comp);
		if (exhaustive) {
			auto const brute = gf::subset_forest(n, edges, comp(Weight(1), Weight(0)));
			REQUIRE(brute.first == expected.components);
			REQUIRE(brute.second == expected.total);
		}
		auto const kruskal = g::kruskal<Wide>(n, edges, comp);
		REQUIRE(kruskal.components == expected.components);
		REQUIRE(kruskal.total == expected.total);
		REQUIRE(kruskal.edge_ids == expected.ids);
		certify(n, edges, kruskal.edge_ids, expected, comp);

		auto oracle_body = edge_oracle(edges);
		std::size_t phases = 0;
		auto oracle = fuzz::reentrant_callback([&] { return edges.size(); }, [&](auto component, auto best, auto const &order) {
			++phases;
			REQUIRE(component.size() == n);
			std::vector<bool> seen(best.size());
			V next = 0;
			for (auto c : component) {
				REQUIRE(c < best.size());
				if (!seen[c]) { REQUIRE(c == next++); seen[c] = true; }
			}
			REQUIRE(next == best.size());
			for (auto const &entry : best) REQUIRE_FALSE(entry);
			oracle_body(component, best, order); });
		auto const boruvka = g::boruvka<Weight, Wide>(n, oracle, comp);
		REQUIRE(boruvka.components == expected.components);
		REQUIRE(boruvka.total == expected.total);
		auto const implicit_ids = selected_ids(edges, boruvka.edges);
		REQUIRE(implicit_ids == phase_boruvka(n, edges, comp));
		certify(n, edges, implicit_ids, expected, comp);
		if (n <= 1) REQUIRE(phases == 0);

		auto const table = dense_table(n, edges, comp);
		std::vector<unsigned> calls(std::size_t(n) * n);
		auto cost = fuzz::reentrant_callback([&] { return std::pair{table.size(), table.empty() ? std::optional<Weight>{} : table[0].back()}; }, [&](V u, V v) {
			REQUIRE(u < v);
			REQUIRE(v < n);
			REQUIRE(++calls[std::size_t(u) * n + v] == 1u);
			return table[u][v]; });
		auto const prim = g::dense_prim<Wide>(n, cost, comp);
		REQUIRE(prim.components == expected.components);
		REQUIRE(prim.total == expected.total);
		REQUIRE(prim.parent == frontier_prim(n, edges, comp));
		std::vector<V> dense_ids;
		for (V v = 0; v < n; ++v) {
			V const p = prim.parent[v];
			if (p == g::none) continue;
			REQUIRE(p < n);
			V best = g::none;
			for (V i = 0; i < edges.size(); ++i) {
				auto const &e = edges[i];
				if (!((e.from == p && e.to == v) || (e.from == v && e.to == p))) continue;
				if (best == g::none || comp(e.weight, edges[best].weight)) best = i;
			}
			REQUIRE(best != g::none);
			dense_ids.push_back(best);
		}
		certify(n, edges, dense_ids, expected, comp);

		// Check both forms with/without totals, reuse capacity, then shrink to an empty graph.
		std::vector<V> out(std::size_t(n) + 10, 42);
		out.reserve(std::size_t(n) + 20);
		auto const capacity = out.capacity();
		std::vector<g::selected_edge> selected(std::size_t(n) + 10);
		auto const selected_capacity = selected.capacity();
		auto plain_cost = [&](V u, V v) { return table[u][v]; };
		for (int repeat = 0; repeat < 2; ++repeat) {
			auto const ki = g::kruskal<Wide>(n, edges, out, comp);
			REQUIRE(ki.total == expected.total);
			REQUIRE(ki.components == expected.components);
			REQUIRE(out == expected.ids);
			REQUIRE(g::kruskal(n, edges, out, comp).components == expected.components);
			REQUIRE(out == expected.ids);
			REQUIRE(g::kruskal(n, edges, comp).edge_ids == expected.ids);
			auto const pi = g::dense_prim<Wide>(n, plain_cost, out, comp);
			REQUIRE(pi.total == expected.total);
			REQUIRE(pi.components == expected.components);
			REQUIRE(out == prim.parent);
			REQUIRE(g::dense_prim(n, plain_cost, out, comp).components == expected.components);
			REQUIRE(out == prim.parent);
			REQUIRE(g::dense_prim(n, plain_cost, comp).parent == prim.parent);
			auto const bi = g::boruvka<Weight, Wide>(n, oracle_body, selected, comp);
			REQUIRE(bi.total == expected.total);
			REQUIRE(bi.components == expected.components);
			REQUIRE(selected_ids(edges, selected) == implicit_ids);
			REQUIRE(g::boruvka<Weight>(n, oracle_body, selected, comp).components == expected.components);
			REQUIRE(selected_ids(edges, selected) == implicit_ids);
			REQUIRE(selected_ids(edges, g::boruvka<Weight>(n, oracle_body, comp).edges) == implicit_ids);
		}
		std::vector<g::arc<Weight>> const tiny{{0, 1, Weight(0)}};
		auto tiny_oracle = edge_oracle(tiny);
		auto const tiny_k = g::kruskal<Wide>(2, tiny, out);
		REQUIRE(tiny_k.components == 1u);
		REQUIRE(tiny_k.total == Wide(0));
		REQUIRE(out == std::vector<V>{0});
		auto const tiny_p = g::dense_prim<Wide>(2, [](V, V) { return Weight(0); }, out);
		REQUIRE(tiny_p.components == 1u);
		REQUIRE(tiny_p.total == Wide(0));
		REQUIRE(out == std::vector<V>{g::none, 0});
		auto const tiny_b = g::boruvka<Weight, Wide>(2, tiny_oracle, selected);
		REQUIRE(tiny_b.components == 1u);
		REQUIRE(tiny_b.total == Wide(0));
		REQUIRE(selected_ids(tiny, selected) == std::vector<V>{0});
		REQUIRE(out.capacity() == capacity);
		REQUIRE(selected.capacity() == selected_capacity);
		REQUIRE(g::kruskal(0, std::vector<g::arc<Weight>>{}, out).components == 0u);
		REQUIRE(out.empty());
		REQUIRE(g::dense_prim(0, plain_cost, out).components == 0u);
		REQUIRE(out.empty());
		REQUIRE(g::boruvka<Weight>(0, oracle_body, selected).components == 0u);
		REQUIRE(selected.empty());
	}

	template<typename R>
	concept forest_range = requires(R const &range) { g::kruskal(2, range); };
	static_assert(!forest_range<gf::InputOnly<g::arc<int>>>);
}

TEST_CASE("forest fuzz: exhaustive small multigraphs and all result forms", "[graph][fuzz]") {
	fuzz::sequence([](auto &random, auto step) {
		auto const sample = gf::shaped_weighted(random, step, 6);
		compare_all(sample, std::less<>{}, true);
		compare_all(sample, std::greater<>{}, true);
	},
				   1000);
}

TEST_CASE("forest fuzz: larger label model cut and cycle certificates", "[graph][fuzz]") {
	fuzz::sequence([](auto &random, auto step) {
		auto sample = gf::shaped_weighted(random, step, 12, 320);
		// Cross the radix threshold without increasing the vertex domain or introducing another generator.
		if (step % 16 == 15 && !sample.edges.empty()) {
			auto const original = sample.edges;
			while (sample.edges.size() < 320) sample.edges.push_back(original[random() % original.size()]);
		}
		if (step % 2)
			compare_all(sample, std::greater<>{}, false);
		else
			compare_all(sample, std::less<>{}, false);
	},
				   1000);
}

TEST_CASE("forest fuzz: ranges sorters and read-only comparators", "[graph][fuzz]") {
	fuzz::sequence([](auto &random, auto step) {
		auto const [n, edges] = gf::shaped_weighted<int>(random, step, 7, 24);
		auto const expected = gf::label_kruskal(n, edges);
		auto exercise = [&](auto const &range) {
			REQUIRE(g::kruskal<Wide>(n, range).edge_ids == expected.ids);
			REQUIRE(g::kruskal<Wide>(n, range, std::ranges::stable_sort).edge_ids == expected.ids);
			auto arbitrary = g::kruskal<Wide>(n, range, std::ranges::sort);
			REQUIRE(arbitrary.components == expected.components);
			REQUIRE(arbitrary.total == expected.total);
			certify(n, edges, arbitrary.edge_ids, expected, std::less<>{});
		};
		exercise(std::span(edges));
		std::forward_list<g::arc<int>> forward(edges.begin(), edges.end());
		exercise(forward);
		auto const proxy = std::views::iota(std::size_t(0), edges.size()) | std::views::transform([&](std::size_t i) { return edges[i]; });
		exercise(proxy);
		auto filtered = edges | std::views::filter([](auto const &) { return true; });
		exercise(std::ranges::subrange(filtered.begin(), filtered.end()));
		auto reversed_input = edges;
		std::ranges::reverse(reversed_input);
		auto const reverse_expected = gf::label_kruskal(n, reversed_input);
		REQUIRE(g::kruskal(n, edges | std::views::reverse).edge_ids == reverse_expected.ids);
		auto const suffix = std::span(edges).subspan(edges.size() / 2);
		std::vector<g::arc<int>> const suffix_edges(suffix.begin(), suffix.end());
		REQUIRE(g::kruskal(n, suffix).edge_ids == gf::label_kruskal(n, suffix_edges).ids);

		// Deliberately reverse ID ties: the sorter, not atl, fixes acceptance order here.
		std::size_t calls = 0;
		auto callback = fuzz::reentrant_callback([&] { return edges.size(); }, [&](std::span<V> ids, auto less, auto projection) {
			++calls;
			for (std::size_t i = 0; i < ids.size(); ++i) {
				REQUIRE(ids[i] == i);
				REQUIRE(projection(ids[i]) == edges[i].weight);
			}
			std::ranges::sort(ids, [&](V a, V b) {
				if (less(projection(a), projection(b))) return true;
				return !less(projection(b), projection(a)) && a > b;
			}); });
		auto sorter = [&](std::span<V> ids, std::ranges::less less, auto projection) { callback(ids, less, projection); };
		auto const reversed = gf::label_kruskal(n, edges, std::less<>{}, true);
		std::vector<V> out(30, 42);
		auto const info = g::kruskal<Wide>(n, edges, out, sorter);
		REQUIRE(info.total == reversed.total);
		REQUIRE(info.components == reversed.components);
		REQUIRE(out == reversed.ids);
		REQUIRE(g::kruskal(n, edges, sorter).edge_ids == reversed.ids);
		REQUIRE(g::kruskal<Wide>(n, edges, sorter).edge_ids == reversed.ids);
		REQUIRE(g::kruskal(n, edges, out, sorter).components == reversed.components);
		REQUIRE(out == reversed.ids);
		REQUIRE(calls == (n > 1 && !edges.empty() ? 4u : 0u));

		auto observer = fuzz::reentrant_callback([&] { return edges.size(); }, [](int a, int b) { return a < b; });
		auto comparator = [&](int a, int b) { return observer(a, b); };
		REQUIRE(g::kruskal(n, edges, comparator).edge_ids == expected.ids);
	},
				   1000);
}

TEMPLATE_TEST_CASE("forest fuzz: weight widths extreme complete costs and wider sums", "[graph][fuzz]", std::int8_t, std::uint8_t, std::int16_t, std::uint16_t, std::int32_t, std::uint32_t, std::int64_t, std::uint64_t, bool) {
	using Weight = TestType;
	fuzz::sequence([](auto &random, auto step) {
		auto const sample = gf::shaped_weighted<Weight>(random, step, 5, 8);
		compare_all(sample, std::less<>{}, true);
		// Plain costs exercise the arithmetic fast path at exact numeric limits.
		std::array<Weight, 4> const values{(std::numeric_limits<Weight>::lowest)(), (std::numeric_limits<Weight>::max)(), Weight(0), Weight(1)};
		std::vector<g::arc<Weight>> complete;
		V const n = V(step % 5);
		std::vector<std::vector<Weight>> table(n, std::vector<Weight>(n));
		for (V u = 0; u < n; ++u)
			for (V v = u + 1; v < n; ++v) {
				table[u][v] = values[random() % values.size()];
				complete.push_back({u, v, table[u][v]});
			}
		auto cost = [&](V u, V v) { return Weight(table[u][v]); };
		auto check = [&](auto comp) {
			auto const expected = gf::label_kruskal(n, complete, comp);
			auto const result = g::dense_prim<Wide>(n, cost, comp);
			REQUIRE(result.components == expected.components);
			REQUIRE(result.total == expected.total);
			REQUIRE(result.parent == frontier_prim(n, complete, comp));
			auto general_compare = [&](Weight const &a, Weight const &b) { return comp(a, b); };
			auto const general = g::dense_prim<Wide>(n, cost, general_compare);
			REQUIRE(general.parent == result.parent);
			REQUIRE(general.total == expected.total);
			REQUIRE(general.components == expected.components);
			std::vector<V> out(10, 42);
			REQUIRE(g::dense_prim<Wide>(n, cost, out, comp).total == expected.total);
			REQUIRE(out == result.parent);
			REQUIRE(g::dense_prim(n, cost, out, comp).components == expected.components);
			REQUIRE(out == result.parent);
			REQUIRE(g::dense_prim(n, cost, comp).parent == result.parent);
		};
		check(std::less<>{});
		check(std::greater<>{});
	},
				   1000);
}

namespace {
	/** @brief Output may be partial after failure; the next successful call must replace it completely. */
	template<typename Output, typename Call, typename Check>
	void sweep_output(Call call, Check check) {
		using Info = decltype(call(std::declval<Output &>()));
		auto const count = fuzz::allocation_sweep(
			[] { return std::pair{Output(1), Info{}}; },
			[&](auto &state) { state.second = call(state.first); },
			[&](auto &state, bool failed) {
				if (!failed) check(state.first, state.second);
				state.second = call(state.first);
				check(state.first, state.second);
			});
		REQUIRE(count > 0);
	}
}

TEST_CASE("forest fuzz: allocation sweeps for every owning and caller-output entry point", "[graph][fuzz][allocations]") {
	std::vector<g::arc<int>> const edges{{0, 1, -3}, {1, 2, 0}, {0, 2, -3}, {2, 3, 5}, {0, 0, -9}, {4, 5, 2}};
	V const n = 7;
	auto const expected = gf::label_kruskal(n, edges);
	auto oracle = edge_oracle(edges);
	auto const table = dense_table(n, edges, std::less<>{});
	auto cost = [&](V u, V v) { return table[u][v]; };
	auto const parents = frontier_prim(n, edges, std::less<>{});
	// No sorter allocations: injection can reach all library allocations after sorting.
	auto sorter = [](std::span<V> ids, std::ranges::less less, auto projection) {
		std::ranges::sort(ids, [&](V a, V b) {
			if (less(projection(a), projection(b))) return true;
			return !less(projection(b), projection(a)) && a < b;
		});
	};
	auto exercise = [&]<typename Sum>() {
		auto info_check = [&](auto const &info) {
			REQUIRE(info.components == expected.components);
			if constexpr (!std::same_as<Sum, void>) REQUIRE(info.total == expected.total);
		};
		auto check_k = [&](auto const &ids, auto const &info) { info_check(info); REQUIRE(ids == expected.ids); };
		auto check_b = [&](auto const &selected, auto const &info) {
			info_check(info);
			REQUIRE(selected_ids(edges, selected) == phase_boruvka(n, edges, std::less<>{}));
		};
		auto check_p = [&](auto const &parent, auto const &info) { info_check(info); REQUIRE(parent == parents); };
		gf::allocation_retry([&] { return g::kruskal<Sum>(n, edges); }, [&](auto const &r) { check_k(r.edge_ids, r); });
		gf::allocation_retry([&] { return g::kruskal<Sum>(n, edges, sorter); }, [&](auto const &r) { check_k(r.edge_ids, r); });
		gf::allocation_retry([&] { return g::kruskal<Sum>(n, edges, std::ranges::stable_sort); }, [&](auto const &r) { check_k(r.edge_ids, r); });
		sweep_output<std::vector<V>>([&](auto &out) { return g::kruskal<Sum>(n, edges, out); }, check_k);
		sweep_output<std::vector<V>>([&](auto &out) { return g::kruskal<Sum>(n, edges, out, sorter); }, check_k);
		sweep_output<std::vector<V>>([&](auto &out) { return g::kruskal<Sum>(n, edges, out, std::ranges::stable_sort); }, check_k);
		gf::allocation_retry([&] { return g::boruvka<int, Sum>(n, oracle); }, [&](auto const &r) { check_b(r.edges, r); });
		sweep_output<std::vector<g::selected_edge>>([&](auto &out) { return g::boruvka<int, Sum>(n, oracle, out); }, check_b);
		gf::allocation_retry([&] { return g::dense_prim<Sum>(n, cost); }, [&](auto const &r) { check_p(r.parent, r); });
		sweep_output<std::vector<V>>([&](auto &out) { return g::dense_prim<Sum>(n, cost, out); }, check_p);
		// A complete graph also takes the separate compact-key implementation.
		auto complete_cost = [](V u, V v) { return int(u + v); };
		auto const complete_parent = std::vector<V>{g::none, 0, 0, 0, 0, 0, 0};
		auto check_complete = [&](auto const &parent, auto const &info) {
			REQUIRE(parent == complete_parent);
			REQUIRE(info.components == 1u);
			if constexpr (!std::same_as<Sum, void>) REQUIRE(info.total == Sum(21));
		};
		gf::allocation_retry([&] { return g::dense_prim<Sum>(n, complete_cost); }, [&](auto const &r) { check_complete(r.parent, r); });
		sweep_output<std::vector<V>>([&](auto &out) { return g::dense_prim<Sum>(n, complete_cost, out); }, check_complete);
	};
	exercise.operator()<void>();
	exercise.operator()<Wide>();

	std::forward_list<g::arc<int>> const forward(edges.begin(), edges.end());
	gf::allocation_retry([&] { return g::kruskal<Wide>(n, forward); }, [&](auto const &r) { REQUIRE(r.edge_ids == expected.ids); REQUIRE(r.total == expected.total); });
	std::vector<g::arc<int>> radix;
	for (unsigned i = 0; i < 320; ++i) radix.push_back({V(i % n), V((i + 1) % n), i % 2 ? int(i * 65537) : -int(i * 257)});
	auto const radix_expected = gf::label_kruskal(n, radix);
	gf::allocation_retry([&] { return g::kruskal<Wide>(n, radix); }, [&](auto const &r) { REQUIRE(r.edge_ids == radix_expected.ids); REQUIRE(r.total == radix_expected.total); });
}

namespace {
	/** @brief No default weight or numeric sentinel: exercise optional-key storage. */
	struct forest_payload {
		int value;

		explicit forest_payload(int x) : value(x) {}

		explicit operator Wide() const { return Wide(value); }

		auto operator<=>(forest_payload const &) const = default;
	};

	/** @brief Records conversions and additions, making acceptance-order accumulation observable. */
	struct forest_sum_trace {
		std::vector<int> values;

		forest_sum_trace() = default;

		explicit forest_sum_trace(int value) : values{value} {}

		forest_sum_trace &operator+=(forest_sum_trace const &other) {
			values.insert(values.end(), other.values.begin(), other.values.end());
			return *this;
		}
	};
}

TEST_CASE("forest fuzz: nonnumeric weights extended integers and acceptance-order sums", "[graph][fuzz]") {
	gf::weighted_sample<forest_payload> const payloads{5, {{0, 1, forest_payload(-3)}, {1, 2, forest_payload(2)}, {2, 0, forest_payload(-3)}, {3, 3, forest_payload(-9)}}};
	compare_all(payloads, std::less<>{}, true);
	compare_all(payloads, std::greater<>{}, true);
	Wide const huge = Wide(1) << 80;
	gf::weighted_sample<Wide> const extended{4, {{0, 1, huge}, {1, 2, -huge}, {2, 3, huge + 1}, {0, 3, huge - 1}, {0, 0, -huge}}};
	compare_all(extended, std::less<>{}, true);
	compare_all(extended, std::greater<>{}, true);
	gf::weighted_sample<Wide> const extended_limits{2, {{0, 1, (std::numeric_limits<Wide>::lowest)()}, {1, 0, (std::numeric_limits<Wide>::max)()}}};
	compare_all(extended_limits, std::less<>{}, true);
	compare_all(extended_limits, std::greater<>{}, true);

	std::vector<g::arc<int>> const edges{{0, 1, 8}, {1, 2, -3}, {2, 3, 2}, {0, 3, 4}, {0, 2, 0}, {1, 3, 2}};
	auto weights_of = [&](std::vector<V> const &ids) {
		std::vector<int> values;
		for (auto i : ids) values.push_back(edges[i].weight);
		return values;
	};
	REQUIRE(g::kruskal<forest_sum_trace>(4, edges).total.values == weights_of(gf::label_kruskal(4, edges).ids));
	auto oracle = edge_oracle(edges);
	REQUIRE(g::boruvka<int, forest_sum_trace>(4, oracle).total.values == weights_of(phase_boruvka(4, edges, std::less<>{})));
	auto const table = dense_table(4, edges, std::less<>{});
	std::vector<int> accepted;
	std::vector<bool> visited(4);
	visited[0] = true;
	while (accepted.size() != 3) {
		V best = g::none;
		for (V i = 0; i < edges.size(); ++i) {
			auto const &e = edges[i];
			if (visited[e.from] == visited[e.to]) continue;
			auto key = [&](V j) { return std::tuple{edges[j].weight, (std::min)(edges[j].from, edges[j].to), (std::max)(edges[j].from, edges[j].to)}; };
			if (best == g::none || key(i) < key(best)) best = i;
		}
		REQUIRE(best != g::none);
		accepted.push_back(edges[best].weight);
		visited[edges[best].from] = visited[edges[best].to] = true;
	}
	REQUIRE(g::dense_prim<forest_sum_trace>(4, [&](V u, V v) { return table[u][v]; }).total.values == accepted);

	// The optional edge ID is opaque to Boruvka, including the default sentinel.
	auto anonymous = [&](auto component, auto best, auto const &comp) {
		oracle(component, best, comp);
		for (auto &entry : best)
			if (entry) entry->id = g::none;
	};
	auto const selected = g::boruvka<int, Wide>(4, anonymous);
	auto const order = phase_boruvka(4, edges, std::less<>{});
	REQUIRE(selected.edges.size() == order.size());
	REQUIRE(selected.total == gf::label_kruskal(4, edges).total);
	for (std::size_t i = 0; i < order.size(); ++i) {
		REQUIRE(selected.edges[i].id == g::none);
		REQUIRE(selected.edges[i].from == (std::min)(edges[order[i]].from, edges[order[i]].to));
		REQUIRE(selected.edges[i].to == (std::max)(edges[order[i]].from, edges[order[i]].to));
	}
}

TEMPLATE_TEST_CASE("forest fuzz: exact floating fractions and representable extremes", "[graph][fuzz]", float, double, long double) {
	using Weight = TestType;
	fuzz::sequence([](auto &random, auto step) {
		// Integer multiples of 1/4 keep every sum exact, independent of acceptance order.
		auto sample = gf::shaped_weighted<int>(random, step, 6, 10);
		std::vector<g::arc<Weight>> edges;
		for (auto &e : sample.edges) {
			e.weight %= 13;
			edges.push_back({e.from, e.to, Weight(e.weight) / Weight(4)});
		}
		auto check = [&](auto comp) {
			auto const expected = gf::label_kruskal(sample.n, sample.edges, comp);
			Weight const total = Weight(gf::I(expected.total)) / Weight(4);
			auto const k = g::kruskal<Weight>(sample.n, edges, comp);
			REQUIRE(k.components == expected.components);
			REQUIRE(k.edge_ids == expected.ids);
			REQUIRE(k.total == total);
			auto oracle = edge_oracle(edges);
			auto const b = g::boruvka<Weight, Weight>(sample.n, oracle, comp);
			REQUIRE(b.components == expected.components);
			REQUIRE(b.total == total);
			REQUIRE(selected_ids(edges, b.edges) == phase_boruvka(sample.n, sample.edges, comp));
			auto const table = dense_table(sample.n, edges, comp);
			auto const p = g::dense_prim<Weight>(sample.n, [&](V u, V v) { return table[u][v]; }, comp);
			REQUIRE(p.components == expected.components);
			REQUIRE(p.total == total);
			REQUIRE(p.parent == frontier_prim(sample.n, sample.edges, comp));
		};
		check(std::less<>{});
		check(std::greater<>{});
	},
				   1000);
	for (Weight extreme : {(std::numeric_limits<Weight>::lowest)(), (std::numeric_limits<Weight>::max)(), -std::numeric_limits<Weight>::infinity(), std::numeric_limits<Weight>::infinity()}) {
		// No accumulation for infinities or totals exceeding the finite weight domain.
		std::vector<g::arc<Weight>> const edges{{0, 1, extreme}, {1, 2, extreme}, {0, 2, extreme}};
		REQUIRE(g::kruskal(3, edges).edge_ids == std::vector<V>{0, 1});
		auto oracle = edge_oracle(edges);
		REQUIRE(selected_ids(edges, g::boruvka<Weight>(3, oracle).edges) == std::vector<V>{0, 1});
		auto cost = [&](V, V) { return extreme; };
		REQUIRE(g::dense_prim(3, cost).parent == std::vector<V>{g::none, 0, 0});
		REQUIRE(g::dense_prim(3, cost, std::greater<>{}).parent == std::vector<V>{g::none, 0, 0});
	}
}
