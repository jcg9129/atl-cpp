#include <atl/graph/kruskal.hpp>
#include <atl/graph/kruskal_reconstruction_forest.hpp>
#include <array>
#include <forward_list>
#include "../expect_abort.hpp"
#include "../graph_fuzz_support.hpp"

namespace {
	namespace g = atl::graph;
	namespace gf = atl_test::graph_fuzz;
	namespace fuzz = atl_test::fuzz;
	using gf::V;
	using Wide = gf::W;

	/** @brief Union all edges at each distinct threshold; record the first connection of every pair. */
	template<typename Weight, typename Compare>
	auto threshold_connections(V n, std::vector<g::arc<Weight>> const &edges, Compare comp) {
		std::vector<Weight> thresholds;
		for (auto const &e : edges) thresholds.push_back(e.weight);
		std::sort(thresholds.begin(), thresholds.end(), comp);
		thresholds.erase(std::unique(thresholds.begin(), thresholds.end()), thresholds.end());
		std::vector<std::vector<std::optional<Weight>>> first(n, std::vector<std::optional<Weight>>(n));
		for (auto threshold : thresholds) {
			gf::forest_labels labels(n);
			for (auto const &e : edges)
				if (!comp(threshold, e.weight)) labels.join(e.from, e.to);
			for (V u = 0; u < n; ++u)
				for (V v = u + 1; v < n; ++v)
					if (!first[u][v] && labels.label[u] == labels.label[v]) first[u][v] = threshold;
		}
		return first;
	}

	/** @brief Check every aggregate field by replaying merges on naive labels and component tops. */
	template<typename Weight, typename Compare>
	void check_result(V n, std::vector<g::arc<Weight>> const &edges, g::kruskal_reconstruction_result<Weight> const &forest, Compare comp, std::vector<V> const *exact = nullptr) {
		auto const optimum = gf::label_kruskal(n, edges, comp);
		REQUIRE(forest.merges.size() == std::size_t(n - optimum.components));
		REQUIRE(forest.roots.size() == optimum.components);
		gf::forest_labels labels(n);
		std::vector<V> top(n), parent(std::size_t(n) + forest.merges.size(), g::none);
		std::iota(top.begin(), top.end(), V(0));
		Wide total = 0;
		for (std::size_t i = 0; i < forest.merges.size(); ++i) {
			CAPTURE(i);
			auto const &merge = forest.merges[i];
			V const node = V(std::uint64_t(n) + i);
			REQUIRE(merge.id < edges.size());
			if (exact) {
				REQUIRE(i < exact->size());
				REQUIRE(merge.id == (*exact)[i]);
			}
			auto const &e = edges[merge.id];
			REQUIRE(merge.weight == e.weight);
			if (i != 0) REQUIRE_FALSE(comp(merge.weight, forest.merges[i - 1].weight));
			REQUIRE(merge.left == (std::min)(top[e.from], top[e.to]));
			REQUIRE(merge.right == (std::max)(top[e.from], top[e.to]));
			REQUIRE(merge.left < merge.right);
			REQUIRE(merge.right < node);
			REQUIRE(parent[merge.left] == g::none);
			REQUIRE(parent[merge.right] == g::none);
			parent[merge.left] = parent[merge.right] = node;
			REQUIRE(labels.join(e.from, e.to));
			for (V v = 0; v < n; ++v)
				if (labels.label[v] == labels.label[e.from]) top[v] = node;
			total += Wide(merge.weight);
		}
		REQUIRE(total == optimum.total);
		std::vector<V> expected_roots = top;
		std::sort(expected_roots.begin(), expected_roots.end());
		expected_roots.erase(std::unique(expected_roots.begin(), expected_roots.end()), expected_roots.end());
		REQUIRE(forest.roots == expected_roots);
		std::vector<V> parentless;
		for (V node = 0; node < parent.size(); ++node)
			if (parent[node] == g::none) parentless.push_back(node);
		REQUIRE(forest.roots == parentless);

		auto const first = threshold_connections(n, edges, comp);
		for (V u = 0; u < n; ++u) {
			std::vector<bool> ancestor(parent.size());
			for (V node = u; node != g::none; node = parent[node]) ancestor[node] = true;
			for (V v = u; v < n; ++v) {
				V common = v;
				while (common != g::none && !ancestor[common]) common = parent[common];
				if (u == v) {
					REQUIRE(common == u); // Leaf LCA has no weight accessor.
				} else if (!first[u][v]) {
					REQUIRE(common == g::none);
				} else {
					REQUIRE(common != g::none);
					REQUIRE(common >= n);
					REQUIRE(forest.merges[common - n].weight == *first[u][v]);
				}
			}
		}
	}

	template<typename R>
	concept reconstruction_range = requires(R const &range) { g::kruskal_reconstruction_forest(2, range); };
	static_assert(!reconstruction_range<gf::InputOnly<g::arc<int>>>);

	/** @brief A wide invalid count must be rejected before attempting to iterate or allocate. */
	struct singleton_count_range {
		std::array<g::arc<int>, 1> data{{{0, 0, 7}}};
		std::uint64_t count = g::none;

		auto begin() const { return data.begin(); }

		auto end() const { return data.end(); }

		std::uint64_t size() const { return count; }
	};
}

TEST_CASE("reconstruction fuzz: every merge field and every pair against thresholds", "[graph][fuzz]") {
	fuzz::sequence([](auto &random, auto step) {
		auto [n, edges] = gf::shaped_weighted(random, step, 8, 24);
		if (step % 16 == 15 && !edges.empty()) {
			auto const original = edges;
			while (edges.size() < 320) edges.push_back(original[random() % original.size()]);
		}
		auto const expected = gf::label_kruskal(n, edges);
		auto result = g::kruskal_reconstruction_forest(n, edges);
		check_result(n, edges, result, std::less<>{}, &expected.ids);
		for (int repeat = 0; repeat < 2; ++repeat) {
			result = g::kruskal_reconstruction_forest(n, edges);
			check_result(n, edges, result, std::less<>{}, &expected.ids);
		}
		auto const descending = gf::label_kruskal(n, edges, std::greater<>{});
		check_result(n, edges, g::kruskal_reconstruction_forest(n, edges, std::greater<>{}), std::greater<>{}, &descending.ids);
		// These assignments replace a potentially large result with smaller roots/merges.
		for (V small : {V(1), V(0)}) {
			std::vector<g::arc<gf::I>> const empty;
			result = g::kruskal_reconstruction_forest(small, empty);
			check_result(small, empty, result, std::less<>{});
		}
	},
				   1000);
}

TEST_CASE("reconstruction fuzz: forward spans proxy views and caller-controlled ties", "[graph][fuzz]") {
	fuzz::sequence([](auto &random, auto step) {
		auto const [n, edges] = gf::shaped_weighted<int>(random, step, 6, 10);
		auto const expected = gf::label_kruskal(n, edges);
		auto const brute = gf::subset_forest(n, edges);
		REQUIRE(brute.first == expected.components);
		REQUIRE(brute.second == expected.total);
		auto exercise = [&](auto const &range) {
			check_result(n, edges, g::kruskal_reconstruction_forest(n, range), std::less<>{}, &expected.ids);
			check_result(n, edges, g::kruskal_reconstruction_forest(n, range, std::ranges::stable_sort), std::less<>{}, &expected.ids);
			check_result(n, edges, g::kruskal_reconstruction_forest(n, range, std::ranges::sort), std::less<>{});
		};
		switch ((step / 16) % 4) {
		case 0:
			exercise(std::span(edges));
			break;
		case 1: {
			std::forward_list<g::arc<int>> const forward(edges.begin(), edges.end());
			exercise(forward);
			break;
		}
		case 2: {
			auto const proxy = std::views::iota(std::size_t(0), edges.size()) | std::views::transform([&](std::size_t i) { return edges[i]; });
			exercise(proxy);
			break;
		}
		default: {
			auto filtered = edges | std::views::filter([](auto const &) { return true; });
			exercise(std::ranges::subrange(filtered.begin(), filtered.end()));
			break;
		}
		}
		auto reversed_input = edges;
		std::ranges::reverse(reversed_input);
		auto const reverse_expected = gf::label_kruskal(n, reversed_input);
		check_result(n, reversed_input, g::kruskal_reconstruction_forest(n, edges | std::views::reverse), std::less<>{}, &reverse_expected.ids);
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
		check_result(n, edges, g::kruskal_reconstruction_forest(n, edges, sorter), std::less<>{}, &reversed.ids);
		REQUIRE(calls == (n > 1 && !edges.empty() ? 1u : 0u));
		auto callback_compare = fuzz::reentrant_callback([&] { return edges.size(); }, [](int a, int b) { return a < b; });
		auto compare = [&](int a, int b) { return callback_compare(a, b); };
		check_result(n, edges, g::kruskal_reconstruction_forest(n, edges, compare), std::less<>{}, &expected.ids);
	},
				   1000);
}

TEST_CASE("reconstruction fuzz: allocation retries materialization radix and result replacement", "[graph][fuzz][allocations]") {
	V const n = 7;
	std::vector<g::arc<int>> edges{{0, 1, -3}, {1, 2, 0}, {0, 2, -3}, {2, 3, 5}, {0, 0, -9}, {4, 5, 2}};
	auto exercise = [&](auto const &range) {
		auto const expected = gf::label_kruskal(n, edges);
		auto check = [&](auto const &result) { check_result(n, edges, result, std::less<>{}, &expected.ids); };
		gf::allocation_retry([&] { return g::kruskal_reconstruction_forest(n, range); }, check);
		auto sorter = [](std::span<V> ids, std::ranges::less less, auto projection) {
			std::ranges::sort(ids, [&](V a, V b) {
				if (less(projection(a), projection(b))) return true;
				return !less(projection(b), projection(a)) && a < b;
			});
		};
		gf::allocation_retry([&] { return g::kruskal_reconstruction_forest(n, range, sorter); }, check);
		gf::allocation_retry([&] { return g::kruskal_reconstruction_forest(n, range, std::ranges::stable_sort); }, check);
	};
	exercise(edges);
	std::forward_list<g::arc<int>> const forward(edges.begin(), edges.end());
	exercise(forward);
	for (unsigned i = 0; i < 320; ++i) edges.push_back({V(i % n), V((i + 1) % n), i % 2 ? int(i * 65537) : -int(i * 257)});
	exercise(edges);
	std::vector<g::arc<int>> const small{{0, 1, -1}};
	auto const count = fuzz::allocation_sweep(
		[&] { return g::kruskal_reconstruction_forest(n, edges); },
		[&](auto &result) { result = g::kruskal_reconstruction_forest(2, small); },
		[&](auto &result, bool failed) {
			if (failed)
				check_result(n, edges, result, std::less<>{});
			else
				check_result(2, small, result, std::less<>{});
			result = g::kruskal_reconstruction_forest(2, small);
			check_result(2, small, result, std::less<>{});
		});
	REQUIRE(count > 0);
}

TEST_CASE("reconstruction fuzz: wide count validation before narrowing on 32-bit hosts", "[graph][fuzz]") {
	REQUIRE(g::detail::forest_checked_count(std::uint64_t(g::none)) == std::size_t(g::none));
	std::vector<g::arc<int>> const empty;
	REQUIRE(g::kruskal<Wide>(g::none, empty).components == g::none);
	REQUIRE(g::kruskal<Wide>(g::none, empty).total == Wide(0));
	singleton_count_range range;
	range.count = std::uint64_t(g::none) + 1;
	REQUIRE(atl_test::aborts([&] { (void)g::kruskal_reconstruction_forest(1, range); }));
	REQUIRE(atl_test::aborts([&] { (void)g::kruskal(1, range); }));
}
