#include <atl/experimental/graph/k_shortest_paths_variants.hpp>
#include <atl/graph/k_shortest_paths.hpp>
#include <atl/types/alias.hpp>
#include <algorithm>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <random>
#include <type_traits>
#include <vector>
#include "../fuzz_support.hpp"
#include "../graph_fuzz_support.hpp"
#include "../k_shortest_paths_support.hpp"

namespace {
	namespace g = atl::graph;
	namespace ex = atl::experimental;
	namespace sp = atl_test::simple_paths;
	namespace fuzz = atl_test::fuzz;
	namespace gf = atl_test::graph_fuzz;
	using V = g::vertex_id;

	template<typename Sum, typename Weight>
	void check_path_case(V n, std::vector<g::arc<Weight>> const &edges, V source, V target, std::size_t k) {
		auto const expected = sp::exhaustive(n, edges, source, target);
		auto const out = g::k_shortest_paths<Sum>(n, edges, source, target, k);
		sp::compare(n, edges, source, target, k, out, expected);
		sp::compare(n, edges, source, target, k, ex::k_shortest_paths_by_plain_yen<Sum>(n, edges, source, target, k), expected);
		sp::compare(n, edges, source, target, k, ex::k_shortest_paths_by_lawler<Sum>(n, edges, source, target, k), expected);
		sp::compare(n, edges, source, target, k, ex::k_shortest_paths_by_target_potential<Sum>(n, edges, source, target, k), expected);
		using Length = typename decltype(out.lengths)::value_type;
		g::k_shortest_walks_result<Length> reused;
		reused.lengths.reserve(k + 1);
		reused.offsets.reserve(k + 2);
		reused.edge_ids.reserve(k * std::size_t(n));
		auto const lc = reused.lengths.capacity(), oc = reused.offsets.capacity(), ec = reused.edge_ids.capacity();
		for (auto count : {k, std::size_t(0), k}) {
			g::k_shortest_paths<Sum>(n, edges, source, target, count, reused);
			sp::compare(n, edges, source, target, count, reused, expected);
			REQUIRE(reused.lengths.capacity() == lc);
			REQUIRE(reused.offsets.capacity() == oc);
			REQUIRE(reused.edge_ids.capacity() == ec);
		}
	}

	template<typename Weight>
	void random_cases() {
		fuzz::sequence([](std::mt19937_64 &random, std::uint64_t step) {
			V const n = V(1 + random() % 6);
			std::vector<g::arc<Weight>> edges;
			auto add = [&](V from, V to) {
				Weight w = Weight(random() % 4);
				if constexpr (std::floating_point<Weight>) w /= Weight(4);
				edges.push_back({V(from % n), V(to % n), w});
			};
			auto const rows = gf::shaped_rows(random, step, (std::max)(n, V(2)));
			for (V u = 0; u < rows.size(); ++u)
				for (auto v : rows[u]) add(u, v);
			for (V j = 0; j < n; ++j) add(V(random() % n), V(random() % n));
			V const source = V(random() % n), target = step % 4 == 0 ? source : V(random() % n);
			auto const k = std::size_t(random() % 25);
			check_path_case<void>(n, edges, source, target, k);
			check_path_case<double>(n, edges, source, target, k);
			if constexpr (std::same_as<Weight, int>) {
				check_path_case<atl::int128>(n, edges, source, target, k);
				check_path_case<atl::uint128>(n, edges, source, target, k);
			}
		},
					   150);
	}
}

TEST_CASE("k shortest simple paths differential fuzz", "[graph][fuzz][k_shortest_paths]") {
	random_cases<signed char>();
	random_cases<unsigned char>();
	random_cases<short>();
	random_cases<unsigned short>();
	random_cases<int>();
	random_cases<unsigned>();
	random_cases<atl::int64>();
	random_cases<atl::uint64>();
	random_cases<float>();
	random_cases<double>();
	random_cases<long double>();
}

TEST_CASE("k shortest paths exhaustive multigraph ties", "[graph][fuzz][k_shortest_paths]") {
	for (unsigned mask = 0; mask < 729; ++mask) {
		auto choices = mask;
		std::vector<g::arc<int>> edges;
		for (V u = 0; u < 4; ++u) {
			for (V v = u + 1; v < 4; ++v) {
				for (unsigned copy = 0; copy < choices % 3; ++copy) edges.push_back({u, v, int((u + v + copy) % 3)});
				choices /= 3;
			}
		}
		check_path_case<void>(4, edges, 0, 3, 100);
		for (auto &e : edges) e.weight = 0;
		check_path_case<void>(4, edges, 0, 3, 5);
	}
}

TEST_CASE("k shortest paths dense cyclic ties and boundary prefixes", "[graph][fuzz][k_shortest_paths]") {
	// All ordered pairs, including parallel arcs and loops. This exercises
	// root-vertex bans and different Lawler partitions with every length tied.
	std::vector<g::arc<int>> edges;
	for (V u = 0; u < 5; ++u)
		for (V v = 0; v < 5; ++v)
			for (unsigned copy = 0; copy < 2; ++copy) edges.push_back({u, v, 0});
	for (auto k : {std::size_t(1), std::size_t(7), std::size_t(100), std::size_t(1000)})
		check_path_case<void>(5, edges, 0, 4, k);
	// Give the exhaustive comparison a nonempty strict prefix before its tie
	// boundary as well, then exhaust all paths in a second call.
	for (std::size_t id = 0; id < edges.size(); ++id) edges[id].weight = int(id % 3);
	check_path_case<void>(5, edges, 0, 4, 40);
	check_path_case<void>(5, edges, 0, 4, 1000);
}

TEST_CASE("k shortest paths allocations and retry", "[graph][fuzz][allocations]") {
	std::vector<g::arc<int>> const edges{{0, 1, 0}, {0, 1, 0}, {1, 2, 1}, {1, 0, 0}, {0, 2, 2}};
	auto const expected = sp::exhaustive(3, edges, 0, 2);
	auto check = [&](auto const &out) { sp::compare(3, edges, 0, 2, 10, out, expected); };
	gf::allocation_retry([&] { return g::k_shortest_paths(3, edges, 0, 2, 10); }, check);
	gf::allocation_retry([&] { return ex::k_shortest_paths_by_plain_yen(3, edges, 0, 2, 10); }, check);
	gf::allocation_retry([&] { return ex::k_shortest_paths_by_lawler(3, edges, 0, 2, 10); }, check);
	gf::allocation_retry([&] { return ex::k_shortest_paths_by_target_potential(3, edges, 0, 2, 10); }, check);
	REQUIRE(fuzz::allocation_sweep(
				[] { return g::k_shortest_result<int>{}; },
				[&](auto &out) { g::k_shortest_paths(3, edges, 0, 2, 10, out); },
				[&](auto &out, bool) { g::k_shortest_paths(3, edges, 0, 2, 10, out); check(out); })
			> 0);
}

TEST_CASE("k shortest paths bool and rounded floating sums", "[graph][fuzz][k_shortest_paths]") {
	std::vector<g::arc<bool>> const bits{{0, 1, true}, {1, 0, false}, {0, 1, false}};
	check_path_case<void>(2, bits, 0, 1, 8);
	check_path_case<int>(2, bits, 0, 1, 8);
	std::vector<g::arc<float>> const edges{{0, 1, 0.1f}, {1, 2, 0.2f}, {0, 2, 0.3f}, {1, 0, 0.01f}};
	auto check = [&](auto const &out) {
		auto sequences = sp::certify(3, edges, 0, 2, out);
		REQUIRE(out.lengths.size() == 2);
		REQUIRE(sequences.size() == 2);
		for (std::size_t i = 0; i < sequences.size(); ++i) {
			// Float lengths accumulate in double and convert once on output.
			if (sequences[i] == std::vector<V>{0, 1})
				REQUIRE(out.lengths[i] == float(double(edges[0].weight) + double(edges[1].weight)));
			else {
				REQUIRE(sequences[i] == std::vector<V>{2});
				REQUIRE(out.lengths[i] == float(double(edges[2].weight)));
			}
		}
		std::ranges::sort(sequences);
		REQUIRE(sequences == std::vector<std::vector<V>>{{0, 1}, {2}});
	};
	check(g::k_shortest_paths(3, edges, 0, 2, 10));
	check(ex::k_shortest_paths_by_target_potential(3, edges, 0, 2, 10));
}

TEST_CASE("k shortest paths search queue differential operations", "[graph][fuzz][k_shortest_paths]") {
	// Independent minimum scan checks inserts, decreases, cascading cuts,
	// extraction and abandoning a partly consumed search forest.
	fuzz::sequence([](std::mt19937_64 &random, std::uint64_t) {
		V const n = 100;
		g::detail::path_fibonacci_queue<int> queue(n);
		std::vector<int> keys(n);
		std::vector<bool> present(n);
		for (unsigned step = 0; step < 1000; ++step) {
			if (step % 137 == 0) {
				queue.clear();
				std::ranges::fill(present, false);
			}
			V const v = V(random() % n);
			if (random() % 3 != 0) {
				int const key = int(random() % 10000);
				if (!present[v]) {
					queue.insert(key, v);
					present[v] = true;
					keys[v] = key;
				} else if (key < keys[v]) {
					queue.decrease(key, v);
					keys[v] = key;
				}
			} else if (!queue.empty()) {
				int best = 10000;
				for (V u = 0; u < n; ++u)
					if (present[u]) best = (std::min)(best, keys[u]);
				auto const top = queue.pop();
				REQUIRE(present[top]);
				REQUIRE(keys[top] == best);
				present[top] = false;
			}
			REQUIRE(queue.empty() == std::ranges::none_of(present, [](bool has_key) { return has_key; }));
		}
	},
				   30);
}
