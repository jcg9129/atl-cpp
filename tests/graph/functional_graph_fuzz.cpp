#include <atl/graph/functional_graph.hpp>
#include <algorithm>
#include <array>
#include <optional>
#include <span>
#include <vector>
#include "../graph_fuzz_support.hpp"

namespace {
	namespace g = atl::graph;
	namespace f = atl_test::fuzz;
	namespace gf = atl_test::graph_fuzz;
	using gf::V;
	using Permutation = std::array<unsigned, 3>;
	constexpr Permutation identity_permutation{0, 1, 2};

	struct Compose {
		Permutation operator()(Permutation const &a, Permutation const &b) const {
			return {b[a[0]], b[a[1]], b[a[2]]};
		}
	};

	using Walk = g::functional_graph_walk_index<Permutation, Compose>;

	/** @brief Direct successor iteration, retaining the entire orbit to recognize its first repetition. */
	std::vector<V> orbit(std::vector<V> const &next, V start) {
		std::vector<V> path;
		while (std::ranges::find(path, start) == path.end()) {
			path.push_back(start);
			start = next[start];
		}
		return path;
	}

	void check_metadata(std::vector<V> const &next, g::functional_graph_decomposition const &out) {
		REQUIRE(out.cycle_id.size() == next.size());
		REQUIRE(out.cycle_position.size() == next.size());
		REQUIRE(out.depth_to_cycle.size() == next.size());
		REQUIRE(out.cycle_root.size() == next.size());
		std::vector<std::vector<V>> cycles;
		for (V start = 0; start < next.size(); ++start) {
			auto const path = orbit(next, start);
			auto const repeated = next[path.back()];
			auto const begin = std::ranges::find(path, repeated);
			std::vector<V> cycle(begin, path.end());
			std::ranges::rotate(cycle, std::ranges::min_element(cycle));
			if (std::ranges::find(cycles, cycle) == cycles.end()) cycles.push_back(cycle);
		}
		std::ranges::sort(cycles);
		REQUIRE(out.cycles.count() == cycles.size());
		for (std::size_t id = 0; id < cycles.size(); ++id) REQUIRE(std::ranges::equal(out.cycles[id], cycles[id]));
		for (V start = 0; start < next.size(); ++start) {
			auto const path = orbit(next, start);
			auto const root = next[path.back()];
			auto const depth = std::size_t(std::ranges::find(path, root) - path.begin());
			REQUIRE(out.depth_to_cycle[start] == depth);
			REQUIRE(out.cycle_root[start] == root);
			REQUIRE(out.cycle_id[start] < cycles.size());
			auto const &cycle = cycles[out.cycle_id[start]];
			REQUIRE(std::ranges::find(cycle, root) != cycle.end());
			REQUIRE(out.cycle_position[start] == (depth ? g::none : V(std::ranges::find(cycle, start) - cycle.begin())));
		}
	}

	/** @brief Directly iterate the finite (vertex, permutation) state space; no jump table or monoid powering. */
	g::functional_graph_walk_result<Permutation> direct(std::vector<V> const &next, std::vector<Permutation> const &values,
														V start, atl::uint64 steps) {
		std::vector<g::functional_graph_walk_result<Permutation>> states;
		Permutation fold = identity_permutation;
		V at = start;
		for (;;) {
			if (states.size() == steps) return {at, fold};
			auto const found = std::ranges::find_if(states, [&](auto const &s) { return s.vertex == at && s.fold == fold; });
			if (found != states.end()) {
				auto const first = std::size_t(found - states.begin());
				return states[first + std::size_t((steps - first) % (states.size() - first))];
			}
			states.push_back({at, fold});
			fold = Compose{}(fold, values[at]);
			at = next[at];
		}
	}
}

TEST_CASE("functional graph fuzz: canonical cycles, tails and ordered huge walks", "[graph][fuzz][functional]") {
	g::functional_graph_successor_index reused(std::vector<V>{});
	Walk reused_walk(std::vector<V>{}, std::vector<Permutation>{}, identity_permutation, {});
	f::sequence([&](auto &random, auto step) {
		std::size_t const n = step % 12 == 0 ? 0 : step % 12 == 1 ? 1
																  : 2 + std::size_t(random() % 11);
		std::vector<V> next(n);
		std::vector<Permutation> values(n, identity_permutation);
		for (V v = 0; v < n; ++v) {
			next[v] = step % 6 == 0 ? v : step % 6 == 1 ? V((v + 1) % n)
									: step % 6 == 2		? (v + 1 < n ? v + 1 : v)
									: step % 6 == 3		? 0
														: V(random() % n);
			std::ranges::shuffle(values[v], random);
		}
		auto const span = std::span<V const>(next);
		auto const input = gf::SizedInput<V>{{{span}}};
		check_metadata(next, g::functional_graph_decomposition_of(next));
		check_metadata(next, g::functional_graph_decomposition_of(gf::SizedInput<V>{{{span}}}));
		g::functional_graph_successor_index index(span);
		Walk walk(input, gf::SizedInput<Permutation>{{{values}}}, identity_permutation, {});
		REQUIRE(index.size() == n);
		REQUIRE(walk.size() == n);
		REQUIRE(input.begin_calls == 1);
		check_metadata(next, index.decomposition());
		check_metadata(next, walk.decomposition());
		reused = index;
		reused_walk = walk;
		check_metadata(next, reused.decomposition());
		check_metadata(next, reused_walk.decomposition());
		for (V v = 0; v < n; ++v) {
			for (atl::uint64 k : {atl::uint64(0), atl::uint64(1), atl::uint64(n - 1), atl::uint64(n), atl::uint64(n + 1),
								  g::maximum_functional_graph_steps, g::maximum_functional_graph_steps - 1, atl::uint64(random() % 100)}) {
				CAPTURE(v, k);
				auto const expected = direct(next, values, v, k);
				REQUIRE(index.successor(v, k) == expected.vertex);
				REQUIRE(walk.successor(v, k) == expected.vertex);
				auto const actual = walk.walk(v, k);
				REQUIRE(actual.vertex == expected.vertex);
				REQUIRE(actual.fold == expected.fold);
				REQUIRE(reused.successor(v, k) == expected.vertex);
				REQUIRE(reused_walk.walk(v, k).fold == expected.fold);
			}
		}
		auto moved = std::move(index);
		auto moved_walk = std::move(walk);
		REQUIRE(index.size() == 0);
		REQUIRE(index.decomposition().cycles.empty());
		REQUIRE(walk.size() == 0);
		REQUIRE(walk.decomposition().cycles.empty());
		index = std::move(moved);
		walk = std::move(moved_walk);
		check_metadata(next, index.decomposition());
		check_metadata(next, walk.decomposition());
	});
}

TEST_CASE("functional graph fuzz: allocation sweeps for construction and copying", "[graph][fuzz][allocation]") {
	std::vector<V> const next{1, 2, 0, 2, 3, 5, 5, 6};
	std::vector<Permutation> const values(next.size(), Permutation{1, 2, 0});
	for (int operation = 0; operation < 3; ++operation) {
		f::allocation_sweep(
			[] { return g::functional_graph_successor_index(std::vector<V>{}); },
			[&](auto &out) {
				if (operation == 0) {
					auto decomposition = g::functional_graph_decomposition_of(next);
					(void)decomposition;
				}
				if (operation == 1) out = g::functional_graph_successor_index(next);
				if (operation == 2) {
					auto source = g::functional_graph_successor_index(next);
					out = source;
				}
			},
			[&](auto &out, bool) {
				out = g::functional_graph_successor_index(next);
				check_metadata(next, out.decomposition());
				for (V v = 0; v < next.size(); ++v) REQUIRE(out.successor(v, 21) == direct(next, values, v, 21).vertex);
			});
	}
	Walk const source(next, values, identity_permutation, {});
	for (int operation = 0; operation < 3; ++operation) {
		f::allocation_sweep(
			[] { return Walk(std::vector<V>{}, std::vector<Permutation>{}, identity_permutation, {}); },
			[&](auto &out) {
				if (operation == 0) out = Walk(next, values, identity_permutation, {});
				if (operation == 1) out = source;
				if (operation == 2) {
					auto copy = source;
					(void)copy;
				}
			},
			[&](auto &out, bool) {
				out = source;
				check_metadata(next, out.decomposition());
				for (V v = 0; v < next.size(); ++v) {
					auto const expected = direct(next, values, v, g::maximum_functional_graph_steps);
					REQUIRE(out.walk(v, g::maximum_functional_graph_steps).vertex == expected.vertex);
					REQUIRE(out.walk(v, g::maximum_functional_graph_steps).fold == expected.fold);
				}
			});
	}
}
