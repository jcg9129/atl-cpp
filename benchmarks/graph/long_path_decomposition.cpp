/**
 * @file
 * @brief Long-path layout build latency, independent k-th-ancestor throughput
 * and peak heap memory: full ladder jumps (library), leaf-only jumps, and
 * linear-space macro/micro jumps, versus heavy-light LCA and binary lifting.
 * n=q=500000; random recursive, path, star, caterpillar, binary, broom,
 * branches of distinct lengths 1, 2, 3, ... from the root, and a deep spine
 * with short branches. Every query
 * is checked against binary lifting before timing. Build probes include
 * temporary storage; inputs and already-built query indexes are excluded.
 * Dedicated-server measurements pending; local sanity timings are noise.
 * See docs/long-path-decomposition.md for memory bounds and engine details.
 */
#include <atl/experimental/graph/lca_variants.hpp>
#include <atl/experimental/graph/long_path_decomposition_variants.hpp>
#include <atl/graph/lca.hpp>
#include <atl/graph/long_path_decomposition.hpp>
#include <atl/types/alias.hpp>
#include <catch2/catch.hpp>
#include <concepts>
#include <cstddef>
#include <functional>
#include <random>
#include <string>
#include <utility>
#include <vector>
#include "../memory.hpp"

namespace {
	namespace g = atl::graph;
	namespace ex = atl::experimental;
	using atl::uint32;
	using atl::uint64;
	using Rows = std::vector<std::vector<uint32>>;
	using Query = std::pair<uint32, uint32>;

	template<typename QueryAncestor>
		requires std::invocable<QueryAncestor &, uint32, uint32>
	uint64 query_loop(QueryAncestor query, std::vector<Query> const &queries) {
		uint64 sum = 0;
		for (auto const &[v, k] : queries) sum += std::invoke(query, v, k);
		return sum;
	}

	template<typename Build>
		requires std::invocable<Build &>
	void contender(std::string const &shape, std::string const &name, Build build, std::vector<Query> const &queries, std::vector<uint32> const &expected) {
		{
			auto const index = std::invoke(build);
			for (std::size_t i = 0; i < queries.size(); ++i) {
				auto const [v, k] = queries[i];
				REQUIRE(index.ancestor(v, k) == expected[i]);
			}
		}
		atl_bench::measure(shape + " | build " + name, build);
		auto const index = std::invoke(build);
		atl_bench::measure(shape + " | 5e5 ancestor " + name, [&] {
			return query_loop([&](uint32 v, uint32 k) { return index.ancestor(v, k); }, queries);
		});
	}

	void race(std::string const &shape, std::vector<uint32> const &parents, std::mt19937_64 &random) {
		Rows rows(parents.size());
		for (uint32 v = 1; v < parents.size(); ++v) {
			rows[v].push_back(parents[v]);
			rows[parents[v]].push_back(v);
		}
		std::vector<Query> queries;
		std::vector<uint32> expected;
		{
			ex::lca_by_binary_lifting const oracle(rows, 0);
			queries.reserve(parents.size());
			expected.reserve(parents.size());
			for (std::size_t i = 0; i < parents.size(); ++i) {
				uint32 const v = std::uniform_int_distribution<uint32>(0, uint32(parents.size() - 1))(random);
				uint32 const k = std::uniform_int_distribution<uint32>(0, oracle.depth(v))(random);
				queries.emplace_back(v, k);
				expected.push_back(oracle.ancestor(v, k));
			}
		}
		contender(shape, "(library)", [&] { return g::long_path_decomposition(rows, 0); }, queries, expected);
		contender(shape, "by leaf jumps", [&] { return ex::long_path_decomposition_by_leaf_jumps(rows, 0); }, queries, expected);
		contender(shape, "by macro micro", [&] { return ex::long_path_decomposition_by_macro_micro(rows, 0); }, queries, expected);
		contender(shape, "by heavy-light lca", [&] { return g::lca(rows, 0); }, queries, expected);
		contender(shape, "by binary lifting", [&] { return ex::lca_by_binary_lifting(rows, 0); }, queries, expected);
	}
}

TEST_CASE("long path decomposition", "[long_path_decomposition]") {
	constexpr uint32 n = 500000;
	std::mt19937_64 random(42);
	std::vector<uint32> parents(n, g::none);
	for (uint32 v = 1; v < n; ++v) parents[v] = uint32(random() % v);
	race("random recursive", parents, random);
	for (uint32 v = 1; v < n; ++v) parents[v] = v - 1;
	race("path", parents, random);
	for (uint32 v = 1; v < n; ++v) parents[v] = 0;
	race("star", parents, random);
	for (uint32 v = 1; v < n; ++v) parents[v] = v % 2 ? v - 1 : v - 2;
	race("caterpillar", parents, random);
	for (uint32 v = 1; v < n; ++v) parents[v] = (v - 1) / 2;
	race("binary tree", parents, random);
	for (uint32 v = 1; v < n; ++v) parents[v] = v < n / 2 ? v - 1 : n / 2 - 1;
	race("broom", parents, random);
	uint32 length = 1, remaining = 0, previous = 0;
	for (uint32 v = 1; v < n; ++v) {
		if (remaining == 0) {
			previous = 0;
			remaining = length++;
		}
		parents[v] = previous;
		previous = v;
		--remaining;
	}
	race("distinct chain lengths", parents, random);
	// One third of the vertices form a spine; about two short branches per spine vertex.
	constexpr uint32 spine = n / 3;
	for (uint32 v = 1; v < n; ++v) parents[v] = v < spine ? v - 1 : (v - spine) % spine;
	race("deep spine short branches", parents, random);
}
