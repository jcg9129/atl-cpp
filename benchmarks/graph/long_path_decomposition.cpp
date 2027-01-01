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
 * The depth-DP case races dominant depth, 500000 offline depth-count queries,
 * and signed int64 third-level sums: raw slot loops, the experimental span
 * driver, and small-to-large reversed vectors. Layout/children/query bucketing
 * and hand/driver buffers are built once, outside timing. The dynamic-vector
 * baseline includes scratch allocation/destruction. All outputs agree before
 * timing; timed kernels record every answer and return a checksum. Reverse
 * preorder avoids an on-demand postorder for all three contenders; hand and
 * driver use identical subtree jumps, cached bounds and local running bests. Depth-DP
 * dedicated-server results are pending; local sanity timings are not a verdict.
 * Dedicated-server ancestor results are in docs/long-path-decomposition.md.
 * See docs/long-path-decomposition.md for memory bounds and engine details.
 */
#include <atl/experimental/graph/lca_variants.hpp>
#include <atl/experimental/graph/long_path_decomposition_variants.hpp>
#include <atl/experimental/graph/long_path_depth_dp.hpp>
#include <atl/graph/lca.hpp>
#include <atl/graph/long_path_decomposition.hpp>
#include <atl/types/alias.hpp>
#include <algorithm>
#include <catch2/catch.hpp>
#include <concepts>
#include <cstddef>
#include <functional>
#include <limits>
#include <random>
#include <span>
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

namespace {
	using atl::int64;
	using QueryRows = std::vector<std::vector<Query>>; // (depth below vertex, answer id)

	/** @brief Histogram loops with the running best held locally until the vertex finishes. */
	int64 dominant_depth_by_hand(g::long_path_decomposition const &tree, std::vector<uint32> &buffer, std::vector<uint32> &best) {
		int64 checksum = 0;
		auto const *order = tree.order().data();
		auto *const data = buffer.data();
		auto *const modes = best.data();
		for (std::size_t i = tree.size(); i-- > 0;) {
			uint32 const v = order[i], long_child = tree.long_child(v), end = tree.exit_slot(v);
			auto at = long_child == g::none ? end : tree.exit_slot(long_child);
			auto *const a = data + i;
			if (at == end) {
				a[0] = 1;
				std::size_t const mode = long_child != g::none && a[modes[long_child] + 1] > 1 ? modes[long_child] + 1 : 0;
				modes[v] = uint32(mode);
				checksum += int64(mode);
				continue;
			}
			a[0] = 1;
			std::size_t mode = long_child != g::none && a[modes[long_child] + 1] > 1 ? modes[long_child] + 1 : 0;
			for (; at < end;) {
				uint32 const child = order[at], height = tree.height(child);
				auto const *c = data + at;
				for (std::size_t d = 0; d < height; ++d) {
					std::size_t const candidate = d + 1;
					a[candidate] += c[d];
					if (a[candidate] > a[mode] || (a[candidate] == a[mode] && candidate < mode)) mode = candidate;
				}
				at = tree.exit_slot(child);
			}
			modes[v] = uint32(mode);
			checksum += int64(mode);
		}
		return checksum;
	}

	/** @brief The same local running best shared by the three borrowed callbacks. */
	int64 dominant_depth_by_driver(g::long_path_decomposition const &tree, std::vector<uint32> &buffer, std::vector<uint32> &best) {
		int64 checksum = 0;
		std::size_t mode = 0;
		auto *const modes = best.data();
		ex::depth_dp(tree, std::span(buffer), [&](uint32, uint32 child, std::span<uint32> a) {
				a[0] = 1;
				mode = child != g::none && a[modes[child] + 1] > 1 ? modes[child] + 1 : 0; }, [&](uint32, uint32, std::span<uint32> a, std::span<uint32 const> c) {
				for (std::size_t d = 0; d < c.size(); ++d) {
					std::size_t const candidate = d + 1;
					a[candidate] += c[d];
					if (a[candidate] > a[mode] || (a[candidate] == a[mode] && candidate < mode)) mode = candidate;
				} }, [&](uint32 v, std::span<uint32>) {
				modes[v] = uint32(mode);
				checksum += int64(mode); });
		return checksum;
	}

	/** @brief Grow reversed histograms, moving the longest child's allocation. */
	int64 dominant_depth_by_small_to_large(g::long_path_decomposition const &tree, Rows const &children, std::vector<uint32> &best) {
		std::vector<std::vector<uint32>> histograms(tree.size());
		int64 checksum = 0;
		for (std::size_t i = tree.size(); i-- > 0;) {
			uint32 const v = tree.order()[i], long_child = tree.long_child(v);
			auto &a = histograms[v];
			if (long_child != g::none) a.swap(histograms[long_child]);
			best[v] = long_child != g::none && a[a.size() - 1 - best[long_child]] > 1 ? best[long_child] + 1 : 0;
			a.push_back(1);
			for (uint32 child : children[v]) {
				if (child == long_child) continue;
				auto const &c = histograms[child];
				for (std::size_t d = 0; d < c.size(); ++d) {
					std::size_t const candidate = d + 1, at = a.size() - 1 - candidate;
					a[at] += c[c.size() - 1 - d];
					auto const current = a[a.size() - 1 - best[v]];
					if (a[at] > current || (a[at] == current && candidate < best[v])) best[v] = uint32(candidate);
				}
				std::vector<uint32>().swap(histograms[child]);
			}
			checksum += best[v];
		}
		return checksum;
	}

	/** @brief Raw counts; answer bucketed queries before ancestors overwrite them. */
	int64 depth_queries_by_hand(g::long_path_decomposition const &tree, QueryRows const &queries, std::vector<uint32> &buffer, std::vector<uint32> &answers) {
		int64 checksum = 0;
		auto const *order = tree.order().data();
		auto *const data = buffer.data();
		for (std::size_t i = tree.size(); i-- > 0;) {
			uint32 const v = order[i], long_child = tree.long_child(v), end = tree.exit_slot(v), height = tree.height(v);
			auto at = long_child == g::none ? end : tree.exit_slot(long_child);
			auto *const a = data + i;
			if (at == end) {
				a[0] = 1;
				for (auto const &[d, id] : queries[v]) {
					auto const count = d < height ? a[d] : 0;
					answers[id] = count;
					checksum += count;
				}
				continue;
			}
			a[0] = 1;
			for (; at < end;) {
				uint32 const child = order[at], child_height = tree.height(child);
				auto const *c = data + at;
				for (std::size_t d = 0; d < child_height; ++d) a[d + 1] += c[d];
				at = tree.exit_slot(child);
			}
			for (auto const &[d, id] : queries[v]) {
				auto const count = d < height ? a[d] : 0;
				answers[id] = count;
				checksum += count;
			}
		}
		return checksum;
	}

	/** @brief Count merges and offline answers expressed as driver callbacks. */
	int64 depth_queries_by_driver(g::long_path_decomposition const &tree, QueryRows const &queries, std::vector<uint32> &buffer, std::vector<uint32> &answers) {
		int64 checksum = 0;
		ex::depth_dp(tree, std::span(buffer), [](uint32, uint32, std::span<uint32> a) { a[0] = 1; }, [](uint32, uint32, std::span<uint32> a, std::span<uint32 const> c) {
				for (std::size_t d = 0; d < c.size(); ++d) a[d + 1] += c[d]; }, [&](uint32 v, std::span<uint32> a) {
				for (auto const &[d, id] : queries[v]) {
					auto const count = d < a.size() ? a[d] : 0;
					answers[id] = count;
					checksum += count;
				} });
		return checksum;
	}

	/** @brief Raw int64 merges, recording each vertex's third-level sum. */
	int64 weighted_depth_sums_by_hand(g::long_path_decomposition const &tree, std::vector<int64> const &values, std::vector<int64> &buffer, std::vector<int64> &answers) {
		int64 checksum = 0;
		auto const *order = tree.order().data();
		auto *const data = buffer.data();
		for (std::size_t i = tree.size(); i-- > 0;) {
			uint32 const v = order[i], long_child = tree.long_child(v), end = tree.exit_slot(v), height = tree.height(v);
			auto at = long_child == g::none ? end : tree.exit_slot(long_child);
			auto *const a = data + i;
			if (at == end) {
				a[0] = values[v];
				answers[v] = height > 3 ? a[3] : 0;
				checksum += answers[v];
				continue;
			}
			a[0] = values[v];
			for (; at < end;) {
				uint32 const child = order[at], child_height = tree.height(child);
				auto const *c = data + at;
				for (std::size_t d = 0; d < child_height; ++d) a[d + 1] += c[d];
				at = tree.exit_slot(child);
			}
			answers[v] = height > 3 ? a[3] : 0;
			checksum += answers[v];
		}
		return checksum;
	}

	/** @brief The same signed int64 merge through span callbacks. */
	int64 weighted_depth_sums_by_driver(g::long_path_decomposition const &tree, std::vector<int64> const &values, std::vector<int64> &buffer, std::vector<int64> &answers) {
		int64 checksum = 0;
		ex::depth_dp(tree, std::span(buffer), [&](uint32 v, uint32, std::span<int64> a) { a[0] = values[v]; }, [](uint32, uint32, std::span<int64> a, std::span<int64 const> c) {
				for (std::size_t d = 0; d < c.size(); ++d) a[d + 1] += c[d]; }, [&](uint32 v, std::span<int64> a) {
				answers[v] = a.size() > 3 ? a[3] : 0;
				checksum += answers[v]; });
		return checksum;
	}

	/** @brief Reversed growable depth vectors reused by size, without the slot layout. */
	template<std::integral T, typename Finish>
		requires std::invocable<Finish &, uint32, std::vector<T> const &> && std::convertible_to<std::invoke_result_t<Finish &, uint32, std::vector<T> const &>, int64>
	int64 depth_values_by_small_to_large(g::long_path_decomposition const &tree, Rows const &children, std::vector<T> const &values, Finish finish) {
		std::vector<std::vector<T>> histograms(tree.size());
		int64 checksum = 0;
		for (std::size_t i = tree.size(); i-- > 0;) {
			uint32 const v = tree.order()[i], long_child = tree.long_child(v);
			auto &a = histograms[v];
			if (long_child != g::none) a.swap(histograms[long_child]);
			a.push_back(values[v]);
			for (uint32 child : children[v]) {
				if (child == long_child) continue;
				auto const &c = histograms[child];
				for (std::size_t d = 0; d < c.size(); ++d) a[a.size() - 2 - d] += c[c.size() - 1 - d];
				std::vector<T>().swap(histograms[child]);
			}
			checksum += std::invoke(finish, v, a);
		}
		return checksum;
	}

	void depth_race(std::string const &shape, std::vector<uint32> const &parents, std::mt19937_64 &random) {
		g::long_path_decomposition const tree(parents);
		Rows children(tree.size());
		for (uint32 v = 0; v < tree.size(); ++v)
			if (tree.parent(v) != g::none) children[tree.parent(v)].push_back(v);
		std::vector<uint32> buffer(tree.size()), answers(tree.size());
		auto hand_mode = [&] { return dominant_depth_by_hand(tree, buffer, answers); };
		auto driver_mode = [&] { return dominant_depth_by_driver(tree, buffer, answers); };
		auto small_mode = [&] { return dominant_depth_by_small_to_large(tree, children, answers); };
		auto const mode_checksum = hand_mode();
		auto const modes = answers;
		std::ranges::fill(answers, g::none);
		REQUIRE(driver_mode() == mode_checksum);
		REQUIRE(answers == modes);
		std::ranges::fill(answers, g::none);
		REQUIRE(small_mode() == mode_checksum);
		REQUIRE(answers == modes);

		constexpr uint32 query_count = 500000;
		QueryRows queries(tree.size());
		for (uint32 id = 0; id < query_count; ++id) {
			uint32 const v = std::uniform_int_distribution<uint32>(0, uint32(tree.size() - 1))(random);
			uint32 const d = std::uniform_int_distribution<uint32>(0, tree.height(v) + 3)(random);
			queries[v].emplace_back(d, id);
		}
		std::vector<uint32> query_answers(query_count), ones(tree.size(), 1);
		auto hand_queries = [&] { return depth_queries_by_hand(tree, queries, buffer, query_answers); };
		auto driver_queries = [&] { return depth_queries_by_driver(tree, queries, buffer, query_answers); };
		auto small_queries = [&] {
			return depth_values_by_small_to_large(tree, children, ones, [&](uint32 v, std::vector<uint32> const &a) {
				int64 checksum = 0;
				for (auto const &[d, id] : queries[v]) {
					query_answers[id] = d < a.size() ? a[a.size() - 1 - d] : 0;
					checksum += query_answers[id];
				}
				return checksum;
			});
		};
		auto const query_checksum = hand_queries();
		auto const expected_queries = query_answers;
		std::ranges::fill(query_answers, g::none);
		REQUIRE(driver_queries() == query_checksum);
		REQUIRE(query_answers == expected_queries);
		std::ranges::fill(query_answers, g::none);
		REQUIRE(small_queries() == query_checksum);
		REQUIRE(query_answers == expected_queries);

		std::vector<int64> values(tree.size()), sum_buffer(tree.size()), sums(tree.size());
		for (auto &value : values) value = int64(random() % 20000000001ULL) - 10000000000LL;
		auto hand_sums = [&] { return weighted_depth_sums_by_hand(tree, values, sum_buffer, sums); };
		auto driver_sums = [&] { return weighted_depth_sums_by_driver(tree, values, sum_buffer, sums); };
		auto small_sums = [&] {
			return depth_values_by_small_to_large(tree, children, values, [&](uint32 v, std::vector<int64> const &a) {
				sums[v] = a.size() > 3 ? a[a.size() - 4] : 0;
				return sums[v];
			});
		};
		auto const sums_checksum = hand_sums();
		auto const expected_sums = sums;
		std::ranges::fill(sums, std::numeric_limits<int64>::min());
		REQUIRE(driver_sums() == sums_checksum);
		REQUIRE(sums == expected_sums);
		std::ranges::fill(sums, std::numeric_limits<int64>::min());
		REQUIRE(small_sums() == sums_checksum);
		REQUIRE(sums == expected_sums);

		atl_bench::measure(shape + " | dominant depth (by hand)", hand_mode);
		atl_bench::measure(shape + " | dominant depth (by driver)", driver_mode);
		atl_bench::measure(shape + " | dominant depth (by small to large)", small_mode);
		atl_bench::measure(shape + " | offline depth queries (by hand)", hand_queries);
		atl_bench::measure(shape + " | offline depth queries (by driver)", driver_queries);
		atl_bench::measure(shape + " | offline depth queries (by small to large)", small_queries);
		atl_bench::measure(shape + " | weighted depth sums (by hand)", hand_sums);
		atl_bench::measure(shape + " | weighted depth sums (by driver)", driver_sums);
		atl_bench::measure(shape + " | weighted depth sums (by small to large)", small_sums);
	}
}

TEST_CASE("long path depth dp", "[long_path_depth_dp]") {
	constexpr uint32 n = 500000;
	std::mt19937_64 random(42);
	std::vector<uint32> parents(n, g::none);
	for (uint32 v = 1; v < n; ++v) parents[v] = uint32(random() % v);
	depth_race("random recursive", parents, random);
	for (uint32 v = 1; v < n; ++v) parents[v] = v - 1;
	depth_race("path", parents, random);
	for (uint32 v = 1; v < n; ++v) parents[v] = 0;
	depth_race("star", parents, random);
	for (uint32 v = 1; v < n; ++v) parents[v] = v % 2 ? v - 1 : v - 2;
	depth_race("caterpillar", parents, random);
	for (uint32 v = 1; v < n; ++v) parents[v] = (v - 1) / 2;
	depth_race("binary tree", parents, random);
	for (uint32 v = 1; v < n; ++v) parents[v] = v < n / 2 ? v - 1 : n / 2 - 1;
	depth_race("broom", parents, random);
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
	depth_race("distinct chain lengths", parents, random);
	constexpr uint32 spine = n / 3;
	for (uint32 v = 1; v < n; ++v) parents[v] = v < spine ? v - 1 : (v - spine) % spine;
	depth_race("deep spine short branches", parents, random);
}
