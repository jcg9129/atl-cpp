/** @file
 * @brief Construction from resident random edge lists: atl CSR, cursor copy,
 * bucket gather, nested vectors, Boost, LEMON and OR-Tools; directed and doubled
 * arcs, unweighted and weighted. Sorting for LEMON StaticDigraph is timed.
 * Each callable returns its graph; the extra untimed memory pass retains it.
 * No local measurements recorded here; dedicated-server results: docs/graph.md.
 */
#include "external/csr.hpp"
#include <atl/experimental/graph/csr_variants.hpp>
#include <atl/graph/csr.hpp>
#include <catch2/catch.hpp>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <span>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
#include "../memory.hpp"

// Benchmark-local adaptation keeps every unweighted library on the same pair list.
namespace atl::graph {
	template<>
	struct graph_traits<csr_bench::external::arc> {
		static vertex_id source(csr_bench::external::arc const &a) { return a.first; }

		static vertex_id target(csr_bench::external::arc const &a) { return a.second; }
	};
}

namespace csr_bench {
	namespace g = atl::graph;
	namespace ex = atl::experimental;
	using atl_bench::measure;
	using external::vertex;

	/** @brief Reproduce the existing mt19937 random families, including loops. */
	template<typename Arc>
	auto random_input(std::size_t n, std::size_t m) {
		std::mt19937 rng(1);
		std::vector<Arc> arcs(m);
		for (auto &a : arcs) {
			auto u = vertex(rng() % n), v = vertex(rng() % n);
			if constexpr (std::is_same_v<Arc, external::weighted_arc>)
				a = {u, v, std::int64_t(rng())};
			else
				a = {u, v};
		}
		return arcs;
	}

	template<typename Range>
	std::uint64_t checksum(Range const &row) {
		std::uint64_t sum = 0;
		for (auto const &e : row) {
			std::int64_t w = 0;
			if constexpr (g::weighted_adjacency_edge<std::remove_cvref_t<decltype(e)>>) w = g::weight(e);
			sum += external::fingerprint(g::target(e), w);
		}
		return sum;
	}

	/** @brief One family in, all construction rows out; setup and checks are untimed. */
	template<typename Arc>
	void race(std::string const &family, std::size_t n, std::vector<Arc> const &arcs, bool has_lists) {
		REQUIRE(n > 0);
		REQUIRE(n <= std::size_t((std::numeric_limits<int>::max)()));
		REQUIRE(arcs.size() <= std::size_t((std::numeric_limits<int>::max)()) / 2);
		using edge_t = g::detail::adjacent_of_t<Arc>;
		for (bool doubled : {false, true}) {
			auto library = doubled ? g::undirected_csr(n, arcs) : g::csr(n, arcs);
			auto prefix = family + (doubled ? " | undirected " : " | directed ");
			std::vector<vertex> samples{0, vertex(n / 7), vertex(n / 3), vertex(n / 2), vertex(n - 1)};
			if (n <= 16) {
				samples.clear();
				for (vertex u = 0; u < n; ++u) samples.push_back(u);
			}
			auto check = [&](auto const &built, auto row) {
				REQUIRE(built == library.edge_count());
				for (auto u : samples) REQUIRE(row(u) == checksum(library.out_edges(u)));
			};
			auto contender = [&](std::string const &name, auto run, auto verify) {
				{
					auto result = run();
					verify(result);
				}
				measure(prefix + name, run);
			};
			contender("csr library", [&] { return doubled ? g::undirected_csr(n, arcs) : g::csr(n, arcs); }, [&](auto const &result) { check(result.edge_count(), [&](vertex u) { return checksum(result.out_edges(u)); }); });
			auto cursor = [&] {
				return doubled ? ex::csr_by_cursor_copy<edge_t, true>(n, arcs) : ex::csr_by_cursor_copy<edge_t, false>(n, arcs);
			};
			auto bucket = [&] {
				return doubled ? ex::csr_by_bucket_gather<edge_t, true>(n, arcs) : ex::csr_by_bucket_gather<edge_t, false>(n, arcs);
			};
			auto verify_flat = [&](auto const &result) {
				check(result.edges.size(), [&](vertex u) {
					return checksum(std::span(result.edges).subspan(result.offset[u], result.offset[u + 1] - result.offset[u]));
				});
				bool stable = true;
				for (vertex u = 0; u < n; ++u) {
					auto row = library.out_edges(u);
					stable &= row.size() == result.offset[u + 1] - result.offset[u];
					if (!stable) break;
					for (std::size_t k = 0; k < row.size(); ++k) {
						auto const &e = result.edges[result.offset[u] + k];
						stable &= g::target(row[k]) == g::target(e);
						if constexpr (g::weighted_adjacency_edge<edge_t>) stable &= g::weight(row[k]) == g::weight(e);
					}
				}
				REQUIRE(stable);
			};
			contender("csr by cursor copy", cursor, verify_flat);
			contender("csr by bucket gather", bucket, verify_flat);
			if (has_lists) {
				contender("csr by nested vectors", [&] {
					std::vector<std::vector<edge_t>> lists(n);
					for (auto const &a : arcs) {
						lists[g::source(a)].push_back(g::detail::adjacent_from<edge_t>(a));
						if (doubled) lists[g::target(a)].push_back(g::detail::adjacent_from<edge_t>(a, g::source(a)));
					}
					return lists; }, [&](auto const &result) {
					std::size_t count = 0;
					for (auto const &row : result) count += row.size();
					check(count, [&](vertex u) { return checksum(result[u]); }); });
			}
#if defined(ATL_BENCH_HAS_BGL) || defined(ATL_BENCH_HAS_LEMON) || defined(ATL_BENCH_HAS_ORTOOLS)
			auto external_contender = [&](std::string const &name, auto run) {
				{
					auto result = run();
					check(result->edge_count(), [&](vertex u) { return result->row_checksum(u); });
				}
				measure(prefix + name, run, true);
			};
#endif
#ifdef ATL_BENCH_HAS_BGL
			auto boost_suffix = " [Boost " + external::bgl_version() + "]";
			for (auto [kind, label] : {std::pair{external::bgl_kind::csr, "bgl csr unsorted multi-pass"}, {external::bgl_kind::adjacency, "bgl adjacency_list directedS add_edge"}, {external::bgl_kind::bidirectional, "bgl adjacency_list bidirectionalS add_edge"}}) {
				// Like nested vectors, the optional bidirectional row is limited to
				// smaller families to keep construction feasible on modest machines.
				if (kind == external::bgl_kind::bidirectional && !has_lists) continue;
				external_contender(label + boost_suffix, [&, kind] { return external::build_bgl(n, arcs, doubled, kind); });
			}
#endif
#ifdef ATL_BENCH_HAS_LEMON
			auto lemon_suffix = " [LEMON " + external::lemon_version() + "; C++17]";
			for (auto [kind, label] : {std::pair{external::lemon_kind::static_graph, "lemon StaticDigraph sort + build"}, {external::lemon_kind::smart, "lemon SmartDigraph addNode/addArc"}, {external::lemon_kind::list, "lemon ListDigraph addNode/addArc"}})
				external_contender(label + lemon_suffix, [&, kind] { return external::build_lemon(n, arcs, doubled, kind); });
#endif
#ifdef ATL_BENCH_HAS_ORTOOLS
			auto ortools_suffix = " [OR-Tools " + external::ortools_version() + "]";
			for (auto [kind, label] : {std::pair{external::ortools_kind::static_graph, "ortools StaticGraph AddArc + Build"}, {external::ortools_kind::reverse_static, "ortools ReverseArcStaticGraph AddArc + Build (peak lower bound: malloc)"}, {external::ortools_kind::list, "ortools ListGraph AddArc"}})
				external_contender(label + ortools_suffix, [&, kind] { return external::build_ortools(n, arcs, doubled, kind); });
#endif
		}
	}
}

TEST_CASE("csr build random unweighted", "[graph][benchmark]") {
	csr_bench::race("n=1e6 m=2e6 arc<>", 1'000'000, csr_bench::random_input<csr_bench::external::arc>(1'000'000, 2'000'000), true);
}

TEST_CASE("csr build random weighted", "[graph][benchmark]") {
	csr_bench::race("n=1e6 m=2e6 arc<int64>", 1'000'000, csr_bench::random_input<csr_bench::external::weighted_arc>(1'000'000, 2'000'000), true);
}

TEST_CASE("csr build random large", "[graph][benchmark]") {
	csr_bench::race("n=1e7 m=1e7 arc<>", 10'000'000, csr_bench::random_input<csr_bench::external::arc>(10'000'000, 10'000'000), false);
}

TEST_CASE("csr construction edge cases", "[.][graph][inputs]") {
	// An unsorted list, parallel arcs, self-loops, an empty row and isolated nodes.
	csr_bench::race("edge cases unweighted", 8, std::vector<csr_bench::external::arc>{{3, 1}, {0, 0}, {0, 1}, {3, 1}, {1, 3}, {6, 6}}, true);
	csr_bench::race("edge cases weighted", 8, std::vector<csr_bench::external::weighted_arc>{{3, 1, -7}, {0, 0, 0}, {0, 1, std::int64_t(1) << 40}, {3, 1, 8}, {1, 3, 4}, {6, 6, 11}}, true);
	csr_bench::race("edge cases empty", 1, std::vector<csr_bench::external::arc>{}, true);
}
