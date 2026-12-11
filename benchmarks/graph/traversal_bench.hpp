/** @file
 * @brief Full and fixed-target early traversal: raw-array loops, library lazy BFS/DFS views,
 * eager BFS loops and DFS events, BFS by allocated seeds, byte versus
 * bit markers, and implicit versus materialized grids. Timed loops consume the
 * traversal; graph construction is excluded. Same-order eager loops and untimed
 * allocation probes accompany view rows. Shapes include random digraphs,
 * a million-vertex path, a 2000x2000 grid, and a million tiny-component runs.
 * Intel Xeon Platinum 8358, GCC 15.2.0, RelWithDebInfo, -O2 -g -DNDEBUG
 * -std=c++23, also -march=native, 2026-10-15: n=1e6,m=4e6 BFS library view
 * 61.0/60.3 ms, eager 54.4/50.8 ms, raw arrays 61.0/60.5 ms.
 * Full tables: docs/graph.md.
 */
#pragma once
#include <atl/ds/static_vector.hpp>
#include <atl/graph/csr.hpp>
#include <atl/graph/traversal.hpp>
#include <atl/types/alias.hpp>
#include <algorithm>
#include <catch2/catch.hpp>
#include <concepts>
#include <cstddef>
#include <functional>
#include <iterator>
#include <limits>
#include <random>
#include <ranges>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
#include "../memory.hpp"
#include "external/traversal.hpp"

namespace {
	template<typename Run>
		requires std::is_invocable_r_v<atl::uint64, Run &>
	inline void measure(std::string const &name, atl::uint64 expected, Run run) {
		atl_bench::measure(name, [&] {
			auto result = std::invoke(run);
			if (result != expected) throw std::logic_error("traversal checksum: " + name);
			return result;
		});
	}
}

namespace g = atl::graph;
using atl::uint32;
using atl::uint64;
using atl::uint8;

namespace {
	/** @brief One byte per vertex; the library dense marker stores one bit. */
	class visit_marker_by_bytes {
		std::vector<uint8> seen_;

	public:
		explicit visit_marker_by_bytes(std::size_t n) : seen_(n, 0) {}

		bool try_visit(g::vertex_id v) {
			if (seen_[v]) return false;
			seen_[v] = 1;
			return true;
		}
	};

#if defined(ATL_BENCH_HAS_BGL) || defined(ATL_BENCH_HAS_LEMON)
	namespace external = traversal_bench::external;
	using external_contenders = std::vector<std::pair<std::string, std::unique_ptr<external::prepared>>>;

	/** @brief Copy stored rows without changing their adjacency order; construction is untimed. */
	inline external_contenders prepare_external(g::csr<g::vertex_id> const &h) {
		REQUIRE(h.vertex_count() <= std::size_t((std::numeric_limits<int>::max)()));
		std::vector<external::arc> arcs;
		arcs.reserve(h.edge_count());
		for (g::vertex_id u = 0; u < h.vertex_count(); ++u)
			for (auto v : h.out_edges(u)) arcs.emplace_back(u, v);
		REQUIRE(arcs.size() <= std::size_t((std::numeric_limits<int>::max)()));
		external_contenders contenders;
#ifdef ATL_BENCH_HAS_BGL
		contenders.emplace_back("bgl [Boost " + external::bgl_version() + "]", external::prepare_bgl(h.vertex_count(), 0, arcs));
#endif
#ifdef ATL_BENCH_HAS_LEMON
		contenders.emplace_back("lemon [LEMON " + external::lemon_version() + "; C++17]", external::prepare_lemon(h.vertex_count(), 0, arcs));
#endif
		return contenders;
	}

	inline void check_external(external::prepared const &prepared, external::method algorithm, g::vertex_id stop,
							   external::result const &expected, std::vector<external::vertex> const &expected_order) {
		std::vector<external::vertex> order;
		auto checked = prepared.run(algorithm, stop, &order);
		REQUIRE(checked.reached == expected.reached);
		REQUIRE(checked.id_sum == expected.id_sum);
		if (algorithm == external::method::bfs) REQUIRE(checked.depth_sum == expected.depth_sum);
		REQUIRE(checked.target_reached == expected.target_reached);
		// Both adapters retain the CSR row order, including loops and parallel arcs.
		REQUIRE(order == expected_order);
	}

	inline void external_rows(std::string const &name, g::csr<g::vertex_id> const &h, external_contenders const &contenders,
							  g::vertex_id stop, std::string const &suffix, external::method algorithm) {
		{
			external::result expected;
			std::vector<external::vertex> expected_order;
			auto consume = [&](auto view) {
				for (auto node : view) {
					expected.discover(node.vertex, node.depth, stop, &expected_order);
					if (node.vertex == stop) break;
				}
			};
			if (algorithm == external::method::bfs)
				consume(g::bfs(h, 0));
			else
				consume(g::dfs(h, 0));
			if (stop != g::none) REQUIRE(expected.target_reached);
			for (auto const &[library, prepared] : contenders) {
				std::string api;
				if (library.starts_with("lemon "))
					api = stop == g::none ? "run(s) " : algorithm == external::method::bfs ? "step API processNextNode "
																						   : "step API processNextArc ";
				else if (stop != g::none)
					api = "visitor throw ";
				auto const row = "matrix " + name + " | " + (algorithm == external::method::bfs ? "bfs " : "dfs ") + api + library + suffix;
				INFO(row);
				check_external(*prepared, algorithm, stop, expected, expected_order);
				atl_bench::measure(row, [&] { return prepared->run(algorithm, stop); }, true);
			}
		}
	}
#endif

	/** @brief Repeated short searches on the largest input, stopping without an extra increment. */
	template<typename Make, typename MakeExternal>
	inline void many_search_rows(std::size_t n, std::string const &name, Make make, MakeExternal make_external) {
		auto consume = [](auto &view) {
			uint64 acc = 0;
			unsigned count = 0;
			for (auto node : view) {
				acc += node.vertex;
				if (++count == 64) break;
			}
			return acc;
		};
		auto fresh = [&] {
			uint64 acc = 0;
			for (g::vertex_id source = 0; source < 1000; ++source) {
				auto view = make(source);
				acc += consume(view);
			}
			return acc;
		};
		auto const expected = fresh();
		measure(name + " | many small searches fresh", expected, fresh);
		auto view = make(0);
		auto restart = [&] {
			uint64 acc = 0;
			for (g::vertex_id source = 0; source < 1000; ++source) {
				view.restart(source);
				acc += consume(view);
			}
			return acc;
		};
		REQUIRE(restart() == expected);
		measure(name + " | many small searches restart", expected, restart);
		g::epoch_marker marks(n);
		auto external = make_external(marks);
		auto epoch_restart = [&] {
			uint64 acc = 0;
			for (g::vertex_id source = 0; source < 1000; ++source) {
				marks.next_run();
				external.restart(source);
				acc += consume(external);
			}
			return acc;
		};
		REQUIRE(epoch_restart() == expected);
		measure(name + " | many small searches epoch_marker+restart", expected, epoch_restart);
	}

	/** @brief A connected-ish random sparse digraph: a random tree plus random arcs up to @p m. */
	inline g::csr<g::vertex_id> random_digraph(std::size_t n, std::size_t m) {
		std::mt19937 rng(7);
		std::vector<g::arc<>> arcs;
		arcs.reserve(m);
		for (std::size_t i = 1; i < n; ++i) arcs.push_back({uint32(rng() % i), uint32(i)});
		while (arcs.size() < m) arcs.push_back({uint32(rng() % n), uint32(rng() % n)});
		return g::csr<g::vertex_id>(n, arcs);
	}

}

namespace {
	struct main_input {
		static constexpr std::size_t n = 1'000'000, m = 4'000'000;
		g::csr<g::vertex_id> compressed{0, std::vector<g::arc<>>{}};
		std::vector<std::vector<uint32>> adj;
		std::vector<uint32> off, heads;

		main_input() {
			std::mt19937 rng(1);
			std::vector<g::arc<>> arcs;
			arcs.reserve(m);
			for (std::size_t i = 1; i < n; ++i) arcs.push_back({uint32(rng() % i), uint32(i)}); // connected
			while (arcs.size() < m) arcs.push_back({uint32(rng() % n), uint32(rng() % n)});
			compressed = g::csr<g::vertex_id>(n, arcs);
			adj.resize(n);
			for (auto const &a : arcs) adj[a.from].push_back(a.to);

			// raw CSR arrays for the hand-rolled baselines
			off.resize(n + 1);
			heads.resize(m);
			for (auto const &a : arcs) ++off[a.from + 1];
			for (std::size_t i = 0; i < n; ++i) off[i + 1] += off[i];
			{
				auto cursor = off;
				for (auto const &a : arcs) heads[cursor[a.from]++] = a.to;
			}
		}
	};

	inline auto implicit_grid() {
		constexpr int W = 2000, H = 2000;
		auto const moves = [](g::vertex_id u) {
			atl::static_vector<g::vertex_id, 4> out;
			int const x = int(u) % W, y = int(u) / W;
			if (x > 0) out.push_back(u - 1);
			if (x + 1 < W) out.push_back(u + 1);
			if (y > 0) out.push_back(u - W);
			if (y + 1 < H) out.push_back(u + W);
			return out;
		};
		return g::implicit_graph(std::size_t(W) * H, moves);
	}

	inline auto materialized_grid() {
		auto grid = implicit_grid();
		std::vector<g::arc<>> arcs;
		arcs.reserve(4 * g::vertex_count(grid));
		for (g::vertex_id u = 0; u < g::vertex_count(grid); ++u)
			for (auto v : g::out_edges(grid, u)) arcs.push_back({u, v});
		return g::csr<g::vertex_id>(g::vertex_count(grid), arcs);
	}

	inline auto tiny_components() {
		std::size_t const n = 1'000'000;
		std::mt19937 rng(3);
		std::vector<g::arc<>> arcs;
		for (uint32 start = 0; start < n;) {
			uint32 const size = std::min<uint32>(uint32(1 + rng() % 4), uint32(n - start));
			for (uint32 v = start + 1; v < start + size; ++v) {
				arcs.push_back({v - 1, v});
				arcs.push_back({v, v - 1});
			}
			start += size;
		}

		return g::csr<g::vertex_id>(n, arcs);
	}
}
