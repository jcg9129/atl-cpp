/** @file
 * @brief C++17 bridge adapter boundary, without atl or vendor headers.
 */
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace tecc_bench::external {
	using vertex = std::uint32_t;
	using edge = std::pair<vertex, vertex>;

	/** @brief Native output: either vertex classes or flags in input-edge order. */
	struct result {
		/** @brief Dense native vertex labels, empty for cut-edge methods. */
		std::vector<vertex> component;
		/** @brief Native cut flags in input order, empty for class methods. */
		std::vector<std::uint8_t> bridge;
		/** @brief Number of classes or bridges, matching the populated output. */
		std::size_t count = 0;
	};

	/** @brief Immutable prepared graph; search allocations belong to run(). */
	struct prepared {
		/** @brief Release prepared vendor storage. */
		virtual ~prepared() = default;
		/** @brief Run one complete native search with fresh per-call storage. */
		virtual result run() const = 0;
	};

#ifdef ATL_BENCH_HAS_BGL
	/** @brief Prepare singleton-block bridge derivation, preserving multiplicity. */
	std::unique_ptr<prepared> prepare_bgl(std::size_t n, std::vector<edge> const &edges);
	/** @brief Boost version used for the row label. */
	std::string bgl_version();
#endif
#ifdef ATL_BENCH_HAS_LEMON
	/** @brief Prepare native LEMON classes or cut edges, preserving edge order. */
	std::unique_ptr<prepared> prepare_lemon(std::size_t n, std::vector<edge> const &edges, bool cut_edges);
	/** @brief LEMON version used for the row label. */
	std::string lemon_version();
#endif
}
