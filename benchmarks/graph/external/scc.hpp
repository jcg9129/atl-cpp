/** @file
 * @brief C++17 SCC adapter boundary; contains no atl or vendor headers.
 */
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

/** @namespace scc_bench
 * @brief SCC benchmark support.
 */
/** @brief Native-library SCC adapters behind the C++17 boundary. */
namespace scc_bench::external {
	/** @brief Dense 32-bit vertex index shared across the adapter boundary. */
	using vertex = std::uint32_t;
	/** @brief Source and destination of one unweighted directed arc. */
	using arc = std::pair<vertex, vertex>;

	/** @brief Dense component labels; external labels may have either order. */
	struct result {
		/** @brief One label per vertex, in [0, count). */
		std::vector<vertex> component;
		/** @brief Number of nonempty components. */
		std::size_t count = 0;
	};

	/** @brief Immutable graph; each run allocates and returns a complete partition. */
	struct prepared {
		/** @brief Release the native immutable graph. */
		virtual ~prepared() = default;
		/** @brief Allocate fresh work storage and return the complete SCC partition. */
		virtual result run() const = 0;
	};

	// Arcs are grouped by source, preserving destination order within each row.
#ifdef ATL_BENCH_HAS_BGL
	/** @brief Build the native graph outside timing. */
	std::unique_ptr<prepared> prepare_bgl(std::size_t n, std::vector<arc> const &arcs);
	/** @brief Version of the external library used by this adapter. */
	std::string bgl_version();
#endif
#ifdef ATL_BENCH_HAS_LEMON
	/** @brief Build the native graph outside timing. */
	std::unique_ptr<prepared> prepare_lemon(std::size_t n, std::vector<arc> const &arcs);
	/** @brief Version of the external library used by this adapter. */
	std::string lemon_version();
#endif
#ifdef ATL_BENCH_HAS_ORTOOLS
	/** @brief Build the native graph outside timing. */
	std::unique_ptr<prepared> prepare_ortools(std::size_t n, std::vector<arc> const &arcs);
	/** @brief Version of the external library used by this adapter. */
	std::string ortools_version();
#endif
}
