/** @file
 * @brief C++17 topological-order boundary, with no atl or vendor headers.
 */
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace topological_bench::external {
	using vertex = std::uint32_t;
	using arc = std::pair<vertex, vertex>;

	/** @brief A complete order, or a failed DAG test. */
	struct result {
		std::vector<vertex> order; ///< Complete order on success; empty on failure.
		bool is_dag = true;		   ///< Whether the checked input is acyclic.
	};

	/** @brief Immutable CSR; all per-call algorithm storage is allocated in run. */
	struct prepared {
		/** @brief Release the prepared graph. */
		virtual ~prepared() = default;
		/** @brief Return an order; checked requests cycle detection (always enabled in BGL). */
		virtual result run(bool checked) const = 0;
	};

	// Arcs are grouped by source, retaining atl's order within each row.
#ifdef ATL_BENCH_HAS_BGL
	/** @brief Prepare Boost CSR outside measurement. */
	std::unique_ptr<prepared> prepare_bgl(std::size_t n, std::vector<arc> const &arcs);
	/** @brief Boost version for row labels. */
	std::string bgl_version();
#endif
#ifdef ATL_BENCH_HAS_LEMON
	/** @brief Prepare LEMON StaticDigraph outside measurement. */
	std::unique_ptr<prepared> prepare_lemon(std::size_t n, std::vector<arc> const &arcs);
	/** @brief LEMON version for row labels. */
	std::string lemon_version();
#endif
}
