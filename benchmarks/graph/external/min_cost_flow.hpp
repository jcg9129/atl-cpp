/** @file
 * @brief C++17 flow adapter boundary; contains no atl or vendor headers.
 */
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

/** @brief Native flow solvers isolated from the benchmark's C++23 headers. */
namespace min_cost_flow_bench::external {
	/** @brief Input arc, retained in original insertion order. */
	struct arc {
		/** @brief Dense source index. */
		std::uint32_t from;
		/** @brief Dense destination index. */
		std::uint32_t to;
		/** @brief Signed 64-bit upper capacity. */
		std::int64_t capacity;
		/** @brief Signed 64-bit unit cost. */
		std::int64_t cost;
	};

	/** @brief Objective and flow value returned by a complete solve. */
	struct result {
		/** @brief Net source outflow. */
		std::int64_t value;
		/** @brief Sum of flow times input cost. */
		std::int64_t cost;
	};

	/** @brief Native graph prepared outside timing; each run resets solver state. */
	struct prepared {
		/** @brief Release native graph storage. */
		virtual ~prepared() = default;
		/** @brief Solve from scratch using the prepared input. */
		virtual result run() = 0;
	};
#ifdef ATL_BENCH_HAS_BGL
	/** @brief Prepare the named native solver outside timing, preserving input arcs.
	 * Method: 0 selects SSP with nonnegative input costs; 1 selects push-relabel plus cycle canceling.
	 */
	std::unique_ptr<prepared> prepare_bgl(std::size_t n, std::vector<arc> const &arcs, std::uint32_t source, std::uint32_t sink, std::int64_t value, int method);
	/** @brief Version of the external library used by this adapter. */
	std::string bgl_version();
#endif
#ifdef ATL_BENCH_HAS_LEMON
	/** @brief Prepare the named native solver outside timing, preserving input arcs.
	 * Method: 0 selects NetworkSimplex; 1 CostScaling; 2 CapacityScaling.
	 */
	std::unique_ptr<prepared> prepare_lemon(std::size_t n, std::vector<arc> const &arcs, std::uint32_t source, std::uint32_t sink, std::int64_t value, int method);
	/** @brief Version of the external library used by this adapter. */
	std::string lemon_version();
#endif
#ifdef ATL_BENCH_HAS_ORTOOLS
	/** @brief Prepare the named native solver outside timing, preserving input arcs. */
	std::unique_ptr<prepared> prepare_ortools(std::size_t n, std::vector<arc> const &arcs, std::uint32_t source, std::uint32_t sink, std::int64_t value);
	/** @brief Version of the external library used by this adapter. */
	std::string ortools_version();
#endif
}
