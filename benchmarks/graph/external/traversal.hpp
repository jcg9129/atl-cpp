/** @file
 * @brief C++17 traversal adapter boundary, with no atl or vendor headers.
 */
#pragma once
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace traversal_bench::external {
	using vertex = std::uint32_t;
	using arc = std::pair<vertex, vertex>;
	inline constexpr vertex no_target = (std::numeric_limits<vertex>::max)();
	enum class method { bfs,
						dfs };

	struct result {
		std::size_t reached = 0;
		std::uint64_t id_sum = 0, depth_sum = 0;
		bool target_reached = false;

		void discover(vertex v, vertex depth, vertex target, std::vector<vertex> *order) {
			if (target_reached) return;
			++reached;
			id_sum += v;
			depth_sum += depth;
			if (order) order->push_back(v);
			target_reached = v == target;
		}
	};

	/** @brief Immutable graph; all per-call search storage is allocated inside run(). */
	struct prepared {
		virtual ~prepared() = default;
		// Order recording is enabled only for untimed correctness checks.
		virtual result run(method algorithm, vertex target, std::vector<vertex> *order = nullptr) const = 0;
	};

	// Arcs are grouped by source, retaining atl's original order within each row.
#ifdef ATL_BENCH_HAS_BGL
	std::unique_ptr<prepared> prepare_bgl(std::size_t n, vertex source, std::vector<arc> const &arcs);
	std::string bgl_version();
#endif
#ifdef ATL_BENCH_HAS_LEMON
	std::unique_ptr<prepared> prepare_lemon(std::size_t n, vertex source, std::vector<arc> const &arcs);
	std::string lemon_version();
#endif
}
