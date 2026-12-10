/** @file
 * @brief C++17 block adapter boundary; contains no atl or vendor headers.
 */
#pragma once
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace bcc_bench::external {
	using vertex = std::uint32_t;
	using arc = std::pair<vertex, vertex>;
	inline constexpr vertex absent = (std::numeric_limits<vertex>::max)();

	/** @brief Select the vendor block API or its articulation-only API. */
	enum class method { blocks,
						cuts };

	/** @brief Native edge labels and a 0/1 articulation mask, owning per-call storage. */
	struct result {
		std::vector<vertex> blocks;
		std::vector<std::uint8_t> cuts;
	};

	/** @brief Immutable prepared graph; construction is excluded from search timing. */
	struct prepared {
		/** @brief Original input edge to native edge id; loops map to absent. */
		std::vector<vertex> edge_ids;
		virtual ~prepared() = default;
		/** @brief Allocate search storage and run one vendor API. */
		virtual result run(method algorithm) const = 0;
	};

#ifdef ATL_BENCH_HAS_BGL
	std::unique_ptr<prepared> prepare_bgl(std::size_t n, std::vector<arc> const &arcs);
	std::string bgl_version();
#endif
#ifdef ATL_BENCH_HAS_LEMON
	std::unique_ptr<prepared> prepare_lemon(std::size_t n, std::vector<arc> const &arcs);
	std::string lemon_version();
#endif
}
