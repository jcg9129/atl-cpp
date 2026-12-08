/** @file
 * @brief C++17 boundary for optional Dijkstra libraries; no external headers.
 */
#pragma once
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace dijkstra_bench::external {
	using vertex = std::uint32_t;
	inline constexpr vertex no_target = (std::numeric_limits<vertex>::max)();

	template<typename Dist>
	struct arc {
		vertex from, to;
		Dist weight;
	};

	/** @brief Own fresh per-search state; distance queries are used only in setup. */
	template<typename Dist>
	struct result {
		virtual ~result() = default;
		virtual Dist distance(vertex v) const = 0;
	};

	enum class heap { binary,
					  radix,
					  four_ary };

	/** @brief Immutable static graph; each run allocates and initializes its search. */
	template<typename Dist>
	struct prepared {
		virtual ~prepared() = default;
		virtual std::unique_ptr<result<Dist>> run(vertex target, heap method = heap::binary) const = 0;
	};

	// Factories require arcs sorted by (from,to), with counts fitting signed int.
#ifdef ATL_BENCH_HAS_LEMON
	template<typename Dist>
	std::unique_ptr<prepared<Dist>> prepare_lemon(std::size_t n, vertex source, std::vector<arc<Dist>> const &arcs);
	std::string lemon_version();
#endif
#ifdef ATL_BENCH_HAS_BGL
	template<typename Dist>
	std::unique_ptr<prepared<Dist>> prepare_bgl(std::size_t n, vertex source, std::vector<arc<Dist>> const &arcs);
	std::string bgl_version();
#endif
#ifdef ATL_BENCH_HAS_ORTOOLS
	template<typename Dist>
	std::unique_ptr<prepared<Dist>> prepare_ortools(std::size_t n, vertex source, std::vector<arc<Dist>> const &arcs);
	std::string ortools_version();
#endif
}
