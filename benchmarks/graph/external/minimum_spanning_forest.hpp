/** @file
 * @brief C++17 minimum spanning forest adapter boundary, independent of atl.
 */
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace mst_bench::external {
	struct edge {
		std::uint32_t from, to;
		std::int64_t weight;
	};

	// Signed two-limb sum: exact for all benchmark sizes, without compiler extensions.
	struct total {
		std::uint64_t low = 0;
		std::int64_t high = 0;
		total() = default;

		explicit total(std::int64_t w) { *this += w; }

		total &operator+=(std::int64_t w) {
			auto old = low;
			low += static_cast<std::uint64_t>(w);
			high += static_cast<std::int64_t>(low < old) - static_cast<std::int64_t>(w < 0);
			return *this;
		}

		total &operator+=(total w) {
			auto old = low;
			low += w.low;
			high += w.high + static_cast<std::int64_t>(low < old);
			return *this;
		}

		friend bool operator==(total a, total b) { return a.low == b.low && a.high == b.high; }
	};

	struct prepared {
		virtual ~prepared() = default;
		virtual total run() const = 0;
	};
#ifdef ATL_BENCH_HAS_BGL
	std::unique_ptr<prepared> prepare_bgl(std::size_t n, std::vector<edge> const &edges, bool prim);
	std::string bgl_version();
#endif
#ifdef ATL_BENCH_HAS_LEMON
	std::unique_ptr<prepared> prepare_lemon(std::size_t n, std::vector<edge> const &edges, bool prim);
	std::string lemon_version();
#endif
#ifdef ATL_BENCH_HAS_ORTOOLS
	std::unique_ptr<prepared> prepare_ortools(std::size_t n, std::vector<edge> const &edges, bool prim);
	std::string ortools_version();
#endif
}
