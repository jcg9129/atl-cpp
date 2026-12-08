/** @file
 * @brief C++17 construction adapter boundary, with no atl or vendor headers.
 */
#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace csr_bench::external {
	using vertex = std::uint32_t;
	using arc = std::pair<vertex, vertex>;

	struct weighted_arc {
		vertex from, to;
		std::int64_t weight;
	};

	inline arc endpoints(arc const &a) { return a; }

	inline arc endpoints(weighted_arc const &a) { return {a.from, a.to}; }

	inline std::int64_t weight(arc const &) { return 0; }

	inline std::int64_t weight(weighted_arc const &a) { return a.weight; }

	/** @brief Order-independent checksum retains multiplicity and optional weights. */
	inline std::uint64_t fingerprint(vertex target, std::int64_t weight = 0) {
		auto x = std::uint64_t(target) + std::uint64_t(weight) * 0x9e3779b97f4a7c15ULL;
		x += 0x9e3779b97f4a7c15ULL;
		x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
		x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
		return x ^ (x >> 31);
	}

	struct result {
		virtual ~result() = default;
		virtual std::size_t edge_count() const = 0;
		virtual std::uint64_t row_checksum(vertex u) const = 0;
	};

	enum class bgl_kind { csr,
						  adjacency,
						  bidirectional };
	enum class lemon_kind { static_graph,
							smart,
							list };
	enum class ortools_kind { static_graph,
							  reverse_static,
							  list };

#ifdef ATL_BENCH_HAS_BGL
	template<typename Arc>
	std::unique_ptr<result> build_bgl(std::size_t n, std::vector<Arc> const &arcs, bool doubled, bgl_kind kind);
	std::string bgl_version();
#endif
#ifdef ATL_BENCH_HAS_LEMON
	template<typename Arc>
	std::unique_ptr<result> build_lemon(std::size_t n, std::vector<Arc> const &arcs, bool doubled, lemon_kind kind);
	std::string lemon_version();
#endif
#ifdef ATL_BENCH_HAS_ORTOOLS
	template<typename Arc>
	std::unique_ptr<result> build_ortools(std::size_t n, std::vector<Arc> const &arcs, bool doubled, ortools_kind kind);
	std::string ortools_version();
#endif
}
