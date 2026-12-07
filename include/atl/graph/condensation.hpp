#pragma once
#include <atl/graph/concepts.hpp>
#include <atl/graph/csr.hpp>
#include <atl/graph/partition.hpp>
#include <atl/graph/traversal.hpp>
#include <atl/types/alias.hpp>
#include <atl/utils/assert.hpp>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

namespace atl::graph {
	/** @brief Retain one inter-component arc per original arc. */
	struct keep_parallel_arcs_t {
		explicit keep_parallel_arcs_t() = default;
	};

	/** @brief Select the multiplicity-preserving condensation overload. */
	inline constexpr keep_parallel_arcs_t keep_parallel_arcs{};

	namespace detail {
		template<bool KeepsParallelArcs, scannable_graph Graph>
		constexpr csr<vertex_id> condensation_run(Graph const &g, vertex_partition const &partition) {
			atl_assert(graph::vertex_count(g) < none);
			atl_assert(partition.component.size() == graph::vertex_count(g));
			atl_assert(partition.count() <= none && partition.count() < (std::numeric_limits<std::size_t>::max)());
			for ([[maybe_unused]] auto c : partition.component) atl_assert(c < partition.count());
			auto const groups = partition.grouped();
			std::vector<uint32> offsets(partition.count() + 1);
			std::vector<vertex_id> edges;
			std::vector<vertex_id> seen;
			if constexpr (!KeepsParallelArcs) seen.assign(partition.count(), none);
			for (vertex_id c = 0; c < partition.count(); ++c) {
				for (auto const u : groups[c])
					for (edge_scan<Graph, true> scan(g, u); !scan.exhausted(); scan.advance()) {
						auto const v = graph::target(scan.current());
						atl_assert(v < partition.component.size());
						auto const target_component = partition.component[v];
						if (target_component == c) continue;
						if constexpr (!KeepsParallelArcs) {
							if (seen[target_component] == c) continue;
							seen[target_component] = c;
						}
						atl_assert(edges.size() < none);
						edges.push_back(target_component);
					}
				offsets[c + 1] = uint32(edges.size());
			}
			return csr<vertex_id>::adopt(std::move(offsets), std::move(edges));
		}
	}

	/**
	 * @brief Contract a partition, dropping internal arcs and duplicate component pairs.
	 * Rows scan member vertices in ascending order and each original row in its
	 * own order; only the first occurrence of a component pair is retained.
	 * @pre Same graph preconditions as scc; partition has one valid component id
	 * per vertex, `count() + 1` fits `size_t`, stored output arcs fit `uint32` (asserted).
	 * @return Unweighted CSR over all partition ids, including unused ids.
	 * It is a DAG when the partition comes from scc; arbitrary partitions may cycle.
	 * @complexity O(n + m + count()) time and storage, plus graph access costs.
	 */
	template<detail::scannable_graph Graph>
	[[nodiscard]] constexpr csr<vertex_id> condensation(Graph const &g, vertex_partition const &partition) {
		return detail::condensation_run<false>(g, partition);
	}

	/**
	 * @brief Contract a partition, retaining parallel inter-component arcs in scan order.
	 * @pre As for the deduplicating overload. Internal arcs are always dropped.
	 * @complexity O(n + m + count()) time and storage, plus graph access costs.
	 */
	template<detail::scannable_graph Graph>
	[[nodiscard]] constexpr csr<vertex_id> condensation(Graph const &g, vertex_partition const &partition, keep_parallel_arcs_t) {
		return detail::condensation_run<true>(g, partition);
	}
}
