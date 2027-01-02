#pragma once
#include <atl/graph/detail/k_shortest_paths.hpp>

namespace atl::experimental {
	/** @brief Plain Yen: spur at every index, sharing the library workspace and deduplication.
	 * Same contracts, result, runtime-only status and worst-case bounds as graph::k_shortest_paths. */
	template<typename Sum = void, typename R>
		requires graph::detail::walk_input<R, Sum>
	[[nodiscard]] auto k_shortest_paths_by_plain_yen(graph::vertex_id n, R const &edges, graph::vertex_id source, graph::vertex_id target, std::size_t k) {
		graph::k_shortest_result<graph::detail::walk_length_t<Sum, R>> out;
		atl::graph::detail::enumerate_paths<false, false, Sum>(n, edges, source, target, k, out);
		return out;
	}

	/** @brief Yen with Lawler's deviation index, using forward Dijkstra spur searches.
	 * Same contracts and bounds as graph::k_shortest_paths. */
	template<typename Sum = void, typename R>
		requires graph::detail::walk_input<R, Sum>
	[[nodiscard]] auto k_shortest_paths_by_lawler(graph::vertex_id n, R const &edges, graph::vertex_id source, graph::vertex_id target, std::size_t k) {
		graph::k_shortest_result<graph::detail::walk_length_t<Sum, R>> out;
		atl::graph::detail::enumerate_paths<true, false, Sum>(n, edges, source, target, k, out);
		return out;
	}

	/** @brief Lawler Yen with full-graph reverse distances as a consistent A* lower bound after bans.
	 * Floating lengths fall back to forward Dijkstra: rounded reverse sums need not be consistent.
	 * Same contracts and bounds as graph::k_shortest_paths, with all heuristic sums also required to fit. */
	template<typename Sum = void, typename R>
		requires graph::detail::walk_input<R, Sum>
	[[nodiscard]] auto k_shortest_paths_by_target_potential(graph::vertex_id n, R const &edges, graph::vertex_id source, graph::vertex_id target, std::size_t k) {
		graph::k_shortest_result<graph::detail::walk_length_t<Sum, R>> out;
		atl::graph::detail::enumerate_paths<true, true, Sum>(n, edges, source, target, k, out);
		return out;
	}
}
