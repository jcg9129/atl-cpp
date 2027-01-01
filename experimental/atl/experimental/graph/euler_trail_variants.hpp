#pragma once
#include <atl/graph/concepts.hpp>
#include <atl/graph/euler_trail.hpp>
#include <atl/utils/assert.hpp>
#include <cstddef>
#include <ranges>
#include <utility>
#include <vector>

namespace atl::experimental {
	namespace detail {
		template<bool IsUndirected, graph::edge_list EdgeList>
		constexpr graph::euler_trail_info euler_vectors(graph::vertex_id n, EdgeList const &edges, std::vector<graph::vertex_id> &out) {
			out.clear();
			auto const m = graph::detail::euler_edge_count(n, edges);
			if (m == 0) return {true, graph::none};
			std::vector<std::vector<graph::detail::euler_adjacency>> rows(n);
			graph::vertex_id id = 0;
			auto const last = std::ranges::end(edges);
			for (auto it = std::ranges::begin(edges); it != last; static_cast<void>(++it), ++id) {
				auto const u = graph::source(*it), v = graph::target(*it);
				atl_assert(u < n && v < n);
				rows[u].push_back({v, id});
				if constexpr (IsUndirected) rows[v].push_back({u, id});
			}
			return graph::detail::euler_walk<IsUndirected>(rows, m, out);
		}
	}

	/**
	 * @brief Hierholzer with vector-of-vectors adjacency instead of counting-sort CSR.
	 * Shares the production walk engine to isolate adjacency layout and allocation costs.
	 * Benchmark verdict pending; benchmarks/graph/euler_trail.cpp races both layouts.
	 * Tests designate exhaustive edge-subset search as the independent certifying oracle.
	 * @param n Vertex count. @param edges Edge list. @param out Reused edge-ID output.
	 * @pre Same as atl::graph::euler_trail. @return Same feasibility and start rules.
	 * @complexity O(n+m) amortized time and storage, including per-row vector growth.
	 */
	template<graph::edge_list EdgeList>
	constexpr graph::euler_trail_info euler_trail_by_vector_rows(graph::vertex_id n, EdgeList const &edges, std::vector<graph::vertex_id> &out) {
		return detail::euler_vectors<false>(n, edges, out);
	}

	/** @brief Owning vector-row directed trail; same contract as its caller-output overload. */
	template<graph::edge_list EdgeList>
	[[nodiscard]] constexpr graph::euler_trail_result euler_trail_by_vector_rows(graph::vertex_id n, EdgeList const &edges) {
		std::vector<graph::vertex_id> out;
		auto const info = atl::experimental::euler_trail_by_vector_rows(n, edges, out);
		return {info.is_feasible, info.start, std::move(out)};
	}

	/** @brief Vector-row undirected trail; same contracts as atl::graph::euler_trail_undirected, O(n+m) amortized. */
	template<graph::edge_list EdgeList>
	constexpr graph::euler_trail_info euler_trail_undirected_by_vector_rows(graph::vertex_id n, EdgeList const &edges, std::vector<graph::vertex_id> &out) {
		return detail::euler_vectors<true>(n, edges, out);
	}

	/** @brief Owning vector-row undirected trail; same contract as its caller-output overload. */
	template<graph::edge_list EdgeList>
	[[nodiscard]] constexpr graph::euler_trail_result euler_trail_undirected_by_vector_rows(graph::vertex_id n, EdgeList const &edges) {
		std::vector<graph::vertex_id> out;
		auto const info = atl::experimental::euler_trail_undirected_by_vector_rows(n, edges, out);
		return {info.is_feasible, info.start, std::move(out)};
	}

	/** @brief Directed adjacency vector-row trail; same dense-ID contracts as atl::graph::euler_trail. */
	template<graph::detail::euler_indexed_graph Graph>
	constexpr graph::euler_trail_info euler_trail_by_vector_rows(Graph const &g, std::vector<graph::vertex_id> &out) {
		out.clear();
		auto const edges = graph::detail::euler_collect<false>(g);
		return atl::experimental::euler_trail_by_vector_rows(graph::vertex_id(graph::vertex_count(g)), edges, out);
	}

	/** @brief Owning directed adjacency vector-row trail; same contract as its caller-output overload. */
	template<graph::detail::euler_indexed_graph Graph>
	[[nodiscard]] constexpr graph::euler_trail_result euler_trail_by_vector_rows(Graph const &g) {
		std::vector<graph::vertex_id> out;
		auto const info = atl::experimental::euler_trail_by_vector_rows(g, out);
		return {info.is_feasible, info.start, std::move(out)};
	}

	/** @brief Undirected adjacency vector-row trail; same paired-ID contracts as atl::graph::euler_trail_undirected. */
	template<graph::detail::euler_indexed_graph Graph>
	constexpr graph::euler_trail_info euler_trail_undirected_by_vector_rows(Graph const &g, std::vector<graph::vertex_id> &out) {
		out.clear();
		auto const edges = graph::detail::euler_collect<true>(g);
		return atl::experimental::euler_trail_undirected_by_vector_rows(graph::vertex_id(graph::vertex_count(g)), edges, out);
	}

	/** @brief Owning undirected adjacency vector-row trail; same contract as its caller-output overload. */
	template<graph::detail::euler_indexed_graph Graph>
	[[nodiscard]] constexpr graph::euler_trail_result euler_trail_undirected_by_vector_rows(Graph const &g) {
		std::vector<graph::vertex_id> out;
		auto const info = atl::experimental::euler_trail_undirected_by_vector_rows(g, out);
		return {info.is_feasible, info.start, std::move(out)};
	}
}
