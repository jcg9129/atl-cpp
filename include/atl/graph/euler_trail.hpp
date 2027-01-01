#pragma once
#include <atl/graph/concepts.hpp>
#include <atl/graph/csr.hpp>
#include <atl/types/alias.hpp>
#include <atl/utils/assert.hpp>
#include <algorithm>
#include <cstddef>
#include <ranges>
#include <type_traits>
#include <utility>
#include <vector>

namespace atl::graph {
	/** @brief Feasibility and starting vertex of an edge-by-edge Euler walk. */
	struct euler_trail_info {
		bool is_feasible{};		///< Whether every edge can be used exactly once.
		vertex_id start = none; ///< First vertex; none on failure or when there are no edges.
	};

	/** @brief Owning Euler walk, with edge-list indices in walking order. */
	struct euler_trail_result {
		bool is_feasible{};				   ///< Whether every edge can be used exactly once.
		vertex_id start = none;			   ///< First vertex; none on failure or when there are no edges.
		std::vector<vertex_id> edge_ids{}; ///< Empty on failure and for an edgeless graph.
	};

	namespace detail {
		template<typename Edge>
		concept euler_indexed_edge = adjacency_edge<Edge> && requires(Edge const &e) {
			requires vertex_integral<std::remove_cvref_t<decltype(e.id)>>;
		};

		template<typename Graph>
		concept euler_indexed_graph = adjacency_graph<Graph>
								   && euler_indexed_edge<edge_t<Graph>>
								   && euler_indexed_edge<std::remove_cvref_t<std::ranges::range_reference_t<out_edges_t<Graph>>>>;

		template<typename Graph>
		concept euler_walk_graph = euler_indexed_graph<Graph>
								&& std::ranges::random_access_range<out_edges_t<Graph>>
								&& std::ranges::sized_range<out_edges_t<Graph>>;

		struct euler_adjacency {
			vertex_id to{};
			vertex_id id{};
		};

		struct euler_frame {
			vertex_id vertex{};
			vertex_id incoming = none;
		};

		constexpr void euler_check_size(std::size_t n, std::size_t m) {
			atl_assert(n < (uint64(1) << 31) && m < (uint64(1) << 31));
		}

		template<edge_list EdgeList>
		[[nodiscard]] constexpr std::size_t euler_edge_count(std::size_t n, EdgeList const &edges) {
			detail::euler_check_size(n, 0);
			// Check the caller's count before narrowing on 32-bit hosts.
			if constexpr (std::ranges::sized_range<EdgeList const>) {
				auto const count = std::ranges::size(edges);
				atl_assert(count <= 0x7fff'ffffU);
				return std::size_t(count);
			} else {
				// Count in std::size_t: the iterator's difference_type may be narrower.
				std::size_t count = 0;
				auto const last = std::ranges::end(edges);
				for (auto it = std::ranges::begin(edges); it != last; ++it) {
					atl_assert(count < 0x7fff'ffffU);
					++count;
				}
				return count;
			}
		}

		/** @brief Count and scatter identities directly, avoiding an intermediate indexed edge list. */
		template<bool IsUndirected, edge_list EdgeList>
		[[nodiscard]] constexpr csr<euler_adjacency> euler_rows(std::size_t n, EdgeList const &edges, std::size_t m) {
			std::vector<uint32> offsets(n + 1);
			auto const last = std::ranges::end(edges);
			for (auto it = std::ranges::begin(edges); it != last; ++it) {
				auto const u = graph::source(*it), v = graph::target(*it);
				atl_assert(u < n && v < n);
				++offsets[u + 1];
				if constexpr (IsUndirected) ++offsets[v + 1];
			}
			for (std::size_t v = 1; v <= n; ++v) offsets[v] += offsets[v - 1];
			std::vector<euler_adjacency> rows(m * (IsUndirected ? 2U : 1U));
			vertex_id id = 0;
			for (auto it = std::ranges::begin(edges); it != last; static_cast<void>(++it), ++id) {
				auto const u = graph::source(*it), v = graph::target(*it);
				rows[offsets[u]++] = {v, id};
				if constexpr (IsUndirected) rows[offsets[v]++] = {u, id};
			}
			std::ranges::copy_backward(offsets.begin(), offsets.end() - 1, offsets.end());
			offsets[0] = 0;
			return csr<euler_adjacency>::adopt(std::move(offsets), std::move(rows));
		}

		template<bool IsUndirected, euler_walk_graph Graph>
		constexpr euler_trail_info euler_walk(Graph const &rows, std::size_t m, std::vector<vertex_id> &out) {
			out.clear();
			if (m == 0) return {true, none};
			auto const n = graph::vertex_count(rows);
			vertex_id start = none;
			{
				std::vector<uint32> incoming;
				if constexpr (!IsUndirected) {
					incoming.resize(n);
					for (vertex_id u = 0; u < n; ++u) {
						auto &&row = graph::out_edges(rows, u);
						auto const last = std::ranges::end(row);
						for (auto it = std::ranges::begin(row); it != last; ++it) ++incoming[graph::target(*it)];
					}
				}
				unsigned starts = 0;
				[[maybe_unused]] unsigned ends = 0;
				for (vertex_id u = 0; u < n; ++u) {
					auto const degree = std::ranges::size(graph::out_edges(rows, u));
					if (degree != 0 && start == none) start = u;
					if constexpr (IsUndirected) {
						if (degree % 2 != 0) {
							if (++starts == 1) start = u;
							if (starts > 2) return {};
						}
					} else {
						if (degree == incoming[u]) continue;
						if (degree == std::size_t(incoming[u]) + 1) {
							start = u;
							if (++starts > 1) return {};
						} else if (std::size_t(incoming[u]) == degree + 1) {
							if (++ends > 1) return {};
						} else
							return {};
					}
				}
				if constexpr (IsUndirected) {
					if (starts != 0 && starts != 2) return {};
				} else if (starts != ends)
					return {};
			}
			std::vector<uint32> cursor(n);
			std::vector<unsigned char> used;
			if constexpr (IsUndirected) used.resize(m);
			std::vector<euler_frame> stack;
			stack.reserve(m + 1);
			out.reserve(m);
			stack.push_back({start, none});
			while (!stack.empty()) {
				auto const u = stack.back().vertex;
				auto &&row = graph::out_edges(rows, u);
				using Difference = std::ranges::range_difference_t<decltype(row)>;
				auto &pos = cursor[u];
				if constexpr (IsUndirected)
					while (pos < std::ranges::size(row) && used[std::ranges::begin(row)[Difference(pos)].id]) ++pos;
				if (pos == std::ranges::size(row)) {
					auto const id = stack.back().incoming;
					stack.pop_back();
					if (id != none) out.push_back(id);
				} else {
					auto const edge = std::ranges::begin(row)[Difference(pos++)];
					if constexpr (IsUndirected) used[edge.id] = 1;
					stack.push_back({graph::target(edge), edge.id});
				}
			}
			// With the degree conditions established, a short walk means a separate edge component.
			if (out.size() != m) {
				out.clear();
				return {};
			}
			std::ranges::reverse(out);
			return {true, start};
		}

		template<bool IsUndirected, edge_list EdgeList>
		constexpr euler_trail_info euler_list(std::size_t n, EdgeList const &edges, std::vector<vertex_id> &out) {
			out.clear();
			auto const m = detail::euler_edge_count(n, edges);
			if (m == 0) return {true, none};
			auto const rows = detail::euler_rows<IsUndirected>(n, edges, m);
			return detail::euler_walk<IsUndirected>(rows, m, out);
		}

		template<bool IsUndirected, euler_indexed_graph Graph>
		[[nodiscard]] constexpr std::vector<arc<>> euler_collect(Graph const &g) {
			auto const n = graph::vertex_count(g);
			detail::euler_check_size(n, 0);
			std::size_t arcs = 0;
			for (vertex_id u = 0; u < n; ++u) {
				auto &&row = graph::out_edges(g, u);
				auto const last = std::ranges::end(row);
				for (auto it = std::ranges::begin(row); it != last; ++it) {
					atl_assert(arcs < (uint64(1) << (IsUndirected ? 32 : 31)) - 1);
					++arcs;
				}
			}
			if constexpr (IsUndirected) atl_assert(arcs % 2 == 0);
			auto const m = arcs / (IsUndirected ? 2U : 1U);
			detail::euler_check_size(n, m);
			std::vector<arc<>> edges(m);
			std::vector<unsigned char> occurrences(m);
			for (vertex_id u = 0; u < n; ++u) {
				auto &&row = graph::out_edges(g, u);
				auto const last = std::ranges::end(row);
				for (auto it = std::ranges::begin(row); it != last; ++it) {
					auto const &e = *it;
					auto const v = graph::target(e);
					atl_assert(v < n && detail::fits_vertex_id(e.id));
					auto const id = vertex_id(e.id);
					atl_assert(id < m);
					if constexpr (IsUndirected) {
						atl_assert(occurrences[id] < 2);
						if (occurrences[id] != 0) atl_assert(edges[id].from == v && edges[id].to == u);
					} else
						atl_assert(occurrences[id] == 0);
					if (occurrences[id]++ == 0) edges[id] = {u, v};
				}
			}
			atl_assert(std::ranges::all_of(occurrences, [](unsigned char count) { return count == (IsUndirected ? 2 : 1); }));
			return edges;
		}
	}

	/**
	 * @brief Directed Euler trail, reusing the output capacity; weights are ignored.
	 * @param n Vertex count. @param edges Multipass edge list. @param out Edge indices in walking order.
	 * @pre n and m are below 2^31; endpoints are in [0,n) (asserted). Output must not alias input.
	 * @return Feasibility and start: the excess-outdegree vertex, or the smallest nonisolated vertex for a circuit.
	 * Failure clears out and returns {false, none}; zero edges returns {true, none} with empty out.
	 * Allocation/accessor exceptions propagate; output is valid but unspecified until a successful call.
	 * @complexity O(n + m) time and heap storage; iterative, including on deep trails.
	 */
	template<edge_list EdgeList>
	constexpr euler_trail_info euler_trail(vertex_id n, EdgeList const &edges, std::vector<vertex_id> &out) {
		return detail::euler_list<false>(n, edges, out);
	}

	/** @brief Owning directed trail; same contracts and complexity as the caller-output overload. */
	template<edge_list EdgeList>
	[[nodiscard]] constexpr euler_trail_result euler_trail(vertex_id n, EdgeList const &edges) {
		std::vector<vertex_id> out;
		auto const info = atl::graph::euler_trail(n, edges, out);
		return {info.is_feasible, info.start, std::move(out)};
	}

	/**
	 * @brief Undirected Euler trail; each input edge is used once in either direction.
	 * Same parameters, preconditions, exception guarantee and complexity as the directed overload.
	 * @return Start is the smaller odd vertex, or the smallest nonisolated vertex for a circuit.
	 * Failure clears out and returns {false, none}; zero edges returns {true, none} with empty out.
	 */
	template<edge_list EdgeList>
	constexpr euler_trail_info euler_trail_undirected(vertex_id n, EdgeList const &edges, std::vector<vertex_id> &out) {
		return detail::euler_list<true>(n, edges, out);
	}

	/** @brief Owning undirected trail; same contracts and complexity as the caller-output overload. */
	template<edge_list EdgeList>
	[[nodiscard]] constexpr euler_trail_result euler_trail_undirected(vertex_id n, EdgeList const &edges) {
		std::vector<vertex_id> out;
		auto const info = atl::graph::euler_trail_undirected(n, edges, out);
		return {info.is_feasible, info.start, std::move(out)};
	}

	/**
	 * @brief Directed adjacency input with dense integral .id members; returns those IDs.
	 * @param g Adjacency graph. @param out Edge IDs in walking order, retaining capacity.
	 * @pre Each ID in [0,m) occurs exactly once; all targets are valid; n,m < 2^31 (asserted).
	 * Repeated row access preserves adjacency. Output must not alias input.
	 * @return Same start, failure and exception semantics as the edge-list overload.
	 * @complexity O(n + m) time and heap storage, plus graph access costs.
	 */
	template<detail::euler_indexed_graph Graph>
	constexpr euler_trail_info euler_trail(Graph const &g, std::vector<vertex_id> &out) {
		out.clear();
		auto const edges = detail::euler_collect<false>(g);
		atl_assert(graph::vertex_count(g) < (std::size_t(1) << 31));
		return atl::graph::euler_trail(vertex_id(graph::vertex_count(g)), edges, out);
	}

	/** @brief Owning directed adjacency trail; same contracts as the caller-output overload. */
	template<detail::euler_indexed_graph Graph>
	[[nodiscard]] constexpr euler_trail_result euler_trail(Graph const &g) {
		std::vector<vertex_id> out;
		auto const info = atl::graph::euler_trail(g, out);
		return {info.is_feasible, info.start, std::move(out)};
	}

	/**
	 * @brief Undirected adjacency input with paired dense integral .id members.
	 * @param g Symmetric adjacency graph. @param out Edge IDs in walking order, retaining capacity.
	 * @pre Each ID in [0,m) occurs on exactly two opposite arcs, including two arcs for a loop (asserted).
	 * Targets are valid and n,m < 2^31 (asserted); repeated row access preserves adjacency; output must not alias input.
	 * @return Same start, failure and exception semantics as the undirected edge-list overload.
	 * @complexity O(n + m) time and heap storage, plus graph access costs.
	 */
	template<detail::euler_indexed_graph Graph>
	constexpr euler_trail_info euler_trail_undirected(Graph const &g, std::vector<vertex_id> &out) {
		out.clear();
		auto const edges = detail::euler_collect<true>(g);
		atl_assert(graph::vertex_count(g) < (std::size_t(1) << 31));
		return atl::graph::euler_trail_undirected(vertex_id(graph::vertex_count(g)), edges, out);
	}

	/** @brief Owning undirected adjacency trail; same contracts as the caller-output overload. */
	template<detail::euler_indexed_graph Graph>
	[[nodiscard]] constexpr euler_trail_result euler_trail_undirected(Graph const &g) {
		std::vector<vertex_id> out;
		auto const info = atl::graph::euler_trail_undirected(g, out);
		return {info.is_feasible, info.start, std::move(out)};
	}
}
