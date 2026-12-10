#pragma once
#include <atl/graph/concepts.hpp>
#include <atl/graph/csr.hpp>
#include <atl/graph/partition.hpp>
#include <atl/graph/scc.hpp>
#include <atl/graph/traversal.hpp>
#include <atl/types/alias.hpp>
#include <atl/utils/assert.hpp>
#include <algorithm>
#include <cstddef>
#include <numeric>
#include <utility>
#include <vector>

/** @file
 * @brief SCC comparisons with topological component ids. All searches use
 * heap stacks. Kosaraju builds a transpose and performs two traversals;
 * it is the designated readable oracle. Other variants use Tarjan low-links,
 * DFS event delivery or Gabow path boundaries. See docs/graph-components.md
 * for complete measurements and input contracts.
 */
namespace atl::experimental {
	/**
	 * @brief Tarjan expressed over the dfs_visit events — the textbook
	 *        algorithm as three lambdas.
	 *
	 * @tparam Graph Scannable adjacency graph.
	 * @pre Same input preconditions as atl::graph::scc.
	 * @complexity O(n + m) time, O(n) heap storage; no depth-proportional recursion.
	 *
	 * @param g Input graph; valid targets, unchanged adjacency.
	 * @return A dense vertex partition.
	 * @note Not constexpr (runtime comparison; constant evaluation is not enabled).
	 */
	template<graph::detail::scannable_graph Graph>
#if defined(__GNUC__)
	[[gnu::flatten]]
#endif
	[[nodiscard]] graph::vertex_partition scc_by_tarjan_events(Graph const &g) {
		std::vector<uint32> component(graph::vertex_count(g), graph::none);
		std::size_t const n = component.size();
		atl_assert(n < graph::none);
		auto const remaining = graph::detail::scc_singleton_suffix(g, component);
		if (remaining == 0) return graph::vertex_partition{std::move(component), n};
		uint32 next_component = remaining;
		std::vector<uint32> low(n), disc(n, graph::none);
		std::fill(disc.begin() + std::ptrdiff_t(remaining), disc.end(), uint32(0));

		/** @brief Discovery indices also serve as the DFS visited marker. */
		struct discovery_marker {
			/** @brief Borrow the discovery array; none denotes an undiscovered vertex. */
			std::vector<uint32> &indices;

			/** @brief Claim an undiscovered vertex before its enter event. */
			bool try_visit(graph::vertex_id v) {
				if (indices[v] != graph::none) return false;
				indices[v] = 0; // enter() immediately installs the discovery index.
				return true;
			}
		} marks{disc};

		std::vector<graph::vertex_id> open;
		open.reserve(remaining);
		uint32 timer = 0;
		graph::dfs_visit(
			g, marks,
			[&](graph::vertex_id v, graph::vertex_id, uint32, uint32) {
				disc[v] = low[v] = timer++;
				open.push_back(v);
			},
			[&](graph::vertex_id u, uint32, graph::vertex_id v) {
				// on Tarjan's stack iff visited and not yet assigned a component
				if (component[v] == graph::none && disc[v] < low[u]) low[u] = disc[v];
			},
			[&](graph::vertex_id v, graph::vertex_id parent) {
				if (low[v] == disc[v]) {
					auto const id = --next_component;
					graph::vertex_id w = 0;
					do {
						w = open.back();
						open.pop_back();
						component[w] = id;
					} while (w != v);
				}
				if (parent != v && low[v] < low[parent]) low[parent] = low[v];
			});
		for (auto &c : component) c -= next_component;
		return graph::vertex_partition{std::move(component), n - next_component};
	}

	namespace detail {
		struct scc_frame {
			uint32 v, idx;
		};
	}

	/**
	 * @brief Textbook iterative Tarjan: discovery + low-link arrays, one open
	 *        stack, on-stack tested via component-unassigned (no separate
	 *        flag array).
	 * @pre net.vertex_count() < graph::none
	 * @complexity O(n + m) time, O(n) heap storage; no depth-proportional recursion.
	 *
	 * @param net Input graph; valid targets, unchanged adjacency.
	 * @return A dense vertex partition.
	 * @note Not constexpr (runtime comparison; constant evaluation is not enabled).
	 */
	// GCC 15 -O2 misattributes the `open` vector's teardown to an offset
	// pointer it invented from the back()/pop_back() arithmetic — a
	// -Wfree-nonheap-object false positive on plain std::vector use.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wfree-nonheap-object"
#endif
#if defined(__GNUC__)
	[[gnu::flatten]]
#endif
	[[nodiscard]] inline graph::vertex_partition scc_by_tarjan(graph::csr<graph::vertex_id> const &net) {
		std::vector<uint32> component(net.vertex_count(), graph::none);
		std::size_t const n = component.size();
		atl_assert(n < graph::none);
		auto const remaining = graph::detail::scc_singleton_suffix(net, component);
		if (remaining == 0) return graph::vertex_partition{std::move(component), n};
		uint32 next_component = remaining;
		std::vector<uint32> disc(n, graph::none), low(n);
		std::fill(disc.begin() + std::ptrdiff_t(remaining), disc.end(), uint32(0));
		std::vector<uint32> open;
		open.reserve(remaining);
		std::vector<detail::scc_frame> frames;
		uint32 timer = 0;
		for (uint32 s = 0; s < remaining; ++s) {
			if (disc[s] != graph::none) continue;
			uint32 v = s;
			disc[s] = low[s] = timer++;
			open.push_back(s);
			uint32 idx = 0;
			auto es = net.out_edges(s);
			uint32 active_low = low[s];
			for (;;) {
				if (idx == uint32(es.size())) {
					low[v] = active_low;
					if (active_low == disc[v]) {
						auto const id = --next_component;
						uint32 w = 0;
						do {
							w = open.back();
							open.pop_back();
							component[w] = id;
						} while (w != v);
					}
					if (frames.empty()) break;
					auto const parent = frames.back();
					frames.pop_back();
					v = parent.v;
					if (low[v] < active_low) active_low = low[v];
					idx = parent.idx;
					es = net.out_edges(v);
					continue;
				}
				uint32 const w = es[idx++];
				if (disc[w] == graph::none) {
					low[v] = active_low;
					frames.push_back({v, idx});
					disc[w] = low[w] = timer++;
					open.push_back(w);
					v = w;
					active_low = low[w];
					idx = 0;
					es = net.out_edges(w);
					continue;
				}
				if (component[w] == graph::none && disc[w] < active_low) active_low = disc[w];
			}
		}
		for (auto &c : component) c -= next_component;
		return graph::vertex_partition{std::move(component), n - next_component};
	}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

	/**
	 * @brief Gabow's path-based variant: low-links replaced by a second stack
	 *        of path-segment boundaries; an edge into an open vertex contracts
	 *        the segments above it.
	 *
	 * @pre net.vertex_count() < graph::none
	 * @complexity O(n + m) time, O(n) heap storage; no depth-proportional recursion.
	 *
	 * @param net Input graph; valid targets, unchanged adjacency.
	 * @return A dense vertex partition.
	 * @note Not constexpr (runtime comparison; constant evaluation is not enabled).
	 */
#if defined(__GNUC__)
	[[gnu::flatten]]
#endif
	[[nodiscard]] inline graph::vertex_partition scc_by_gabow(graph::csr<graph::vertex_id> const &net) {
		std::vector<uint32> component(net.vertex_count(), graph::none);
		std::size_t const n = component.size();
		atl_assert(n < graph::none);
		auto const remaining = graph::detail::scc_singleton_suffix(net, component);
		if (remaining == 0) return graph::vertex_partition{std::move(component), n};
		uint32 next_component = remaining;
		std::vector<uint32> disc(n, graph::none);
		std::fill(disc.begin() + std::ptrdiff_t(remaining), disc.end(), uint32(0));
		std::vector<uint32> open, bounds;
		std::vector<detail::scc_frame> frames;
		uint32 timer = 0;
		for (uint32 s = 0; s < remaining; ++s) {
			if (disc[s] != graph::none) continue;
			disc[s] = timer++;
			open.push_back(s);
			bounds.push_back(s);
			uint32 v = s;
			uint32 idx = 0;
			auto es = net.out_edges(s);
			for (;;) {
				if (idx == uint32(es.size())) {
					if (bounds.back() == v) {
						bounds.pop_back();
						auto const id = --next_component;
						uint32 w = 0;
						do {
							w = open.back();
							open.pop_back();
							component[w] = id;
						} while (w != v);
					}
					if (frames.empty()) break;
					auto const parent = frames.back();
					frames.pop_back();
					v = parent.v;
					idx = parent.idx;
					es = net.out_edges(v);
					continue;
				}
				uint32 const w = es[idx++];
				if (disc[w] == graph::none) {
					frames.push_back({v, idx});
					disc[w] = timer++;
					open.push_back(w);
					bounds.push_back(w);
					v = w;
					idx = 0;
					es = net.out_edges(w);
					continue;
				}
				if (component[w] == graph::none)
					while (disc[bounds.back()] > disc[w]) bounds.pop_back();
			}
		}
		for (auto &c : component) c -= next_component;
		return graph::vertex_partition{std::move(component), n - next_component};
	}

	/**
	 * @brief Kosaraju–Sharir: finish order on G, then collection on the
	 *        transpose in reverse finish order — components emerge directly in
	 *        topological order.
	 *
	 * @pre net.vertex_count() < graph::none, net.edge_count() < 2^32
	 * @complexity O(n + m) time, O(n + m) heap storage; no depth-proportional recursion.
	 *
	 * @param net Input graph; valid targets, unchanged adjacency.
	 * @return A dense vertex partition.
	 * @note Not constexpr (runtime comparison; constant evaluation is not enabled).
	 */
#if defined(__GNUC__)
	[[gnu::flatten]]
#endif
	[[nodiscard]] inline graph::vertex_partition scc_by_kosaraju(graph::csr<graph::vertex_id> const &net) {
		std::vector<uint32> component(net.vertex_count(), graph::none);
		std::size_t count = 0;
		std::size_t const n = component.size();
		atl_assert(n < graph::none);
		atl_assert(net.edge_count() < (uint64(1) << 32)); // transpose offsets are uint32
		auto const remaining = graph::detail::scc_singleton_suffix(net, component);
		if (remaining == 0) return graph::vertex_partition{std::move(component), n};
		std::vector<uint32> finish;
		finish.reserve(n);
		{
			std::vector<uint8> seen(n, 0);
			std::fill(seen.begin() + std::ptrdiff_t(remaining), seen.end(), uint8(1));
			std::vector<detail::scc_frame> frames;
			for (uint32 s = 0; s < remaining; ++s) {
				if (seen[s]) continue;
				seen[s] = 1;
				frames.push_back({s, 0});
				uint32 idx = 0;
				auto es = net.out_edges(s);
				for (;;) {
					if (idx == uint32(es.size())) {
						uint32 const v = frames.back().v;
						frames.pop_back();
						finish.push_back(v);
						if (frames.empty()) break;
						idx = frames.back().idx;
						es = net.out_edges(frames.back().v);
						continue;
					}
					uint32 const w = es[idx++];
					if (!seen[w]) {
						frames.back().idx = idx;
						seen[w] = 1;
						frames.push_back({w, 0});
						idx = 0;
						es = net.out_edges(w);
						continue;
					}
				}
			}
		}
		std::vector<uint32> offset(n + 1, 0), heads(net.edge_count());
		for (uint32 v = 0; v < n; ++v)
			for (uint32 const w : net.out_edges(v)) ++offset[w + 1];
		std::partial_sum(offset.begin(), offset.end(), offset.begin());
		{
			auto cursor = offset;
			for (uint32 v = 0; v < n; ++v)
				for (uint32 const w : net.out_edges(v)) heads[cursor[w]++] = v;
		}
		std::vector<uint32> stack;
		for (std::size_t i = finish.size(); i-- > 0;) {
			if (component[finish[i]] != graph::none) continue;
			auto const id = uint32(count++);
			stack.push_back(finish[i]);
			component[finish[i]] = id;
			while (!stack.empty()) {
				uint32 const v = stack.back();
				stack.pop_back();
				for (uint32 j = offset[v]; j < offset[v + 1]; ++j)
					if (component[heads[j]] == graph::none) {
						component[heads[j]] = id;
						stack.push_back(heads[j]);
					}
			}
		}
		for (std::size_t v = remaining; v < n; ++v) component[v] -= remaining - uint32(count);
		return graph::vertex_partition{std::move(component), count + n - remaining};
	}

}
