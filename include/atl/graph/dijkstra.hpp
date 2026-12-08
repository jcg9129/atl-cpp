#pragma once
#include <atl/config.hpp>
#include <atl/ds/indexed_d_ary_heap.hpp>
#include <atl/ds/radix_heap.hpp>
#include <atl/graph/concepts.hpp>
#include <atl/graph/traversal.hpp>
#include <atl/types/vertex.hpp>
#include <atl/utils/assert.hpp>
#include <algorithm>
#include <concepts>
#include <cstddef>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <ranges>
#include <type_traits>
#include <utility>
#include <vector>

namespace atl::graph {
	namespace detail {
		template<typename Dist>
		concept dijkstra_distance = (std::integral<Dist> && !std::same_as<Dist, bool>) || std::floating_point<Dist>;

		template<scannable_graph Graph>
		inline constexpr bool borrows_dijkstra_edge =
			std::is_lvalue_reference_v<decltype(std::declval<edge_scan<Graph> const &>().current())>
			&& std::same_as<std::remove_cvref_t<decltype(std::declval<edge_scan<Graph> const &>().current())>, edge_t<Graph>>
			&& (has_edges_by_reference<Graph> || std::ranges::borrowed_range<out_edges_t<Graph>>);

		template<typename Graph>
		concept dijkstra_graph = weighted_adjacency_graph<Graph> && scannable_graph<Graph>
							  && dijkstra_distance<weight_t<Graph>>
							  && (borrows_dijkstra_edge<Graph>
								  || (std::movable<edge_t<Graph>>
									  && std::constructible_from<edge_t<Graph>, decltype(std::declval<edge_scan<Graph> const &>().current())>));

		template<dijkstra_distance Dist, bool IsIntegral = std::integral<Dist>>
		struct dijkstra_heap {
			using type = atl::indexed_d_ary_heap<Dist>;
		};

		template<dijkstra_distance Dist>
		struct dijkstra_heap<Dist, true> {
			using type = atl::radix_heap<Dist, vertex_id>;
		};

		template<typename Dist, typename Graph>
		using dijkstra_distance_t = std::conditional_t<std::is_void_v<Dist>, weight_t<Graph>, Dist>;
	}

	/** @brief Queue contract for Dijkstra: numeric key_type, push(key, vertex),
	 * pop() returning `std::pair<key_type, vertex_id>`, empty(), and reset(n).
	 * reset(n) empties the queue for ids in [0, n), restoring its insertion bound.
	 * push inserts or decreases a key; keys are at least the last popped key.
	 * pop extracts a minimum. Duplicate vertices are allowed; the search skips
	 * already-settled vertices. empty() is const and convertible to bool.
	 */
	template<typename Queue>
	concept dijkstra_queue = requires(std::remove_reference_t<Queue> &queue,
									  std::remove_reference_t<Queue> const &constant_queue,
									  typename std::remove_reference_t<Queue>::key_type key,
									  vertex_id vertex, std::size_t n) {
		requires detail::dijkstra_distance<typename std::remove_reference_t<Queue>::key_type>;
		{ queue.push(key, vertex) } -> std::same_as<void>;
		{ queue.pop() } -> std::same_as<std::pair<typename std::remove_reference_t<Queue>::key_type, vertex_id>>;
		{ constant_queue.empty() } -> std::convertible_to<bool>;
		{ queue.reset(n) } -> std::same_as<void>;
	};

	/** @brief One settled vertex, its shortest-path predecessor and exact distance.
	 * @tparam Dist Integral (except bool) or floating distance type.
	 */
	template<detail::dijkstra_distance Dist>
	struct settled {
		vertex_id vertex; ///< Settled vertex.
		vertex_id parent; ///< Predecessor, or the vertex itself for a source.
		Dist distance;	  ///< Distance to the nearest source; zero for every source.
	};

	/**
	 * @brief Stateful, resumable single-pass shortest-path view for nonnegative weights.
	 * @tparam Graph Weighted graph supporting traversal's resumable row scans.
	 * @tparam Dist Integral (except bool) or floating distance, defaulting to the weight type.
	 * @tparam Queue Deduced queue storage; lvalue references borrow, values own.
	 * A borrowed queue must remain alive and exclusively used by this search,
	 * including across resumption. Construction resets it for the graph size.
	 *
	 * Only settled results are visible. Each begin() advances past the last
	 * yielded vertex, resuming after break; it invalidates previous cursors.
	 * Increment expands the previous vertex's entire row, then settles the next.
	 * Breaking performs no further scans. Equal-distance order is unspecified.
	 * Iterators borrow this search and share its cursor; increment, begin(),
	 * finish(), moving or destroying the search invalidate retained visit references.
	 * Iterators must not outlive or be used after moving the search.
	 *
	 * The graph and adjacency storage must remain alive and unchanged. Incoming
	 * edges are borrowed when scans yield storage lvalues (including CSR spans),
	 * otherwise copied into the search. Borrowed edge references last while the
	 * graph is alive and unchanged; copied references last while the search lives
	 * without being moved or assigned. Settled edge references survive resumption.
	 * @pre Vertex count at most none; valid sources/targets and row lengths at most
	 * none (asserted). Every scanned weight is nonnegative (asserted). Conversions
	 * and sums fit Dist, and finite distances are below `std::numeric_limits<Dist>::max()`.
	 * Floating weights and sums are finite. Overflow is the caller's responsibility.
	 * @complexity Construction O(n + K) for default queues. Indexed-heap time
	 * O(n + K + (m + K) log(n + 1)), storage O(n). Radix time
	 * O(n + K + (m + K) b), retained storage O(n + (m + K) b), b the key bit width.
	 * Custom queue and graph access costs add their own bounds.
	 */
	template<detail::dijkstra_graph Graph, detail::dijkstra_distance Dist = weight_t<Graph>,
			 dijkstra_queue Queue = typename detail::dijkstra_heap<Dist>::type>
		requires std::same_as<Dist, typename std::remove_reference_t<Queue>::key_type>
	class dijkstra_view : public std::ranges::view_interface<dijkstra_view<Graph, Dist, Queue>> {
		using Edge = edge_t<Graph>;
		static constexpr bool borrows_edges = detail::borrows_dijkstra_edge<Graph>;
		using stored_edge = std::conditional_t<borrows_edges, Edge const *, std::optional<Edge>>;

		Graph const *g_;
		std::vector<Dist> distance_;
		std::vector<vertex_id> parent_;
		std::vector<stored_edge> incoming_;
		dense_marker settled_;
		std::conditional_t<std::is_lvalue_reference_v<Queue>,
						   std::reference_wrapper<std::remove_reference_t<Queue>>, Queue>
			heap_;
		settled<Dist> current_{none, none, 0};

		constexpr auto &queue() {
			if constexpr (std::is_lvalue_reference_v<Queue>)
				return heap_.get();
			else
				return heap_;
		}

		[[nodiscard]] static constexpr std::size_t checked_count(Graph const &g) {
			atl_assert(graph::vertex_count(g) <= none);
			return graph::vertex_count(g);
		}

		constexpr void seed(vertex_id s) {
			atl_assert(s < distance_.size());
			if (distance_[s] == 0) return;
			distance_[s] = 0;
			parent_[s] = s;
			queue().push(0, s);
		}

		// A draining run keeps its frontier local instead of publishing each yield.
		template<bool Finishes>
		ATL_ALWAYS_INLINE constexpr void advance() {
			auto u = current_.vertex;
			auto d = current_.distance;
			do {
				if (u != none) {
					for (detail::edge_scan<Graph> scan(*g_, u); !scan.exhausted(); scan.advance()) {
						auto &&e = scan.current();
						auto const v = graph::target(e);
						atl_assert(v < distance_.size());
						auto const w = graph::weight(e);
						atl_assert(w >= 0);
						auto const next = Dist(d + Dist(w));
						if (next < distance_[v]) {
							distance_[v] = next;
							parent_[v] = u;
							if constexpr (borrows_edges)
								incoming_[v] = std::addressof(e);
							else
								incoming_[v].emplace(std::forward<decltype(e)>(e));
							queue().push(next, v);
						}
					}
				}
				u = none;
				while (!queue().empty()) {
					auto const entry = queue().pop();
					if (!settled_.try_visit(entry.second)) continue;
					u = entry.second;
					d = entry.first;
					break;
				}
				if constexpr (!Finishes) break;
			} while (u != none);
			current_ = {u, u == none ? none : parent_[u], d};
		}

	public:
		/** @brief Input cursor borrowing its search; copies share the cursor state. */
		class iterator {
			dijkstra_view *search_ = nullptr;

		public:
			using value_type = settled<Dist>;				  ///< Yielded aggregate type.
			using difference_type = std::ptrdiff_t;			  ///< Iterator difference type.
			using iterator_concept = std::input_iterator_tag; ///< Single-pass iteration.

			/** @brief Unbound end cursor. */
			iterator() = default;

			/** @brief Bind to the current settlement of search. */
			constexpr explicit iterator(dijkstra_view &search) : search_(&search) {}

			/** @brief Current settlement; invalidated by cursor advancement. @pre Not at end. */
			[[nodiscard]] constexpr value_type const &operator*() const { return search_->current_; }

			/** @brief Expand the current row and settle the next vertex. @pre Not at end. */
			ATL_ALWAYS_INLINE constexpr iterator &operator++() {
				search_->template advance<false>();
				return *this;
			}

			/** @brief Advance this single-pass cursor. @pre Not at end. */
			constexpr void operator++(int) { ++*this; }

			/** @brief Whether all reachable vertices have been settled and expanded. */
			[[nodiscard]] constexpr bool operator==(std::default_sentinel_t) const {
				return !search_ || search_->current_.vertex == none;
			}
		};

		/** @brief Initialize a search from a valid source; no arcs are scanned. */
		constexpr dijkstra_view(Graph const &g, vertex_id source, Queue heap = Queue{})
			: g_(&g), distance_(checked_count(g), (std::numeric_limits<Dist>::max)()),
			  parent_(distance_.size(), none), incoming_(distance_.size()), settled_(distance_.size()), heap_(std::forward<Queue>(heap)) {
			queue().reset(distance_.size());
			seed(source);
		}

		/** @brief Initialize all supplied sources as roots; duplicates are ignored. */
		template<typename Sources>
			requires vertex_range<Sources const>
		constexpr dijkstra_view(Graph const &g, Sources const &sources, Queue heap = Queue{})
			: g_(&g), distance_(checked_count(g), (std::numeric_limits<Dist>::max)()),
			  parent_(distance_.size(), none), incoming_(distance_.size()), settled_(distance_.size()), heap_(std::forward<Queue>(heap)) {
			queue().reset(distance_.size());
			for (auto const &s : sources) seed(vertex_id(s));
		}

		/** @brief Settle the next vertex, resuming past the last yield; invalidates older cursors. */
		ATL_ALWAYS_INLINE constexpr iterator begin() {
			advance<false>();
			return iterator(*this);
		}

		/** @brief Sentinel for exhaustion. */
		[[nodiscard]] constexpr std::default_sentinel_t end() const { return {}; }

		/** @brief Settle and expand everything remaining. @return This search. */
		constexpr dijkstra_view &finish() {
			advance<true>();
			return *this;
		}

		/** @brief Whether v is settled, including roots already yielded. @pre v is valid. @complexity O(1). */
		[[nodiscard]] constexpr bool reachable(vertex_id v) const {
			atl_assert(v < distance_.size());
			return settled_.visited(v);
		}

		/** @brief Exact settled distance, else `std::numeric_limits<Dist>::max()`. @pre v is valid. @complexity O(1). */
		[[nodiscard]] constexpr Dist distance(vertex_id v) const {
			return reachable(v) ? distance_[v] : (std::numeric_limits<Dist>::max)();
		}

		/** @brief Settled predecessor, self for a root, none if unsettled. @pre v is valid. @complexity O(1). */
		[[nodiscard]] constexpr vertex_id parent(vertex_id v) const { return reachable(v) ? parent_[v] : none; }

		/** @brief The exact arc parent(v) -> v used by this search. @pre v is settled and not a root (asserted). @complexity O(1). */
		[[nodiscard]] constexpr Edge const &edge_to(vertex_id v) const {
			atl_assert(reachable(v) && parent_[v] != v);
			if constexpr (!borrows_edges) atl_assert(incoming_[v].has_value());
			return *incoming_[v];
		}

		/** @brief Source-to-t vertices, or empty if unsettled. @pre t is valid. @complexity O(path length + 1) time/storage. */
		[[nodiscard]] constexpr std::vector<vertex_id> path_to(vertex_id t) const {
			std::vector<vertex_id> path;
			if (!reachable(t)) return path;
			while (parent_[t] != t) {
				path.push_back(t);
				t = parent_[t];
			}
			path.push_back(t);
			std::ranges::reverse(path);
			return path;
		}

		/** @brief Ordered path arcs as Edge const&; empty for roots/unsettled t. Owns reference wrappers, borrowing edges as edge_to does.
		 * @pre t is valid. @complexity O(path length + 1) time/storage.
		 */
		[[nodiscard]] constexpr auto edges_to(vertex_id t) const {
			std::vector<std::reference_wrapper<Edge const>> path;
			if (reachable(t)) {
				while (parent_[t] != t) {
					path.push_back(std::cref(edge_to(t)));
					t = parent_[t];
				}
				std::ranges::reverse(path);
			}
			return std::views::all(std::move(path)) | std::views::transform([](std::reference_wrapper<Edge const> e) -> Edge const & { return e.get(); });
		}
	};

	/** @brief Deduce distance and borrowed/owned storage from a single-source queue argument. */
	template<detail::dijkstra_graph Graph, dijkstra_queue Queue>
	dijkstra_view(Graph const &, vertex_id, Queue &&)
		-> dijkstra_view<Graph, typename std::remove_reference_t<Queue>::key_type, Queue>;

	/** @brief Deduce distance and borrowed/owned storage from a multi-source queue argument. */
	template<detail::dijkstra_graph Graph, typename Sources, dijkstra_queue Queue>
		requires vertex_range<Sources const>
	dijkstra_view(Graph const &, Sources const &, Queue &&)
		-> dijkstra_view<Graph, typename std::remove_reference_t<Queue>::key_type, Queue>;

	/** @brief Lazy Dijkstra search from source. Use bfs for unweighted graphs.
	 * @tparam Dist Distance type, or void (default) to use `weight_t<Graph>`.
	 * @pre As for dijkstra_view. @return A resumable dijkstra_view; no arcs scanned yet.
	 */
	template<typename Dist = void, detail::dijkstra_graph Graph>
		requires detail::dijkstra_distance<detail::dijkstra_distance_t<Dist, Graph>>
	[[nodiscard]] constexpr auto dijkstra(Graph const &g, vertex_id source) {
		return dijkstra_view<Graph, detail::dijkstra_distance_t<Dist, Graph>>(g, source);
	}

	/** @brief Multi-source lazy Dijkstra search; every source is a zero-distance root.
	 * @tparam Dist Distance type, or void (default) to use `weight_t<Graph>`.
	 * @pre As for dijkstra_view; Sources const models vertex_range, ids already fit the domain.
	 * @return A resumable search, with duplicate sources ignored; no arcs scanned yet.
	 */
	template<typename Dist = void, detail::dijkstra_graph Graph, typename Sources>
		requires vertex_range<Sources const> && detail::dijkstra_distance<detail::dijkstra_distance_t<Dist, Graph>>
	[[nodiscard]] constexpr auto dijkstra(Graph const &g, Sources const &sources) {
		return dijkstra_view<Graph, detail::dijkstra_distance_t<Dist, Graph>>(g, sources);
	}

	/** @brief Lazy search with a borrowed lvalue queue or an owned, moved rvalue queue.
	 * Distance is deduced from the queue key_type.
	 * @pre As for dijkstra_view. A borrowed queue must outlive the search and be
	 * exclusively used by it; it is reset(n) before seeding.
	 * @return A resumable search; no arcs scanned yet.
	 */
	template<detail::dijkstra_graph Graph, dijkstra_queue Queue>
	[[nodiscard]] constexpr auto dijkstra(Graph const &g, vertex_id source, Queue &&heap) {
		return dijkstra_view<Graph, typename std::remove_reference_t<Queue>::key_type, Queue>(g, source, std::forward<Queue>(heap));
	}

	/** @brief Single-source search with an explicit distance and supplied queue.
	 * @tparam Dist Must equal the queue key_type.
	 * @pre As for dijkstra_view, including borrowed queue lifetime and exclusive use.
	 * @return A resumable search; no arcs scanned yet.
	 */
	template<typename Dist, detail::dijkstra_graph Graph, dijkstra_queue Queue>
		requires std::same_as<Dist, typename std::remove_reference_t<Queue>::key_type>
	[[nodiscard]] constexpr auto dijkstra(Graph const &g, vertex_id source, Queue &&heap) {
		return dijkstra(g, source, std::forward<Queue>(heap));
	}

	/** @brief Multi-source search with a borrowed lvalue queue or an owned, moved rvalue queue.
	 * Distance is deduced from the queue key_type.
	 * @pre As for dijkstra_view; Sources const models vertex_range. The borrowed
	 * queue lifetime and exclusive-use contract is the same as the single-source overload.
	 * @return A resumable search; duplicate sources ignored, no arcs scanned yet.
	 */
	template<detail::dijkstra_graph Graph, typename Sources, dijkstra_queue Queue>
		requires vertex_range<Sources const>
	[[nodiscard]] constexpr auto dijkstra(Graph const &g, Sources const &sources, Queue &&heap) {
		return dijkstra_view<Graph, typename std::remove_reference_t<Queue>::key_type, Queue>(g, sources, std::forward<Queue>(heap));
	}

	/** @brief Multi-source search with an explicit distance and supplied queue.
	 * @tparam Dist Must equal the queue key_type.
	 * @pre As for dijkstra_view; Sources const models vertex_range, and borrowed
	 * queues follow the single-source lifetime and exclusive-use contract.
	 * @return A resumable search; duplicate sources ignored, no arcs scanned yet.
	 */
	template<typename Dist, detail::dijkstra_graph Graph, typename Sources, dijkstra_queue Queue>
		requires vertex_range<Sources const>
			  && std::same_as<Dist, typename std::remove_reference_t<Queue>::key_type>
	[[nodiscard]] constexpr auto dijkstra(Graph const &g, Sources const &sources, Queue &&heap) {
		return dijkstra(g, sources, std::forward<Queue>(heap));
	}
}
