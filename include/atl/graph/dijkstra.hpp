#pragma once
#include <atl/graph/concepts.hpp>
#include <atl/graph/traversal.hpp>
#include <atl/types/vertex.hpp>
#include <atl/utils/assert.hpp>
#include <algorithm>
#include <array>
#include <bit>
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

		template<dijkstra_distance Dist>
		class dijkstra_binary_heap {
			using entry = std::pair<Dist, vertex_id>;
			std::vector<entry> heap_;

		public:
			[[nodiscard]] constexpr bool empty() const { return heap_.empty(); }

			constexpr void push(Dist d, vertex_id v) {
				heap_.emplace_back(d, v);
				std::ranges::push_heap(heap_, std::greater<>{});
			}

			constexpr entry pop() {
				std::ranges::pop_heap(heap_, std::greater<>{});
				auto result = heap_.back();
				heap_.pop_back();
				return result;
			}
		};

		// Nonnegative signed distances have the same ordering as their unsigned
		// representation. New keys are at least the last extracted key.
		template<std::integral Dist>
			requires(!std::same_as<Dist, bool>)
		class dijkstra_radix_heap {
			using key = std::make_unsigned_t<Dist>;
			using entry = std::pair<Dist, vertex_id>;
			std::array<std::vector<entry>, std::numeric_limits<key>::digits + 1> buckets_;
			key last_ = 0;
			std::size_t size_ = 0;
			std::size_t singleton_bucket_ = 0;

			[[nodiscard]] constexpr std::size_t bucket(Dist d) const { return std::size_t(std::bit_width(key(key(d) ^ last_))); }

		public:
			[[nodiscard]] constexpr bool empty() const { return size_ == 0; }

			constexpr void push(Dist d, vertex_id v) {
				// Remember a lone insertion to avoid redistribution on path frontiers.
				auto const i = bucket(d);
				singleton_bucket_ = size_ == 0 ? std::size_t(i) : buckets_.size();
				buckets_[i].emplace_back(d, v);
				++size_;
			}

			constexpr entry pop() {
				if (size_ == 1 && singleton_bucket_ != buckets_.size()) {
					auto result = buckets_[singleton_bucket_].back();
					buckets_[singleton_bucket_].pop_back();
					last_ = key(result.first);
					--size_;
					return result;
				}
				if (buckets_[0].empty()) {
					std::size_t i = 1;
					while (buckets_[i].empty()) ++i;
					last_ = key(std::ranges::min(buckets_[i]).first);
					for (auto e : buckets_[i]) buckets_[bucket(e.first)].push_back(e);
					buckets_[i].clear();
				}
				auto result = buckets_[0].back();
				buckets_[0].pop_back();
				--size_;
				return result;
			}
		};

		template<dijkstra_distance Dist, bool IsIntegral = std::integral<Dist>>
		struct dijkstra_heap {
			using type = dijkstra_binary_heap<Dist>;
		};

		template<dijkstra_distance Dist>
		struct dijkstra_heap<Dist, true> {
			using type = dijkstra_radix_heap<Dist>;
		};

		template<typename Dist, typename Graph>
		using dijkstra_distance_t = std::conditional_t<std::is_void_v<Dist>, weight_t<Graph>, Dist>;
	}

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
	 * @complexity Construction O(n + K), no edge scans. Binary-heap storage is O(n + K + m); retained
	 * radix bucket capacity is O(n + (m + K) b). Binary-heap time O(n + K + (m + K) log(m + K + 1)), integral radix
	 * time O(n + K + (m + K) b), b the distance's bit width. Graph access costs extra.
	 */
	template<detail::dijkstra_graph Graph, detail::dijkstra_distance Dist = weight_t<Graph>>
	class dijkstra_view : public std::ranges::view_interface<dijkstra_view<Graph, Dist>> {
		using Edge = edge_t<Graph>;
		static constexpr bool borrows_edges = detail::borrows_dijkstra_edge<Graph>;
		using stored_edge = std::conditional_t<borrows_edges, Edge const *, std::optional<Edge>>;

		Graph const *g_;
		std::vector<Dist> distance_;
		std::vector<vertex_id> parent_;
		std::vector<stored_edge> incoming_;
		dense_marker settled_;
		typename detail::dijkstra_heap<Dist>::type heap_;
		settled<Dist> current_{none, none, 0};

		[[nodiscard]] static constexpr std::size_t checked_count(Graph const &g) {
			atl_assert(graph::vertex_count(g) <= none);
			return graph::vertex_count(g);
		}

		constexpr void seed(vertex_id s) {
			atl_assert(s < distance_.size());
			if (distance_[s] == 0) return;
			distance_[s] = 0;
			parent_[s] = s;
			heap_.push(0, s);
		}

		// A draining run keeps its frontier local instead of publishing each yield.
		template<bool Finishes>
		constexpr void advance() {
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
							heap_.push(next, v);
						}
					}
				}
				u = none;
				while (!heap_.empty()) {
					auto const entry = heap_.pop();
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
			constexpr iterator &operator++() {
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
		constexpr dijkstra_view(Graph const &g, vertex_id source)
			: g_(&g), distance_(checked_count(g), (std::numeric_limits<Dist>::max)()),
			  parent_(distance_.size(), none), incoming_(distance_.size()), settled_(distance_.size()) { seed(source); }

		/** @brief Initialize all supplied sources as roots; duplicates are ignored. */
		template<typename Sources>
			requires vertex_range<Sources const>
		constexpr dijkstra_view(Graph const &g, Sources const &sources)
			: g_(&g), distance_(checked_count(g), (std::numeric_limits<Dist>::max)()),
			  parent_(distance_.size(), none), incoming_(distance_.size()), settled_(distance_.size()) {
			for (auto const &s : sources) seed(vertex_id(s));
		}

		/** @brief Settle the next vertex, resuming past the last yield; invalidates older cursors. */
		constexpr iterator begin() {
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
}
