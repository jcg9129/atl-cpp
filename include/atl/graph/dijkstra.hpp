#pragma once
#include <atl/config.hpp>
#include <atl/ds/indexed_d_ary_heap.hpp>
#include <atl/ds/radix_heap.hpp>
#include <atl/graph/concepts.hpp>
#include <atl/graph/traversal.hpp>
#include <atl/types/alias.hpp>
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

		template<atl::detail::radix_key Dist>
			requires std::floating_point<Dist>
		struct dijkstra_heap<Dist, false> {
			using type = atl::radix_heap<Dist, vertex_id>;
		};

		template<dijkstra_distance Dist>
		struct dijkstra_heap<Dist, true> {
			using type = atl::radix_heap<Dist, vertex_id>;
		};

		template<typename Queue>
		inline constexpr bool is_radix_dijkstra_heap = false;

		template<atl::detail::radix_key Key>
		inline constexpr bool is_radix_dijkstra_heap<atl::radix_heap<Key, vertex_id>> = true;

		template<typename Queue>
		inline constexpr bool is_indexed_dijkstra_heap = false;

		/** @brief Comparators under which the indexed heap's top is the minimum, as Dijkstra needs. */
		template<typename Compare, typename Key>
		inline constexpr bool is_min_order = std::same_as<Compare, std::less<>> || std::same_as<Compare, std::less<Key>>
										  || std::same_as<Compare, std::ranges::less>;

		template<typename Key, std::size_t Arity, typename Compare>
			requires std::movable<Key> && (Arity >= 2) && std::strict_weak_order<Compare const &, Key const &, Key const &>
		inline constexpr bool is_indexed_dijkstra_heap<atl::indexed_d_ary_heap<Key, Arity, Compare>> = true;

		/** @brief Rejects indexed heaps ordered other than by `<`: Dijkstra must extract minima. */
		template<typename Queue>
		inline constexpr bool is_min_dijkstra_queue = true;

		template<typename Key, std::size_t Arity, typename Compare>
			requires std::movable<Key> && (Arity >= 2) && std::strict_weak_order<Compare const &, Key const &, Key const &>
		inline constexpr bool is_min_dijkstra_queue<atl::indexed_d_ary_heap<Key, Arity, Compare>> = is_min_order<Compare, Key>;

		template<typename Dist, typename Graph>
		using dijkstra_distance_t = std::conditional_t<std::is_void_v<Dist>, weight_t<Graph>, Dist>;
	}

	/** @brief Queue contract for Dijkstra: numeric key_type, push(key, vertex),
	 * pop() returning `std::pair<key_type, vertex_id>`, empty(), and reset(n).
	 * reset(n) empties the queue for ids in [0, n), restoring its insertion bound.
	 * For an unchanged domain it must reuse capacity and cost O(queued entries + 1),
	 * with a constant depending on key width for radix queues.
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
	 * @brief Stateful, restartable shortest-path view for nonnegative weights.
	 * @tparam Graph Weighted graph supporting traversal's resumable row scans.
	 * @tparam Dist Integral (except bool) or floating distance, defaulting to the weight type.
	 * @tparam Queue Deduced queue storage; lvalue references borrow, values own.
	 * A borrowed queue must remain alive and exclusively used by this search,
	 * including across resumption. Construction resets it for the graph size.
	 *
	 * Only settled results are visible. Each begin() starts over from the sources,
	 * invalidating previous cursors and reusing storage. rest() includes the current
	 * settlement; increment a kept iterator to continue past it after break.
	 * Reset restores touched vertices for sparse runs, or clears the arrays after a dense run;
	 * the first begin() pays no reset. Sources and touched ids retain capacity.
	 * Increment expands the previous vertex's entire row, then settles the next.
	 * Breaking performs no further scans. Equal-distance order is unspecified.
	 * Iterators borrow this search and share its cursor. Settlements are yielded
	 * by value (bind with auto or auto const&; auto& does not compile).
	 * Iterators must not outlive or be used after moving the search.
	 * Views are move-only; clone() copies results and owns an independent queue.
	 * A moved-from view is empty and restartable on the same graph. Beginning and
	 * reseeding provide the basic exception guarantee; a successful restart clears
	 * all state from a failed run.
	 *
	 * The graph and adjacency storage must remain alive and unchanged. Incoming
	 * edges are borrowed when scans yield storage lvalues (including CSR spans),
	 * otherwise copied into the search. Borrowed edge references last while the
	 * graph is alive and unchanged; copied references last while the search lives
	 * without being moved or assigned. Settled edge references survive resumption, but restart invalidates copied edges.
	 * @pre Vertex count at most none; valid sources/targets and row lengths at most
	 * none (asserted). Every scanned weight is nonnegative (asserted). Conversions
	 * and sums fit Dist, and finite distances are below `std::numeric_limits<Dist>::max()`.
	 * Floating weights and sums are finite. Overflow is the caller's responsibility.
	 * @complexity Construction O(n + K) for default queues. Indexed-heap time
	 * O(n + K + (m + K) log(n + 1)), storage O(n + K). Radix time
	 * O(n + K + (m + K) b), retained storage O(n + (m + K) b), b the key bit width.
	 * Custom queue and graph access costs add their own bounds.
	 */
	template<detail::dijkstra_graph Graph, detail::dijkstra_distance Dist = weight_t<Graph>,
			 dijkstra_queue Queue = typename detail::dijkstra_heap<Dist>::type>
		requires std::same_as<Dist, typename std::remove_reference_t<Queue>::key_type>
	class dijkstra_view : public std::ranges::view_interface<dijkstra_view<Graph, Dist, Queue>> {
		static_assert(detail::is_min_dijkstra_queue<std::remove_cvref_t<Queue>>,
					  "Dijkstra extracts minimum distances: pass an indexed heap ordered by std::less");
		template<detail::dijkstra_graph G, detail::dijkstra_distance D, dijkstra_queue Q>
			requires std::same_as<D, typename std::remove_reference_t<Q>::key_type>
		friend class dijkstra_view;

		using Edge = edge_t<Graph>;
		static constexpr bool borrows_edges = detail::borrows_dijkstra_edge<Graph>;
		static constexpr bool indexes_edges = borrows_edges && detail::has_indexable_edges<Graph>;
		using stored_edge = std::conditional_t<indexes_edges, uint32,
											   std::conditional_t<borrows_edges, Edge const *, std::optional<Edge>>>;

		// Stable random-access rows need only two 32-bit coordinates per predecessor.
		struct predecessor {
			vertex_id parent = none;
			stored_edge incoming{};
		};

		Graph const *g_;
		std::vector<Dist> distance_;
		std::vector<predecessor> predecessor_;
		// Indexed queues retain every discovered, unsettled id exactly once.
		static constexpr bool uses_heap_marks = detail::is_indexed_dijkstra_heap<std::remove_reference_t<Queue>>;
		dense_marker settled_;
		// Keep per-yield state at short offsets regardless of the queue size.
		settled<Dist> current_{none, none, 0};
		// Set once the queue drains; a borrowed queue may then serve another search.
		bool exhausted_ = false;
		using heap_type = std::conditional_t<std::is_lvalue_reference_v<Queue>,
											 std::reference_wrapper<std::remove_reference_t<Queue>>, Queue>;
		heap_type heap_;

		std::vector<vertex_id> touched_;
		bool dense_reset_ = false;
		std::vector<vertex_id> sources_;
		vertex_id source_ = none;
		bool has_begun_ = false;
		friend struct detail::search_view_test_access;

		constexpr auto &queue() {
			if constexpr (std::is_lvalue_reference_v<Queue>)
				return heap_.get();
			else
				return heap_;
		}

		constexpr auto const &queue() const {
			if constexpr (std::is_lvalue_reference_v<Queue>)
				return heap_.get();
			else
				return heap_;
		}

		[[nodiscard]] static constexpr std::size_t checked_count(Graph const &g) {
			atl_assert(graph::vertex_count(g) <= none);
			return graph::vertex_count(g);
		}

		// Stop logging before the list can become a significant per-vertex array.
		// A dense clear is then bounded by a constant times the preceding run.
		constexpr void record_touch(vertex_id v) {
			if (dense_reset_) return;
			auto const bound = distance_.size() / 64;
			if (touched_.size() == bound) {
				dense_reset_ = true;
				return;
			}
			if (touched_.size() == touched_.capacity())
				touched_.reserve((std::min)(bound, (std::max)(std::size_t(1), touched_.size() * 2)));
			touched_.push_back(v);
		}

		constexpr void seed(vertex_id s) {
			atl_assert(s < distance_.size());
			if (distance_[s] == 0) return;
			record_touch(s);
			distance_[s] = 0;
			predecessor_[s].parent = s;
			Dist const zero{};
			queue().push(zero, s);
		}

		constexpr void reset() {
			if (dense_reset_) {
				std::ranges::fill(distance_, (std::numeric_limits<Dist>::max)());
				for (auto &p : predecessor_) p = {};
				if constexpr (!uses_heap_marks) settled_.reset();
			} else {
				for (auto v : touched_) {
					distance_[v] = (std::numeric_limits<Dist>::max)();
					predecessor_[v] = {};
					if constexpr (!uses_heap_marks) settled_.reset(v);
				}
			}
			touched_.clear();
			dense_reset_ = false;
			current_ = {none, none, 0};
			exhausted_ = false;
			has_begun_ = false;
			try {
				queue().reset(distance_.size());
			} catch (...) {
				dense_reset_ = true;
				exhausted_ = has_begun_ = true;
				throw;
			}
		}

		constexpr void seed_sources() {
			if (source_ != none)
				seed(source_);
			else
				for (auto s : sources_) seed(s);
		}

		/** @brief Recover the whole reset-and-seed operation without touching the hot loop. */
		constexpr void reseed() {
			try {
				reset();
				seed_sources();
			} catch (...) {
				std::ranges::fill(distance_, (std::numeric_limits<Dist>::max)());
				if constexpr (!uses_heap_marks) settled_.reset();
				dense_reset_ = true;
				current_ = {none, none, 0};
				exhausted_ = has_begun_ = true;
				throw;
			}
		}

		// A draining run keeps its frontier local instead of publishing each yield.
		// Inline the queue operations too; otherwise extraction can remain a call per yield.
		template<bool Finishes, bool RecordsTouches>
#if defined(__GNUC__)
		[[gnu::flatten]]
#endif
		ATL_ALWAYS_INLINE constexpr void advance_run() {
			auto *const distance = distance_.data();
			auto *const predecessors = predecessor_.data();
			auto &heap = queue();
			auto u = current_.vertex;
			auto d = current_.distance;
			do {
				if (u != none) {
					for (detail::edge_scan<Graph, indexes_edges> scan(*g_, u); !scan.exhausted(); scan.advance()) {
						auto &&e = scan.current();
						auto const v = graph::target(e);
						atl_assert(v < distance_.size());
						auto const w = graph::weight(e);
						atl_assert(w >= 0);
						auto const next = Dist(d + Dist(w));
						if (next < distance[v]) {
							if constexpr (RecordsTouches)
								if (distance[v] == (std::numeric_limits<Dist>::max)()) record_touch(v);
							distance[v] = next;
							predecessors[v].parent = u;
							if constexpr (indexes_edges)
								predecessors[v].incoming = scan.index();
							else if constexpr (borrows_edges)
								predecessors[v].incoming = std::addressof(e);
							else
								predecessors[v].incoming.emplace(std::forward<decltype(e)>(e));
							heap.push(next, v);
						}
					}
				}
				u = none;
				while (!static_cast<bool>(std::as_const(heap).empty())) {
					auto const entry = [&] {
						if constexpr (detail::is_radix_dijkstra_heap<std::remove_reference_t<Queue>>)
							return heap.pop_valid([distance](auto const &e) { return e.first == distance[e.second]; });
						else
							return std::optional(heap.pop());
					}();
					if (!entry) break;
					if constexpr (!uses_heap_marks)
						if (!settled_.try_visit(entry->second)) continue;
					u = entry->second;
					d = entry->first;
					break;
				}
				if constexpr (!Finishes) break;
				if constexpr (RecordsTouches) {
					if (dense_reset_) {
						current_.vertex = u;
						current_.distance = d;
						advance_run<Finishes, false>();
						return;
					}
				}
			} while (u != none);
			if (u == none) exhausted_ = true;
			// The parent is read on dereference, so loops that ignore it never load it.
			current_.vertex = u;
			current_.distance = d;
		}

		// Keep sparse logging out of the dense loop's register allocation.
		template<bool Finishes>
#if defined(__GNUC__)
		[[gnu::noinline]]
#endif
		constexpr void advance_sparse() {
			advance_run<Finishes, true>();
		}

		/** @brief Discard partial relaxations without consulting a possibly failed queue. */
#if defined(__GNUC__)
		[[gnu::noinline, gnu::cold]]
#endif
		constexpr void abandon() {
			std::ranges::fill(distance_, (std::numeric_limits<Dist>::max)());
			if constexpr (!uses_heap_marks) settled_.reset();
			dense_reset_ = true;
			current_ = {none, none, 0};
			exhausted_ = has_begun_ = true;
		}

		template<bool Finishes>
		ATL_ALWAYS_INLINE constexpr void advance() {
			try {
				if (dense_reset_) [[likely]]
					advance_run<Finishes, false>();
				else
					advance_sparse<Finishes>();
			} catch (...) {
				abandon();
				throw;
			}
		}

		/** @brief Snapshot state and copy the queue, including when the source borrows it. */
		template<typename OtherQueue>
		constexpr dijkstra_view(dijkstra_view<Graph, Dist, OtherQueue> const &other, detail::nothing)
			: g_(other.g_), distance_(other.distance_),
			  settled_(other.settled_), current_(other.current_), exhausted_(other.exhausted_), heap_(other.queue()),
			  touched_(other.touched_), dense_reset_(other.dense_reset_), sources_(other.sources_),
			  source_(other.source_), has_begun_(other.has_begun_) {
			predecessor_.reserve(other.predecessor_.size());
			for (auto const &entry : other.predecessor_) predecessor_.emplace_back(entry.parent, entry.incoming);
		}

		/** @brief Leave the source empty without touching a transferred or borrowed queue. */
		constexpr void clear_moved() {
			distance_.clear();
			predecessor_.clear();
			touched_.clear();
			sources_.clear();
			source_ = none;
			current_ = {none, none, 0};
			exhausted_ = has_begun_ = true;
			dense_reset_ = false;
		}

		/** @brief Recover a failed queue construction by emptying the source search. */
		static constexpr auto take_heap(dijkstra_view &other) noexcept(std::is_nothrow_move_constructible_v<heap_type>) {
			if constexpr (std::is_nothrow_move_constructible_v<heap_type>)
				return heap_type(std::move(other.heap_));
			else {
				try {
					return heap_type(std::move(other.heap_));
				} catch (...) {
					other.clear_moved();
					throw;
				}
			}
		}

		/** @brief Rebuild the vertex domain when restarting a moved-from search. */
		constexpr void restore_domain() {
			auto const n = checked_count(*g_);
			if (distance_.size() == n) return;
			std::vector<Dist> distances(n, (std::numeric_limits<Dist>::max)());
			std::vector<predecessor> predecessors(n);
			if constexpr (!uses_heap_marks) settled_ = dense_marker(n);
			distance_.swap(distances);
			predecessor_.swap(predecessors);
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
			constexpr explicit iterator(dijkstra_view &search) : search_(std::addressof(search)) {}

			/** @brief Current settlement by value; the parent is read here. @pre Not at end. */
			[[nodiscard]] constexpr value_type operator*() const {
				auto const &c = search_->current_;
				return {c.vertex, search_->predecessor_[c.vertex].parent, c.distance};
			}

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

		/** @brief Views are move-only; use clone() for an independent snapshot. */
		constexpr dijkstra_view(dijkstra_view const &) = delete;
		/** @brief Views are move-only; use clone() for an independent snapshot. */
		constexpr dijkstra_view &operator=(dijkstra_view const &) = delete;

		/** @brief Deep-copy the published state and queue; the returned view owns its queue.
		 * @complexity Linear in retained storage. */
		[[nodiscard]] constexpr auto clone() const
			requires std::copy_constructible<std::remove_reference_t<Queue>> && std::is_copy_constructible_v<stored_edge>
		{
			return dijkstra_view<Graph, Dist, std::remove_reference_t<Queue>>(*this, detail::nothing{});
		}

		/** @brief Transfer storage, leaving an empty, restartable source view. */
		constexpr dijkstra_view(dijkstra_view &&other) noexcept(std::is_nothrow_move_constructible_v<decltype(heap_)>)
			: g_(other.g_), distance_(std::move(other.distance_)), predecessor_(std::move(other.predecessor_)),
			  settled_(std::move(other.settled_)), current_(other.current_), exhausted_(other.exhausted_), heap_(take_heap(other)),
			  touched_(std::move(other.touched_)), dense_reset_(other.dense_reset_),
			  sources_(std::move(other.sources_)), source_(other.source_), has_begun_(other.has_begun_) {
			other.clear_moved();
		}

		/** @brief Transfer storage, leaving an empty, restartable source view. */
		constexpr dijkstra_view &operator=(dijkstra_view &&other) noexcept(std::is_nothrow_move_assignable_v<decltype(heap_)>) {
			if (this != std::addressof(other)) {
				if constexpr (std::is_nothrow_move_assignable_v<decltype(heap_)>)
					heap_ = std::move(other.heap_);
				else {
					try {
						heap_ = std::move(other.heap_);
					} catch (...) {
						clear_moved();
						other.clear_moved();
						throw;
					}
				}
				g_ = other.g_;
				distance_ = std::move(other.distance_);
				predecessor_ = std::move(other.predecessor_);
				settled_ = std::move(other.settled_);
				current_ = other.current_;
				exhausted_ = other.exhausted_;
				touched_ = std::move(other.touched_);
				dense_reset_ = other.dense_reset_;
				sources_ = std::move(other.sources_);
				source_ = other.source_;
				has_begun_ = other.has_begun_;
				other.clear_moved();
			}
			return *this;
		}

		/** @brief Initialize a search from a valid source; no arcs are scanned. */
		constexpr dijkstra_view(Graph const &g, vertex_id source, Queue heap = Queue{})
			: g_(std::addressof(g)), distance_(checked_count(g), (std::numeric_limits<Dist>::max)()),
			  predecessor_(distance_.size()), settled_(uses_heap_marks ? 0 : distance_.size()), heap_(std::forward<Queue>(heap)) {
			queue().reset(distance_.size());
			source_ = source;
			seed(source);
		}

		/** @brief Initialize all supplied sources as roots; duplicates are ignored. */
		template<typename Sources>
			requires vertex_range<Sources const>
		constexpr dijkstra_view(Graph const &g, Sources const &sources, Queue heap = Queue{})
			: g_(std::addressof(g)), distance_(checked_count(g), (std::numeric_limits<Dist>::max)()),
			  predecessor_(distance_.size()), settled_(uses_heap_marks ? 0 : distance_.size()), heap_(std::forward<Queue>(heap)) {
			queue().reset(distance_.size());
			detail::collect_sources(sources, sources_);
			seed_sources();
		}

		/** @brief Start over from the sources, reusing all storage; a moved-from view stays empty. */
		constexpr iterator begin() {
			if (has_begun_) {
				if (source_ == none && sources_.empty()) return iterator(*this);
				reseed();
			}
			has_begun_ = true;
			advance<false>();
			return iterator(*this);
		}

		/** @brief Range from the current settlement, or the start if never begun. */
		[[nodiscard]] constexpr auto rest() {
			if (!has_begun_) {
				has_begun_ = true;
				advance<false>();
			}
			return std::ranges::subrange(iterator(*this), std::default_sentinel);
		}

		/** @brief Reseed in the same storage. */
		constexpr dijkstra_view &restart(vertex_id source) {
			atl_assert(source < graph::vertex_count(*g_));
			restore_domain();
			sources_.clear();
			source_ = source;
			reseed();
			return *this;
		}

		/** @brief Reseed with multiple sources in the same storage.
		 * Source collection failure leaves the search empty.
		 * @pre The replacement range must not read this view while it is being restarted. */
		template<typename Sources>
			requires vertex_range<Sources const>
		constexpr dijkstra_view &restart(Sources const &sources) {
			try {
				detail::collect_sources(sources, sources_);
				restore_domain();
			} catch (...) {
				clear_moved();
				throw;
			}
			source_ = none;
			reseed();
			return *this;
		}

		/** @brief Sentinel for exhaustion. */
		[[nodiscard]] constexpr std::default_sentinel_t end() const { return {}; }

		/** @brief Settle and expand everything remaining. @return This search. */
		constexpr dijkstra_view &finish() & {
			has_begun_ = true;
			if (!exhausted_) advance<true>();
			return *this;
		}

		/**
		 * @brief Finish a temporary search and move it out, so `auto s = dijkstra(g, src).finish();`
		 * moves instead of copying and `auto &s = dijkstra(g, src).finish();` does not compile.
		 * @return The finished search.
		 */
		constexpr dijkstra_view finish() && {
			has_begun_ = true;
			if (!exhausted_) advance<true>();
			return std::move(*this);
		}

		/** @brief Whether v is settled, including roots already yielded. @pre v is valid. @complexity O(1). */
		[[nodiscard]] constexpr bool reachable(vertex_id v) const {
			atl_assert(v < ::atl::graph::vertex_count(*g_));
			if (distance_.empty()) return false;
			if constexpr (uses_heap_marks)
				return distance_[v] != (std::numeric_limits<Dist>::max)() && (exhausted_ || !queue().contains(v));
			else
				return settled_.visited(v);
		}

		/** @brief Exact settled distance, else `std::numeric_limits<Dist>::max()`. @pre v is valid. @complexity O(1). */
		[[nodiscard]] constexpr Dist distance(vertex_id v) const {
			return reachable(v) ? distance_[v] : (std::numeric_limits<Dist>::max)();
		}

		/** @brief Settled predecessor, self for a root, none if unsettled. @pre v is valid. @complexity O(1). */
		[[nodiscard]] constexpr vertex_id parent(vertex_id v) const { return reachable(v) ? predecessor_[v].parent : none; }

		/** @brief The exact arc parent(v) -> v used by this search. @pre v is settled and not a root (asserted). @complexity O(1). */
		[[nodiscard]] constexpr Edge const &edge_to(vertex_id v) const {
			atl_assert(reachable(v) && predecessor_[v].parent != v);
			if constexpr (indexes_edges) {
				auto const &row = graph::out_edges(*g_, predecessor_[v].parent);
				return std::ranges::begin(row)[predecessor_[v].incoming];
			} else {
				if constexpr (!borrows_edges) atl_assert(predecessor_[v].incoming.has_value());
				return *predecessor_[v].incoming;
			}
		}

		/** @brief Source-to-t vertices, or empty if unsettled. @pre t is valid. @complexity O(path length + 1) time/storage. */
		[[nodiscard]] constexpr std::vector<vertex_id> path_to(vertex_id t) const {
			std::vector<vertex_id> path;
			if (!reachable(t)) return path;
			while (predecessor_[t].parent != t) {
				path.push_back(t);
				t = predecessor_[t].parent;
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
				while (predecessor_[t].parent != t) {
					path.push_back(std::cref(edge_to(t)));
					t = predecessor_[t].parent;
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
		return ::atl::graph::dijkstra(g, source, std::forward<Queue>(heap));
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
		return ::atl::graph::dijkstra(g, sources, std::forward<Queue>(heap));
	}
}
