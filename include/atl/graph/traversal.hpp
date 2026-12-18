#pragma once
#include <atl/config.hpp>
#include <atl/ds/flat_hash_set.hpp>
#include <atl/graph/concepts.hpp>
#include <atl/types/alias.hpp>
#include <atl/utils/assert.hpp>
#include <algorithm>
#include <array>
#include <bit>
#include <concepts>
#include <cstddef>
#include <exception>
#include <functional>
#include <iterator>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace atl::graph {
	namespace detail {
		/** @brief Collect source ids using the standard range access protocol. */
		template<typename Sources>
		constexpr void collect_sources(Sources const &sources, std::vector<vertex_id> &result) {
			result.clear();
			auto it = std::ranges::begin(sources);
			auto last = std::ranges::end(sources);
			for (; it != last; ++it) result.push_back(vertex_id(*it));
		}

		struct search_view_test_access;
	}

	/**
	 * @brief One traversal step: the tree edge `parent -> vertex` at @p depth. The
	 * source visits itself (`parent == vertex`, depth 0).
	 */
	struct visit {
		vertex_id vertex; ///< Discovered vertex.
		vertex_id parent; ///< Discovery parent; the source is its own parent.
		uint32 depth;	  ///< Tree distance from the source.
	};

	/**
	 * @brief Visited-state customization for traversals: one primitive,
	 *        `try_visit(v)` — mark v and report whether it was new.
	 *
	 * Traversals use a @ref atl::graph::dense_marker by default; views retain it. Pass your
	 * own marker (by reference, outliving the run) to control the cost model:
	 * an @ref atl::graph::epoch_marker amortizes repeated small traversals over one big
	 * graph to O(reached vertices + scanned edges) each, a
	 * @ref atl::graph::hash_marker traverses implicit graphs with up to 2^32 - 1 vertices,
	 * too many to allocate densely.
	 */
	template<typename M>
	concept visit_marker = requires(M &m, vertex_id v, vertex_id const constant_v) {
		{ m.try_visit(v) } -> std::convertible_to<bool>;
		{ m.try_visit(constant_v) } -> std::convertible_to<bool>;
	};

	/**
	 * @brief Bit flags — the default marker, O(n / 8) storage, O(n / 64) reset.
	 * One bit per vertex reduces flag storage relative to byte marks; cache
	 * effects under random probes are measured in
	 * benchmarks/graph/traversal.cpp, "marker width".
	 */
	class dense_marker {
		friend struct detail::search_view_test_access;
		std::vector<uint64> words_;
		std::size_t size_ = 0;

	public:
		/** @brief Allocate clear marks for @p n vertices. @complexity O(n / 64 + 1) */
		constexpr explicit dense_marker(std::size_t n) : words_(n / 64 + std::size_t(n % 64 != 0), 0), size_(n) {}

		/** @brief Copy the marks independently. */
		constexpr dense_marker(dense_marker const &) = default;
		/** @brief Copy the marks independently. */
		constexpr dense_marker &operator=(dense_marker const &) = default;

		/** @brief Transfer marks, leaving an empty marker. */
		constexpr dense_marker(dense_marker &&other) noexcept
			: words_(std::move(other.words_)), size_(std::exchange(other.size_, 0)) { other.words_.clear(); }

		/** @brief Transfer marks, leaving an empty marker. */
		constexpr dense_marker &operator=(dense_marker &&other) noexcept {
			if (this != std::addressof(other)) {
				words_ = std::move(other.words_);
				size_ = std::exchange(other.size_, 0);
				other.words_.clear();
			}
			return *this;
		}

		/** @brief Mark @p v and return whether it was clear. @pre `v < n` (asserted). @complexity O(1) */
		constexpr bool try_visit(vertex_id v) {
			atl_assert(v < size_);
			uint64 &word = words_[v >> 6];
			uint64 const bit = uint64(1) << (v & 63);
			// Avoid dirtying a cache line on repeated probes.
			if (word & bit) return false;
			word |= bit;
			return true;
		}

		/** @brief Whether @p v is marked. @pre `v < n` (asserted). @complexity O(1) */
		[[nodiscard]] constexpr bool visited(vertex_id v) const {
			atl_assert(v < size_);
			return ((words_[v >> 6] >> (v & 63)) & 1) != 0;
		}

		/** @brief Clear one mark. @pre v is valid. @complexity O(1). */
		constexpr void reset(vertex_id v) {
			atl_assert(v < size_);
			words_[v >> 6] &= ~(uint64(1) << (v & 63));
		}

		/** @brief Clear every bit. @complexity O(n / 64 + 1) */
		constexpr void reset() { std::ranges::fill(words_, uint64(0)); }
	};

	/**
	 * @brief Generation-stamped flags: `next_run()` invalidates every mark in O(1),
	 * so repeated traversals over one graph cost O(reached vertices + scanned edges) each following the
	 * single O(n) allocation — the marker for small-side component races.
	 */
	class epoch_marker {
		friend struct detail::search_view_test_access;
		std::vector<uint32> stamp_;
		uint32 epoch_ = 1;

	public:
		/** @brief Allocate clear stamps for @p n vertices. @complexity O(n) */
		constexpr explicit epoch_marker(std::size_t n) : stamp_(n, 0) {}

		/** @brief Copy the stamps independently. */
		constexpr epoch_marker(epoch_marker const &) = default;
		/** @brief Copy the stamps independently. */
		constexpr epoch_marker &operator=(epoch_marker const &) = default;

		/** @brief Transfer stamps, leaving an empty marker. */
		constexpr epoch_marker(epoch_marker &&other) noexcept
			: stamp_(std::move(other.stamp_)), epoch_(std::exchange(other.epoch_, 1)) { other.stamp_.clear(); }

		/** @brief Transfer stamps, leaving an empty marker. */
		constexpr epoch_marker &operator=(epoch_marker &&other) noexcept {
			if (this != std::addressof(other)) {
				stamp_ = std::move(other.stamp_);
				epoch_ = std::exchange(other.epoch_, 1);
				other.stamp_.clear();
			}
			return *this;
		}

		/** @brief Mark @p v and return whether it was clear. @pre `v < n` (asserted). @complexity O(1) */
		constexpr bool try_visit(vertex_id v) {
			atl_assert(v < stamp_.size());
			if (stamp_[v] == epoch_) return false;
			stamp_[v] = epoch_;
			return true;
		}

		/** @brief Whether @p v is marked. @pre `v < n` (asserted). @complexity O(1) */
		[[nodiscard]] constexpr bool visited(vertex_id v) const {
			atl_assert(v < stamp_.size());
			return stamp_[v] == epoch_;
		}

		/** @brief Forget every mark. O(1) (O(n) once per ~4·10⁹ runs, on epoch wrap). */
		constexpr void next_run() {
			if (++epoch_ == 0) {
				std::ranges::fill(stamp_, uint32(0));
				epoch_ = 1;
			}
		}
	};

	/**
	 * @brief Hash-set marks: O(visited) memory, no dependence on the vertex count —
	 * for implicit graphs over domains up to the full `vertex_id` range
	 * (2^32 - 1 vertices), too large to allocate densely.
	 */
	class hash_marker {
		friend struct detail::search_view_test_access;
		flat_hash_set<vertex_id> seen_;

	public:
		/** @brief Construct empty hash marks. */
		hash_marker() = default;
		/** @brief Copy marks independently. */
		hash_marker(hash_marker const &) = default;
		/** @brief Copy marks independently. */
		hash_marker &operator=(hash_marker const &) = default;

		/** @brief Transfer marks, leaving an empty, reusable marker. */
		hash_marker(hash_marker &&other) noexcept : seen_(std::move(other.seen_)) { other.seen_ = {}; }

		/** @brief Transfer marks, leaving an empty, reusable marker. */
		hash_marker &operator=(hash_marker &&other) noexcept {
			if (this != std::addressof(other)) {
				seen_ = std::move(other.seen_);
				other.seen_ = {};
			}
			return *this;
		}

		/** @brief Mark @p v and return whether it was new.
		 * @complexity Expected amortized O(1), worst-case O(marked vertices).
		 * @note Not constexpr (the hash table uses runtime allocation).
		 */
		bool try_visit(vertex_id v) { return seen_.insert(v); }

		/** @brief Whether @p v is marked. @complexity Expected O(1), worst-case O(marked vertices).
		 * @note Not constexpr (queries the runtime hash table).
		 */
		[[nodiscard]] bool visited(vertex_id v) const { return seen_.contains(v); }

		/** @brief Clear all marks. @complexity O(table capacity).
		 * @note Not constexpr (mutates the runtime hash table).
		 */
		void clear() { seen_.clear(); }
	};

	namespace detail {
		struct nothing {};
		struct search_view_test_access;

		template<adjacency_graph Graph>
		inline constexpr bool has_edges_by_reference =
			std::is_lvalue_reference_v<decltype(graph::out_edges(std::declval<Graph const &>(), vertex_id{}))>;

		/**
		 * @brief What the lazy views and the visit functions need beyond
		 *        adjacency_graph: reference-returning out_edges may be any
		 *        forward range (iterator positions are stable);
		 *        prvalue-returning out_edges must be random-access and sized
		 *        (positions are indices into retained row storage).
		 */
		template<typename Graph>
		concept scannable_graph =
			adjacency_graph<Graph>
			&& ((has_edges_by_reference<Graph> && std::ranges::forward_range<out_edges_t<Graph> const>)
				|| (std::ranges::random_access_range<out_edges_t<Graph> const>
					&& std::ranges::sized_range<out_edges_t<Graph> const>
					&& (has_edges_by_reference<Graph>
						|| (std::default_initializable<out_edges_t<Graph>>
							&& std::assignable_from<out_edges_t<Graph> &, out_edges_t<Graph>>))));

		/** @brief Random-access const rows support a compact resumable index. */
		template<adjacency_graph Graph>
		inline constexpr bool has_indexable_edges =
			std::ranges::random_access_range<out_edges_t<Graph> const> && std::ranges::sized_range<out_edges_t<Graph> const>;

		/**
		 * @brief What a paused scan must remember to resume — the part stored
		 *        in traversal frames, so it must survive its frame moving
		 *        (stack / queue reallocation).
		 *
		 * When `out_edges` returns a reference, its iterators point into the
		 * graph's own storage and stay valid whatever the frame does — so the
		 * position is the iterator itself (plus the running edge index for
		 * event coordinates) — or, when @p PrefersIndex and the range is
		 * random-access and sized (see `has_indexable_edges`), a bare
		 * index — and *any forward range* qualifies: `set`, `map`,
		 * `list` adjacency all work. When it returns a prvalue, the range must
		 * remain owned across pauses and iterators into it would dangle on move
		 * (inline-storage ranges, self-referencing views) — the position is an
		 * index, and the range must be random-access + sized.
		 */
		template<scannable_graph Graph, bool PrefersIndex = false>
		struct scan_position {
			struct by_iterator {
				std::ranges::iterator_t<out_edges_t<Graph> const> it{};
				uint32 edge_index = 0;
			};

			using type = std::conditional_t<has_edges_by_reference<Graph> && !(PrefersIndex && has_indexable_edges<Graph>),
											by_iterator, uint32>;
		};

		template<scannable_graph Graph, bool PrefersIndex = false>
		using scan_position_t = typename scan_position<Graph, PrefersIndex>::type;

		/**
		 * @brief Resumable scan over one vertex's out-edges; construct fresh or
		 *        from a saved `scan_position_t`, read the position back with
		 *        `pos()`.
		 * @tparam PrefersIndex Resume reference-returning random-access ranges
		 *         from an index rather than an iterator (see
		 *         `has_indexable_edges`).
		 */
		template<scannable_graph Graph, bool PrefersIndex = false>
		struct edge_scan {
			using position = scan_position_t<Graph, PrefersIndex>;
			static constexpr bool is_by_reference = has_edges_by_reference<Graph>;
			static constexpr bool is_iterator_mode = is_by_reference && !(PrefersIndex && has_indexable_edges<Graph>);

			[[no_unique_address]] std::conditional_t<
				is_iterator_mode, out_edges_t<Graph> const *,
				std::conditional_t<is_by_reference, std::ranges::iterator_t<out_edges_t<Graph> const>, out_edges_t<Graph>>>
				edges{};
			[[no_unique_address]] std::conditional_t<is_iterator_mode, std::ranges::sentinel_t<out_edges_t<Graph> const>,
													 uint32>
				last{};
			position at{};

			edge_scan() = default;

			constexpr edge_scan(Graph const &g, vertex_id u) : edge_scan(g, u, position{}) {
				if constexpr (is_iterator_mode) at.it = std::ranges::begin(*edges);
			}

			constexpr edge_scan(Graph const &g, vertex_id u, position resume) : at(resume) {
				if constexpr (is_iterator_mode) {
					edges = std::addressof(graph::out_edges(g, u));
					last = std::ranges::end(*edges);
				} else if constexpr (is_by_reference) {
					auto const &range = graph::out_edges(g, u);
					atl_assert(std::ranges::size(range) <= none);
					edges = std::ranges::begin(range);
					last = uint32(std::ranges::size(range));
				} else {
					edges = graph::out_edges(g, u);
					atl_assert(std::ranges::size(edges) <= none);
					last = uint32(std::ranges::size(edges));
				}
			}

			/**
			 * @brief The position a fresh scan of @p u starts from — for index mode
			 * this is free (no out_edges call).
			 */
			[[nodiscard]] static constexpr position initial(Graph const &g, vertex_id u) {
				if constexpr (is_iterator_mode)
					return {std::ranges::begin(graph::out_edges(g, u)), 0};
				else
					return {};
			}

			[[nodiscard]] constexpr bool exhausted() const {
				if constexpr (is_iterator_mode)
					return at.it == last;
				else
					return at == last;
			}

			/** @brief The edge at the scan position. @pre `!exhausted()` */
			[[nodiscard]] constexpr decltype(auto) current() const {
				if constexpr (is_iterator_mode)
					return *at.it;
				else if constexpr (is_by_reference)
					return edges[at];
				else
					return std::ranges::begin(edges)[at];
			}

			/** @brief The scan position's edge index (the `k` of event coordinates). */
			[[nodiscard]] constexpr uint32 index() const {
				if constexpr (is_iterator_mode)
					return at.edge_index;
				else
					return at;
			}

			constexpr void advance() {
				if constexpr (is_iterator_mode) {
					++at.it;
					++at.edge_index;
				} else {
					++at;
				}
			}

			[[nodiscard]] constexpr position const &pos() const { return at; }
		};

		/** @brief Retain expensive generated rows; trivial indexable rows regenerate on resumption. */
		template<scannable_graph Graph>
		inline constexpr bool retains_dfs_rows = !has_edges_by_reference<Graph>
											  && !std::ranges::borrowed_range<out_edges_t<Graph>>
											  && std::is_move_constructible_v<out_edges_t<Graph>>
											  && !(std::is_trivially_copyable_v<out_edges_t<Graph>> && has_indexable_edges<Graph>);

		/** @brief Index into a separately owned generated row; never caches an iterator into inline storage. */
		template<scannable_graph Graph>
		struct generated_row_scan {
			out_edges_t<Graph> const *edges;
			uint32 at, last;

			constexpr bool exhausted() const { return at == last; }

			constexpr decltype(auto) current() const { return std::ranges::begin(*edges)[at]; }

			constexpr uint32 index() const { return at; }

			constexpr void advance() { ++at; }

			constexpr uint32 pos() const { return at; }
		};

		// A user-defined copy constructor's body is not checked by the standard traits.
		// Be conservative for opaque rows, and inspect vector/array elements recursively.
		template<typename T>
		struct dfs_row_copyable : std::bool_constant<std::is_trivially_copy_constructible_v<T>> {};

		template<typename T, typename Allocator>
		struct dfs_row_copyable<std::vector<T, Allocator>> : dfs_row_copyable<T> {};

		template<typename T, std::size_t Size>
		struct dfs_row_copyable<std::array<T, Size>> : dfs_row_copyable<T> {};

		/**
		 * @brief Stable generated-row slots in geometric blocks, reused across siblings and runs.
		 * Only path rows are live; allocated slot capacity is retained. Pool growth takes
		 * O(log depth) allocations and never moves a live row. Stored/borrowed, trivial indexable and non-movable generated rows keep their original scans.
		 */
		template<scannable_graph Graph, bool Retains = retains_dfs_rows<Graph>>
		struct dfs_rows {
			constexpr void trim(std::size_t) {}

			template<bool PrefersIndex = false>
			constexpr auto scan(Graph const &g, vertex_id v, scan_position_t<Graph, PrefersIndex> at, std::size_t) {
				return edge_scan<Graph, PrefersIndex>(g, v, at);
			}
		};

		template<scannable_graph Graph>
		struct dfs_rows<Graph, true> {
			using row_type = out_edges_t<Graph>;

			// A library wrapper constructs the row directly, without a move or a
			// class-specific allocation function, including during constant evaluation.
			struct owned_row {
				row_type value;

				constexpr owned_row(Graph const &g, vertex_id v) : value(graph::out_edges(g, v)) {}

				constexpr explicit owned_row(row_type const &source) : value(source) {}
			};

			struct entry {
				std::optional<owned_row> row;
				vertex_id v = none;
				uint32 last = 0;
			};

			Graph const *graph = nullptr;
			std::vector<std::unique_ptr<entry[]>> blocks;
			std::size_t length = 0;
			entry const *active = nullptr;

			dfs_rows() = default;

			constexpr dfs_rows(dfs_rows &&other) noexcept
				: graph(other.graph), blocks(std::move(other.blocks)), length(std::exchange(other.length, 0)), active(std::exchange(other.active, nullptr)) {}

			constexpr dfs_rows &operator=(dfs_rows &&other) noexcept {
				blocks = std::move(other.blocks);
				graph = other.graph;
				length = std::exchange(other.length, 0);
				active = std::exchange(other.active, nullptr);
				return *this;
			}

			constexpr entry &slot(std::size_t depth) const {
				auto const block = static_cast<std::size_t>(std::bit_width(depth + 1) - 1);
				return blocks[block][depth + 1 - (std::size_t(1) << block)];
			}

#if defined(__GNUC__)
			[[gnu::noinline, gnu::cold]]
#endif
			constexpr void add_block(std::size_t block) {
				blocks.push_back(std::make_unique<entry[]>(std::size_t(1) << block));
			}

			ATL_ALWAYS_INLINE constexpr entry &acquire(std::size_t depth) {
				auto const block = static_cast<std::size_t>(std::bit_width(depth + 1) - 1);
				if (block == blocks.size()) add_block(block);
				return slot(depth);
			}

			/** @brief Container copy traits alone can lie, e.g. vector<unique_ptr<T>>. */
			constexpr dfs_rows(dfs_rows const &other) : graph(other.graph) {
				for (; length < other.length; ++length) {
					auto const &source = other.slot(length);
					auto &destination = acquire(length);
					if constexpr (dfs_row_copyable<row_type>::value)
						destination.row.emplace(std::as_const(source.row->value));
					else
						destination.row.emplace(*graph, source.v);
					destination.v = source.v;
					destination.last = source.last;
					active = std::addressof(destination);
				}
			}

			ATL_ALWAYS_INLINE constexpr void trim(std::size_t count) {
				if (length <= count) return;
				if constexpr (std::is_trivially_destructible_v<row_type>)
					length = count; // Trivial slot contents can be overwritten on reuse.
				else
					while (length > count) slot(--length).row.reset();
				active = length ? std::addressof(slot(length - 1)) : nullptr;
			}

			ATL_ALWAYS_INLINE constexpr row_type const &get(Graph const &g, vertex_id v, std::size_t depth) {
				graph = std::addressof(g);
				trim(depth + 1);
				atl_assert(depth <= length);
				if (depth == length) {
					auto &item = acquire(depth);
					item.row.emplace(g, v);
					try {
						auto const count = std::ranges::size(item.row->value);
						atl_assert(count <= none);
						item.last = static_cast<uint32>(count);
					} catch (...) {
						item.row.reset();
						throw;
					}
					item.v = v;
					++length;
					active = std::addressof(item);
				}
				return active->row->value;
			}

			constexpr row_type const &back() const { return active->row->value; }

			constexpr uint32 back_size() const { return active->last; }

			template<bool PrefersIndex = false>
			constexpr auto scan(Graph const &g, vertex_id v, scan_position_t<Graph, PrefersIndex> at, std::size_t depth) {
				auto const &row = get(g, v, depth);
				return generated_row_scan<Graph>{std::addressof(row), at, back_size()};
			}
		};

		/** @brief Stable contiguous rows can be paused using only a pointer pair. */
		template<scannable_graph Graph>
		struct contiguous_scan {
			using pointer = decltype(std::ranges::data(std::declval<out_edges_t<Graph> const &>()));
			pointer next{};
			pointer last{};

			contiguous_scan() = default;

			constexpr contiguous_scan(Graph const &g, vertex_id u) {
				auto const &row = graph::out_edges(g, u);
				atl_assert(std::ranges::size(row) <= none);
				next = std::ranges::data(row);
				last = next + std::ranges::size(row);
			}

			[[nodiscard]] constexpr bool exhausted() const { return next == last; }

			[[nodiscard]] constexpr decltype(auto) current() const { return *next; }

			constexpr void advance() { ++next; }
		};

		template<scannable_graph Graph>
		using traversal_scan = std::conditional_t<
			std::ranges::contiguous_range<out_edges_t<Graph> const>
				&& std::ranges::sized_range<out_edges_t<Graph> const>
				&& (has_edges_by_reference<Graph> || std::ranges::borrowed_range<out_edges_t<Graph>>),
			contiguous_scan<Graph>, edge_scan<Graph, true>>;

		/**
		 * @brief Marker storage for a traversal iterator: an owned dense_marker
		 *        when the caller passed none (Marker = void), else a pointer to
		 *        theirs.
		 */
		template<typename Marker>
			requires(std::is_void_v<Marker> || visit_marker<Marker>)
		struct marks_of {
			static constexpr bool owns_marker = std::is_void_v<Marker>;
			[[no_unique_address]] std::conditional_t<owns_marker, dense_marker, nothing> owned_marker;
			[[no_unique_address]] std::conditional_t<owns_marker, nothing, Marker *> external_marker;

			[[nodiscard]] constexpr auto &get() {
				if constexpr (owns_marker)
					return owned_marker;
				else
					return *external_marker;
			}

			[[nodiscard]] constexpr auto &get() const {
				if constexpr (owns_marker)
					return owned_marker;
				else
					return std::as_const(*external_marker);
			}
		};
	}

	/**
	 * @brief Breadth-first traversal as a lazy range: yields each reachable
	 *        vertex exactly once, in nondecreasing depth order, as a
	 *        @ref atl::graph::visit. For unweighted graphs `depth` is the shortest
	 *        distance; with several sources, the distance to the nearest one. With prepopulated
	 * external marks, these statements apply to the search with marked vertices blocked.
	 *
	 * `operator++` is **edge-granular**: it scans forward only until the next
	 * undiscovered vertex — O(K + reached vertices + scanned edges) over a full run,
	 * where K counts supplied sources, including duplicates (K = 1 for a single source).
	 * Breaking immediately after the k-th visit performs no further increment.
	 * Fully consuming `| std::views::take(k)` increments the underlying iterator
	 * after the k-th visit: it may scan through several adjacency rows until
	 * discovering and marking one additional vertex, or exhaust the traversal.
	 * For k = 0, begin() still initializes the traversal and may mark a source.
	 *
	 * The view refers to the graph. A C++23 range-for over `bfs(temporary_graph, s)`
	 * keeps that temporary graph alive through the loop. Storing the view beyond
	 * that full-expression leaves a dangling graph reference. Otherwise the graph
	 * must outlive use of the view and its iterators; adjacency order and storage
	 * stay unchanged. Dereferencing yields a visit by value; `auto` and
	 * `auto const &` loop variables work, while `auto &` does not. Targets are in
	 * `[0, vertex_count(g))`, vertex count is at most `none`, and each row has at most `none` edges.
	 * Graph access is assumed O(1); regenerating rows adds its own cost.
	 * O(K + reached vertices) storage for copied sources, pending seeds and the
	 * queue, plus the marker; construction copies K ids in O(K) time. An owned
	 * dense marker adds O(n / 64 + 1) initialization time and words and O(n)
	 * reserved queue capacity. No recursion.
	 * Each `begin()` starts over from the sources using retained storage.
	 * Iterators borrow the view and yield values. Copying an iterator shares its
	 * single-pass position; moving transfers it. An unshared iterator keeps a
	 * private cursor and publishes it on destruction, including after `break`.
	 * Before calling `begin()`, `rest()`, `finish()`, `restart()`, or cloning,
	 * moving or assigning the view, destroy that iterator or copy it to enable
	 * shared iteration (asserted). Thus nested resumption requires an iterator
	 * copy first. `begin()` and `restart()` invalidate all iterators; destroying
	 * an invalidated iterator is harmless. `clone()` copies its published
	 * position, sources, frontier and owned marks; external marks remain borrowed.
	 * Views are move-only; moving or assigning invalidates affected iterators.
	 * Moved-from views are empty and restartable on the same graph. Reseeding
	 * provides the basic exception guarantee; a successful restart restores fresh
	 * owned marks. External marks persist even when a run throws.
	 * Keep the view alive until its iterators are destroyed. `reachable()` may be
	 * called during iteration.
	 * `rest()` includes the current yield; increment a kept iterator to skip it.
	 * `finish()` consumes what remains. Owned marks are cleared through the previous
	 * queue for sparse runs, or by clearing all words for dense runs; the first begin pays no reset. An external
	 * @ref atl::graph::visit_marker (see `bfs(g, s, marker)`) is used as-is, so its
	 * already-visited vertices are silently skipped and the marks it gains
	 * remain for the caller — the substrate for component races. If initial seeding
	 * throws, retained state is discarded and initialization can be retried; caller-owned
	 * marks already set remain marked, so retrying skips those sources unless the
	 * caller clears their marks first.
	 */
	template<detail::scannable_graph Graph, typename Marker = void>
		requires(std::is_void_v<Marker> || visit_marker<Marker>)
	class bfs_view : public std::ranges::view_interface<bfs_view<Graph, Marker>> {
		static constexpr bool owns_marks = std::is_void_v<Marker>;
		/**
		 * @brief Marker in signatures — a placeholder when Marker is void, so no
		 * `void&` is ever formed (the constrained overloads are gone anyway).
		 */
		using marker_param = std::conditional_t<owns_marks, detail::nothing, Marker>;

	public:
		/** @brief Single-pass cursor sharing the view's current position. */
		class iterator;

	private:
		/** @brief Retained queue and scan storage. */
		class state;

		/** @brief Non-owning queue descriptor, copied with the scan into a local iterator. */
		class queue_cursor {
			friend class bfs_view;
			friend class state;
			friend class iterator;
			friend struct detail::search_view_test_access;
			vertex_id *data_ = nullptr; ///< Allocation owned by retained state.
			std::size_t size_ = 0;		///< Number of discovered vertices.
			std::size_t capacity_ = 0;	///< Allocated vertex slots.

		public:
			/** @brief Queue allocation. */
			constexpr vertex_id *data() const { return data_; }

			/** @brief Number of queued vertices. */
			constexpr std::size_t size() const { return size_; }

			/** @brief Number of reserved vertex slots. */
			constexpr std::size_t capacity() const { return capacity_; }

			/** @brief First queued vertex. */
			constexpr vertex_id *begin() const { return data_; }

			/** @brief End of initialized queue entries. */
			constexpr vertex_id *end() const { return size_ ? data_ + size_ : data_; }

			/** @brief Read a queued vertex. */
			constexpr vertex_id operator[](std::size_t i) const { return data_[i]; }

			/** @brief Forget discoveries while retaining storage. */
			constexpr void clear() { size_ = 0; }

/** @brief Replace an allocation, preserving its discovered vertices. */
#if defined(__GNUC__)
			[[gnu::noinline, gnu::malloc]]
#elif defined(_MSC_VER)
			__declspec(noinline)
#endif
			static constexpr vertex_id *grow(vertex_id *previous, std::size_t size, std::size_t capacity) {
				auto *replacement = new vertex_id[capacity];
				for (std::size_t i = 0; i < size; ++i) replacement[i] = previous[i];
				delete[] previous;
				return replacement;
			}

			/** @brief Cold growth result; failures are rethrown after cursor write-back. */
			struct growth_result {
				vertex_id *data;		  ///< Replacement allocation, or null on failure.
				std::exception_ptr error; ///< Original allocation exception, if any.
			};

			/** @brief Catch allocation failure so only the cold caller must flush its cursor. */
#if defined(__GNUC__)
			[[gnu::noinline, gnu::cold]]
#elif defined(_MSC_VER)
			__declspec(noinline)
#endif
			static growth_result try_grow(vertex_id *previous, std::size_t size, std::size_t capacity) noexcept {
				try {
					return {grow(previous, size, capacity), {}};
				} catch (...) {
					return {nullptr, std::current_exception()};
				}
			}

			/** @brief Reserve queue storage without exposing the cursor to the allocator. */
			ATL_ALWAYS_INLINE constexpr void reserve(std::size_t capacity) {
				if (capacity > capacity_) {
					data_ = grow(data_, size_, capacity);
					capacity_ = capacity;
				}
			}

			/**
			 * @brief Append a newly marked vertex. Owned marks admit at most n
			 * discoveries into the n slots reserved by seed(); only external
			 * markers need geometric growth. Keeping that potentially throwing
			 * path out of owned iteration lets its cursor stay in registers.
			 */
			ATL_ALWAYS_INLINE constexpr void push_back(vertex_id v) {
				if constexpr (!owns_marks) {
					if (size_ == capacity_) [[unlikely]] {
						auto const capacity = capacity_ == 0 ? 1 : (capacity_ <= std::size_t(none) / 2 ? capacity_ * 2 : std::size_t(none));
						data_ = grow(data_, size_, capacity);
						capacity_ = capacity;
					}
				}
				atl_assert(size_ < capacity_);
				data_[size_++] = v;
			}
		};

		/** @brief Keep owned contiguous rows outside the private cursor so row access cannot alias its indices. */
		static constexpr bool retains_row = !detail::has_edges_by_reference<Graph>
										 && !std::ranges::borrowed_range<out_edges_t<Graph>>
										 && std::ranges::contiguous_range<out_edges_t<Graph> const>;

		/** @brief Index cursor kept separate from the retained generated row. */
		struct generated_scan {
			uint32 next = 0; ///< Index of the next edge.
			uint32 last = 0; ///< Number of edges in the retained row.

			/** @brief Whether the retained row is exhausted. */
			[[nodiscard]] constexpr bool exhausted() const { return next == last; }

			/** @brief Consume the current edge. */
			constexpr void advance() { ++next; }
		};

		/** @brief Scan representation selected without changing stored-row scans. */
		using scan_type = std::conditional_t<retains_row, generated_scan, detail::traversal_scan<Graph>>;
		/** @brief Only owned contiguous rows need separate stable storage. */
		using row_type = std::conditional_t<retains_row, out_edges_t<Graph>, detail::nothing>;
		/** @brief Cloning a view also copies its retained generated row. */
		static constexpr bool copyable_cursor = std::is_copy_constructible_v<scan_type> && std::is_copy_constructible_v<row_type>;

		/** @brief Working descriptor; ownership flags reuse its existing padding. */
		class cursor {
			friend class bfs_view;
			friend class state;
			friend class iterator;
			friend struct detail::search_view_test_access;
			uint32 scan_ = 0;	   ///< Queue row being expanded.
			uint32 level_end_ = 0; ///< First row of the next level.
			uint32 depth_ = 0;	   ///< Depth of the current discovery.
			bool is_done_ = false; ///< Whether traversal has exhausted the queue.
			bool seeding_ = true;  ///< Whether remaining sources precede row expansion.
			bool active_ = false;  ///< Private ownership, in retained state or an iterator.
			bool shared_ = false;  ///< Retained sharing flag; unused by private descriptors.
			scan_type edges_;	   ///< Resumable scan of the current row.
			queue_cursor order_;   ///< Working queue descriptor.

		public:
			/** @brief Transfer working fields, leaving ownership flags unchanged. */
			ATL_ALWAYS_INLINE constexpr void take(cursor &&other) noexcept(std::is_nothrow_move_assignable_v<scan_type>) {
				scan_ = other.scan_;
				level_end_ = other.level_end_;
				depth_ = other.depth_;
				is_done_ = other.is_done_;
				seeding_ = other.seeding_;
				edges_ = std::move(other.edges_);
				order_ = other.order_;
			}

			/** @brief Reconstruct the current discovery metadata. */
			constexpr visit read() const {
				return read(order_[order_.size() - 1]);
			}

			/** @brief Reconstruct metadata using an iterator's cached discovery. */
			constexpr visit read(vertex_id current) const {
				// External generated-row runs enter expansion immediately, but their
				// initial queue entry still yields the source at depth zero. Stored rows
				// retain the seed phase so their metadata needs only that flag.
				bool const is_seed = seeding_ || (!owns_marks && retains_row && scan_ == 0 && order_.size() == 1);
				return {current, is_seed ? current : order_[scan_], is_seed ? 0 : depth_};
			}
		};

		/** @brief Retained traversal state, with capacity reused between runs. */
		class state : public cursor {
			friend class bfs_view;
			friend struct detail::search_view_test_access;
			friend class iterator;
			using cursor::active_;
			using cursor::depth_;
			using cursor::edges_;
			using cursor::is_done_;
			using cursor::level_end_;
			using cursor::order_;
			using cursor::scan_;
			using cursor::shared_;
			Graph const *g_ = nullptr;
			std::size_t cursors_ = 0; ///< Valid borrowing iterators in this run.

			/** @brief Copy a published cursor; private iteration must have ended. */
			static constexpr cursor const &published(state const &other) {
				atl_assert(!other.active_);
				return static_cast<cursor const &>(other);
			}

			/** @brief Transfer a published cursor; private iteration must have ended. */
			static constexpr cursor &published(state &other) {
				atl_assert(!other.active_);
				return static_cast<cursor &>(other);
			}

			std::vector<vertex_id> pending_;
			[[no_unique_address]] detail::marks_of<Marker> marks_;

			/** @brief Stable row owner, placed after metadata to isolate indexed generation from cached pointers. */
			[[no_unique_address]] row_type generated_{};

			/** @brief Convert a deferred generator call directly into its final row storage. */
			struct row_factory {
				Graph const &graph; ///< Graph supplying the generated row.
				vertex_id vertex;	///< Vertex whose adjacency is generated.

				/** @brief Materialize the row with guaranteed copy elision. */
				constexpr explicit operator row_type() const { return graph::out_edges(graph, vertex); }
			};

			/** @brief Generate into retained storage and reset its working indices. */
			ATL_ALWAYS_INLINE constexpr void reset_scan(cursor &work, vertex_id u) {
				if constexpr (retains_row) {
					if constexpr (std::is_trivially_copyable_v<row_type> && std::is_nothrow_default_constructible_v<row_type>) {
						/** @brief Restore a live empty row if generation throws during reconstruction. */
						struct rollback {
							row_type &row;		   ///< Storage whose lifetime is being replaced.
							bool complete = false; ///< Whether direct row construction succeeded.

							/** @brief Keep retained storage destructible after an exception. */
							ATL_ALWAYS_INLINE constexpr ~rollback() {
								if (!complete) std::construct_at(std::addressof(row));
							}
						} guard{generated_};

						std::destroy_at(std::addressof(generated_));
						std::construct_at(std::addressof(generated_), row_factory{*g_, u});
						guard.complete = true;
					} else
						generated_ = graph::out_edges(*g_, u);
					atl_assert(std::ranges::size(generated_) <= none);
					work.edges_ = {0, static_cast<uint32>(std::ranges::size(generated_))};
				}
			}

			/** @brief Read the working scan's current edge. */
			ATL_ALWAYS_INLINE constexpr decltype(auto) current_edge(cursor const &work) const {
				if constexpr (retains_row)
					return std::ranges::begin(std::as_const(generated_))[work.edges_.next];
				else
					return work.edges_.current();
			}

			ATL_ALWAYS_INLINE constexpr void seed(std::span<vertex_id const> sources) {
				atl_assert(graph::vertex_count(*g_) <= none);
				for ([[maybe_unused]] vertex_id const s : sources) atl_assert(s < graph::vertex_count(*g_));
				std::size_t first = 0;
				while (first < sources.size() && !static_cast<bool>(marks_.get().try_visit(sources[first]))) ++first;
				if (first == sources.size()) {
					if constexpr (!owns_marks && retains_row) this->seeding_ = false;
					is_done_ = true;
					return;
				}
				if (first + 1 < sources.size())
					pending_.assign(sources.rbegin(), sources.rend() - std::ptrdiff_t(first + 1));
				if constexpr (owns_marks) order_.reserve(graph::vertex_count(*g_));
				order_.push_back(sources[first]);
				if constexpr (retains_row) {
					// Keep the one-time seed assignment separate: direct reconstruction
					// here obscures the initial cursor constants in generated code.
					generated_ = graph::out_edges(*g_, sources[first]);
					atl_assert(std::ranges::size(generated_) <= none);
					edges_ = {0, static_cast<uint32>(std::ranges::size(generated_))};
				} else
					edges_ = detail::traversal_scan<Graph>(*g_, sources[first]);
				if constexpr (!owns_marks && retains_row) {
					// Publish the phase after callbacks, including on the already-marked path.
					this->seeding_ = first + 1 < sources.size();
					is_done_ = false;
					scan_ = 0;
					depth_ = this->seeding_ ? 0 : 1;
					level_end_ = this->seeding_ ? 0 : static_cast<uint32>(order_.size());
				}
			}

			constexpr void reset(std::span<vertex_id const> sources) {
				atl_assert(!active_);
				active_ = shared_ = false;
				cursors_ = 0;
				if constexpr (owns_marks) {
					if (order_.size() > graph::vertex_count(*g_) / 64)
						marks_.get().reset();
					else
						for (auto v : order_) marks_.get().reset(v);
				}
				order_.clear();
				pending_.clear();
				scan_ = level_end_ = depth_ = 0;
				is_done_ = false;
				this->seeding_ = true;
				seed(sources);
			}

		public:
			/** @brief Empty retained storage; allocation is deferred until the first run. */
			constexpr state()
				requires(owns_marks)
				: marks_{.owned_marker = dense_marker(0), .external_marker = {}} {}

			/** @brief Empty retained storage for a caller-owned marker. */
			constexpr state()
				requires(!owns_marks)
				: marks_{.owned_marker = {}, .external_marker = nullptr} {}

			/** @brief Copy published retained storage independently. */
			constexpr state(state const &other)
				requires(copyable_cursor)
				: cursor(published(other)),
				  g_(other.g_), pending_(other.pending_), marks_(other.marks_), generated_(other.generated_) {
				active_ = shared_ = false;
				auto const source = order_;
				order_ = {};
				order_.reserve(source.capacity_);
				for (auto v : source) order_.push_back(v);
			}

			/** @brief Transfer storage; existing iterators into the source are invalidated. */
			constexpr state(state &&other) noexcept(std::is_nothrow_move_constructible_v<cursor>
													&& std::is_nothrow_move_constructible_v<row_type> && std::is_nothrow_move_constructible_v<detail::marks_of<Marker>>)
				: cursor(std::move(published(other))),
				  g_(other.g_), pending_(std::move(other.pending_)), marks_(std::move(other.marks_)), generated_(std::move(other.generated_)) {
				active_ = shared_ = false;
				other.active_ = other.shared_ = false;
				other.cursors_ = 0;
				other.order_ = {};
			}

			/** @brief Replace the position with an independent copy. */
			constexpr state &operator=(state const &other)
				requires(copyable_cursor)
			{
				atl_assert(!active_ && !other.active_);
				if (this != std::addressof(other)) {
					state replacement(other);
					*this = std::move(replacement);
				}
				return *this;
			}

			/** @brief Transfer retained storage and invalidate existing cursors. */
			constexpr state &operator=(state &&other) noexcept(std::is_nothrow_move_assignable_v<scan_type>
															   && std::is_nothrow_move_assignable_v<row_type> && std::is_nothrow_move_assignable_v<detail::marks_of<Marker>>) {
				atl_assert(!active_ && !other.active_);
				if (this != std::addressof(other)) {
					auto *previous = order_.data_;
					if constexpr (retains_row) generated_ = std::move(other.generated_);
					// A throwing row move leaves the queue owned here.
					static_cast<cursor &>(*this).take(std::move(static_cast<cursor &>(other)));
					other.order_ = {};
					delete[] previous;
					g_ = other.g_;
					pending_ = std::move(other.pending_);
					marks_ = std::move(other.marks_);
					active_ = other.active_ = false;
					shared_ = other.shared_ = false;
					cursors_ = other.cursors_ = 0;
				}
				return *this;
			}

			/** @brief Release the retained queue; iterators must no longer be in use. */
			ATL_ALWAYS_INLINE constexpr ~state() {
				atl_assert(!active_);
				delete[] order_.data_;
			}
		};

		std::optional<state> state_;
		uint64 run_ = 0; ///< Monotonic iterator generation, surviving retained-state replacement.
		Graph const *g_;
		/** @brief The seeds of a multi-source view; empty for a single source. */
		std::vector<vertex_id> sources_;
		/** @brief The seed of a single-source view, held inline: no allocation per view. */
		vertex_id source_ = none;
		[[no_unique_address]] std::conditional_t<owns_marks, detail::nothing, Marker *> marker_{};

		/**
		 * @brief The seeds: `sources_`, else the inline source (`none` marks an
		 * empty multi-source view).
		 */
		[[nodiscard]] constexpr std::span<vertex_id const> seeds() const {
			if (!sources_.empty()) return sources_;
			if (source_ == none) return {};
			return {std::addressof(source_), 1};
		}

		bool has_begun_ = false;
		friend struct detail::search_view_test_access;

		ATL_ALWAYS_INLINE constexpr void start() {
			auto const run = run_;
			state_.emplace();

			/** @brief Discard incomplete initialization while preserving the original exception. */
			struct rollback {
				bfs_view &owner;	   ///< View whose initial state is being seeded.
				bool complete = false; ///< Whether seeding completed successfully.

				/** @brief Release incomplete state during unwinding. */
				ATL_ALWAYS_INLINE constexpr ~rollback() {
					if (!complete) owner.state_.reset();
				}
			} guard{*this};

			state_->g_ = g_;
			if constexpr (owns_marks)
				state_->marks_.owned_marker = dense_marker(graph::vertex_count(*g_));
			else
				state_->marks_.external_marker = marker_;
			state_->seed(seeds());
			// Republish the unchanged generation after callbacks so fresh iteration can keep it constant.
			run_ = run;
			guard.complete = true;
		}

		/** @brief Construct an explicit snapshot without enabling implicit view copies. */
		constexpr bfs_view(bfs_view const &other, detail::nothing)
			: state_(other.state_), g_(other.g_), sources_(other.sources_), source_(other.source_),
			  marker_(other.marker_), has_begun_(other.has_begun_) {}

		/** @brief Discard incomplete reseeding so the next start has fresh owned marks. */
		constexpr void reseed() {
			try {
				state_->reset(seeds());
			} catch (...) {
				state_.reset();
				has_begun_ = false;
				throw;
			}
		}

		/** @brief Leave the moved-from view empty while preserving its graph and external marker. */
		constexpr void clear_moved() {
			state_.reset();
			sources_.clear();
			source_ = none;
			has_begun_ = false;
		}

		/** @brief Invalidate source iterators before transferring its optional storage. */
		static constexpr std::optional<state> &&move_state(bfs_view &other) noexcept {
			atl_assert(!other.state_ || !other.state_->active_);
			++other.run_;
			return std::move(other.state_);
		}

	public:
		/** @brief Input cursor borrowing the view; copies share its position. */
		class iterator {
			friend class bfs_view;
			mutable cursor cursor_;
			vertex_id current_ = 0;
			bfs_view *view_ = nullptr; ///< Owner of retained state and stable invalidation metadata.
			Graph const *graph_ = nullptr;
			using marker_type = std::conditional_t<owns_marks, dense_marker, Marker>;
			marker_type *marks_ = nullptr;
			uint64 run_ = 0; ///< Generation used to reject stale cursor write-back.
			static constexpr bool local_cursor = std::is_nothrow_move_assignable_v<cursor> && std::is_nothrow_move_assignable_v<row_type>;

			constexpr void share() const {
				if (cursor_.active_) {
					static_cast<cursor &>(*view_->state_).take(std::move(cursor_));
					cursor_.active_ = false;
				}
				view_->state_->active_ = false;
				view_->state_->shared_ = true;
			}

			/** @brief Save a valid private position; invalidated cursors have no effects. */
			ATL_ALWAYS_INLINE constexpr void release() {
				if (!view_) return;
				if (run_ == view_->run_) {
					if (cursor_.active_) {
						static_cast<cursor &>(*view_->state_).take(std::move(cursor_));
						cursor_.active_ = false;
					}
					view_->state_->active_ = false;
					if (--view_->state_->cursors_ == 0) view_->state_->shared_ = false;
				}
				view_ = nullptr;
			}

			constexpr iterator(bfs_view &owner, std::true_type)
				: view_(std::addressof(owner)), graph_(owner.state_->g_), marks_(std::addressof(owner.state_->marks_.get())), run_(owner.run_) {
				auto &current = *owner.state_;
				atl_assert(!current.active_);
				bool use_local = false; // a plain `if` on local_cursor trips MSVC C4127
				if constexpr (local_cursor) use_local = !std::is_constant_evaluated();
				if (use_local) {
					cursor_.take(std::move(static_cast<cursor &>(current)));
					if (!cursor_.is_done_) current_ = cursor_.order_[cursor_.order_.size() - 1];
					cursor_.active_ = true;
					current.active_ = true;
				} else
					current.shared_ = true;
				++current.cursors_;
			}

		public:
			using value_type = visit;						  ///< Yielded aggregate type.
			using difference_type = std::ptrdiff_t;			  ///< Iterator difference type.
			using iterator_concept = std::input_iterator_tag; ///< Single-pass iteration.

			/** @brief Unbound end cursor. */
			iterator() = default;

		private:
			/** @brief Acquire the current position. @pre No private cursor is live (asserted). */
			constexpr explicit iterator(bfs_view &owner)
				: view_(std::addressof(owner)), graph_(owner.state_->g_), marks_(std::addressof(owner.state_->marks_.get())), run_(owner.run_) {
				auto &current = *owner.state_;
				atl_assert(!current.active_);
				++current.cursors_;
				bool use_local = false; // a plain `if` on local_cursor trips MSVC C4127
				if constexpr (local_cursor) use_local = !current.shared_ && !std::is_constant_evaluated();
				if (use_local) {
					cursor_.take(std::move(static_cast<cursor &>(current)));
					if (!cursor_.is_done_) current_ = cursor_.order_[cursor_.order_.size() - 1];
					cursor_.active_ = true;
					current.active_ = true;
				} else
					current.shared_ = true;
			}

		public:
			/** @brief Share the source's position, flushing its working cursor first. */
			constexpr iterator(iterator const &other) : view_(other.view_), graph_(other.graph_), marks_(other.marks_), run_(other.run_) {
				if (view_) {
					atl_assert(run_ == view_->run_);
					other.share();
					++view_->state_->cursors_;
				}
			}

			/** @brief Share another cursor's position and release this cursor's old position. */
			constexpr iterator &operator=(iterator const &other) {
				if (this != std::addressof(other)) {
					release();
					view_ = other.view_;
					graph_ = other.graph_;
					marks_ = other.marks_;
					run_ = other.run_;
					if (view_) {
						atl_assert(run_ == view_->run_);
						other.share();
						++view_->state_->cursors_;
					}
				}
				return *this;
			}

			/** @brief Transfer the working cursor without enabling shared iteration. */
			constexpr iterator(iterator &&other) noexcept(std::is_nothrow_default_constructible_v<cursor>
														  && std::is_nothrow_move_assignable_v<scan_type>) : current_(other.current_), graph_(other.graph_), marks_(other.marks_), run_(other.run_) {
				cursor_.take(std::move(other.cursor_));
				current_ = other.current_;
				view_ = std::exchange(other.view_, nullptr);
				cursor_.active_ = std::exchange(other.cursor_.active_, false);
			}

			/** @brief Release this position and transfer another cursor's working state. */
			constexpr iterator &operator=(iterator &&other) noexcept(std::is_nothrow_move_assignable_v<scan_type>) {
				if (this != std::addressof(other)) {
					release();
					cursor_.take(std::move(other.cursor_));
					current_ = other.current_;
					view_ = std::exchange(other.view_, nullptr);
					graph_ = other.graph_;
					marks_ = other.marks_;
					run_ = other.run_;
					cursor_.active_ = std::exchange(other.cursor_.active_, false);
				}
				return *this;
			}

			/** @brief Save the working position, including on early loop exit. */
			ATL_ALWAYS_INLINE constexpr ~iterator() { release(); }

			/** @brief Current visit by value. @pre Not at end. */
			[[nodiscard]] constexpr visit operator*() const {
				atl_assert(view_ && run_ == view_->run_);
				return cursor_.active_ ? cursor_.read(current_) : view_->state_->read();
			}

		private:
			/** @brief Append without keeping the hot cursor live for allocation unwinding. */
			ATL_ALWAYS_INLINE static constexpr void append(cursor &work, state &retained, bool &primary, vertex_id v) {
				if constexpr (!owns_marks) {
					if (work.order_.size_ == work.order_.capacity_) [[unlikely]] {
						auto const size = work.order_.size_;
						auto const capacity = size == 0 ? 1 : (size <= std::size_t(none) / 2 ? size * 2 : std::size_t(none));
						if consteval {
							work.order_.reserve(capacity);
						} else {
							auto result = queue_cursor::try_grow(work.order_.data_, size, capacity);
							if (result.error) {
								work.is_done_ = true;
								if (primary) {
									static_cast<cursor &>(retained).take(std::move(work));
									// Keep active_ set: only copying or destruction releases the private lock.
									primary = false;
								}
								std::rethrow_exception(result.error);
							}
							work.order_.data_ = result.data;
							work.order_.capacity_ = capacity;
						}
					}
				}
				atl_assert(work.order_.size_ < work.order_.capacity_);
				work.order_.data_[work.order_.size_++] = v;
			}

			ATL_ALWAYS_INLINE static constexpr vertex_id advance(cursor &work, state &retained, Graph const &graph, marker_type &marks, bool &primary) {
				if (work.seeding_) [[unlikely]] {
					while (!retained.pending_.empty()) [[unlikely]] {
						vertex_id const s = retained.pending_.back();
						retained.pending_.pop_back();
						if (marks.try_visit(s)) {
							append(work, retained, primary, s);
							return s;
						}
					}
					work.seeding_ = false;
					work.depth_ = 1;
					work.level_end_ = uint32(work.order_.size());
				}
				for (;;) {
					while (work.edges_.exhausted()) {
						if (++work.scan_ == work.order_.size()) {
							work.is_done_ = true;
							return 0;
						}
						if (work.scan_ == work.level_end_) {
							++work.depth_;
							work.level_end_ = uint32(work.order_.size());
						}
						if constexpr (retains_row)
							retained.reset_scan(work, work.order_[work.scan_]);
						else
							work.edges_ = detail::traversal_scan<Graph>(graph, work.order_[work.scan_]);
					}
					vertex_id const v = graph::target(retained.current_edge(work));
					work.edges_.advance();
					if (marks.try_visit(v)) {
						append(work, retained, primary, v);
						return v;
					}
				}
			}

#if defined(__GNUC__)
			[[gnu::noinline, gnu::cold]]
#endif
			static constexpr void advance_shared(state &retained) {
				bool primary = false;
				advance(retained, retained, *retained.g_, retained.marks_.get(), primary);
			}

		public:
			/** @brief Advance to the next discovery. @pre Not at end. */
			ATL_ALWAYS_INLINE constexpr iterator &operator++() {
				atl_assert(view_ && run_ == view_->run_);
				if (cursor_.active_)
					current_ = advance(cursor_, *view_->state_, *graph_, *marks_, cursor_.active_);
				else
					advance_shared(*view_->state_);
				return *this;
			}

			/** @brief Advance; input iterators return nothing from postfix increment. */
			constexpr void operator++(int) { ++*this; }

			/** @brief Whether the traversal is exhausted (always true when unbound). */
			[[nodiscard]] constexpr bool operator==(std::default_sentinel_t) const {
				atl_assert(!view_ || run_ == view_->run_);
				return !view_ || (cursor_.active_ ? cursor_.is_done_ : view_->state_->is_done_);
			}
		};

		/** @brief Views are move-only; use clone() for an independent snapshot. */
		constexpr bfs_view(bfs_view const &) = delete;
		/** @brief Views are move-only; use clone() for an independent snapshot. */
		constexpr bfs_view &operator=(bfs_view const &) = delete;

		/** @brief Copy sources, owned marks and the published position; external marks remain borrowed.
		 * @pre No private iterator is live (asserted). @complexity Linear in retained storage. */
		[[nodiscard]] constexpr bfs_view clone() const
			requires(copyable_cursor)
		{
			return bfs_view(*this, detail::nothing{});
		}

		/** @brief Transfer storage. @pre No private iterator is live. */
		constexpr bfs_view(bfs_view &&other) noexcept(std::is_nothrow_move_constructible_v<state>)
			: state_(move_state(other)), g_(other.g_), sources_(std::move(other.sources_)),
			  source_(other.source_), marker_(other.marker_), has_begun_(other.has_begun_) { other.clear_moved(); }

		/** @brief Transfer storage and invalidate affected iterators.
		 * @pre Neither view has a live private iterator (asserted). */
		constexpr bfs_view &operator=(bfs_view &&other) noexcept(std::is_nothrow_move_constructible_v<state>
																 && std::is_nothrow_move_assignable_v<state>) {
			atl_assert((!state_ || !state_->active_) && (!other.state_ || !other.state_->active_));
			if (this != std::addressof(other)) {
				++run_;
				state_ = move_state(other);
				g_ = other.g_;
				source_ = other.source_;
				sources_ = std::move(other.sources_);
				marker_ = other.marker_;
				has_begun_ = other.has_begun_;
				other.clear_moved();
			}
			return *this;
		}

		/** @brief Release retained storage after all borrowing cursors are destroyed. */
		ATL_ALWAYS_INLINE constexpr ~bfs_view() = default;

		/** @brief Start with the supplied graph, valid source(s), and optional persistent marker. */
		constexpr bfs_view(Graph const &g, vertex_id source)
			requires(owns_marks)
			: g_(std::addressof(g)), source_(source) { atl_assert(source < graph::vertex_count(g)); }

		/** @brief Start with the supplied graph, valid source(s), and optional persistent marker. */
		constexpr bfs_view(Graph const &g, vertex_id source, marker_param &marker)
			requires(!owns_marks)
			: g_(std::addressof(g)), source_(source), marker_(std::addressof(marker)) { atl_assert(source < graph::vertex_count(g)); }

		/** @brief Start with the supplied graph, valid source(s), and optional persistent marker. */
		template<typename Sources>
			requires vertex_range<Sources const>
		constexpr bfs_view(Graph const &g, Sources const &sources)
			requires(owns_marks)
			: g_(std::addressof(g)) {
			detail::collect_sources(sources, sources_);
		}

		/** @brief Start with the supplied graph, valid source(s), and optional persistent marker. */
		template<typename Sources>
			requires vertex_range<Sources const>
		constexpr bfs_view(Graph const &g, Sources const &sources, marker_param &marker)
			requires(!owns_marks)
			: g_(std::addressof(g)), marker_(std::addressof(marker)) {
			detail::collect_sources(sources, sources_);
		}

		/** @brief Restart at the sources, reusing storage; caller-owned marks persist.
		 * @pre No private cursor is live (asserted). */
#if defined(__GNUC__)
		[[gnu::flatten]]
#endif
		ATL_ALWAYS_INLINE constexpr iterator begin() {
			if (!state_) {
				start();
				has_begun_ = true;
				return iterator(*this, std::true_type{});
			}
			if (has_begun_) {
				++run_;
				reseed();
			}
			has_begun_ = true;
			return iterator(*this, std::true_type{});
		}

		/** @brief Range from the current yield, or the start if never begun.
		 * @pre No private cursor is live (asserted); copy a kept cursor first to share it. */
		[[nodiscard]] constexpr auto rest() {
			if (!state_) start();
			has_begun_ = true;
			return std::ranges::subrange(iterator(*this), std::default_sentinel);
		}

		/** @brief Consume the remaining traversal and return this view.
		 * @pre No private cursor is live (asserted). */
		constexpr bfs_view &finish() & {
			for ([[maybe_unused]] auto node : rest()) {
			}
			return *this;
		}

		/** @brief Finish a temporary and return it by move. */
		constexpr bfs_view finish() && {
			finish();
			return std::move(*this);
		}

		/** @brief Replace the source, retaining traversal storage and external marks. */
		constexpr bfs_view &restart(vertex_id source) {
			atl_assert(source < graph::vertex_count(*g_));
			atl_assert(!state_ || !state_->active_);
			sources_.clear();
			source_ = source;
			if (state_) {
				++run_;
				reseed();
			} else
				start();
			has_begun_ = false;
			return *this;
		}

		/** @brief Replace the sources, retaining storage and external marks.
		 * Source collection failure leaves the view empty; caller marks are unchanged.
		 * @pre The replacement range must not read this view while it is being restarted. */
		template<typename Sources>
			requires vertex_range<Sources const>
		constexpr bfs_view &restart(Sources const &sources) {
			atl_assert(!state_ || !state_->active_);
			try {
				detail::collect_sources(sources, sources_);
			} catch (...) {
				++run_;
				clear_moved();
				throw;
			}
			source_ = none;
			if (state_) {
				++run_;
				reseed();
			} else
				start();
			has_begun_ = false;
			return *this;
		}

		/** @brief Whether v is marked discovered so far (including caller marks). */
		[[nodiscard]] constexpr bool reachable(vertex_id v) const
			requires(owns_marks || requires(Marker const &marker) { { marker.visited(v) } -> std::convertible_to<bool>; })
		{
			atl_assert(v < graph::vertex_count(*g_));
			if (state_) return static_cast<bool>(std::as_const(state_->marks_.get()).visited(v));
			if constexpr (owns_marks)
				return false;
			else
				return static_cast<bool>(std::as_const(*marker_).visited(v));
		}

		/** @brief Sentinel reached when no discoveries remain. */
		[[nodiscard]] constexpr std::default_sentinel_t end() const { return {}; }
	};

	/** @brief Breadth-first traversal of @p g from @p source. */
	template<detail::scannable_graph Graph>
	[[nodiscard]] constexpr auto bfs(Graph const &g, vertex_id source) {
		return bfs_view<Graph>(g, source);
	}

	/**
	 * @brief Multi-source breadth-first traversal: every source at depth 0 on one
	 * shared frontier — depths are distances to the *nearest* source.
	 */
	template<detail::scannable_graph Graph, typename Sources>
		requires vertex_range<Sources const>
	[[nodiscard]] constexpr auto bfs(Graph const &g, Sources const &sources) {
		return bfs_view<Graph>(g, sources);
	}

	/**
	 * @brief Breadth-first traversal against caller-owned visited state (see
	 * @ref atl::graph::visit_marker); the marker must outlive the iteration.
	 */
	template<detail::scannable_graph Graph, visit_marker Marker>
	[[nodiscard]] constexpr auto bfs(Graph const &g, vertex_id source, Marker &marker) {
		return bfs_view<Graph, Marker>(g, source, marker);
	}

	/** @brief Multi-source form with caller-owned visited state. */
	template<detail::scannable_graph Graph, typename Sources, visit_marker Marker>
		requires vertex_range<Sources const>
	[[nodiscard]] constexpr auto bfs(Graph const &g, Sources const &sources, Marker &marker) {
		return bfs_view<Graph, Marker>(g, sources, marker);
	}

	/**
	 * @brief Depth-first traversal as a lazy range: yields each reachable
	 *        vertex exactly once, in recursive preorder (children in
	 *        adjacency order), as a @ref atl::graph::visit value. `auto` and
	 * `auto const &` loop variables work; `auto &` cannot bind to the value.
	 *
	 * Iterative — one slim frame per path vertex, no recursion. `operator++`
	 * is edge-granular like @ref atl::graph::bfs_view; markers, lifetimes and graph
	 * preconditions work identically. O(K + reached vertices + scanned edges) time
	 * with O(1) graph access. An owned dense marker adds O(n/64 + 1)
	 * first-run initialization time and words. Uses O(K + depth) source ids and heap frames plus bounded sparse
	 * touched ids and marker storage. Reset clears discovered vertices or all bits after a dense run
	 * when marks are owned; caller marks are never cleared. Multiple sources
	 * root successive DFS trees in source order. Storage capacity is retained.
	 * @complexity O(K + reached vertices + scanned edges), plus marker initialization
	 * and row generation. Pooled generated rows are built once per
	 * reached vertex and retained in stable owners: O(depth + sum of row storage on
	 * the current path) extra storage. Linear row generation gives O(reached vertices
	 * + scanned edges) total generation. Trivial indexable and non-movable rows regenerate on resumption,
	 * potentially O(sum(degree(u)^2)) generated entries. Stored/borrowed scans are unchanged.
	 * The view refers to the graph: a C++23 range-for over `dfs(temporary_graph, s)`
	 * keeps that graph alive through the loop; storing the view beyond that
	 * full-expression dangles. No call-stack recursion, including on a million-vertex path.
	 *
	 * Iterators borrow the view and yield values. Copying an iterator shares its
	 * single-pass position; moving transfers it. An unshared iterator keeps a
	 * private cursor and publishes it on destruction, including after `break`.
	 * Before calling `begin()`, `rest()`, `finish()`, `restart()`, or cloning,
	 * moving or assigning the view, destroy that iterator or copy it to enable
	 * shared iteration (asserted). Thus nested resumption requires an iterator
	 * copy first. `begin()` and `restart()` invalidate all iterators; destroying
	 * an invalidated iterator is harmless. `clone()` copies its published
	 * position, sources, frontier and owned marks; external marks remain borrowed.
	 * Retained rows with known copyable storage are copied by clone(); other rows are regenerated
	 * for the snapshot. Moving transfers row ownership without regeneration.
	 * Views are move-only; moving or assigning invalidates affected iterators.
	 * Moved-from views are empty and restartable on the same graph. Reseeding
	 * provides the basic exception guarantee; a successful restart restores fresh
	 * owned marks. External marks persist even when a run throws.
	 * Keep the view alive until its iterators are destroyed. `reachable()` may be
	 * called during iteration.
	 */
	template<detail::scannable_graph Graph, typename Marker = void>
		requires(std::is_void_v<Marker> || visit_marker<Marker>)
	class dfs_view : public std::ranges::view_interface<dfs_view<Graph, Marker>> {
		static constexpr bool owns_marks = std::is_void_v<Marker>;
		using marker_param = std::conditional_t<owns_marks, detail::nothing, Marker>;

	public:
		/** @brief Single-pass cursor borrowing the view. */
		class iterator;

	private:
		using saved_scan = detail::edge_scan<Graph, true>;
		static constexpr bool retains_row = !detail::has_edges_by_reference<Graph>
										 && !std::ranges::borrowed_range<out_edges_t<Graph>>;
		static constexpr bool caches_rows = detail::retains_dfs_rows<Graph>;
		using row_type = std::conditional_t<retains_row && !caches_rows, out_edges_t<Graph>, detail::nothing>;

		/** @brief Compact continuation for a vertex on the current path. */
		struct frame {
			vertex_id v;											///< Path vertex.
			[[no_unique_address]] typename saved_scan::position at; ///< Next edge on resumption.
		};

		/** @brief Indices kept apart from a generated row's inline storage. */
		struct generated_scan {
			uint32 at = 0;	 ///< Next edge index.
			uint32 last = 0; ///< Row size.

			/** @brief Whether all edges have been examined. */
			constexpr bool exhausted() const { return at == last; }

			/** @brief Advance one edge. */
			constexpr void advance() { ++at; }

			/** @brief Saved position for the path frame. */
			constexpr uint32 pos() const { return at; }
		};

		/** @brief Stable row scan without redundant row storage or size fields. */
		struct retained_scan {
			static constexpr bool iterator_mode = saved_scan::is_iterator_mode;
			using row_iterator = std::ranges::iterator_t<out_edges_t<Graph> const>;
			[[no_unique_address]] std::conditional_t<iterator_mode, detail::nothing, row_iterator> first{};							   ///< Stable index-mode row origin.
			[[no_unique_address]] std::conditional_t<iterator_mode, std::ranges::sentinel_t<out_edges_t<Graph> const>, uint32> last{}; ///< Row sentinel or size.
			typename saved_scan::position at{};																						   ///< Next edge position.

			/** @brief Empty scan before the first source. */
			retained_scan() = default;

			/** @brief Rebuild stable row bounds at an already computed continuation. */
			constexpr retained_scan(Graph const &graph, vertex_id v, typename saved_scan::position resume) : at(resume) {
				auto const &row = graph::out_edges(graph, v);
				if constexpr (iterator_mode)
					last = std::ranges::end(row);
				else {
					atl_assert(std::ranges::size(row) <= none);
					first = std::ranges::begin(row);
					last = static_cast<uint32>(std::ranges::size(row));
				}
			}

			/** @brief Whether the row has ended. */
			constexpr bool exhausted() const {
				if constexpr (iterator_mode)
					return at.it == last;
				else
					return at == last;
			}

			/** @brief Read the current edge. */
			constexpr decltype(auto) current() const {
				if constexpr (iterator_mode)
					return *at.it;
				else
					return first[at];
			}

			/** @brief Consume one edge. */
			constexpr void advance() {
				if constexpr (iterator_mode) {
					++at.it;
					++at.edge_index;
				} else
					++at;
			}

			/** @brief Compact continuation saved in a path frame. */
			constexpr typename saved_scan::position const &pos() const { return at; }
		};

		using scan_type = std::conditional_t<retains_row, generated_scan, retained_scan>;

		class state;

		/** @brief Register-friendly descriptor; retained state owns its allocation. */
		class cursor {
			friend class dfs_view;
			friend class state;
			friend class iterator;
			frame *end_ = nullptr;	 ///< One past the current path (depth plus one).
			frame *limit_ = nullptr; ///< Fast-path end; allocation origin while sparse discoveries need recording.

			// Each yield enters a vertex whose frame already records the scan's initial position.
			// Keeping scans out of this descriptor removes their exception write-back dependency.

		public:
			/** @brief Current path length, including before its first allocation. */
			constexpr std::size_t size(frame const *data) const { return data ? static_cast<std::size_t>(end_ - data) : 0; }

			/** @brief Restore both bounds after a cold allocation or source transition. */
			constexpr void bounds(frame *data, std::size_t length, std::size_t capacity) {
				end_ = data ? data + length : data;
				limit_ = data ? data + capacity : data;
			}

			/** @brief Reconstruct the discovery from the path. */
			constexpr visit read(frame const *data) const {
				return {end_[-1].v, end_[size(data) > 1 ? -2 : -1].v, static_cast<uint32>(size(data) - 1)};
			}
		};

		/** @brief Retained allocations, marker, sources, and shared cursor. */
		class state : public cursor {
			friend class dfs_view;
			friend class iterator;
			friend struct detail::search_view_test_access;
			Graph const *g_ = nullptr;							   ///< Borrowed graph.
			scan_type scan_;									   ///< Scan used only by shared cursors or initial acquisition.
			bool needs_scan_ = false;							   ///< Private cursor destruction resumes from the current frame.
			[[no_unique_address]] detail::dfs_rows<Graph> rows_;   ///< Stable generated rows on the current path.
			[[no_unique_address]] row_type generated_{};		   ///< Fallback owner for non-movable generated rows.
			std::unique_ptr<frame[]> storage_;					   ///< Owner of the geometric path allocation.
			std::size_t allocated_ = 0;							   ///< Capacity, also while the descriptor is private.
			[[no_unique_address]] detail::marks_of<Marker> marks_; ///< Owned or persistent marks.
			std::vector<vertex_id> touched_;					   ///< Bounded sparse-reset log.
			bool dense_reset_ = false;							   ///< Next reset clears all marker words.
			std::vector<vertex_id> pending_;					   ///< Remaining sources, in reverse order.
			bool active_ = false;								   ///< A private iterator owns the working descriptor.
			bool shared_ = false;								   ///< Live copies use retained state.
			std::size_t cursors_ = 0;							   ///< Valid borrowing iterators in this run.

			/** @brief Copy a published cursor; private iteration must have ended. */
			static constexpr cursor published(state const &other) {
				atl_assert(!other.active_);
				return static_cast<cursor const &>(other);
			}

			/** @brief Record sparse discoveries without exceeding the reset bound. */
			constexpr void record_touch(vertex_id v) {
				if constexpr (owns_marks) {
					if (dense_reset_) return;
					auto const bound = graph::vertex_count(*g_) / 1024;
					if (touched_.size() == bound) {
						dense_reset_ = true;
						return;
					}
					try {
						if (touched_.size() == touched_.capacity())
							touched_.reserve((std::min)(bound, (std::max)(std::size_t(1), touched_.size() * 2)));
						touched_.push_back(v);
					} catch (...) {
						dense_reset_ = true;
						throw;
					}
				}
			}

			/** @brief Replace the active row using an already computed saved position. */
			ATL_ALWAYS_INLINE constexpr void reset_scan(scan_type &scan, Graph const &graph, vertex_id v, typename saved_scan::position at, [[maybe_unused]] std::size_t length) {
				try {
					if constexpr (caches_rows) {
						rows_.get(graph, v, length - 1);
						scan = {at, rows_.back_size()};
					} else if constexpr (retains_row) {
						generated_ = graph::out_edges(graph, v);
						atl_assert(std::ranges::size(generated_) <= none);
						scan = {at, static_cast<uint32>(std::ranges::size(generated_))};
					} else {
						scan = scan_type(graph, v, at);
					}
				} catch (...) {
					needs_scan_ = true;
					throw;
				}
			}

			/** @brief Read an edge without placing generated storage in the working cursor. */
			ATL_ALWAYS_INLINE constexpr decltype(auto) current_edge(scan_type const &scan) const {
				if constexpr (caches_rows)
					return std::ranges::begin(rows_.back())[scan.at];
				else if constexpr (retains_row)
					return std::ranges::begin(std::as_const(generated_))[scan.at];
				else
					return scan.current();
			}

			/** @brief Grow geometrically, preserving the same depth-sized storage as a vector. */
			constexpr void reserve(frame const *data, std::size_t size, std::size_t capacity) {
				auto replacement = std::unique_ptr<frame[]>(new frame[capacity]);
				std::copy_n(data, size, replacement.get());
				storage_ = std::move(replacement);
				allocated_ = capacity;
			}

			/** @brief Allocate a full path buffer and record a sparse discovery. */
			constexpr void prepare(frame const *data, std::size_t size, std::size_t capacity, vertex_id v, bool track) {
				if (size == capacity) {
					auto const next = capacity == 0 ? 1 : (capacity <= std::size_t(none) / 2 ? capacity * 2 : std::size_t(none));
					try {
						reserve(data, size, next);
					} catch (...) {
						if constexpr (owns_marks) dense_reset_ = true;
						throw;
					}
				}
				if (track) record_touch(v);
			}

			/** @brief Result of cold preparation; an error never escapes its noexcept boundary. */
			struct prepared {
				frame *data;			  ///< Current path allocation, also on failure.
				std::size_t capacity;	  ///< Fast-path capacity limit after preparation.
				std::exception_ptr error; ///< Allocation or marker-bookkeeping failure.
			};

			/** @brief Keep allocation unwinding away from the live working cursor. */
#if defined(__GNUC__)
			[[gnu::noinline, gnu::cold]]
#endif
			static prepared try_prepare(state &retained, frame const *data, vertex_id v, std::size_t size) noexcept {
				try {
					retained.prepare(data, size, retained.allocated_, v, owns_marks && !retained.dense_reset_);
					return {retained.storage_.get(), owns_marks && !retained.dense_reset_ ? 0 : retained.allocated_, {}};
				} catch (...) {
					return {retained.storage_.get(), owns_marks && !retained.dense_reset_ ? 0 : retained.allocated_, std::current_exception()};
				}
			}

			/** @brief Start the next unmarked source tree. */
			constexpr void next_seed(cursor &work, scan_type &scan) {
				while (!pending_.empty()) {
					auto const v = pending_.back();
					pending_.pop_back();
					if (!static_cast<bool>(marks_.get().try_visit(v))) continue;
					auto const length = work.size(storage_.get());
					try {
						prepare(storage_.get(), length, allocated_, v, owns_marks && !dense_reset_);
						work.bounds(storage_.get(), length, owns_marks && !dense_reset_ ? 0 : allocated_);
						auto const at = saved_scan::initial(*g_, v);
						*work.end_++ = {v, at};
						reset_scan(scan, *g_, v, at, work.size(storage_.get()));
					} catch (...) {
						if constexpr (owns_marks) marks_.get().reset(v);
						work.bounds(storage_.get(), 0, allocated_);
						rows_.trim(0);
						pending_.clear();
						needs_scan_ = false;
						throw;
					}
					return;
				}
			}

			/** @brief Initialize sources in reverse pending order. */
			constexpr void seed(std::span<vertex_id const> sources) {
				atl_assert(graph::vertex_count(*g_) <= none);
				for ([[maybe_unused]] auto source : sources) atl_assert(source < graph::vertex_count(*g_));
				pending_.clear();
				for (std::size_t i = sources.size(); i > 1; --i) pending_.push_back(sources[i - 1]);
				if (!sources.empty() && marks_.get().try_visit(sources.front())) {
					auto const v = sources.front();
					prepare(storage_.get(), 0, allocated_, v, owns_marks && !dense_reset_);
					this->bounds(storage_.get(), 0, owns_marks && !dense_reset_ ? 0 : allocated_);
					auto const at = saved_scan::initial(*g_, v);
					*this->end_++ = {v, at};
					reset_scan(scan_, *g_, v, at, this->size(storage_.get()));
				} else
					next_seed(*this, scan_);
			}

			/** @brief Invalidate all cursors and clear the previous run's owned marks. */
			constexpr void reset(std::span<vertex_id const> sources) {
				atl_assert(!active_);
				active_ = shared_ = false;
				cursors_ = 0;
				if constexpr (owns_marks) {
					if (dense_reset_)
						marks_.get().reset();
					else
						for (auto v : touched_) marks_.get().reset(v);
				}
				touched_.clear();
				dense_reset_ = false;
				this->bounds(storage_.get(), 0, allocated_);
				rows_.trim(0);
				seed(sources);
				needs_scan_ = false;
			}

		public:
			/** @brief Initialize owned marks and the first source. */
			constexpr state(Graph const &g, std::span<vertex_id const> sources)
				requires(owns_marks)
				: g_(std::addressof(g)), marks_{.owned_marker = dense_marker(graph::vertex_count(g)), .external_marker = {}} { seed(sources); }

			/** @brief Initialize persistent caller marks and the first source. */
			constexpr state(Graph const &g, std::span<vertex_id const> sources, marker_param &marker)
				requires(!owns_marks)
				: g_(std::addressof(g)), marks_{.owned_marker = {}, .external_marker = std::addressof(marker)} { seed(sources); }

			/** @brief Copy published retained storage independently. */
			constexpr state(state const &other)
				: cursor(published(other)), g_(other.g_), rows_(other.rows_), marks_(other.marks_),
				  touched_(other.touched_), dense_reset_(other.dense_reset_), pending_(other.pending_) {
				auto const length = other.size(other.storage_.get());
				if (other.allocated_) reserve(other.storage_.get(), length, other.allocated_);
				this->bounds(storage_.get(), length, owns_marks && !dense_reset_ ? 0 : allocated_);
				if (this->size(storage_.get())) reset_scan(scan_, *g_, this->end_[-1].v, other.needs_scan_ ? this->end_[-1].at : other.scan_.pos(), length);
			}

			/** @brief Transfer storage and invalidate source cursors. */
			constexpr state(state &&other)
				: cursor(published(other)), g_(other.g_), rows_(std::move(other.rows_)),
				  storage_(std::move(other.storage_)), allocated_(other.allocated_), marks_(std::move(other.marks_)),
				  touched_(std::move(other.touched_)), dense_reset_(other.dense_reset_), pending_(std::move(other.pending_)) {
				needs_scan_ = true;
				other.active_ = other.shared_ = false;
				other.cursors_ = 0;
				other.end_ = other.limit_ = nullptr;
				other.allocated_ = 0;
			}

			/** @brief Replace storage by an independent copy. */
			constexpr state &operator=(state const &other) {
				atl_assert(!active_ && !other.active_);
				if (this != std::addressof(other)) {
					state replacement(other);
					*this = std::move(replacement);
				}
				return *this;
			}

			/** @brief Transfer storage and invalidate borrowing cursors. */
			constexpr state &operator=(state &&other) {
				atl_assert(!active_ && !other.active_);
				if (this != std::addressof(other)) {
					rows_ = std::move(other.rows_);
					static_cast<cursor &>(*this) = published(other);
					g_ = other.g_;
					storage_ = std::move(other.storage_);
					allocated_ = other.allocated_;
					marks_ = std::move(other.marks_);
					touched_ = std::move(other.touched_);
					dense_reset_ = other.dense_reset_;
					pending_ = std::move(other.pending_);
					needs_scan_ = true;
					active_ = other.active_ = false;
					shared_ = other.shared_ = false;
					cursors_ = other.cursors_ = 0;
					other.end_ = other.limit_ = nullptr;
					other.allocated_ = 0;
				}
				return *this;
			}
		};

		std::optional<state> state_;
		uint64 run_ = 0; ///< Monotonic iterator generation, surviving retained-state replacement.
		Graph const *g_;
		vertex_id source_ = none;
		std::vector<vertex_id> sources_;
		[[no_unique_address]] std::conditional_t<owns_marks, detail::nothing, Marker *> marker_{};
		bool has_begun_ = false; ///< Whether the next begin resets the run.
		friend struct detail::search_view_test_access;

		/** @brief Inline single source or retained multi-source list. */
		[[nodiscard]] constexpr std::span<vertex_id const> seeds() const {
			if (!sources_.empty()) return sources_;
			if (source_ == none) return {};
			return {std::addressof(source_), 1};
		}

		/** @brief Lazily allocate the marker and initial path. */
		constexpr void start() {
			if constexpr (owns_marks)
				state_.emplace(*g_, seeds());
			else
				state_.emplace(*g_, seeds(), *marker_);
		}

		/** @brief Construct an explicit snapshot without enabling implicit view copies. */
		constexpr dfs_view(dfs_view const &other, detail::nothing)
			: state_(other.state_), g_(other.g_), source_(other.source_), sources_(other.sources_),
			  marker_(other.marker_), has_begun_(other.has_begun_) {}

		/** @brief Discard incomplete reseeding so the next start has fresh owned marks. */
		constexpr void reseed() {
			try {
				state_->reset(seeds());
			} catch (...) {
				state_.reset();
				has_begun_ = false;
				throw;
			}
		}

		/** @brief Leave the moved-from view empty while preserving its graph and external marker. */
		constexpr void clear_moved() {
			state_.reset();
			sources_.clear();
			source_ = none;
			has_begun_ = false;
		}

		/** @brief Invalidate source iterators before transferring its optional storage. */
		static constexpr std::optional<state> &&move_state(dfs_view &other) noexcept {
			atl_assert(!other.state_ || !other.state_->active_);
			++other.run_;
			return std::move(other.state_);
		}

	public:
		/** @brief Input cursor; copying promotes private iteration to shared single-pass state. */
		class iterator {
			friend class dfs_view;
			mutable cursor cursor_;		   ///< Private working path descriptor.
			mutable scan_type scan_;	   ///< Private scan; no write-back is needed at a discovery.
			visit current_{none, none, 0}; ///< Cached discovery by value; none denotes exhaustion.
			dfs_view *view_ = nullptr;	   ///< Owner of stable invalidation metadata.
			Graph const *graph_ = nullptr; ///< Graph used by the private loop.
			using marker_type = std::conditional_t<owns_marks, dense_marker, Marker>;
			marker_type *marks_ = nullptr; ///< Marker used by the private loop.
			uint64 run_ = 0;			   ///< Generation used to reject stale cursor write-back.
			mutable bool primary_ = false; ///< Whether this iterator owns the private descriptor.
			static constexpr bool local_cursor = std::is_nothrow_copy_assignable_v<scan_type> && std::is_nothrow_copy_constructible_v<scan_type>;

			/** @brief Publish a private position before sharing it. */
			constexpr void share() const {
				if (primary_) {
					static_cast<cursor &>(*view_->state_) = cursor_;
					view_->state_->scan_ = scan_;
					view_->state_->needs_scan_ = false;
					primary_ = false;
				}
				view_->state_->active_ = false;
				view_->state_->shared_ = true;
			}

			// Inline both release and the destructor, including on unwinding paths:
			// an out-of-line cleanup exposes the iterator's address and forces hot cursor spills.
			/** @brief Save a valid private position; invalidated cursors have no effects. */
			ATL_ALWAYS_INLINE constexpr void release() {
				if (!view_) return;
				if (run_ == view_->run_) {
					if (primary_) {
						static_cast<cursor &>(*view_->state_) = cursor_;
						view_->state_->needs_scan_ = true;
					}
					view_->state_->active_ = false;
					if (--view_->state_->cursors_ == 0) view_->state_->shared_ = false;
				}
				view_ = nullptr;
			}

			/** @brief Acquire a fresh private cursor where copying its scan cannot throw. */
			constexpr explicit iterator(dfs_view &owner)
				: view_(std::addressof(owner)), graph_(owner.state_->g_), marks_(std::addressof(owner.state_->marks_.get())), run_(owner.run_) {
				auto &retained = *view_->state_;
				atl_assert(!retained.active_);
				if (retained.needs_scan_ && retained.size(retained.storage_.get())) {
					auto const &top = retained.end_[-1];
					retained.reset_scan(retained.scan_, *graph_, top.v, top.at, retained.size(retained.storage_.get()));
					retained.needs_scan_ = false;
				}
				if constexpr (local_cursor) {
					if (!retained.shared_ && !std::is_constant_evaluated()) {
						cursor_ = static_cast<cursor const &>(retained);
						scan_ = retained.scan_;
						if (cursor_.end_ != retained.storage_.get()) current_ = cursor_.read(retained.storage_.get());
						primary_ = retained.active_ = true;
					}
				}
				if (!primary_) retained.shared_ = true;
				++retained.cursors_;
			}

			/** @brief Acquire a fresh run without a shared-mode test. */
			constexpr iterator(dfs_view &owner, std::true_type)
				: view_(std::addressof(owner)), graph_(owner.state_->g_), marks_(std::addressof(owner.state_->marks_.get())), run_(owner.run_) {
				auto &retained = *view_->state_;
				atl_assert(!retained.active_);
				bool use_local = false; // a plain `if` on local_cursor trips MSVC C4127
				if constexpr (local_cursor) use_local = !std::is_constant_evaluated();
				if (use_local) {
					cursor_ = static_cast<cursor const &>(retained);
					scan_ = retained.scan_;
					if (cursor_.end_ != retained.storage_.get()) current_ = cursor_.read(retained.storage_.get());
					primary_ = retained.active_ = true;
				} else
					retained.shared_ = true;
				++retained.cursors_;
			}

			/** @brief Cold seed transition returning a value, without exposing the private cursor's address. */
			struct seeded {
				cursor work;			  ///< Position after the source transition.
				scan_type scan;			  ///< Initial scan of the new source.
				std::exception_ptr error; ///< Failure while starting a tree.
			};

			/** @brief Start another source without exposing the private cursor's address. */
#if defined(__GNUC__)
			[[gnu::noinline, gnu::cold]]
#endif
			static seeded try_seed(cursor work, state &retained) noexcept {
				try {
					retained.next_seed(work, retained.scan_);
					return {std::move(work), retained.scan_, {}};
				} catch (...) {
					work.bounds(retained.storage_.get(), 0, retained.allocated_);
					return {std::move(work), retained.scan_, std::current_exception()};
				}
			}

			/** @brief Prepare capacity and sparse reset bookkeeping, flushing only on failure.
			 * @pre The path contains the parent frame. */
			ATL_ALWAYS_INLINE static constexpr void prepare(cursor &work, state &retained, bool &primary, vertex_id v) {
				if (work.end_ >= work.limit_) [[unlikely]] {
					if consteval {
						auto const length = static_cast<std::size_t>(work.end_ - retained.storage_.get());
						retained.prepare(retained.storage_.get(), length, retained.allocated_, v, owns_marks && !retained.dense_reset_);
						work.bounds(retained.storage_.get(), length, owns_marks && !retained.dense_reset_ ? 0 : retained.allocated_);
					} else {
						auto const length = static_cast<std::size_t>(work.end_ - retained.storage_.get());
						auto result = state::try_prepare(retained, retained.storage_.get(), v, length);
						work.bounds(result.data, length, result.capacity);
						if (result.error) {
							if constexpr (owns_marks) {
								retained.marks_.get().reset(v);
								retained.needs_scan_ = true;
							} else {
								work.bounds(result.data, 0, result.capacity);
								retained.rows_.trim(0);
								retained.pending_.clear();
								retained.needs_scan_ = false;
							}
							if (primary) {
								static_cast<cursor &>(retained) = work;
								primary = false;
								retained.shared_ = true;
							}
							std::rethrow_exception(result.error);
						}
					}
				}
			}

			/** @brief Skip marked neighbours without updating the path or yielding.
			 * @pre The scan has an edge. */
			ATL_ALWAYS_INLINE static constexpr vertex_id next_unmarked(scan_type &scan, state const &retained, marker_type &marks) {
				do {
					auto const v = graph::target(retained.current_edge(scan));
					// Valid targets exclude none, which also denotes an exhausted scan.
					atl_assert(v != none);
					if (v == none) std::unreachable();
					scan.advance();
					if (marks.try_visit(v)) return v;
				} while (!scan.exhausted());
				return none;
			}

			/** @brief Resume the retained row, constructing a child's scan from its new position. */
			ATL_ALWAYS_INLINE static constexpr visit advance(cursor &work, scan_type &scan, state &retained, Graph const &graph, marker_type &marks, bool &primary) {
				for (;;) {
					vertex_id v = none;
					if (!scan.exhausted()) v = next_unmarked(scan, retained, marks);
					if (v == none) {
						--work.end_;
						if constexpr (caches_rows) retained.rows_.trim(work.size(retained.storage_.get()));
						if (work.end_ == retained.storage_.get()) {
							if (retained.pending_.empty()) {
								return {none, none, 0};
							}
							if consteval {
								retained.next_seed(work, scan);
							} else {
								if constexpr (!local_cursor)
									retained.next_seed(work, retained.scan_);
								else {
									auto result = try_seed(work, retained);
									work = std::move(result.work);
									scan = std::move(result.scan);
									if (result.error) {
										if (primary) {
											static_cast<cursor &>(retained) = work;
											primary = false;
											retained.shared_ = true;
										}
										std::rethrow_exception(result.error);
									}
								}
							}
							return work.end_ == retained.storage_.get() ? visit{none, none, 0} : work.read(retained.storage_.get());
						}
						auto const &parent = work.end_[-1];
						retained.reset_scan(scan, graph, parent.v, parent.at, work.size(retained.storage_.get()));
						continue;
					}
					prepare(work, retained, primary, v);
					auto const resume = scan.pos();
					if constexpr (caches_rows) {
						try {
							// Acquire before committing the child frame or parent continuation.
							retained.rows_.get(graph, v, work.size(retained.storage_.get()));
						} catch (...) {
							if constexpr (owns_marks)
								marks.reset(v);
							else {
								work.bounds(retained.storage_.get(), 0, retained.allocated_);
								retained.pending_.clear();
								retained.rows_.trim(0);
							}
							retained.needs_scan_ = owns_marks;
							if (primary) {
								static_cast<cursor &>(retained) = work;
								primary = false;
								retained.shared_ = true;
							}
							throw;
						}
					}
					auto &parent = work.end_[-1];
					parent.at = resume;
					auto const p = parent.v;
					auto const at = saved_scan::initial(graph, v);
					// The parent frame guarantees non-null storage, including after growth.
					auto const depth = static_cast<uint32>(work.end_ - retained.storage_.get());
					*work.end_++ = {v, at};
					if constexpr (caches_rows)
						scan = {at, retained.rows_.back_size()};
					else
						retained.reset_scan(scan, graph, v, at, work.size(retained.storage_.get()));
					return {v, p, depth};
				}
			}

			/** @brief Keep copied iterators off the private cursor's hot path. */
#if defined(__GNUC__)
			[[gnu::noinline, gnu::cold]]
#endif
			static constexpr void advance_shared(state &retained) {
				bool primary = false;
				if (retained.needs_scan_ && retained.size(retained.storage_.get())) {
					auto const &top = retained.end_[-1];
					retained.reset_scan(retained.scan_, *retained.g_, top.v, top.at, retained.size(retained.storage_.get()));
					retained.needs_scan_ = false;
				}
				advance(retained, retained.scan_, retained, *retained.g_, retained.marks_.get(), primary);
			}

		public:
			using value_type = visit;						  ///< Yielded aggregate.
			using difference_type = std::ptrdiff_t;			  ///< Iterator difference.
			using iterator_concept = std::input_iterator_tag; ///< Single-pass iteration.

			/** @brief Unbound end cursor. */
			iterator() = default;

			/** @brief Share the source's current position. */
			constexpr iterator(iterator const &other)
				: view_(other.view_), graph_(other.graph_), marks_(other.marks_), run_(other.run_) {
				if (view_) {
					atl_assert(run_ == view_->run_);
					other.share();
					++view_->state_->cursors_;
				}
			}

			/** @brief Release this position and share another. */
			constexpr iterator &operator=(iterator const &other) {
				if (this != std::addressof(other)) {
					release();
					iterator replacement(other);
					*this = std::move(replacement);
				}
				return *this;
			}

			/** @brief Transfer a private cursor without promoting it to shared state. */
			constexpr iterator(iterator &&other)
				: cursor_(std::move(other.cursor_)), scan_(std::move(other.scan_)), current_(other.current_), view_(std::exchange(other.view_, nullptr)),
				  graph_(other.graph_), marks_(other.marks_), run_(other.run_), primary_(std::exchange(other.primary_, false)) {
			}

			/** @brief Release this position and transfer another. */
			constexpr iterator &operator=(iterator &&other) {
				if (this != std::addressof(other)) {
					release();
					cursor_ = std::move(other.cursor_);
					scan_ = std::move(other.scan_);
					current_ = other.current_;
					view_ = std::exchange(other.view_, nullptr);
					graph_ = other.graph_;
					marks_ = other.marks_;
					run_ = other.run_;
					primary_ = std::exchange(other.primary_, false);
				}
				return *this;
			}

			/** @brief Publish the private cursor, including on early loop exit. */
			ATL_ALWAYS_INLINE constexpr ~iterator() { release(); }

			/** @brief Current discovery by value. @pre Valid and not at end. */
			[[nodiscard]] constexpr visit operator*() const {
				atl_assert(view_ && run_ == view_->run_);
				return primary_ ? current_ : view_->state_->read(view_->state_->storage_.get());
			}

			/** @brief Find the next discovery. @pre Valid and not at end. */
			ATL_ALWAYS_INLINE constexpr iterator &operator++() {
				atl_assert(view_ && run_ == view_->run_);
				if (primary_) {
					auto &retained = *view_->state_;
					// Owned marks are part of retained state: avoid keeping a second
					// marker-object alias live across each yield. Caller markers keep
					// their object reference and may replace their backing storage.
					if constexpr (owns_marks)
						current_ = advance(cursor_, scan_, retained, *graph_, retained.marks_.get(), primary_);
					else
						current_ = advance(cursor_, scan_, retained, *graph_, *marks_, primary_);
				} else
					advance_shared(*view_->state_);
				return *this;
			}

			/** @brief Advance without retaining a postfix value. */
			constexpr void operator++(int) { ++*this; }

			/** @brief Whether this valid cursor is exhausted, or unbound. */
			[[nodiscard]] constexpr bool operator==(std::default_sentinel_t) const {
				atl_assert(!view_ || run_ == view_->run_);
				return !view_ || (primary_ ? current_.vertex == none : view_->state_->end_ == view_->state_->storage_.get());
			}
		};

		/** @brief Views are move-only; use clone() for an independent snapshot. */
		constexpr dfs_view(dfs_view const &) = delete;
		/** @brief Views are move-only; use clone() for an independent snapshot. */
		constexpr dfs_view &operator=(dfs_view const &) = delete;

		/** @brief Copy sources, owned marks and the published position; external marks remain borrowed.
		 * @pre No private iterator is live (asserted). @complexity Linear in retained storage. */
		[[nodiscard]] constexpr dfs_view clone() const {
			return dfs_view(*this, detail::nothing{});
		}

		/** @brief Transfer storage. @pre No private iterator is live. */
		constexpr dfs_view(dfs_view &&other)
			: state_(move_state(other)), g_(other.g_), source_(other.source_), sources_(std::move(other.sources_)),
			  marker_(other.marker_), has_begun_(other.has_begun_) { other.clear_moved(); }

		/** @brief Transfer storage and invalidate affected iterators.
		 * @pre Neither view has a live private iterator (asserted). */
		constexpr dfs_view &operator=(dfs_view &&other) {
			atl_assert((!state_ || !state_->active_) && (!other.state_ || !other.state_->active_));
			if (this != std::addressof(other)) {
				++run_;
				state_ = move_state(other);
				g_ = other.g_;
				source_ = other.source_;
				sources_ = std::move(other.sources_);
				marker_ = other.marker_;
				has_begun_ = other.has_begun_;
				other.clear_moved();
			}
			return *this;
		}

		/** @brief Start with the supplied graph, valid source(s), and optional persistent marker. */
		constexpr dfs_view(Graph const &g, vertex_id source)
			requires(owns_marks)
			: g_(std::addressof(g)), source_(source) { atl_assert(source < graph::vertex_count(g)); }

		/** @brief Start with the supplied graph, valid source(s), and optional persistent marker. */
		constexpr dfs_view(Graph const &g, vertex_id source, marker_param &marker)
			requires(!owns_marks)
			: g_(std::addressof(g)), source_(source), marker_(std::addressof(marker)) { atl_assert(source < graph::vertex_count(g)); }

		/** @brief Traverse each supplied source in order, skipping discovered roots. */
		template<typename Sources>
			requires vertex_range<Sources const>
		constexpr dfs_view(Graph const &g, Sources const &sources)
			requires(owns_marks)
			: g_(std::addressof(g)) {
			detail::collect_sources(sources, sources_);
		}

		/** @brief Multiple sources with persistent caller-owned marks. */
		template<typename Sources>
			requires vertex_range<Sources const>
		constexpr dfs_view(Graph const &g, Sources const &sources, marker_param &marker)
			requires(!owns_marks)
			: g_(std::addressof(g)), marker_(std::addressof(marker)) {
			detail::collect_sources(sources, sources_);
		}

		/** @brief Restart at the sources, reusing storage; caller-owned marks persist. */
#if defined(__GNUC__)
		[[gnu::flatten]]
#endif
		ATL_ALWAYS_INLINE constexpr iterator begin() {
			atl_assert(!state_ || !state_->active_);
			if (!state_) {
				start();
				has_begun_ = true;
				return iterator(*this, std::true_type{});
			}
			++run_;
			if (has_begun_)
				reseed();
			else {
				state_->active_ = state_->shared_ = false;
				state_->cursors_ = 0;
			}
			has_begun_ = true;
			return iterator(*this);
		}

		/** @brief Range from the current yield, or the start if never begun.
		 * @pre No private iterator is live (asserted). */
		[[nodiscard]] constexpr auto rest() {
			if (!state_) start();
			has_begun_ = true;
			return std::ranges::subrange(iterator(*this), std::default_sentinel);
		}

		/** @brief Consume the remaining traversal and return this view.
		 * @pre No private iterator is live (asserted). */
		constexpr dfs_view &finish() & {
			for ([[maybe_unused]] auto node : rest()) {
			}
			return *this;
		}

		/** @brief Finish a temporary and return it by move. */
		constexpr dfs_view finish() && {
			finish();
			return std::move(*this);
		}

		/** @brief Replace the source, retaining traversal storage and external marks. */
		constexpr dfs_view &restart(vertex_id source) {
			atl_assert(!state_ || !state_->active_);
			atl_assert(source < graph::vertex_count(*g_));
			sources_.clear();
			source_ = source;
			if (state_) {
				++run_;
				reseed();
			} else
				start();
			has_begun_ = false;
			return *this;
		}

		/** @brief Replace the sources, retaining storage and external marks.
		 * Source collection failure leaves the view empty; caller marks are unchanged.
		 * @pre The replacement range must not read this view while it is being restarted. */
		template<typename Sources>
			requires vertex_range<Sources const>
		constexpr dfs_view &restart(Sources const &sources) {
			atl_assert(!state_ || !state_->active_);
			try {
				detail::collect_sources(sources, sources_);
			} catch (...) {
				++run_;
				clear_moved();
				throw;
			}
			source_ = none;
			if (state_) {
				++run_;
				reseed();
			} else
				start();
			has_begun_ = false;
			return *this;
		}

		/** @brief Whether v is marked discovered so far (including caller marks). */
		[[nodiscard]] constexpr bool reachable(vertex_id v) const
			requires(owns_marks || requires(Marker const &marker) { { marker.visited(v) } -> std::convertible_to<bool>; })
		{
			atl_assert(v < graph::vertex_count(*g_));
			if (state_) return static_cast<bool>(std::as_const(state_->marks_.get()).visited(v));
			if constexpr (owns_marks)
				return false;
			else
				return static_cast<bool>(std::as_const(*marker_).visited(v));
		}

		/** @brief Sentinel reached when no discoveries remain. */
		[[nodiscard]] constexpr std::default_sentinel_t end() const { return {}; }
	};

	/** @brief Depth-first (preorder) traversal of @p g from @p source. */
	template<detail::scannable_graph Graph>
	[[nodiscard]] constexpr auto dfs(Graph const &g, vertex_id source) {
		return dfs_view<Graph>(g, source);
	}

	/** @brief Depth-first traversal against caller-owned visited state. */
	template<detail::scannable_graph Graph, visit_marker Marker>
	[[nodiscard]] constexpr auto dfs(Graph const &g, vertex_id source, Marker &marker) {
		return dfs_view<Graph, Marker>(g, source, marker);
	}

	/** @brief Depth-first forest from the supplied sources in order. */
	template<detail::scannable_graph Graph, typename Sources>
		requires vertex_range<Sources const>
	[[nodiscard]] constexpr auto dfs(Graph const &g, Sources const &sources) { return dfs_view<Graph>(g, sources); }

	/** @brief Depth-first forest with caller-owned marks. */
	template<detail::scannable_graph Graph, typename Sources, visit_marker Marker>
		requires vertex_range<Sources const>
	[[nodiscard]] constexpr auto dfs(Graph const &g, Sources const &sources, Marker &marker) {
		return dfs_view<Graph, Marker>(g, sources, marker);
	}

	/**
	 * @brief Accepts anything and does nothing — the filler for unused dfs_visit
	 * event slots.
	 */
	inline constexpr auto skip = [](auto &&...) noexcept {};

	/**
	 * @brief Preorder discovery: `enter(v, parent, parent_edge, depth)`; the root
	 * enters with `parent == v`, `parent_edge == none`, depth 0.
	 */
	template<typename F>
	concept dfs_enter_event = std::invocable<F &, vertex_id, vertex_id, uint32, uint32>;

	/**
	 * @brief Non-tree edge: `seen_edge(u, k, v)` — the k-th out-edge of u points at
	 * already-discovered v (back/forward/cross edges; on doubled undirected
	 * graphs this includes the reverse of the tree edge).
	 */
	template<typename F>
	concept dfs_seen_edge_event = std::invocable<F &, vertex_id, uint32, vertex_id>;

	/**
	 * @brief Postorder completion: `exit(v, parent)` — v's subtree is finished; the
	 * root exits with `parent == v`.
	 */
	template<typename F>
	concept dfs_exit_event = std::invocable<F &, vertex_id, vertex_id>;

	namespace detail {

		template<typename... Events>
		concept forwardable_events = (std::constructible_from<Events, Events &&> && ...);

		template<typename F>
		inline constexpr int dfs_roles =
			int(dfs_enter_event<F>) + int(dfs_seen_edge_event<F>) + int(dfs_exit_event<F>);

		template<scannable_graph Graph>
		struct dfs_frame {
			vertex_id v;
			[[no_unique_address]] scan_position_t<Graph, true> at;
		};

		/**
		 * @brief DFS for stored, borrowed and non-movable rows: compact
		 *        resumable positions; depth is the active stack length (see
		 *        edge_scan). Every edge fires exactly one event: enter for
		 *        tree edges, seen_edge otherwise.
		 * @pre @p s is already marked in @p marks.
		 */
		template<scannable_graph Graph, visit_marker Marker, dfs_enter_event Enter, dfs_seen_edge_event SeenEdge,
				 dfs_exit_event Exit>
#if defined(__GNUC__)
		// Keep frame pushes and row construction in the traversal loop.
		[[gnu::flatten]]
#endif
		constexpr void dfs_run(Graph const &g, vertex_id s, Marker &marks, std::vector<dfs_frame<Graph>> &stack, Enter &enter,
							   SeenEdge &seen_edge, Exit &exit) {
			using scan_type = edge_scan<Graph, true>;
			enter(vertex_id{s}, vertex_id{s}, uint32{none}, uint32{0});
			auto const root_at = scan_type::initial(g, s);
			stack.push_back({s, root_at});
			if constexpr (!has_edges_by_reference<Graph> && !std::ranges::borrowed_range<out_edges_t<Graph>>) {
				// Rebuild generated rows directly; assigning a scan would copy their inline storage.
				for (;;) {
					dfs_frame<Graph> &f = stack.back();
					auto scan = scan_type(g, f.v, f.at);
					bool has_child = false;
					while (!scan.exhausted()) {
						vertex_id const v = graph::target(scan.current());
						uint32 const k = scan.index();
						scan.advance();
						if (!static_cast<bool>(marks.try_visit(v))) {
							seen_edge(vertex_id{f.v}, uint32{k}, vertex_id{v});
							continue;
						}
						f.at = scan.pos(); // write back before f can dangle
						enter(vertex_id{v}, vertex_id{f.v}, uint32{k}, uint32(stack.size()));
						stack.push_back({v, scan_type::initial(g, v)});
						has_child = true;
						break;
					}
					if (!has_child) {
						vertex_id const v = f.v;
						stack.pop_back();
						if (stack.empty()) {
							exit(vertex_id{v}, vertex_id{s});
							return;
						}
						exit(vertex_id{v}, vertex_id{stack.back().v});
					}
				}
			} else {
				auto scan = scan_type(g, s, root_at);
				for (;;) {
					if (scan.exhausted()) {
						vertex_id const v = stack.back().v;
						stack.pop_back();
						if (stack.empty()) {
							exit(vertex_id{v}, vertex_id{s});
							return;
						}
						exit(vertex_id{v}, vertex_id{stack.back().v});
						scan = scan_type(g, stack.back().v, stack.back().at);
						continue;
					}
					vertex_id const v = graph::target(scan.current());
					uint32 const k = scan.index();
					scan.advance();
					if (!static_cast<bool>(marks.try_visit(v))) {
						seen_edge(vertex_id{stack.back().v}, uint32{k}, vertex_id{v});
						continue;
					}
					auto &f = stack.back();
					f.at = scan.pos();
					enter(vertex_id{v}, vertex_id{f.v}, uint32{k}, uint32(stack.size()));
					auto const child_at = scan_type::initial(g, v);
					stack.push_back({v, child_at});
					scan = scan_type(g, v, child_at);
				}
			}
		}

		/** @brief Generated-row DFS with a pool shared by successive source trees. */
		template<scannable_graph Graph, visit_marker Marker, dfs_enter_event Enter, dfs_seen_edge_event SeenEdge,
				 dfs_exit_event Exit>
#if defined(__GNUC__)
		// Keep frame pushes and row construction in the traversal loop.
		[[gnu::flatten]]
#endif
		constexpr void dfs_run_generated(Graph const &g, vertex_id s, Marker &marks, std::vector<dfs_frame<Graph>> &stack, dfs_rows<Graph> &rows, Enter &enter,
										 SeenEdge &seen_edge, Exit &exit) {
			using scan_type = edge_scan<Graph, true>;
			enter(vertex_id{s}, vertex_id{s}, uint32{none}, uint32{0});
			auto const root_at = scan_type::initial(g, s);
			stack.push_back({s, root_at});
			// Retain movable generated rows, resuming each parent by index.
			for (;;) {
				dfs_frame<Graph> &f = stack.back();
				auto scan = rows.template scan<true>(g, f.v, f.at, stack.size() - 1);
				bool has_child = false;
				while (!scan.exhausted()) {
					vertex_id const v = graph::target(scan.current());
					uint32 const k = scan.index();
					scan.advance();
					if (!static_cast<bool>(marks.try_visit(v))) {
						seen_edge(vertex_id{f.v}, uint32{k}, vertex_id{v});
						continue;
					}
					f.at = scan.pos(); // write back before f can dangle
					enter(vertex_id{v}, vertex_id{f.v}, uint32{k}, uint32(stack.size()));
					stack.push_back({v, scan_type::initial(g, v)});
					has_child = true;
					break;
				}
				if (!has_child) {
					vertex_id const v = f.v;
					stack.pop_back();
					rows.trim(stack.size());
					if (stack.empty()) {
						exit(vertex_id{v}, vertex_id{s});
						return;
					}
					exit(vertex_id{v}, vertex_id{stack.back().v});
				}
			}
		}

	}

	/**
	 * @brief Event-driven DFS: the traversal is written once, callers observe
	 *        exactly the events they care about and store only what they need
	 *        — parents, Euler intervals, low-links, tree DP are all a couple
	 *        of lambdas (see @ref atl::graph::events for passing a subset).
	 *
	 * Iterative (slim frames, one per path vertex), edge-granular. Each event
	 * slot takes a plain callable with the exact role signature — @ref atl::graph::skip
	 * fills unused slots. A source already visited in a caller-owned marker
	 * is skipped entirely.
	 * @complexity O(reached vertices + scanned edges), plus owned-marker initialization where applicable.
	 * Pooled generated rows add one generation per reached vertex and O(depth + sum
	 * of row storage on the current path) storage. Linear row construction gives
	 * O(reached vertices + scanned edges) total generation. Trivial indexable and non-movable rows regenerate on
	 * parent resumption, potentially O(sum(degree(u)^2)) generated entries.
	 */
	template<detail::scannable_graph Graph, visit_marker Marker, dfs_enter_event Enter,
			 dfs_seen_edge_event SeenEdge, dfs_exit_event Exit>
	constexpr void dfs_visit(Graph const &g, vertex_id source, Marker &marker, Enter enter, SeenEdge seen_edge,
							 Exit exit) {
		atl_assert(graph::vertex_count(g) <= none);
		atl_assert(source < graph::vertex_count(g));
		if (!static_cast<bool>(marker.try_visit(source))) return;
		std::vector<detail::dfs_frame<Graph>> stack;
		if constexpr (detail::retains_dfs_rows<Graph>) {
			detail::dfs_rows<Graph> rows;
			detail::dfs_run_generated(g, source, marker, stack, rows, enter, seen_edge, exit);
		} else
			detail::dfs_run(g, source, marker, stack, enter, seen_edge, exit);
	}

	/** @brief dfs_visit with a fresh internal dense marker. */
	template<detail::scannable_graph Graph, dfs_enter_event Enter, dfs_seen_edge_event SeenEdge,
			 dfs_exit_event Exit>
		requires detail::forwardable_events<Enter, SeenEdge, Exit>
	constexpr void dfs_visit(Graph const &g, vertex_id source, Enter enter, SeenEdge seen_edge, Exit exit) {
		dense_marker marks(graph::vertex_count(g));
		::atl::graph::dfs_visit(g, source, marks, std::move(enter), std::move(seen_edge), std::move(exit));
	}

	/**
	 * @brief Whole-graph dfs_visit against caller-owned visited state: every
	 * yet-unvisited vertex roots a new tree. @complexity O(n + m), plus the
	 * generated-row cost and path storage documented on the single-source overload.
	 */
	template<detail::scannable_graph Graph, visit_marker Marker, dfs_enter_event Enter,
			 dfs_seen_edge_event SeenEdge, dfs_exit_event Exit>
	constexpr void dfs_visit(Graph const &g, Marker &marker, Enter enter, SeenEdge seen_edge, Exit exit) {
		atl_assert(graph::vertex_count(g) <= none);
		std::vector<detail::dfs_frame<Graph>> stack;
		if constexpr (detail::retains_dfs_rows<Graph>) {
			detail::dfs_rows<Graph> rows;
			for (vertex_id v = 0; v < graph::vertex_count(g); ++v)
				if (marker.try_visit(v)) detail::dfs_run_generated(g, v, marker, stack, rows, enter, seen_edge, exit);
		} else {
			for (vertex_id v = 0; v < graph::vertex_count(g); ++v)
				if (marker.try_visit(v)) detail::dfs_run(g, v, marker, stack, enter, seen_edge, exit);
		}
	}

	/** @brief Whole-graph dfs_visit with a fresh internal dense marker. */
	template<detail::scannable_graph Graph, dfs_enter_event Enter, dfs_seen_edge_event SeenEdge,
			 dfs_exit_event Exit>
		requires detail::forwardable_events<Enter, SeenEdge, Exit>
	constexpr void dfs_visit(Graph const &g, Enter enter, SeenEdge seen_edge, Exit exit) {
		dense_marker marks(graph::vertex_count(g));
		::atl::graph::dfs_visit(g, marks, std::move(enter), std::move(seen_edge), std::move(exit));
	}

	namespace detail {
		/**
		 * @brief One @ref atl::graph::dfs_fold stack frame: a vertex mid-visit — its
		 *        identity and depth, the resumable edge-scan position, the
		 *        accumulator being built, and the parent edge element stashed
		 *        at discovery (default-constructed at the root, where it is
		 *        never read).
		 */
		template<scannable_graph Graph, std::movable Acc>
		struct fold_frame {
			vertex_id v, parent;
			[[no_unique_address]] scan_position_t<Graph> at;
			uint32 depth;
			Acc acc;
			[[no_unique_address]] std::ranges::range_value_t<out_edges_t<Graph>> edge;
		};

		struct fold_no_finalize {
			template<std::movable Acc>
			constexpr void operator()(Acc &, visit) const noexcept {}
		};
	}

	/**
	 * @brief The @ref atl::graph::dfs_fold callback bundle over graph `Graph`: `init(visit) -> Acc`
	 * makes a vertex's base accumulator, `fold(Acc&, Acc, parent, child,
	 * Edge const&)` merges a finished child across its connecting edge, and
	 * `finalize(Acc&, visit const&)` seals a vertex after its last child. The edge
	 * element must be default-constructible and copyable because every frame
	 * stashes its parent edge by value (defaulted at the root).
	 */
	template<typename Graph, typename Init, typename Fold, typename Finalize>
	concept dfs_fold_callbacks =
		detail::scannable_graph<Graph>
		&& std::invocable<Init &, visit>
		&& std::movable<std::invoke_result_t<Init &, visit>>
		&& std::default_initializable<std::ranges::range_value_t<out_edges_t<Graph>>>
		&& std::copy_constructible<std::ranges::range_value_t<out_edges_t<Graph>>>
		&& std::constructible_from<std::ranges::range_value_t<out_edges_t<Graph>>,
								   decltype(std::declval<detail::edge_scan<Graph> const &>().current())>
		&& std::invocable<Fold &, std::invoke_result_t<Init &, visit> &,
						  std::invoke_result_t<Init &, visit>, visit, visit,
						  std::ranges::range_value_t<out_edges_t<Graph>> const &>
		&& std::invocable<Finalize &, std::invoke_result_t<Init &, visit> &, visit const &>;

	/**
	 * @brief Bottom-up fold over the DFS tree — the value-returning recursive
	 *        DFS, run iteratively so deep trees never overflow the stack.
	 *
	 * Each vertex gets an accumulator from @p init; as every child finishes,
	 * @p fold merges the child's accumulator into the parent's (across the
	 * connecting edge); once a vertex's children are all folded in, @p
	 * finalize seals its accumulator before it is handed up. The root's
	 * accumulator is returned. Only the accumulators of the vertices on the
	 * current root-to-node path are ever live at once — O(depth), not O(n) —
	 * because each child's result is folded and dropped the moment it
	 * completes.
	 *
	 * Callback contract (`Acc` = `init`'s result; `Edge` = the adjacency
	 * element type; each @ref atl::graph::visit is the vertex's position in the DFS tree):
	 * - `Acc init(visit u)` — u's base accumulator.
	 * - `void fold(Acc &acc, Acc child, visit u, visit child_node, Edge const &edge)`
	 *   — merge `child` (moved in) into u's `acc`; `edge` is u -> child_node.
	 * - `void finalize(Acc &acc, visit const &u)` — after all children folded
	 *   (a by-value visit parameter is also accepted).
	 *
	 * Info a fold needs flows through three channels: structural facts in the
	 * @ref atl::graph::visit arguments, computed/threaded parent state in `acc` (the
	 * mutable accumulator), and external data via the vertex ids. The edge is
	 * passed as the *element*, not an index, so it works on non-random-access
	 * adjacencies (`vector<set<edge>>`, `vector<map<..>>`) too.
	 * @pre Graph and marker storage stay valid; adjacency order is deterministic and
	 * unchanged during the run. Every target is below `vertex_count(g) <= none`;
	 * each row has at most `none` edges. The root is a valid vertex (asserted).
	 * @return The finalized root accumulator of the reachable DFS tree.
	 * @complexity O(n / 64 + reached vertices + scanned edges) plus callback
	 * costs; O(n / 64 + 1) marker words and O(depth) frames/accumulators.
	 * Pooled generated rows add one generation per reached vertex and O(depth + sum
	 * of row storage on the current path) storage. Linear row construction gives
	 * O(reached vertices + scanned edges) total generation. Trivial indexable and non-movable rows regenerate on
	 * parent resumption, potentially O(sum(degree(u)^2)) generated entries.
	 * Graph access and generation costs are additional.
	 */
	template<detail::scannable_graph Graph, typename Init, typename Fold, typename Finalize>
		requires dfs_fold_callbacks<Graph, Init, Fold, Finalize>
	[[nodiscard]] constexpr auto dfs_fold(Graph const &g, vertex_id root, Init init, Fold fold, Finalize finalize)
		-> std::invoke_result_t<Init &, visit> {
		using Acc = std::invoke_result_t<Init &, visit>;
		using Edge = std::ranges::range_value_t<out_edges_t<Graph>>;
		atl_assert(graph::vertex_count(g) <= none);
		atl_assert(root < graph::vertex_count(g));

		dense_marker marks(graph::vertex_count(g));
		marks.try_visit(root);
		std::vector<detail::fold_frame<Graph, Acc>> stack;
		detail::dfs_rows<Graph> rows;
		stack.push_back({root, root, detail::edge_scan<Graph>::initial(g, root), 0,
						 std::invoke(init, visit{root, root, 0}), Edge{}});
		for (;;) {
			auto &f = stack.back();
			auto scan = [&] {
				if constexpr (detail::retains_dfs_rows<Graph>)
					return rows.scan(g, f.v, f.at, stack.size() - 1);
				else
					return detail::edge_scan<Graph>(g, f.v, f.at);
			}();
			bool has_descended = false;
			while (!scan.exhausted()) {
				auto &&e = scan.current();
				vertex_id const w = graph::target(e);
				scan.advance();
				if (!static_cast<bool>(marks.try_visit(w))) continue;
				f.at = scan.pos(); // write back before push may dangle f
				uint32 const cd = f.depth + 1;
				vertex_id const fv = f.v;
				stack.push_back({w, fv, detail::edge_scan<Graph>::initial(g, w), cd,
								 std::invoke(init, visit{w, fv, cd}), Edge(e)});
				has_descended = true;
				break;
			}
			if (has_descended) continue;
			auto &top = stack.back();
			visit const un{top.v, top.parent, top.depth};
			std::invoke(finalize, top.acc, un);
			if (stack.size() == 1) return std::move(top.acc);
			auto &par = stack[stack.size() - 2];
			std::invoke(fold, par.acc, std::move(top.acc), visit{par.v, par.parent, par.depth}, visit{un}, std::as_const(top.edge));
			stack.pop_back();
			if constexpr (detail::retains_dfs_rows<Graph>) rows.trim(stack.size());
		}
	}

	/** @brief @ref atl::graph::dfs_fold without a finalize step (init + fold only). */
	template<detail::scannable_graph Graph, typename Init, typename Fold>
		requires dfs_fold_callbacks<Graph, Init, Fold, detail::fold_no_finalize>
			  && std::constructible_from<Init, Init &&> && std::constructible_from<Fold, Fold &&>
	[[nodiscard]] constexpr auto dfs_fold(Graph const &g, vertex_id root, Init init, Fold fold) {
		return ::atl::graph::dfs_fold(g, root, Init(std::move(init)), Fold(std::move(fold)), detail::fold_no_finalize{});
	}

	/** @brief The three dfs events of an @ref atl::graph::events bundle, unused slots @ref atl::graph::skip. */
	template<dfs_enter_event Enter, dfs_seen_edge_event SeenEdge, dfs_exit_event Exit>
	struct event_set {
		[[no_unique_address]] Enter enter;		  ///< Discovery callback.
		[[no_unique_address]] SeenEdge seen_edge; ///< Non-tree-edge callback.
		[[no_unique_address]] Exit exit;		  ///< Completion callback.
	};

	namespace detail {
		/**
		 * @brief The first tuple element filling dfs role @p Role (0 enter, 1
		 *        seen_edge, 2 exit), or @ref atl::graph::skip if none does. The element
		 *        keeps its original value category (the tuple holds forwarding
		 *        references), so an rvalue callable is moved into the bundle,
		 *        never copied.
		 */
		template<int Role, std::size_t I = 0, typename Tuple>
			requires(Role >= 0 && Role <= 2) && requires { typename std::tuple_size<Tuple>::type; }
				 && (std::tuple_size_v<Tuple> <= 3 && I <= std::tuple_size_v<Tuple>)
		[[nodiscard]] constexpr auto dfs_event_for(Tuple &t) {
			constexpr std::size_t selected = []<std::size_t... Index>(std::index_sequence<Index...>) {
				std::size_t result = std::tuple_size_v<Tuple>;
				((Index >= I && result == std::tuple_size_v<Tuple>
						  && (Role == 0	  ? dfs_enter_event<std::remove_cvref_t<std::tuple_element_t<Index, Tuple>>>
							  : Role == 1 ? dfs_seen_edge_event<std::remove_cvref_t<std::tuple_element_t<Index, Tuple>>>
										  : dfs_exit_event<std::remove_cvref_t<std::tuple_element_t<Index, Tuple>>>)
					  ? result = Index
					  : result),
				 ...);
				return result;
			}(std::make_index_sequence<std::tuple_size_v<Tuple>>{});
			if constexpr (selected == std::tuple_size_v<Tuple>)
				return skip;
			else
				return std::forward<std::tuple_element_t<selected, Tuple>>(std::get<selected>(t));
		}
	}

	/**
	 * @brief Bundle 1-3 dfs event callables given **in any order**, roles
	 *        inferred from their signatures (the three arities are distinct),
	 *        missing roles filled with @ref atl::graph::skip, as in
	 *        `dfs_visit(g, s, events([&](vertex_id v, vertex_id p) { ... }))`.
	 *
	 * Rejected at compile time: a callable matching no role, a catch-all
	 * matching several (ambiguous), and two callables claiming the same role.
	 */
	template<typename... Events>
		requires(sizeof...(Events) >= 1 && sizeof...(Events) <= 3
				 && (std::constructible_from<std::decay_t<Events>, Events &&> && ...)
				 && ((detail::dfs_roles<std::decay_t<Events>> == 1) && ...)
				 && (0 + ... + int(dfs_enter_event<std::decay_t<Events>>)) <= 1
				 && (0 + ... + int(dfs_seen_edge_event<std::decay_t<Events>>)) <= 1
				 && (0 + ... + int(dfs_exit_event<std::decay_t<Events>>)) <= 1)
	[[nodiscard]] constexpr auto events(Events &&...event) {
		auto refs = std::forward_as_tuple(std::forward<Events>(event)...);
		return event_set{detail::dfs_event_for<0>(refs), detail::dfs_event_for<1>(refs), detail::dfs_event_for<2>(refs)};
	}

	/** @brief dfs_visit over an @ref atl::graph::events bundle. */
	template<detail::scannable_graph Graph, dfs_enter_event Enter, dfs_seen_edge_event SeenEdge, dfs_exit_event Exit>
		requires detail::forwardable_events<Enter, SeenEdge, Exit>
	constexpr void dfs_visit(Graph const &g, vertex_id source, event_set<Enter, SeenEdge, Exit> bundle) {
		::atl::graph::dfs_visit(g, source, std::move(bundle.enter), std::move(bundle.seen_edge), std::move(bundle.exit));
	}

	/** @brief dfs_visit over an @ref atl::graph::events bundle with caller-owned visited state. */
	template<detail::scannable_graph Graph, visit_marker Marker, dfs_enter_event Enter,
			 dfs_seen_edge_event SeenEdge, dfs_exit_event Exit>
		requires detail::forwardable_events<Enter, SeenEdge, Exit>
	constexpr void dfs_visit(Graph const &g, vertex_id source, Marker &marker, event_set<Enter, SeenEdge, Exit> bundle) {
		::atl::graph::dfs_visit(g, source, marker, std::move(bundle.enter), std::move(bundle.seen_edge),
								std::move(bundle.exit));
	}

	/** @brief Whole-graph dfs_visit over an @ref atl::graph::events bundle. */
	template<detail::scannable_graph Graph, dfs_enter_event Enter, dfs_seen_edge_event SeenEdge, dfs_exit_event Exit>
		requires detail::forwardable_events<Enter, SeenEdge, Exit>
	constexpr void dfs_visit(Graph const &g, event_set<Enter, SeenEdge, Exit> bundle) {
		::atl::graph::dfs_visit(g, std::move(bundle.enter), std::move(bundle.seen_edge), std::move(bundle.exit));
	}

	/**
	 * @brief Whole-graph dfs_visit over an @ref atl::graph::events bundle with caller-owned
	 * visited state.
	 */
	template<detail::scannable_graph Graph, visit_marker Marker, dfs_enter_event Enter,
			 dfs_seen_edge_event SeenEdge, dfs_exit_event Exit>
		requires detail::forwardable_events<Enter, SeenEdge, Exit>
	constexpr void dfs_visit(Graph const &g, Marker &marker, event_set<Enter, SeenEdge, Exit> bundle) {
		::atl::graph::dfs_visit(g, marker, std::move(bundle.enter), std::move(bundle.seen_edge), std::move(bundle.exit));
	}
}
