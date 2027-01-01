#pragma once
#include <atl/config.hpp>
#include <atl/graph/lca.hpp>
#include <atl/types/alias.hpp>
#include <atl/utils/assert.hpp>
#include <algorithm>
#include <bit>
#include <concepts>
#include <cstddef>
#include <functional>
#include <limits>
#include <memory>
#include <ranges>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace atl::graph::detail {
	template<typename Callback, typename T>
	concept depth_dp_init_callback = std::invocable<Callback &, graph::vertex_id const &, graph::vertex_id const &, std::span<T> const &>;

	template<typename Callback, typename T>
	concept depth_dp_vertex_callback = std::invocable<Callback &, graph::vertex_id const &, std::span<T> const &>;

	template<typename Callback, typename T>
	concept depth_dp_merge_callback = std::invocable<Callback &, graph::vertex_id const &, graph::vertex_id const &, std::span<T> const &, std::span<T const>>;

	/** @brief Shared iterative rooting and long-first layout, without an ancestor engine. */
	class long_path_layout {
		std::vector<uint32> parent_, depth_, root_, height_, long_child_, top_, order_, slot_, exit_slot_;

		constexpr void build() {
			std::size_t const n = size();
			atl_assert(order_.size() == n); // an unreachable parent cycle is invalid
			height_.assign(n, 1);
			long_child_.assign(n, none);
			std::vector<uint32> subtree(n, 1);
			for (std::size_t i = n; i-- > 0;) {
				uint32 const v = order_[i], p = parent_[v];
				if (p == none) continue;
				subtree[p] += subtree[v];
				if (height_[v] + 1 > height_[p]) {
					height_[p] = height_[v] + 1;
					long_child_[p] = v;
				}
			}
			top_.resize(n);
			slot_.resize(n);
			exit_slot_.resize(n);
			std::vector<uint32> preorder(n);
			uint32 next_tree = 0;
			for (uint32 const v : order_) {
				uint32 const p = parent_[v], count = subtree[v];
				uint32 entry = 0;
				if (p == none) {
					entry = next_tree;
					next_tree += count;
					top_[v] = v;
				} else if (long_child_[p] == v) {
					entry = slot_[p] + 1;
					top_[v] = top_[p];
				} else {
					entry = subtree[p]; // parent's cursor, after its long subtree
					subtree[p] += count;
					top_[v] = v;
				}
				slot_[v] = entry;
				exit_slot_[v] = entry + count;
				preorder[entry] = v;
				subtree[v] = entry + 1 + (long_child_[v] == none ? 0 : subtree[long_child_[v]]);
			}
			order_ = std::move(preorder);
		}

		template<adjacency_graph Graph>
		constexpr void grow(Graph const &g, vertex_id r) {
			root_[r] = r;
			std::size_t const first = order_.size();
			order_.push_back(r);
			for (std::size_t i = first; i < order_.size(); ++i) {
				uint32 const v = order_[i];
				for (auto const &edge : graph::out_edges(g, v)) {
					vertex_id const w = graph::target(edge);
					atl_assert(w < size());
					if (root_[w] != none) continue;
					root_[w] = r;
					parent_[w] = v;
					depth_[w] = depth_[v] + 1;
					order_.push_back(w);
				}
			}
		}

	public:
		constexpr long_path_layout() = default;

		template<adjacency_graph Graph>
		constexpr long_path_layout(Graph const &g, vertex_id r) {
			std::size_t const n = graph::vertex_count(g);
			atl_assert(n > 0 && n < (std::size_t(1) << 31));
			parent_.assign(n, none);
			depth_.assign(n, 0);
			root_.assign(n, none);
			order_.reserve(n);
			if (r != none) {
				atl_assert(r < n);
				grow(g, r);
			}
			for (uint32 v = 0; v < n; ++v)
				if (root_[v] == none) grow(g, v);
			build();
		}

		template<typename Parents>
			requires vertex_range<Parents const> && std::convertible_to<std::ranges::range_reference_t<Parents const>, vertex_id>
		constexpr explicit long_path_layout(Parents const &parents) {
			{
				auto parents_it = std::ranges::begin(parents);
				auto parents_last = std::ranges::end(parents);
				for (; parents_it != parents_last; ++parents_it) {
					auto &&p = *parents_it;
					parent_.push_back(tree_vertex_id(std::forward<decltype(p)>(p)));
				}
			}
			std::size_t const n = size();
			atl_assert(n > 0 && n < (std::size_t(1) << 31));
			std::vector<uint32> offset(n + 1, 0);
			for (std::size_t v = 0; v < n; ++v) {
				if (parent_[v] == v) parent_[v] = none;
				atl_assert(parent_[v] == none || parent_[v] < n);
				if (parent_[v] != none) ++offset[parent_[v] + 1];
			}
			for (std::size_t v = 0; v < n; ++v) offset[v + 1] += offset[v];
			std::vector<uint32> children(offset.back()), cursor = offset;
			for (uint32 v = 0; v < n; ++v)
				if (parent_[v] != none) children[cursor[parent_[v]]++] = v;
			depth_.assign(n, 0);
			root_.assign(n, none);
			order_.reserve(n);
			for (uint32 v = 0; v < n; ++v)
				if (parent_[v] == none) {
					root_[v] = v;
					order_.push_back(v);
				}
			for (std::size_t i = 0; i < order_.size(); ++i) {
				uint32 const v = order_[i];
				for (uint32 a = offset[v]; a < offset[v + 1]; ++a) {
					uint32 const w = children[a];
					depth_[w] = depth_[v] + 1;
					root_[w] = root_[v];
					order_.push_back(w);
				}
			}
			build();
		}

		constexpr void swap(long_path_layout &other) noexcept {
			parent_.swap(other.parent_);
			depth_.swap(other.depth_);
			root_.swap(other.root_);
			height_.swap(other.height_);
			long_child_.swap(other.long_child_);
			top_.swap(other.top_);
			order_.swap(other.order_);
			slot_.swap(other.slot_);
			exit_slot_.swap(other.exit_slot_);
		}

		/**
		 * @brief Allocation-free depth DP over the long-path buffer layout.
		 * @param buffer Exactly size() live user states; initial contents need not be identities.
		 * @param init Called once as init(v, long_child, a); long_child is none at a leaf.
		 *             a[1..] is inherited from the finished long child; writes a[0].
		 * @param merge Called as merge(v, child, a, c) once per short child, in unspecified order.
		 *              c is the child's finished height(child)-entry array, disjoint from a.
		 * @param finish Called once as finish(v, a) after all merges. Save answers here:
		 *               ancestors can overwrite a later. Per-vertex state belongs to the caller.
		 * @pre buffer.size() == size(). Callbacks obey the inheritance/merge contract and
		 *      neither modify this index nor invalidate buffer's storage.
		 * @complexity O(n) driver work, O(1) auxiliary space, no allocations or recursion.
		 *             Merging each short-child array linearly takes O(n) total element work.
		 * @note Reverse long-first preorder suffices: each child finishes before its parent,
		 *       and a parent's slice contains only its long chain, never a short subtree.
		 */
		// Keep caller-owned scalar state visible to the optimiser across all three callbacks.
		template<typename T, typename Init, typename Merge, typename Finish>
			requires depth_dp_init_callback<Init, T> && depth_dp_merge_callback<Merge, T> && depth_dp_vertex_callback<Finish, T>
		ATL_ALWAYS_INLINE constexpr void depth_dp(std::span<T> buffer, Init &&init, Merge &&merge, Finish &&finish) const {
			atl_assert(buffer.size() == size());
			for (std::size_t i = size(); i-- > 0;) {
				graph::vertex_id const v = order_[i], long_child = long_child_[v];
				auto const a = std::span<T>(buffer.data() + i, height_[v]);
				auto const end = exit_slot_[v];
				auto at = long_child == graph::none ? end : exit_slot_[long_child];
				if (at == end) {
					std::invoke(init, v, long_child, a);
					std::invoke(finish, v, a);
					continue;
				}
				std::invoke(init, v, long_child, a);
				for (; at < end;) {
					graph::vertex_id const child = order_[at];
					std::invoke(merge, v, child, a, std::span<T const>(buffer.data() + at, height_[child]));
					at = exit_slot_[child];
				}
				std::invoke(finish, v, a);
			}
		}

		/** @brief Number of indexed vertices. @complexity O(1) */
		constexpr std::size_t size() const { return parent_.size(); }

		/** @brief Hop distance from the component root. @pre v < size(). @complexity O(1) */
		[[nodiscard]] constexpr uint32 depth(vertex_id v) const {
			atl_assert(v < size());
			return depth_[v];
		}

		/** @brief Parent, or none at a root. @pre v < size(). @complexity O(1) */
		[[nodiscard]] constexpr vertex_id parent(vertex_id v) const {
			atl_assert(v < size());
			return parent_[v];
		}

		/** @brief Component root. @pre v < size(). @complexity O(1) */
		[[nodiscard]] constexpr vertex_id root(vertex_id v) const {
			atl_assert(v < size());
			return root_[v];
		}

		/** @brief Vertices on a longest downward path; a leaf has height 1. @pre v < size(). @complexity O(1) */
		[[nodiscard]] constexpr uint32 height(vertex_id v) const {
			atl_assert(v < size());
			return height_[v];
		}

		/** @brief Maximum-height child, or none at a leaf; ties unspecified. @pre v < size(). @complexity O(1) */
		[[nodiscard]] constexpr vertex_id long_child(vertex_id v) const {
			atl_assert(v < size());
			return long_child_[v];
		}

		/** @brief Top of the long chain containing v. @pre v < size(). @complexity O(1) */
		[[nodiscard]] constexpr vertex_id top(vertex_id v) const {
			atl_assert(v < size());
			return top_[v];
		}

		/** @brief Position of v in order(), and start of its height(v)-entry DP array. @pre v < size(). @complexity O(1) */
		[[nodiscard]] constexpr uint32 slot(vertex_id v) const {
			atl_assert(v < size());
			return slot_[v];
		}

		/** @brief Exclusive subtree end in order(). @pre v < size(). @complexity O(1) */
		[[nodiscard]] constexpr uint32 exit_slot(vertex_id v) const {
			atl_assert(v < size());
			return exit_slot_[v];
		}

		/** @brief Long-first preorder; borrowed until assignment or destruction. @complexity O(1) */
		[[nodiscard]] constexpr std::vector<uint32> const &order() const { return order_; }

		/** @brief Long-child-first postorder, computed on demand. @complexity O(n) time and output storage. */
		constexpr void postorder(std::vector<uint32> &out) const {
			out.resize(size());
			// At a subtree's exclusive preorder end, exactly depth(v) ancestors
			// remain open. All other preceding vertices have already closed.
			for (uint32 const v : order_) out[exit_slot_[v] - 1 - depth_[v]] = v;
		}

		/** @brief Owning long-child-first postorder. @complexity O(n) time and storage. */
		[[nodiscard]] constexpr std::vector<uint32> postorder() const {
			std::vector<uint32> out;
			postorder(out);
			return out;
		}
	};

	/** @brief Extended long chains; at most 2n vertex entries and one index per vertex. */
	struct long_path_ladders {
		std::vector<uint32> position, vertices;

		constexpr void build(long_path_layout const &layout) {
			position.resize(layout.size());
			std::size_t total = 0;
			for (uint32 const v : layout.order())
				if (layout.top(v) == v) total += layout.height(v) + (std::min)(layout.height(v), layout.depth(v));
			vertices.resize(total);
			std::size_t at = 0;
			for (uint32 const v : layout.order()) {
				if (layout.top(v) != v) continue;
				uint32 const extension = (std::min)(layout.height(v), layout.depth(v));
				uint32 u = v;
				for (uint32 i = 0; i < extension; ++i) {
					u = layout.parent(u);
					vertices[at + extension - 1 - i] = u;
				}
				at += extension;
				for (u = v; u != none; u = layout.long_child(u)) {
					position[u] = uint32(at);
					vertices[at++] = u;
				}
			}
		}

		[[nodiscard]] constexpr vertex_id above(vertex_id v, uint32 k) const {
			atl_assert(position[v] >= k);
			return vertices[position[v] - k];
		}

		constexpr void swap(long_path_ladders &other) noexcept {
			position.swap(other.position);
			vertices.swap(other.vertices);
		}
	};

	/** @brief Jump rows for selected vertices, filled directly from a preorder root path. */
	struct long_path_jump_rows {
		std::vector<uint32> vertices;
		uint32 levels = 0;

		constexpr void build(long_path_layout const &layout, std::vector<uint32> const &row, std::size_t rows) {
			uint32 deepest = 0;
			for (uint32 const v : layout.order()) deepest = (std::max)(deepest, layout.depth(v));
			levels = uint32(std::bit_width(deepest));
			atl_assert(levels == 0 || rows <= (std::numeric_limits<std::size_t>::max)() / levels);
			vertices.assign(rows * levels, none);
			std::vector<uint32> path;
			path.reserve(std::size_t(deepest) + 1);
			for (uint32 const v : layout.order()) {
				uint32 const d = layout.depth(v);
				path.resize(d);
				path.push_back(v);
				if (row[v] == none) continue;
				for (uint32 j = 0; j < levels && (uint32(1) << j) <= d; ++j)
					vertices[std::size_t(row[v]) * levels + j] = path[d - (uint32(1) << j)];
			}
		}

		[[nodiscard]] constexpr vertex_id ancestor(long_path_ladders const &ladders, uint32 row, uint32 k) const {
			uint32 const j = uint32(std::bit_width(k)) - 1;
			vertex_id const u = vertices[std::size_t(row) * levels + j];
			return ladders.above(u, k - (uint32(1) << j));
		}

		constexpr void swap(long_path_jump_rows &other) noexcept {
			vertices.swap(other.vertices);
			std::swap(levels, other.levels);
		}
	};

	/** @brief One full jump row per vertex, then one extended-ladder lookup per query. */
	struct long_path_full_jumps {
		long_path_ladders ladders;
		long_path_jump_rows jumps;

		constexpr void build(long_path_layout const &layout) {
			ladders.build(layout);
			std::vector<uint32> row(layout.size());
			for (uint32 v = 0; v < layout.size(); ++v) row[v] = v;
			jumps.build(layout, row, layout.size());
		}

		[[nodiscard]] constexpr vertex_id ancestor(long_path_layout const &, vertex_id v, uint32 k) const {
			return k == 0 ? v : jumps.ancestor(ladders, v, k);
		}

		constexpr void swap(long_path_full_jumps &other) noexcept {
			ladders.swap(other.ladders);
			jumps.swap(other.jumps);
		}
	};

	/** @brief Engine contract for the shared owning index. */
	template<typename Engine>
	concept long_path_ancestor_engine = std::default_initializable<Engine> && std::is_nothrow_default_constructible_v<Engine> && std::copy_constructible<Engine>
									 && requires(Engine &engine, Engine &other, long_path_layout const &layout, vertex_id v, uint32 k) {
											engine.build(layout);
											{ engine.swap(other) } noexcept;
											{ std::as_const(engine).ancestor(layout, v, k) } -> std::same_as<vertex_id>;
										};

	/** @brief Shared ownership guarantees and constructor contract for the benchmark engines. */
	template<long_path_ancestor_engine Engine>
	class long_path_index : public long_path_layout {
		Engine engine_;

		[[nodiscard]] static constexpr vertex_id checked_root(vertex_id r) {
			atl_assert(r != none);
			return r;
		}

		constexpr void swap(long_path_index &other) noexcept {
			long_path_layout::swap(other);
			engine_.swap(other.engine_);
		}

	public:
		/** @brief Independent copy of the owned state. */
		constexpr long_path_index(long_path_index const &) = default;

		/** @brief Transfer ownership, leaving the source empty; no allocation. */
		constexpr long_path_index(long_path_index &&other) noexcept { swap(other); }

		/** @brief Copy with the strong exception guarantee. */
		constexpr long_path_index &operator=(long_path_index const &other) {
			if (this == std::addressof(other)) return *this;
			long_path_index copy(other);
			swap(copy);
			return *this;
		}

		/** @brief Transfer ownership, leaving the source empty; self-move is a no-op. */
		constexpr long_path_index &operator=(long_path_index &&other) noexcept {
			if (this == std::addressof(other)) return *this;
			long_path_index moved(std::move(other));
			swap(moved);
			return *this;
		}

		/** @brief Root that component at r, every other component at its smallest id. */
		template<adjacency_graph Graph>
		constexpr long_path_index(Graph const &g, vertex_id r) : long_path_layout(g, checked_root(r)) {
			engine_.build(*this);
		}

		/** @brief Root every component at its smallest id. */
		template<adjacency_graph Graph>
		constexpr explicit long_path_index(Graph const &g) : long_path_layout(g, none) { engine_.build(*this); }

		/** @brief Parent array; none, signed -1 or self denotes a root. */
		template<typename Parents>
			requires vertex_range<Parents const> && std::convertible_to<std::ranges::range_reference_t<Parents const>, vertex_id>
		constexpr explicit long_path_index(Parents const &parents) : long_path_layout(parents) { engine_.build(*this); }

		/** @brief k-th ancestor, starting at v; none past the root. @pre v < size(). @complexity O(1) worst case. */
		[[nodiscard]] constexpr vertex_id ancestor(vertex_id v, uint32 k) const {
			atl_assert(v < size());
			return k > depth(v) ? none : engine_.ancestor(*this, v, k);
		}
	};
}

namespace atl::graph {
	/**
	 * @brief Long-path decomposition of a static rooted forest, with constant-time
	 * level ancestors and a shared-buffer layout for depth-indexed tree DP.
	 * Long children maximize height (vertices, including the child); ties unspecified.
	 * Copies own independent state; copy assignment has the strong exception
	 * guarantee. Nonthrowing moves allocate nothing and leave the source empty.
	 * @pre Nonempty input, n < 2^31; graph inputs are symmetric forests
	 * (documented only). Parent ids and acyclicity, roots and query ids are asserted.
	 * @complexity O(n log n) build and storage, O(1) queries; on-demand postorder
	 * takes O(n). All traversals use heap buffers without per-vertex recursion.
	 * Allocation failures propagate. See docs/long-path-decomposition.md.
	 */
	class long_path_decomposition : public detail::long_path_index<detail::long_path_full_jumps> {
		using base = detail::long_path_index<detail::long_path_full_jumps>;

	public:
		using base::base;
	};
}
