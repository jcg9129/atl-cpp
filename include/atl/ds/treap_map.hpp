#pragma once
#include <atl/ds/detail/algebra.hpp>
#include <atl/ds/detail/forward_element.hpp>
#include <atl/ds/detail/heterogeneous_key.hpp>
#include <atl/ds/detail/key_value_entry.hpp>
#include <atl/ds/detail/treap_base.hpp>
#include <atl/types/algebraic.hpp>
#include <atl/types/alias.hpp>
#include <atl/types/tags.hpp>
#include <atl/utils/assert.hpp>
#include <atl/utils/hash.hpp>
#include <atl/utils/prefetch.hpp>
#include <concepts>
#include <cstddef>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <ranges>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace atl {
	/**
	 * @brief Keyed treap: an ordered map with order statistics and value folds
	 *        over key ranges, in expected O(log n) under unbiased independent priorities.
	 *
	 * The ordered-set workhorse for keys `hierarchical_bitset` cannot serve
	 * (arbitrary ordered types, unbounded universes): insert/erase/lookup by key,
	 * `rank`/`kth`, predecessor/successor, key-range split/erase/visit, and —
	 * when an `Op` is supplied — `fold(lo, hi)` folding the *mapped values* of
	 * every key in `[lo, hi)`, read-only. Keys are unique (map semantics). Built
	 * on the same `detail::treap_base` engine as `treap_sequence`.
	 *
	 * Lookups accept any key-like argument; when `Compare::is_transparent` is
	 * present (the default `std::ranges::less` has it) an argument the
	 * comparator orders against `Key` directly is compared without building a
	 * `Key` (a `std::string_view` against `std::string` keys), except mixed
	 * arithmetic arguments such as `contains(1.5)` on int keys convert to `Key`.
	 *
	 * Update and traversal callbacks may read this map and siblings and reserve
	 * sibling storage, but must not insert into or erase from this map or any
	 * handle sharing its pool;
	 * callback arguments follow the usual pool-reallocation invalidation rule.
	 *
	 * `treap_set<Key>` is the mapped-value-free alias.
	 *
	 * @note Maps sharing a pool (copies do: their cloned nodes go to the
	 *       source's pool; `sibling` and `split` results do) share one
	 *       node array: a reference returned by `at`,
	 *       `find`, `kth`, `next`, `prev` or `update` is invalidated by any
	 *       node-allocating call on any of them.
	 *
	 * Expected bounds require unbiased priorities and seed-independent inputs.
	 * Duplicate unions retain the larger priority, so depth is bounded as in a
	 * treap of every element merged in, duplicates included: expected O(log N)
	 * for N such elements, plus O(N / 2^32) from 32-bit priority ties. Worst-case depth is linear.
	 *
	 * Allocating time bounds amortize shared-pool growth: one growing call can
	 * also relocate O(P) constructed slots, including siblings and recycled slots.
	 * Releasing the last owner, including through assignment, adds O(P) cleanup.
	 *
	 * @tparam Key     The key type.
	 * @tparam Value   The mapped type, or `void` for a set.
	 * @tparam Compare A strict weak order over `Key` (default `<`).
	 * @tparam Op      Optional fold over mapped values (values for a map, keys
	 *                 for a set): any `op(T, T)` convertible to `T`.
	 */
	template<std::semiregular Key, typename Value = void, typename Compare = std::ranges::less, typename Op = void>
		requires(std::strict_weak_order<Compare const &, Key const &, Key const &>
				 && (std::is_void_v<Value> || std::semiregular<Value>)
				 && (std::is_void_v<Op>
					 || (std::is_void_v<Value> ? binary_operation<Op, Key> : binary_operation<Op, Value>)))
	class treap_map {
		static constexpr bool has_value = !std::is_void_v<Value>;
		static constexpr bool has_op = !std::is_void_v<Op>;

		/** @brief What Op folds over: mapped values for a map, the keys for a set. */
		using fold_type = std::conditional_t<has_value, std::conditional_t<has_value, Value, Key>, Key>;

		struct no_slot {};

		struct no_value_slot {};

		struct no_aggregate_slot {};

		struct value_slot {
			std::conditional_t<has_value, Value, no_slot> value;
		};

		struct aggregate_slot {
			std::conditional_t<has_op, fold_type, no_slot> aggregate;
		};

		struct node : std::conditional_t<has_value, value_slot, no_value_slot>,
					  std::conditional_t<has_op, aggregate_slot, no_aggregate_slot> {
			Key key;
			uint32 left = 0, right = 0, size = 1, priority = 0;
		};

		template<typename X>
		using slot = std::conditional_t<std::is_void_v<X>, no_slot, X>;

		struct pool {
			std::vector<node> nodes;
			uint32 recycled = 0;
			std::size_t recycled_size = 0;
			uint64 rng;
			[[no_unique_address]] Compare comp;
			[[no_unique_address]] slot<Op> op;
			[[no_unique_address]] std::conditional_t<has_op, fold_type, no_slot> id;

			pool()
				requires std::default_initializable<Compare> && std::default_initializable<slot<Op>>
				: rng(detail::hash_seed() ^ 0x9e3779b97f4a7c15ULL), comp{}, op{}, id{} {
				nodes.emplace_back();
				nodes[0].size = 0;
				if constexpr (has_op) nodes[0].aggregate = id;
			}

			explicit pool(Compare compare, slot<Op> fold = {}, std::conditional_t<has_op, fold_type, no_slot> identity = {})
				: rng(detail::hash_seed() ^ 0x9e3779b97f4a7c15ULL), comp(detail::move_or_copy(compare)), op(detail::move_or_copy(fold)), id(std::move(identity)) {
				nodes.emplace_back(); // id 0 = null: size 0
				nodes[0].size = 0;
				if constexpr (has_op) nodes[0].aggregate = id;
			}

			fold_type const &fold_type_of(node const &nd) const
				requires(has_op)
			{
				if constexpr (has_value)
					return nd.value;
				else
					return nd.key;
			}

			decltype(auto) fold_values(auto &&a, auto &&b) const
				requires has_op && requires { detail::invoke_algebra<fold_type>(op, std::forward<decltype(a)>(a), std::forward<decltype(b)>(b)); }
			{ return detail::invoke_algebra<fold_type>(op, std::forward<decltype(a)>(a), std::forward<decltype(b)>(b)); }

			template<typename Left, typename Right>
				requires std::predicate<Compare const &, Left const &, Right const &>
			bool compare_keys(Left const &a, Right const &b) const { return std::invoke(comp, a, b); }

			uint32 left(uint32 t) const { return nodes[t].left; }

			uint32 right(uint32 t) const { return nodes[t].right; }

			uint32 size(uint32 t) const { return nodes[t].size; }

			uint32 priority(uint32 t) const { return nodes[t].priority; }

			// Recovery preserves ownership even when algebra cannot be called again.
			// Aggregates and lazy state may be unspecified after a callable throws.
			void recover_left(uint32 t, uint32 l) noexcept {
				nodes[t].left = l;
				nodes[t].size = 1 + size(l) + size(nodes[t].right);
			}

			void recover_right(uint32 t, uint32 r) noexcept {
				nodes[t].right = r;
				nodes[t].size = 1 + size(nodes[t].left) + size(r);
			}

			uint32 recover_merge(uint32 a, uint32 b) noexcept {
				if (a == 0 || b == 0) return a | b;
				if (priority(a) < priority(b)) {
					recover_left(b, recover_merge(a, nodes[b].left));
					return b;
				}
				recover_right(a, recover_merge(nodes[a].right, b));
				return a;
			}

			std::pair<uint32, uint32> recover_split(uint32 t, uint32 k) noexcept {
				if (t == 0) return {0, 0};
				uint32 const ls = size(nodes[t].left);
				if (ls < k) {
					auto const parts = recover_split(nodes[t].right, k - ls - 1);
					recover_right(t, parts.first);
					return {t, parts.second};
				}
				auto const parts = recover_split(nodes[t].left, k);
				recover_left(t, parts.second);
				return {parts.first, t};
			}

			void pull_aggregate(node &nd)
				requires(has_op)
			{
				nd.aggregate = fold_values(fold_values(nodes[nd.left].aggregate, fold_type_of(nd)), nodes[nd.right].aggregate);
			}

			void pull(uint32 t) {
				node &nd = nodes[t];
				nd.size = 1 + nodes[nd.left].size + nodes[nd.right].size;
				if constexpr (has_op) pull_aggregate(nd);
			}

			uint32 rebind(uint32 t, uint32 l, uint32 r) {
				nodes[t].left = l;
				nodes[t].right = r;
				pull(t);
				return t;
			}

			uint32 rebind_left(uint32 t, uint32 l) {
				nodes[t].left = l;
				pull(t);
				return t;
			}

			uint32 rebind_right(uint32 t, uint32 r) {
				nodes[t].right = r;
				pull(t);
				return t;
			}

			uint32 push(uint32 t) { return t; } // no tags in the keyed treap

			// Request both children before resolving the direction of descent.
			// Index zero is a valid sentinel.
			void prefetch_children(node const &nd) const {
				atl::prefetch(std::addressof(nodes[nd.left]));
				atl::prefetch(std::addressof(nodes[nd.right]));
			}

			/** @brief Room for @p extra more nodes beyond the live ones and the recycled ids. */
			void reserve(std::size_t extra) {
				if (extra > recycled_size) {
					atl_assert(extra - recycled_size <= (std::numeric_limits<uint32>::max)() - nodes.size());
					nodes.reserve(nodes.size() + (extra - recycled_size));
				}
			}

			uint32 make(Key key, uint32 source = 0) {
				bool const reused = recycled != 0;
				uint32 const nid = reused ? recycled : uint32(nodes.size());
				if (!reused) {
					atl_assert(nodes.size() < (std::numeric_limits<uint32>::max)());
					nodes.emplace_back();
				}
				node &nd = nodes[nid];
				try {
					nd.key = std::move(key);
					if constexpr (has_op && !has_value) nd.aggregate = nd.key;
				} catch (...) {
					if (!reused) nodes.pop_back();
					throw;
				}
				if (reused) {
					recycled = nd.right;
					--recycled_size;
				}
				nd.left = nd.right = 0;
				nd.size = 1;
				// A clone keeps its priority. Unions discard duplicate keys, so
				// copies cannot concatenate equal priorities at distinct keys.
				nd.priority = source == 0 ? uint32(detail::splitmix64(rng += 0x9e3779b97f4a7c15ULL) >> 32) : nodes[source].priority;
				return nid;
			}

			template<typename T>
			static void reset(T &value) noexcept {
				try {
					value = T{};
				} catch (...) {
				}
			}

			void free_node(uint32 t) noexcept {
				node &nd = nodes[t];
				if constexpr (!std::is_trivially_destructible_v<Key>) reset(nd.key);
				if constexpr (has_value && !std::is_trivially_destructible_v<Value>) reset(nd.value);
				if constexpr (has_op && !std::is_trivially_destructible_v<fold_type>) reset(nd.aggregate);
				nd.right = recycled;
				recycled = t;
				++recycled_size;
			}

			void recycle(uint32 t) noexcept {
				if (t == 0) return;
				recycle(nodes[t].left);
				recycle(nodes[t].right);
				free_node(t);
			}

			uint32 clone(uint32 t) {
				if (t == 0) return 0;
				uint32 l = 0, r = 0, nid = 0;
				try {
					prefetch_children(nodes[t]);
					l = clone(nodes[t].left);
					r = clone(nodes[t].right);
					nid = make(nodes[t].key, t);
					node &nd = nodes[nid];
					if constexpr (has_value) nd.value = std::as_const(nodes[t]).value;
					nd.left = std::exchange(l, 0);
					nd.right = std::exchange(r, 0);
					nd.size = nodes[t].size;
					if constexpr (has_op) nd.aggregate = std::as_const(nodes[t]).aggregate;
					return nid;
				} catch (...) {
					recycle(l);
					recycle(r);
					recycle(nid);
					throw;
				}
			}
		};

		using base = detail::treap_base;

		std::shared_ptr<pool> pool_;
		uint32 root_ = 0;

		treap_map(std::shared_ptr<pool> shared, uint32 root) : pool_(std::move(shared)), root_(root) {}

		/**
		 * @brief @p k as the comparator should see it: by reference when it is a
		 *        `Key` or a heterogeneous key, otherwise converted to one `Key`.
		 */
		template<detail::ordered_lookup_key<Key, Compare> Lookup>
		static decltype(auto) as_lookup(Lookup const &k) {
			if constexpr (std::same_as<Lookup, Key> || detail::heterogeneous_key_for<Lookup, Key, Compare>)
				return (k);
			else
				return Key(k);
		}

		/** @brief Split subtree @p t into (keys < k, keys >= k). */
		template<detail::ordered_lookup_key<Key, Compare> Lookup>
		std::pair<uint32, uint32> split_key(uint32 t, Lookup const &k) {
			return base::split(*pool_, t, [&](pool &p, uint32 x) { return p.compare_keys(p.nodes[x].key, k); });
		}

		/** @brief Split subtree @p t into (keys <= k, keys > k). */
		template<detail::ordered_lookup_key<Key, Compare> Lookup>
		std::pair<uint32, uint32> split_key_inclusive(uint32 t, Lookup const &k) {
			return base::split(*pool_, t, [&](pool &p, uint32 x) { return !p.compare_keys(k, p.nodes[x].key); });
		}

		/** @brief Node id holding exactly @p k, or 0. Read-only descent. */
		template<detail::ordered_lookup_key<Key, Compare> Lookup>
		uint32 find_node(Lookup const &k) const {
			if (!pool_) return 0;
			uint32 t = root_, candidate = 0;
			while (t != 0) {
				node const &nd = pool_->nodes[t];
				if (pool_->compare_keys(nd.key, k)) {
					t = nd.right;
				} else {
					candidate = t;
					t = nd.left;
				}
			}
			return candidate != 0 && !pool_->compare_keys(k, pool_->nodes[candidate].key) ? candidate : 0;
		}

		/** @brief Fold of values with keys >= lo inside subtree t (whole right subtrees read their aggregate). */
		template<detail::ordered_lookup_key<Key, Compare> Lookup>
		fold_type fold_from(uint32 t, Lookup const &lo) const
			requires(has_op)
		{
			if (t == 0) return pool_->id;
			node const &nd = pool_->nodes[t];
			if (pool_->compare_keys(nd.key, lo)) return fold_from(nd.right, lo);
			return pool_->fold_values(pool_->fold_values(fold_from(nd.left, lo), pool_->fold_type_of(nd)), pool_->nodes[nd.right].aggregate);
		}

		/** @brief Fold of values with keys < hi inside subtree t. */
		template<detail::ordered_lookup_key<Key, Compare> Lookup>
		fold_type fold_until(uint32 t, Lookup const &hi) const
			requires(has_op)
		{
			if (t == 0) return pool_->id;
			node const &nd = pool_->nodes[t];
			if (!pool_->compare_keys(nd.key, hi)) return fold_until(nd.left, hi);
			return pool_->fold_values(pool_->fold_values(pool_->nodes[nd.left].aggregate, pool_->fold_type_of(nd)), fold_until(nd.right, hi));
		}

	public:
		/** @brief Stored key type. */
		using key_type = Key;
		/** @brief Type used for positions and element counts. */
		using size_type = std::size_t;

		/** @brief A key without a mapped value: what the set tier's `kth`/`next`/`prev` return. */
		struct set_entry {
			Key const &key; ///< Stored key; invalidated when its node is erased or the pool reallocates.
		};

		/** @brief A key with its mapped value: what the map tier's `kth`/`next`/`prev` return. */
		struct map_entry {
			Key const &key;			  ///< Stored key; invalidated when its node is erased or the pool reallocates.
			slot<Value> const &value; ///< Mapped value; shares the key reference's lifetime.
		};

		/**
		 * @brief A stored entry, by reference into the pool: `{key}` for a set,
		 *        `{key, value}` for a map. Invalidated like any returned reference
		 *        (see the class note).
		 */
		using entry = std::conditional_t<has_value, map_entry, set_entry>;

	private:
		entry entry_of(uint32 t) const {
			node const &nd = pool_->nodes[t];
			if constexpr (has_value)
				return {nd.key, nd.value};
			else
				return {nd.key};
		}

		/**
		 * @brief Linear-time build from a range sorted by the comparator with no
		 *        duplicates: a Cartesian tree over the stored priorities kept on
		 *        a right-spine stack, each node pulled when it leaves the stack
		 *        (its subtree is then final).
		 */
		template<std::ranges::input_range R>
			requires(has_value ? detail::key_value_entry<detail::forwarded_element_t<R>, Key, slot<Value>> : std::convertible_to<detail::forwarded_element_t<R>, Key>)
		void build_sorted(R &&entries) {
			if constexpr (std::ranges::sized_range<R>) pool_->reserve(std::ranges::size(entries));
			std::vector<uint32> spine;
			uint32 last_id = 0;
			atl::detail::for_each_range(entries, [&](auto &&e) {
				auto &&element = detail::forward_element<R>(std::forward<decltype(e)>(e));
				uint32 nid;
				if constexpr (has_value) {
					nid = pool_->make(Key(std::get<0>(std::forward<decltype(element)>(element))));
					pool_->nodes[nid].value = Value(std::get<1>(std::forward<decltype(element)>(element)));
				} else {
					nid = pool_->make(Key(std::forward<decltype(element)>(element)));
				}
				atl_assert(last_id == 0 || pool_->compare_keys(pool_->nodes[last_id].key, pool_->nodes[nid].key));
				last_id = nid;
				uint32 last = 0;
				while (!spine.empty() && pool_->priority(spine.back()) < pool_->priority(nid)) {
					last = spine.back();
					spine.pop_back();
					pool_->pull(last);
				}
				pool_->nodes[nid].left = last;
				if (!spine.empty()) pool_->nodes[spine.back()].right = nid;
				spine.push_back(nid);
			});
			for (uint32 const id : std::views::reverse(spine)) pool_->pull(id);
			root_ = spine.empty() ? 0 : spine.front();
		}

	public:
		/**
		 * @brief Not available on the fold tier: a fold needs its identity, which
		 * only the `(identity, op)` constructor supplies.
		 * @note Not constexpr (uses a shared_ptr node pool).
		 */
		treap_map()
			requires(!has_op && std::default_initializable<Compare>)
			: pool_(std::make_shared<pool>()) {}

		/** @brief Construct an empty tree with the supplied comparator. @param comp Key order. @note Not constexpr (uses a shared_ptr node pool). */
		explicit treap_map(Compare comp)
			requires(!has_op)
			: pool_(std::make_shared<pool>(detail::move_or_copy(comp))) {}

		/**
		 * @brief Fold tier: supply the value monoid `(op, identity)` the key-range
		 * queries fold with. The template only gates the tier; both
		 * parameters are non-deduced, so arguments convert as usual.
		 * @note Not constexpr (uses a shared_ptr node pool).
		 */
		template<typename OpArg = Op>
			requires(has_op && std::same_as<OpArg, Op>)
		treap_map(fold_type identity, std::type_identity_t<OpArg> op, Compare comp = {}) : pool_(std::make_shared<pool>(detail::move_or_copy(comp), detail::move_or_copy(op), std::move(identity))) {}

		/**
		 * @brief Build from @p entries — keys for a set, `(key, value)` pairs for a
		 *        map — already sorted by @p comp with no duplicate keys, in O(n)
		 *        instead of n inserts. Elements are moved out of an owning rvalue
		 *        range and copied otherwise.
		 * @pre @p entries is strictly increasing under @p comp (asserted).
		 * @complexity O(n)
		 * @note Not constexpr (uses a shared_ptr node pool).
		 */
		template<std::ranges::input_range R>
			requires(!has_op
					 && (has_value ? detail::key_value_entry<detail::forwarded_element_t<R>, Key, slot<Value>>
								   : std::convertible_to<detail::forwarded_element_t<R>, Key>))
		treap_map(sorted_unique_t, R &&entries, Compare comp = {}) : treap_map(detail::move_or_copy(comp)) {
			build_sorted(std::forward<R>(entries));
		}

		/**
		 * @brief Build from a sorted unique range on the fold tier.
		 * Fold tier: also supplies the value monoid, as the `(identity, op)` constructor.
		 * @note Not constexpr (uses a shared_ptr node pool).
		 */
		template<std::ranges::input_range R, typename OpArg = Op>
			requires(has_op && std::same_as<OpArg, Op>
					 && (has_value ? detail::key_value_entry<detail::forwarded_element_t<R>, Key, slot<Value>>
								   : std::convertible_to<detail::forwarded_element_t<R>, Key>))
		treap_map(sorted_unique_t, R &&entries, fold_type identity, std::type_identity_t<OpArg> op, Compare comp = {})
			: treap_map(std::move(identity), detail::move_or_copy(op), detail::move_or_copy(comp)) {
			build_sorted(std::forward<R>(entries));
		}

		/** @brief Clone the source nodes into its shared pool. @param o Source handle. @complexity Amortized O(source size), plus O(P) on shared-pool growth @note Not constexpr (uses a shared_ptr node pool). */
		treap_map(treap_map const &o) : pool_(o.pool_) {
			if (pool_) {
				root_ = pool_->clone(o.root_);
			}
		}

		/** @brief Transfer the pool and tree root. @param o Source, empty on return. @complexity O(1) @note Not constexpr (uses a shared_ptr node pool). */
		treap_map(treap_map &&o) noexcept : pool_(o.pool_), root_(std::exchange(o.root_, 0)) {}

		/** @brief Build a copy, then replace this handle. @param o Source tree. @return `*this`. @complexity Amortized O(destination size + source size), plus O(P) on pool growth or last-owner release @note Not constexpr (uses a shared_ptr node pool). */
		treap_map &operator=(treap_map const &o) {
			if (this != std::addressof(o)) {
				treap_map copy(o);
				std::swap(pool_, copy.pool_);
				std::swap(root_, copy.root_);
			}
			return *this;
		}

		/** @brief Recycle this tree, then transfer the source handle. @param o Source, empty on return. @return `*this`. @complexity O(destination size), plus O(P) on last-owner release @note Not constexpr (uses a shared_ptr node pool). */
		treap_map &operator=(treap_map &&o) noexcept {
			if (this != std::addressof(o)) {
				if (pool_) pool_->recycle(root_);
				pool_ = o.pool_;
				root_ = o.root_;
				o.root_ = 0;
			} else {
				clear();
			}
			return *this;
		}

		/** @brief Recycle this handle's nodes into its shared pool. @complexity O(n), plus O(P) for the last pool owner @note Not constexpr (uses a shared_ptr node pool). */
		~treap_map() {
			// The last handle releases the entire pool, including recycled slots.
			if (pool_.use_count() > 1) pool_->recycle(root_);
		}

		/** @brief Number of elements in this handle; zero for a moved-from handle. @complexity O(1) @note Not constexpr (uses a shared_ptr node pool). */
		std::size_t size() const noexcept { return pool_ ? pool_->nodes[root_].size : 0; }

		/** @brief Whether this handle contains no elements. @complexity O(1) @note Not constexpr (uses a shared_ptr node pool). */
		bool empty() const noexcept { return size() == 0; }

		/**
		 * @brief Make room in the (shared) pool for @p n more keys, so the next
		 *        @p n insertions never regrow the node array.
		 * @complexity O(pool size) when it reallocates
		 * @note Not constexpr (uses a shared_ptr node pool).
		 */
		void reserve(std::size_t n) {
			atl_assert(pool_ != nullptr);
			pool_->reserve(n);
		}

		/** @brief Whether @p k is present. @complexity expected O(log n) @note Not constexpr (uses a shared_ptr node pool). */
		template<detail::ordered_lookup_key<Key, Compare> Lookup = Key>
		[[nodiscard]] bool contains(Lookup const &k) const {
			return find_node(as_lookup(k)) != 0;
		}

		/**
		 * @brief Insert @p key (set tier); returns true if newly added.
		 * @complexity expected amortized O(log n)
		 * @note Not constexpr (uses a shared_ptr node pool).
		 */
		bool insert(Key key)
			requires(!has_value)
		{
			atl_assert(pool_ != nullptr);
			return upsert<false>(key, no_slot{}).second;
		}

		/**
		 * @brief Insert `{key, value}` (map tier); existing value kept. Returns true if
		 * newly inserted. @complexity expected amortized O(log n)
		 * @note Not constexpr (uses a shared_ptr node pool).
		 */
		template<typename V = Value>
			requires(has_value && std::same_as<V, Value>)
		bool insert(Key key, std::type_identity_t<V> value) {
			atl_assert(pool_ != nullptr);
			return upsert<false>(key, [&](uint32 id, bool) { pool_->nodes[id].value = std::move(value); }).second;
		}

		/**
		 * @brief Insert or overwrite (map tier); returns true if newly inserted.
		 * @complexity expected amortized O(log n)
		 * @note Not constexpr (uses a shared_ptr node pool).
		 */
		template<typename V = Value>
			requires(has_value && std::same_as<V, Value>)
		bool insert_or_assign(Key key, std::type_identity_t<V> value) {
			atl_assert(pool_ != nullptr);
			return upsert<true>(key, [&](uint32 id, bool) { pool_->nodes[id].value = std::move(value); }).second;
		}

		/**
		 * @brief Replace the value at @p key by `f(value)` (map tier), inserting
		 *        `f(Value{})` when @p key is absent — `m[k] += d` in one
		 *        descent, with one pull-up of the path. Returns the new value.
		 * @param key Key to update, or insert when absent.
		 * @param f Invoked exactly once.
		 * @complexity expected amortized O(log n)
		 */
		template<typename Update, typename V = Value>
			requires(has_value && std::same_as<V, Value> && update_function<Update, V>)
		V const &update(Key key, Update &&f) {
			atl_assert(pool_ != nullptr);
			// The callback may relocate the pool; assignment resolves its destination afterwards.
			auto const result = upsert<true>(key, [&](uint32 id, bool inserted) {
				if (inserted) {
					V const fresh{};
					pool_->nodes[id].value = atl::detail::invoke_converted<V>(f, fresh);
				} else {
					pool_->nodes[id].value = atl::detail::invoke_converted<V>(f, std::as_const(pool_->nodes[id].value));
				}
			});
			return pool_->nodes[result.first].value;
		}

		/**
		 * @brief The mapped value at @p k (map tier). @pre `contains(k)`
		 * @complexity expected O(log n)
		 */
		template<detail::ordered_lookup_key<Key, Compare> Lookup = Key, typename V = Value>
			requires(has_value && std::same_as<V, Value>)
		[[nodiscard]] V const &at(Lookup const &k) const {
			uint32 const t = find_node(as_lookup(k));
			atl_assert(t != 0);
			return pool_->nodes[t].value;
		}

		/**
		 * @brief The mapped value at @p k (map tier), or `nullptr` if absent — the
		 *        non-asserting counterpart of `at`.
		 * @complexity expected O(log n)
		 */
		template<detail::ordered_lookup_key<Key, Compare> Lookup = Key, typename V = Value>
			requires(has_value && std::same_as<V, Value>)
		[[nodiscard]] V const *find(Lookup const &k) const {
			uint32 const t = find_node(as_lookup(k));
			return t != 0 ? std::addressof(pool_->nodes[t].value) : nullptr;
		}

		/** @brief Remove @p k; returns true if it was present. @complexity expected O(log n) @note Not constexpr (uses a shared_ptr node pool). */
		template<detail::ordered_lookup_key<Key, Compare> Lookup = Key>
		bool erase(Lookup const &k) {
			atl_assert(pool_ != nullptr);
			pool &p = *pool_;
			search_path path;
			uint32 const hit = path.trace(p, root_, as_lookup(k));
			if (hit == 0) return false;
			// merge restores its inputs on failure. Commit only after it succeeds.
			path.link(p, root_) = base::merge(p, p.left(hit), p.right(hit));
			p.free_node(hit);
			for (std::size_t i = 0; i < path.depth; ++i) --p.nodes[path[i].id].size;
			path.pull_path(p);
			return true;
		}

		/**
		 * @brief Remove every key in `[lo, hi)`; returns how many were removed
		 *        (0 when the range is empty).
		 * @complexity expected O(log n + removed)
		 * @note Not constexpr (uses a shared_ptr node pool).
		 */
		template<detail::ordered_lookup_key<Key, Compare> Lo = Key, detail::ordered_lookup_key<Key, Compare> Hi = Key>
		std::size_t erase(Lo const &lo, Hi const &hi) {
			atl_assert(pool_ != nullptr);
			auto const &low = as_lookup(lo);
			auto const &high = as_lookup(hi);
			// no lo < hi test: lo and hi may be two different heterogeneous types
			// the comparator cannot order against each other, and an empty range
			// already yields an empty middle part
			uint32 l = root_, mid = 0, r = 0;
			try {
				auto const first = split_key(l, low);
				l = first.first;
				mid = first.second;
				auto const second = split_key(mid, high);
				mid = second.first;
				r = second.second;
				root_ = base::merge(*pool_, l, r);
			} catch (...) {
				root_ = pool_->recover_merge(pool_->recover_merge(l, mid), r);
				throw;
			}
			std::size_t const removed = pool_->size(mid);
			pool_->recycle(mid);
			return removed;
		}

		/**
		 * @brief Cut this map at @p k: keys `< k` stay, keys `>= k` move to the
		 *        returned map, which shares this map's pool (so it can be
		 *        `merge_union`'d back) — the inverse of `merge_union`.
		 * @complexity expected O(log n)
		 * @note Not constexpr (uses a shared_ptr node pool).
		 */
		template<detail::ordered_lookup_key<Key, Compare> Lookup = Key>
		[[nodiscard]] treap_map split(Lookup const &k) {
			atl_assert(pool_ != nullptr);
			auto [l, r] = split_key(root_, as_lookup(k));
			root_ = l;
			return treap_map(pool_, r);
		}

		/**
		 * @brief Number of keys strictly before @p k (also `k`'s index if present).
		 * @complexity expected O(log n)
		 * @note Not constexpr (uses a shared_ptr node pool).
		 */
		template<detail::ordered_lookup_key<Key, Compare> Lookup = Key>
		[[nodiscard]] std::size_t rank(Lookup const &k) const {
			if (!pool_) return 0;
			auto const &key = as_lookup(k);
			std::size_t count = 0;
			uint32 t = root_;
			while (t != 0) {
				node const &nd = pool_->nodes[t];
				if (pool_->compare_keys(nd.key, key)) {
					count += pool_->nodes[nd.left].size + 1;
					t = nd.right;
				} else {
					t = nd.left;
				}
			}
			return count;
		}

		/**
		 * @brief The @p i-th smallest entry (`.key`, plus `.value` on the map tier).
		 * @pre `i < size()` @complexity expected O(log n)
		 * @note Not constexpr (uses a shared_ptr node pool).
		 */
		[[nodiscard]] entry kth(std::size_t i) const {
			atl_assert(pool_ && i < size());
			uint32 t = root_;
			auto k = uint32(i);
			for (;;) {
				node const &nd = pool_->nodes[t];
				uint32 const ls = pool_->nodes[nd.left].size;
				if (k < ls)
					t = nd.left;
				else if (k == ls)
					return entry_of(t);
				else
					k -= ls + 1, t = nd.right;
			}
		}

		/** @brief The entry with the smallest key `>= k`, if any. @complexity expected O(log n) @note Not constexpr (uses a shared_ptr node pool). */
		template<detail::ordered_lookup_key<Key, Compare> Lookup = Key>
		[[nodiscard]] std::optional<entry> next(Lookup const &k) const {
			if (!pool_) return std::nullopt;
			auto const &key = as_lookup(k);
			uint32 best = 0, t = root_;
			while (t != 0) {
				node const &nd = pool_->nodes[t];
				if (pool_->compare_keys(nd.key, key)) {
					t = nd.right;
				} else {
					best = t;
					t = nd.left;
				}
			}
			if (best == 0) return std::nullopt;
			return entry_of(best);
		}

		/** @brief The entry with the largest key `<= k`, if any. @complexity expected O(log n) @note Not constexpr (uses a shared_ptr node pool). */
		template<detail::ordered_lookup_key<Key, Compare> Lookup = Key>
		[[nodiscard]] std::optional<entry> prev(Lookup const &k) const {
			if (!pool_) return std::nullopt;
			auto const &key = as_lookup(k);
			uint32 best = 0, t = root_;
			while (t != 0) {
				node const &nd = pool_->nodes[t];
				if (pool_->compare_keys(key, nd.key)) {
					t = nd.left;
				} else {
					best = t;
					t = nd.right;
				}
			}
			if (best == 0) return std::nullopt;
			return entry_of(best);
		}

		/**
		 * @brief Fold of the values (keys, for a set) of every key in `[lo, hi)` —
		 * read-only. @complexity expected O(log n)
		 * @note Not constexpr (uses a shared_ptr node pool).
		 */
		template<detail::ordered_lookup_key<Key, Compare> Lo = Key, detail::ordered_lookup_key<Key, Compare> Hi = Key>
			requires(has_op)
		[[nodiscard]] fold_type fold(Lo const &lo, Hi const &hi) const {
			atl_assert(pool_ != nullptr);
			auto const &low = as_lookup(lo);
			auto const &high = as_lookup(hi);
			// descend to the highest node inside [lo, hi) (none when the range is
			// empty); its left arm folds keys >= lo, its right arm keys < hi
			uint32 t = root_;
			while (t != 0) {
				node const &nd = pool_->nodes[t];
				if (!pool_->compare_keys(nd.key, low) && pool_->compare_keys(nd.key, high)) {
					return pool_->fold_values(pool_->fold_values(fold_from(nd.left, low), pool_->fold_type_of(nd)),
											  fold_until(nd.right, high));
				}
				t = pool_->compare_keys(nd.key, low) ? nd.right : nd.left;
			}
			return pool_->id;
		}

		/** @brief Fold of every value (key, for a set). @complexity O(1) @note Not constexpr (uses a shared_ptr node pool). */
		[[nodiscard]] fold_type fold() const
			requires(has_op)
		{
			atl_assert(pool_ != nullptr);
			return root_ != 0 ? pool_->nodes[root_].aggregate : pool_->id;
		}

		/** @brief In-order visit: `visit(key)` (set) or `visit(key, value)` (map). @note Not constexpr (uses a shared_ptr node pool). */
		template<typename Visit>
			requires(has_value ? std::invocable<Visit &, Key const &, slot<Value> const &>
							   : std::invocable<Visit &, Key const &>)
		void for_each(Visit visit) const {
			if (pool_) visit_subtree(root_, visit);
		}

		/**
		 * @brief In-order visit of the keys in `[lo, hi)` only: `visit(key)` (set)
		 *        or `visit(key, value)` (map); subtrees outside the range are
		 *        never entered.
		 * @complexity expected O(log n + visited)
		 * @note Not constexpr (uses a shared_ptr node pool).
		 */
		template<detail::ordered_lookup_key<Key, Compare> Lo, detail::ordered_lookup_key<Key, Compare> Hi, typename Visit>
			requires(has_value ? std::invocable<Visit &, Key const &, slot<Value> const &>
							   : std::invocable<Visit &, Key const &>)
		void for_each(Lo const &lo, Hi const &hi, Visit visit) const {
			if (!pool_) return;
			auto const &low = as_lookup(lo);
			auto const &high = as_lookup(hi);
			visit_range(root_, low, high, visit);
		}

		/** @brief Release this handle's nodes to its shared pool. @complexity O(n) @note Not constexpr (uses a shared_ptr node pool). */
		void clear() {
			if (pool_) pool_->recycle(root_);
			root_ = 0;
		}

		/**
		 * @brief An empty map sharing this map's pool — the prerequisite for
		 * `merge_union` (and O(1), unlike copying-then-clearing).
		 * @note Not constexpr (uses a shared_ptr node pool).
		 */
		[[nodiscard]] treap_map sibling() const {
			atl_assert(pool_ != nullptr);
			return treap_map(pool_, 0);
		}

		/**
		 * @brief Absorb @p other (distinct source on the same pool; emptied by the call): the union of the two
		 * key sets, keeping **this** map's value on duplicate keys. Expected
		 * O(m log(1 + n/m)) for sizes n >= m — asymptotically better than inserting
		 * the smaller map element by element when the key ranges interleave
		 * little. @complexity expected O(m log(1 + n/m)) with independent unbiased priorities;
		 * after duplicate unions, depth is expected O(log N + N / 2^32) in all elements merged in.
		 * @note After allocation or callable failure, the destination permits only clear,
		 * assignment or destruction; the source is empty and bystanders are unchanged.
		 * @note Not constexpr (uses a shared_ptr node pool).
		 */
		void merge_union(treap_map &&other) {
			atl_assert(this != std::addressof(other) && pool_ && other.pool_ == pool_);
			if constexpr (!has_op && std::is_nothrow_copy_constructible_v<Key>
						  && std::is_nothrow_invocable_r_v<bool, Compare const &, Key const &, Key const &>
						  && (!has_value || std::is_nothrow_move_assignable_v<Value>)) {
				root_ = merge_trees_nothrow(root_, other.root_, true);
				other.root_ = 0;
			} else {
				merge_trees(root_, other.root_, true);
			}
		}

	private:
		template<typename Visit>
			requires(has_value ? std::invocable<Visit &, Key const &, slot<Value> const &> : std::invocable<Visit &, Key const &>)
		void visit_subtree(uint32 t, Visit &visit) const {
			if (t == 0) return;
			visit_subtree(pool_->nodes[t].left, visit);
			if constexpr (has_value)
				std::invoke(visit, std::as_const(pool_->nodes[t].key), std::as_const(pool_->nodes[t].value));
			else
				std::invoke(visit, std::as_const(pool_->nodes[t].key));
			visit_subtree(pool_->nodes[t].right, visit);
		}

		template<detail::ordered_lookup_key<Key, Compare> Lo, detail::ordered_lookup_key<Key, Compare> Hi, typename Visit>
			requires(has_value ? std::invocable<Visit &, Key const &, slot<Value> const &> : std::invocable<Visit &, Key const &>)
		void visit_range(uint32 t, Lo const &lo, Hi const &hi, Visit &visit) const {
			if (t == 0) return;
			if (pool_->compare_keys(pool_->nodes[t].key, lo)) return visit_range(pool_->nodes[t].right, lo, hi, visit);
			if (!pool_->compare_keys(pool_->nodes[t].key, hi)) return visit_range(pool_->nodes[t].left, lo, hi, visit);
			visit_range(pool_->nodes[t].left, lo, hi, visit);
			if constexpr (has_value)
				std::invoke(visit, std::as_const(pool_->nodes[t].key), std::as_const(pool_->nodes[t].value));
			else
				std::invoke(visit, std::as_const(pool_->nodes[t].key));
			visit_range(pool_->nodes[t].right, lo, hi, visit);
		}

		/**
		 * @brief The ancestors of one search, recorded before any link changes.
		 *        Node ids survive pool relocation during leaf construction.
		 */
		struct search_path {
			/** @brief One step of the search. */
			struct edge {
				uint32 id;	///< The node passed.
				bool right; ///< Whether the search continued into its right child.
			};

			// Only the suffix of an unusually long path needs allocation.
			static constexpr std::size_t local_capacity = 64;
			edge local[local_capacity];
			std::vector<edge> extra;
			std::size_t depth = 0;

			edge const &operator[](std::size_t i) const {
				return i < local_capacity ? local[i] : extra[i - local_capacity];
			}

			template<detail::ordered_lookup_key<Key, Compare> Lookup>
			uint32 trace(pool const &p, uint32 t, Lookup const &key) {
				// Track the last left turn, just as in find_node. On a hit
				// only its strict ancestors need repair.
				std::size_t count = 0, bound = 0;
				node const *const nodes = p.nodes.data();
				while (t != 0) {
					node const &nd = nodes[t];
					p.prefetch_children(nd);
					bool const right = p.compare_keys(nd.key, key);
					if (count < local_capacity) [[likely]] {
						local[count].id = t;
						local[count].right = right;
					} else
						extra.push_back({t, right});
					++count;
					if (!right) bound = count;
					t = right ? nd.right : nd.left;
				}
				depth = count;
				if (bound == 0) return 0;
				uint32 const hit = (*this)[bound - 1].id;
				if (p.compare_keys(key, p.nodes[hit].key)) return 0;
				depth = bound - 1;
				return hit;
			}

			// Link from the last ancestor, or the owning handle for an empty path.
			uint32 &link(pool &p, uint32 &root) const {
				if (depth == 0) return root;
				auto const [t, right] = (*this)[depth - 1];
				node &nd = p.nodes[t];
				return right ? nd.right : nd.left;
			}

			void pull_path(pool &p) const {
				if constexpr (has_op)
					for (std::size_t i = depth; i != 0; --i) p.pull_aggregate(p.nodes[(*this)[i - 1].id]);
			}
		};

		// Every link and size is valid before calling user algebra. A rotation
		// moves the entire old subtree under x, so only its former root needs
		// a pull. The aggregate at x can wait until the last rotation.
		template<bool Assign, typename Write>
		std::pair<uint32, bool> upsert(Key &key, Write write) {
			pool &p = *pool_;
			search_path path;
			if (uint32 const hit = path.trace(p, root_, key); hit != 0) {
				if constexpr (Assign) {
					write(hit, false);
					if constexpr (has_op) {
						p.pull_aggregate(p.nodes[hit]);
						path.pull_path(p);
					}
				}
				return {hit, false};
			}
			uint32 const x = p.make(std::move(key));
			if constexpr (has_value) {
				try {
					write(x, true);
					if constexpr (has_op) p.pull_aggregate(p.nodes[x]);
				} catch (...) {
					p.free_node(x);
					throw;
				}
			}
			node &fresh = p.nodes[x];
			path.link(p, root_) = x;
			for (std::size_t i = 0; i < path.depth; ++i) ++p.nodes[path[i].id].size;
			while (path.depth != 0) {
				auto const [t, right] = path[path.depth - 1];
				node &nd = p.nodes[t];
				if (nd.priority >= fresh.priority) break;
				--path.depth;
				if (right) {
					nd.right = fresh.left;
					fresh.left = t;
				} else {
					nd.left = fresh.right;
					fresh.right = t;
				}
				path.link(p, root_) = x;
				fresh.size = nd.size;
				p.pull(t);
			}
			if constexpr (has_op) {
				if (fresh.size != 1) p.pull_aggregate(fresh);
				path.pull_path(p);
			}
			return {x, true};
		}

		// With no fold and nonthrowing key/comparator/value operations, union needs
		// no recovery state. Keep its ordinary value-returning recursion in that case.
		uint32 merge_trees_nothrow(uint32 a, uint32 b, bool a_wins) noexcept {
			if (a == 0 || b == 0) return a | b;
			if (pool_->priority(a) < pool_->priority(b)) {
				std::swap(a, b);
				a_wins = !a_wins;
			}
			Key const k = std::as_const(pool_->nodes[a]).key;
			auto [bl, rest] = split_key(b, k);
			auto [dup, br] = split_key_inclusive(rest, k);
			if (dup != 0) {
				if constexpr (has_value) {
					if (!a_wins) pool_->nodes[a].value = std::move(pool_->nodes[dup].value);
				}
				pool_->free_node(dup); // a single node: no subtree walk needed
			}
			uint32 const l = merge_trees_nothrow(pool_->left(a), bl, a_wins);
			uint32 const r = merge_trees_nothrow(pool_->right(a), br, a_wins);
			return pool_->rebind(a, l, r);
		}

		// Union of two subtrees; `a_wins` says whose value survives a duplicate
		// key (tracked across the priority swap, so semantics stay deterministic).
		void merge_trees(uint32 &a, uint32 &b, bool a_wins) {
			if (a == 0 || b == 0) {
				a |= std::exchange(b, 0);
				return;
			}
			if (pool_->priority(a) < pool_->priority(b)) {
				std::swap(a, b);
				a_wins = !a_wins;
			}
			uint32 bl = 0, dup = 0, br = 0;
			try {
				Key const k = std::as_const(pool_->nodes[a]).key;
				auto const first = split_key(b, k);
				bl = first.first;
				b = first.second;
				auto const second = split_key_inclusive(b, k);
				dup = second.first;
				br = second.second;
				b = 0;
				if (dup != 0) {
					if constexpr (has_value) {
						if (!a_wins) pool_->nodes[a].value = std::move(pool_->nodes[dup].value);
					}
					pool_->free_node(std::exchange(dup, 0));
				}
				merge_trees(pool_->nodes[a].left, bl, a_wins);
				merge_trees(pool_->nodes[a].right, br, a_wins);
				pool_->pull(a);
			} catch (...) {
				// Ordering and aggregates may be lost, but every detached node is owned.
				pool_->recover_left(a, pool_->nodes[a].left);
				b = pool_->recover_merge(pool_->recover_merge(bl, dup), pool_->recover_merge(b, br));
				a = pool_->recover_merge(a, b);
				b = 0;
				throw;
			}
		}
	};

	/** @brief Ordered set of keys: `treap_map` without mapped values. */
	template<typename Key, typename Compare = std::ranges::less, typename Op = void>
	using treap_set = treap_map<Key, void, Compare, Op>;
}
