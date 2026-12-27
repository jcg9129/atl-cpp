#pragma once
#include <atl/ds/detail/algebra.hpp>
#include <atl/ds/detail/forward_element.hpp>
#include <atl/ds/detail/treap_base.hpp>
#include <atl/types/algebraic.hpp>
#include <atl/types/alias.hpp>
#include <atl/utils/assert.hpp>
#include <atl/utils/hash.hpp>
#include <concepts>
#include <cstddef>
#include <functional>
#include <iterator>
#include <limits>
#include <memory>
#include <ranges>
#include <type_traits>
#include <utility>
#include <vector>

namespace atl {
	/**
	 * @brief Implicit treap: a sequence with expected amortized O(log n) surgery anywhere.
	 *
	 * A randomized balanced tree ordered by *position* (no keys): insert or erase
	 * at any index, split off a suffix, concatenate — all expected amortized O(log n) —
	 * with the segment-tree algebra available on top. Capability is opt-in
	 * through the template arguments, in the `lazy_segment_tree` vocabulary:
	 *
	 *  - `treap_sequence<T>` — the plain rope: surgery only;
	 *  - `treap_sequence<T, Op>` — adds `fold(l, r)` range folds and
	 *    `max_right`, with `(T, op, s_identity)` a monoid;
	 *  - `treap_sequence<T, Op, F, Mapping, Compose>` — adds `apply(l, r, f)`
	 *    lazy tags, under the same laws as the lazy tree (mapping distributes
	 *    over op and the identity tag acts as identity; carry widths inside `T` when a tag's effect depends on them).
	 *
	 * Sequences derived from one origin (via `split` / copies) share a node
	 * pool; each handle owns its nodes (destruction recycles them). `concat`
	 * requires the shared pool. Copying is a deep amortized O(n) rebuild — use `split` /
	 * moves for the cheap paths. Priorities are seeded per process (see `atl::set_hash_seed`), expected bounds assume inputs independent of the seed; worst-case depth is linear.
	 *
	 * @note References returned by `at` point into the shared pool's node
	 *       storage: any call that allocates a node (`insert`, `push_back`,
	 *       `push_front`, every `emplace*`, copying, copy assignment, building) on this handle **or any handle
	 *       sharing its pool** may reallocate it and dangle them. Copy the
	 *       value out before mutating.
	 *
	 * @note Constructor algebra arguments are non-deduced; const-qualified callable
	 *       types accept ordinary callable arguments. Defaulted template parameters
	 *       keep disabled tiers from declaring void parameters.
	 *
	 * @note A range implicitly convertible to size_t can match count constructors
	 * or count deduction guides, bypassing a narrowing range guide. Pass a range
	 * view without that conversion to force range deduction. Count parameters keep
	 * their fixed size_t type to preserve braced counts.
	 *
	 * @tparam T       The element type.
	 * @tparam Op      Optional element fold: any `op(T, T)` convertible to `T`.
	 * @tparam F       Optional tag type applied to ranges (requires `Op`).
	 * @tparam Mapping Tag application `mapping(F, T)` (with `F`).
	 * @tparam Compose Tag composition `compose(F, F)`, newer first (with `F`).
	 * @tparam IsReversible Whether reversal and reverse aggregates are enabled.
	 */
	template<std::semiregular T, typename Op = void, typename F = void, typename Mapping = void,
			 typename Compose = void, bool IsReversible = false>
		requires((std::is_void_v<Op> || binary_operation<Op, T>)
				 && (std::is_void_v<F> == std::is_void_v<Mapping>)
				 && (std::is_void_v<F> == std::is_void_v<Compose>)
				 && (std::is_void_v<F> || (!std::is_void_v<Op> && std::semiregular<F>))
				 && (std::is_void_v<Mapping> || action<Mapping, F, T>)
				 && (std::is_void_v<Compose> || binary_operation<Compose, F>))
	class treap_sequence {
		static constexpr bool has_op = !std::is_void_v<Op>;
		static constexpr bool has_tags = !std::is_void_v<F>;

		struct no_slot {};

		struct no_agg_slot {};

		struct no_tag_slot {};

		struct no_rev_slot {};

		struct no_agg_rev_slot {};

		struct aggregate_slot {
			T aggregate;
		};

		struct tag_slot {
			std::conditional_t<has_tags, F, no_slot> tag;
		};

		struct reversed_slot {
			bool is_reversed = false;
		};

		struct reversed_aggregate_slot {
			T reversed_aggregate; ///< fold in reversed order, for correct folds under pending flips
		};

		struct node : std::conditional_t<has_op, aggregate_slot, no_agg_slot>,
					  std::conditional_t<has_tags, tag_slot, no_tag_slot>,
					  std::conditional_t<IsReversible, reversed_slot, no_rev_slot>,
					  std::conditional_t<IsReversible && has_op, reversed_aggregate_slot, no_agg_rev_slot> {
			T value;
			uint32 left = 0, right = 0, size = 1, priority = 0;
		};

		template<typename X>
		using slot = std::conditional_t<std::is_void_v<X>, no_slot, X>;

		/**
		 * @brief The shared node pool: storage, recycling, algebra, and the
		 * `detail::treap_store` interface the engine drives.
		 */
		struct pool {
			std::vector<node> nodes;
			uint32 recycled = 0;
			uint64 rng;
			[[no_unique_address]] slot<Op> op;
			[[no_unique_address]] slot<Mapping> mapping;
			[[no_unique_address]] slot<Compose> compose;
			[[no_unique_address]] std::conditional_t<has_op, T, no_slot> element_identity;
			[[no_unique_address]] slot<F> tag_identity;

			explicit pool(slot<Op> fold = {}, slot<Mapping> map = {}, slot<Compose> composition = {},
						  std::conditional_t<has_op, T, no_slot> identity = {}, slot<F> tag_unit = {})
				: rng(detail::hash_seed() ^ 0x9e3779b97f4a7c15ULL), op(detail::move_or_copy(fold)), mapping(detail::move_or_copy(map)), compose(detail::move_or_copy(composition)),
				  element_identity(std::move(identity)), tag_identity(std::move(tag_unit)) {
				nodes.emplace_back(); // id 0 = null: size 0, never read otherwise
				nodes[0].size = 0;
				if constexpr (has_op) nodes[0].aggregate = element_identity;
				if constexpr (IsReversible && has_op) nodes[0].reversed_aggregate = element_identity;
			}

			decltype(auto) fold_values(auto &&a, auto &&b) const
				requires has_op && requires { detail::invoke_algebra<T>(op, std::forward<decltype(a)>(a), std::forward<decltype(b)>(b)); }
			{ return detail::invoke_algebra<T>(op, std::forward<decltype(a)>(a), std::forward<decltype(b)>(b)); }

			decltype(auto) map_value(auto &&tag_value, auto &&value) const
				requires has_tags && requires { detail::invoke_algebra<T>(mapping, std::forward<decltype(tag_value)>(tag_value), std::forward<decltype(value)>(value)); }
			{ return detail::invoke_algebra<T>(mapping, std::forward<decltype(tag_value)>(tag_value), std::forward<decltype(value)>(value)); }

			decltype(auto) compose_tags(auto &&a, auto &&b) const
				requires has_tags && requires { detail::invoke_algebra<slot<F>>(compose, std::forward<decltype(a)>(a), std::forward<decltype(b)>(b)); }
			{ return detail::invoke_algebra<slot<F>>(compose, std::forward<decltype(a)>(a), std::forward<decltype(b)>(b)); }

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

			// Branchless in-order aggregate: the null sentinel's aggregate holds
			// s_identity (established at construction, never rebound), so folding
			// straight through null sides is lawful without per-child conditions.
			void pull(uint32 t) {
				node &nd = nodes[t];
				nd.size = 1 + nodes[nd.left].size + nodes[nd.right].size;
				if constexpr (has_op) nd.aggregate = fold_values(fold_values(nodes[nd.left].aggregate, nd.value), nodes[nd.right].aggregate);
				if constexpr (IsReversible && has_op)
					nd.reversed_aggregate = fold_values(fold_values(nodes[nd.right].reversed_aggregate, nd.value), nodes[nd.left].reversed_aggregate);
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

			/**
			 * @brief Fold @p f into node @p t: value and aggregate updated now, tag
			 * composed for the subtree below (same convention as the lazy tree).
			 */
			template<typename FArg = F>
				requires(has_tags && std::same_as<FArg, F>)
			void apply_tag(uint32 t, FArg const &f) {
				node &nd = nodes[t];
				nd.value = map_value(f, nd.value);
				if constexpr (has_op) nd.aggregate = map_value(f, nd.aggregate);
				if constexpr (IsReversible && has_op) nd.reversed_aggregate = map_value(f, nd.reversed_aggregate);
				nd.tag = compose_tags(f, nd.tag);
			}

			/**
			 * @brief Mark subtree @p t as reversed: its own aggregates flip now, the
			 * structural swap stays pending (settled by `push`).
			 */
			void flip(uint32 t)
				requires(IsReversible)
			{
				if (t == 0) return;
				node &nd = nodes[t];
				nd.is_reversed = !nd.is_reversed;
				if constexpr (has_op) std::swap(nd.aggregate, nd.reversed_aggregate);
			}

			uint32 push(uint32 t) {
				if constexpr (IsReversible) {
					if (node &nd = nodes[t]; nd.is_reversed) {
						std::swap(nd.left, nd.right);
						flip(nd.left);
						flip(nd.right);
						nd.is_reversed = false;
					}
				}
				if constexpr (has_tags) {
					node &nd = nodes[t];
					// An identity tag has nothing to settle — skip the child
					// mapping/compose calls when F can be compared.
					if constexpr (std::equality_comparable<F>)
						if (nd.tag == tag_identity) return t;
					if (nd.left != 0) apply_tag(nd.left, nd.tag);
					if (nd.right != 0) apply_tag(nd.right, nd.tag);
					nd.tag = tag_identity;
				}
				return t;
			}

			/**
			 * @brief A fresh detached node holding `T(args...)`: one construction
			 *        plus one move into the slot; growth can relocate existing nodes.
			 */
			template<typename... Args>
				requires std::constructible_from<T, Args...>
			uint32 make(Args &&...args) {
				// built before the node array may grow: an argument can alias an
				// element of this very pool (clone, `emplace_back(s.at(0))`)
				T value(std::forward<Args>(args)...);
				bool const reused = recycled != 0;
				uint32 const id = reused ? recycled : uint32(nodes.size());
				if (!reused) {
					atl_assert(nodes.size() < (std::numeric_limits<uint32>::max)());
					nodes.emplace_back();
				}
				node &nd = nodes[id];
				try {
					nd.value = std::move(value);
					if constexpr (has_op) nd.aggregate = nd.value;
					if constexpr (IsReversible && has_op) nd.reversed_aggregate = nd.value;
					if constexpr (has_tags) nd.tag = tag_identity;
				} catch (...) {
					if (!reused)
						nodes.pop_back();
					else
						release_payload(id);
					throw;
				}
				if (reused) recycled = nd.right;
				nd.left = nd.right = 0;
				nd.size = 1;
				nd.priority = uint32(detail::splitmix64(rng += 0x9e3779b97f4a7c15ULL) >> 32);
				if constexpr (IsReversible) nd.is_reversed = false;
				return id;
			}

			void release_payload(uint32 t) noexcept {
				// Releasing retained resources must not add a throwing requirement to
				// destruction. A failed reset leaves a live object in the free slot.
				[[maybe_unused]] auto const reset = []<typename Value>(Value &value) noexcept {
					try {
						value = Value{};
					} catch (...) {
					}
				};
				node &nd = nodes[t];
				if constexpr (!std::is_trivially_destructible_v<T>) {
					reset(nd.value);
					if constexpr (has_op) reset(nd.aggregate);
					if constexpr (IsReversible && has_op) reset(nd.reversed_aggregate);
				}
				if constexpr (has_tags && !std::is_trivially_destructible_v<F>) reset(nd.tag);
			}

			void recycle(uint32 &t) noexcept {
				if (t == 0) return;
				// Reset resources before putting this slot on the intrusive free list.
				release_payload(t);
				recycle(nodes[t].left);
				recycle(nodes[t].right);
				uint32 const id = std::exchange(t, 0);
				nodes[id].right = recycled;
				recycled = id;
			}
		};

		using base = detail::treap_base;

		std::shared_ptr<pool> pool_;
		uint32 root_ = 0;

		treap_sequence(std::shared_ptr<pool> shared, uint32 root) : pool_(std::move(shared)), root_(root) {}

		std::pair<uint32, uint32> split_prefix(uint32 t, std::size_t k) {
			return base::split_at(*pool_, t, uint32(k));
		}

		// Detached roots remain owned until the operation commits. Recovery does
		// not invoke user algebra: a second exception must not escape unwinding.
		struct parts {
			treap_sequence &owner;
			uint32 prefix, middle = 0, suffix = 0;
			bool active = true;

			explicit parts(treap_sequence &sequence) : owner(sequence), prefix(sequence.root_) {}

			parts(parts const &) = delete;

			~parts() {
				if (active) owner.root_ = owner.pool_->recover_merge(owner.pool_->recover_merge(prefix, middle), suffix);
			}

			void split(std::size_t l, std::size_t r) {
				auto const first = owner.split_prefix(prefix, r);
				prefix = first.first;
				suffix = first.second;
				auto const second = owner.split_prefix(prefix, l);
				prefix = second.first;
				middle = second.second;
			}

			void join() {
				prefix = base::merge(*owner.pool_, prefix, middle);
				middle = 0;
				prefix = base::merge(*owner.pool_, prefix, suffix);
				suffix = 0;
				owner.root_ = prefix;
				active = false;
			}
		};

		// Fold of the non-empty [l, r) inside subtree t (subtree-local indices),
		// accumulating pending path tags instead of settling them, and — on the
		// reversible tier — the parity `is_flipped` of ancestors' pending flips: odd
		// parity mirrors child roles and reads reversed aggregates. `acc`
		// excludes t's own tag: a node's value/aggregate already include it.
		template<typename... Acc>
			requires(sizeof...(Acc) == (has_tags ? 1 : 0) && (std::convertible_to<Acc const &, slot<F>> && ...))
		T fold_range(uint32 t, uint32 l, uint32 r, bool is_flipped, Acc const &...acc) const {
			node const &nd = pool_->nodes[t];
			if (l == 0 && r == nd.size) {
				T const &whole = [&]() -> T const & {
					if constexpr (IsReversible && has_op)
						return is_flipped ? nd.reversed_aggregate : nd.aggregate;
					else
						return nd.aggregate;
				}();
				if constexpr (has_tags)
					return pool_->map_value(acc..., whole);
				else
					return whole;
			}
			bool is_child_flipped = is_flipped;
			if constexpr (IsReversible) is_child_flipped = is_flipped != nd.is_reversed;
			uint32 const lc = is_child_flipped ? nd.right : nd.left, rc = is_child_flipped ? nd.left : nd.right;
			uint32 const ls = pool_->nodes[lc].size;
			auto const fold = [&](uint32 child, uint32 cl, uint32 cr) {
				if constexpr (has_tags)
					return fold_range(child, cl, cr, is_child_flipped, pool_->compose_tags(acc..., nd.tag));
				else
					return fold_range(child, cl, cr, is_child_flipped);
			};
			if (r <= ls) return fold(lc, l, r);
			if (l > ls) return fold(rc, l - ls - 1, r - ls - 1);
			auto value_of = [&] {
				if constexpr (has_tags)
					return pool_->map_value(acc..., nd.value);
				else
					return nd.value;
			};
			if (l == ls) { // value, maybe right part
				T v = value_of();
				return r > ls + 1 ? T(pool_->fold_values(std::move(v), fold(rc, 0, r - ls - 1))) : v;
			}
			T left_part = fold(lc, l, ls);
			T v = pool_->fold_values(std::move(left_part), value_of());
			return r > ls + 1 ? T(pool_->fold_values(std::move(v), fold(rc, 0, r - ls - 1))) : v;
		}

		/**
		 * @brief O(n) bulk build: maintain the right spine as a stack; each new
		 * node evicts the lower-priority tail of the spine as its left subtree.
		 * Evicted nodes and, finally, the remaining spine are pulled
		 * children-first, so every augmentation is computed exactly once.
		 * @tparam Source the constructor's range type: elements are moved or
		 * copied out of the source range by the library rule in
		 * `detail::forward_element`.
		 * @complexity O(n)
		 */
		template<std::ranges::input_range Source>
			requires requires { static_cast<T>(std::declval<detail::forwarded_element_t<Source>>()); }
		uint32 build_tree(std::remove_reference_t<Source> &values) {
			std::vector<uint32> ids, spine;

			struct cleanup {
				pool &storage;
				std::vector<uint32> &allocated;
				bool active = true;

				~cleanup() {
					if (active)
						for (uint32 id : allocated) {
							storage.nodes[id].left = storage.nodes[id].right = 0;
							storage.recycle(id);
						}
				}
			} guard{*pool_, ids};

			atl::detail::for_each_range(values, [&](auto &&element) {
				// Reserve before allocating the next node, so tracking cannot throw.
				if (ids.size() == ids.capacity()) ids.reserve(ids.empty() ? 1 : 2 * ids.size());
				ids.push_back(pool_->make(static_cast<T>(detail::forward_element<Source>(element))));
			});
			spine.reserve(ids.size());
			for (uint32 id : ids) {
				uint32 evicted = 0;
				while (!spine.empty() && pool_->nodes[spine.back()].priority < pool_->nodes[id].priority) {
					evicted = spine.back();
					pool_->pull(evicted);
					spine.pop_back();
				}
				pool_->nodes[id].left = evicted;
				if (!spine.empty()) pool_->nodes[spine.back()].right = id;
				spine.push_back(id);
			}
			for (std::size_t i = spine.size(); i-- > 0;) pool_->pull(spine[i]);
			guard.active = false;
			return spine.empty() ? 0 : spine.front();
		}

		template<typename Pred>
		bool search_prefix(uint32 t, std::size_t offset, std::size_t l, bool is_flipped,
						   slot<F> const &tag, T &acc, std::size_t &boundary, Pred &pred) const {
			if (t == 0 || offset + pool_->nodes[t].size <= l) return true;
			node const &nd = pool_->nodes[t];
			if (offset >= l) {
				T const &whole = [&]() -> T const & {
					if constexpr (IsReversible)
						return is_flipped ? nd.reversed_aggregate : nd.aggregate;
					else
						return nd.aggregate;
				}();
				T candidate = [&]() -> T {
					if constexpr (has_tags)
						return pool_->fold_values(acc, pool_->map_value(tag, whole));
					else
						return pool_->fold_values(acc, whole);
				}();
				if (std::invoke(pred, std::as_const(candidate))) {
					acc = std::move(candidate);
					boundary = offset + nd.size;
					return true;
				}
			}
			if constexpr (IsReversible) is_flipped = is_flipped != nd.is_reversed;
			uint32 const lc = is_flipped ? nd.right : nd.left, rc = is_flipped ? nd.left : nd.right;
			std::size_t const position = offset + pool_->nodes[lc].size;
			slot<F> const below = [&] {
				if constexpr (has_tags)
					return pool_->compose_tags(tag, nd.tag);
				else
					return slot<F>{};
			}();
			if (!search_prefix(lc, offset, l, is_flipped, below, acc, boundary, pred)) return false;
			if (position >= l) {
				T candidate = [&]() -> T {
					if constexpr (has_tags)
						return pool_->fold_values(acc, pool_->map_value(tag, nd.value));
					else
						return pool_->fold_values(acc, nd.value);
				}();
				if (!static_cast<bool>(std::invoke(pred, std::as_const(candidate)))) return false;
				acc = std::move(candidate);
				boundary = position + 1;
			}
			return search_prefix(rc, position + 1, l, is_flipped, below, acc, boundary, pred);
		}

		template<typename Visit>
			requires std::invocable<Visit &, T const &>
		void visit_subtree(uint32 t, bool is_flipped, slot<F> const &acc, Visit &visit) const {
			if (t == 0) return;
			if constexpr (IsReversible) is_flipped = is_flipped != pool_->nodes[t].is_reversed;
			slot<F> const below = [&] {
				if constexpr (has_tags)
					return pool_->compose_tags(acc, std::as_const(pool_->nodes[t].tag));
				else
					return slot<F>{};
			}();
			visit_subtree(is_flipped ? pool_->nodes[t].right : pool_->nodes[t].left, is_flipped, below, visit);
			if constexpr (has_tags) {
				T const shown = pool_->map_value(acc, std::as_const(pool_->nodes[t].value));
				std::invoke(visit, shown);
			} else {
				std::invoke(visit, std::as_const(pool_->nodes[t].value));
			}
			visit_subtree(is_flipped ? pool_->nodes[t].left : pool_->nodes[t].right, is_flipped, below, visit);
		}

	public:
		/** @brief Stored element type. */
		using value_type = T;
		/** @brief Type used for positions and element counts. */
		using size_type = std::size_t;

		/** @brief An empty sequence (plain tier; algebra tiers start from values). @note Not constexpr (uses a shared_ptr node pool). */
		treap_sequence()
			requires(!has_op)
			: pool_(std::make_shared<pool>()) {}

		/** @brief @p n copies of @p fill (plain tier). @complexity amortized O(n) @note Not constexpr (uses a shared_ptr node pool). */
		treap_sequence(std::size_t n, T fill)
			requires(!has_op)
			: pool_(std::make_shared<pool>()) {
			auto const same = std::views::repeat(fill, n);
			root_ = build_tree<decltype(same)>(same);
		}

		/** @brief From initial values (plain tier). @complexity O(n) @note Not constexpr (uses a shared_ptr node pool). */
		template<typename R>
			requires(!std::derived_from<std::remove_cvref_t<R>, treap_sequence>) && std::ranges::sized_range<R> && (!has_op && std::ranges::input_range<R> && requires(detail::forwarded_element_t<R> element) { static_cast<T>(std::forward<detail::forwarded_element_t<R>>(element)); })
		explicit treap_sequence(R &&values) : pool_(std::make_shared<pool>()) {
			root_ = build_tree<R>(values);
		}

		/** @brief @p n elements, all equal to @p s_identity (fold tier). @complexity O(n) @note Not constexpr (uses a shared_ptr node pool). */
		template<typename OpArg = Op>
			requires(has_op && !has_tags && std::same_as<OpArg, Op>)
		treap_sequence(std::size_t n, T s_identity, std::type_identity_t<OpArg> op) : pool_(std::make_shared<pool>(detail::move_or_copy(op), slot<Mapping>{}, slot<Compose>{}, std::move(s_identity))) {
			auto const same = std::views::repeat(pool_->element_identity, n);
			root_ = build_tree<decltype(same)>(same);
		}

		/**
		 * @brief From initial values with a fold algebra; `T` is non-deduced so class
		 * deduction goes through the guide below, which rejects narrowing.
		 * @complexity O(n)
		 * @note Not constexpr (uses a shared_ptr node pool).
		 */
		template<std::ranges::sized_range R, typename OpArg = Op>
			requires(has_op && !has_tags && std::ranges::input_range<R> && std::same_as<OpArg, Op>
					 && requires(detail::forwarded_element_t<R> element) { static_cast<T>(std::forward<detail::forwarded_element_t<R>>(element)); })
		treap_sequence(R &&values, std::type_identity_t<T> s_identity, std::type_identity_t<OpArg> op) : pool_(std::make_shared<pool>(detail::move_or_copy(op), slot<Mapping>{}, slot<Compose>{}, std::move(s_identity))) {
			root_ = build_tree<R>(values);
		}

		/**
		 * @brief @p n elements equal to @p s_identity, with the full tag algebra.
		 * @complexity O(n)
		 * @note Not constexpr (uses a shared_ptr node pool).
		 */
		template<typename OpArg = Op, typename FArg = F, typename MapArg = Mapping, typename CompArg = Compose>
			requires(has_tags && std::same_as<OpArg, Op> && std::same_as<FArg, F> && std::same_as<MapArg, Mapping>
					 && std::same_as<CompArg, Compose>)
		treap_sequence(std::size_t n, T s_identity, std::type_identity_t<FArg> f_identity, std::type_identity_t<OpArg> op, std::type_identity_t<MapArg> mapping, std::type_identity_t<CompArg> compose)
			: pool_(std::make_shared<pool>(detail::move_or_copy(op), detail::move_or_copy(mapping), detail::move_or_copy(compose), std::move(s_identity), std::move(f_identity))) {
			auto const same = std::views::repeat(pool_->element_identity, n);
			root_ = build_tree<decltype(same)>(same);
		}

		/**
		 * @brief From initial values with the full tag algebra; narrowing-guarded as
		 * above. @complexity O(n)
		 * @note Not constexpr (uses a shared_ptr node pool).
		 */
		template<std::ranges::sized_range R, typename OpArg = Op, typename FArg = F, typename MapArg = Mapping,
				 typename CompArg = Compose>
			requires(has_tags && std::same_as<OpArg, Op> && std::same_as<FArg, F> && std::same_as<MapArg, Mapping>
					 && std::same_as<CompArg, Compose> && std::ranges::input_range<R> && requires(detail::forwarded_element_t<R> element) { static_cast<T>(std::forward<detail::forwarded_element_t<R>>(element)); })
		treap_sequence(R &&values, std::type_identity_t<T> s_identity, std::type_identity_t<FArg> f_identity, std::type_identity_t<OpArg> op, std::type_identity_t<MapArg> mapping,
					   std::type_identity_t<CompArg> compose)
			: pool_(std::make_shared<pool>(detail::move_or_copy(op), detail::move_or_copy(mapping), detail::move_or_copy(compose), std::move(s_identity), std::move(f_identity))) {
			root_ = build_tree<R>(values);
		}

		/** @brief Rebuild a copy with independent priorities in the source pool. @param o Source handle. @complexity amortized O(source size) @note Not constexpr (uses a shared_ptr node pool). */
		treap_sequence(treap_sequence const &o) : pool_(o.pool_) {
			if (!pool_) return;
			// Copies can be concatenated with their source: independent priorities
			// and a fresh Cartesian build are required to retain expected balance.
			std::vector<T> values;
			values.reserve(o.size());
			o.for_each([&](T const &value) { values.push_back(value); });
			root_ = build_tree<std::vector<T>>(values);
		}

		/** @brief Transfer the pool and tree root. @param o Source, empty on return. @complexity O(1) @note Not constexpr (uses a shared_ptr node pool). */
		treap_sequence(treap_sequence &&o) noexcept : pool_(o.pool_), root_(std::exchange(o.root_, 0)) {}

		/** @brief Build a copy, then replace this handle. @param o Source tree. @return `*this`. @complexity amortized O(destination size + source size), plus O(P) for last-owner pool release @note Not constexpr (uses a shared_ptr node pool). */
		treap_sequence &operator=(treap_sequence const &o) {
			if (this != std::addressof(o)) {
				treap_sequence copy(o);
				std::swap(pool_, copy.pool_);
				std::swap(root_, copy.root_);
			}
			return *this;
		}

		/** @brief Recycle this tree, then transfer the source handle. @param o Source, empty on return. @return `*this`. @complexity O(destination size), plus O(P) for last-owner pool release @note Not constexpr (uses a shared_ptr node pool). */
		treap_sequence &operator=(treap_sequence &&o) noexcept {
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

		/** @brief Recycle this handle's nodes into its shared pool. @complexity O(n), plus O(pool slots ever constructed) for the last pool owner @note Not constexpr (uses a shared_ptr node pool). */
		~treap_sequence() {
			if (pool_) pool_->recycle(root_);
		}

		/** @brief Number of elements in this handle; zero for a moved-from handle. @complexity O(1) @note Not constexpr (uses a shared_ptr node pool). */
		std::size_t size() const noexcept { return pool_ ? pool_->nodes[root_].size : 0; }

		/** @brief Whether this handle contains no elements. @complexity O(1) @note Not constexpr (uses a shared_ptr node pool). */
		bool empty() const noexcept { return size() == 0; }

		/**
		 * @brief Insert @p x before position @p i. @pre `i <= size()`
		 * @complexity expected amortized O(log n)
		 * @note Not constexpr (uses a shared_ptr node pool).
		 */
		void insert(std::size_t i, T x) {
			atl_assert(pool_ && i <= size());
			emplace(i, std::move(x));
		}

		/** @brief Remove the element at @p i. @pre `i < size()` @complexity expected amortized O(log n) @note Not constexpr (uses a shared_ptr node pool). */
		void erase(std::size_t i) { erase(i, i + 1); }

		/** @brief Remove `[l, r)`. @pre `l <= r <= size()` @complexity expected O(log n + r - l) @note Not constexpr (uses a shared_ptr node pool). */
		void erase(std::size_t l, std::size_t r) {
			atl_assert(pool_ && l <= r && r <= size());
			parts pieces(*this);
			pieces.split(l, r);
			pieces.prefix = base::merge(*pool_, pieces.prefix, pieces.suffix);
			pieces.suffix = 0;
			// Recycle only after the throwing merge has completed.
			pool_->recycle(pieces.middle);
			root_ = pieces.prefix;
			pieces.active = false;
		}

		/** @brief Append @p x. @complexity expected amortized O(log n) @note Not constexpr (uses a shared_ptr node pool). */
		void push_back(T x) {
			emplace_back(std::move(x));
		}

		/** @brief Prepend @p x. @complexity expected amortized O(log n) @note Not constexpr (uses a shared_ptr node pool). */
		void push_front(T x) {
			emplace_front(std::move(x));
		}

		/**
		 * @brief Insert `T(args...)` before position @p i: built once from
		 *        @p args and moved into the pool's node (growth may relocate existing values).
		 * @pre `i <= size()` @complexity expected amortized O(log n)
		 * @note Not constexpr (uses a shared_ptr node pool).
		 */
		template<typename... Args>
			requires std::constructible_from<T, Args...>
		void emplace(std::size_t i, Args &&...args) {
			atl_assert(pool_ && i <= size());
			uint32 const fresh = pool_->make(std::forward<Args>(args)...);
			parts pieces(*this);
			pieces.middle = fresh;
			auto const divided = split_prefix(pieces.prefix, i);
			pieces.prefix = divided.first;
			pieces.suffix = divided.second;
			pieces.join();
		}

		/** @brief Append `T(args...)`. @complexity expected amortized O(log n) @note Not constexpr (uses a shared_ptr node pool). */
		template<typename... Args>
			requires std::constructible_from<T, Args...>
		void emplace_back(Args &&...args) {
			atl_assert(pool_);
			uint32 const fresh = pool_->make(std::forward<Args>(args)...);
			parts pieces(*this);
			pieces.middle = fresh;
			pieces.join();
		}

		/** @brief Prepend `T(args...)`. @complexity expected amortized O(log n) @note Not constexpr (uses a shared_ptr node pool). */
		template<typename... Args>
			requires std::constructible_from<T, Args...>
		void emplace_front(Args &&...args) {
			atl_assert(pool_);
			uint32 const fresh = pool_->make(std::forward<Args>(args)...);
			parts pieces(*this);
			pieces.middle = pieces.prefix;
			pieces.prefix = fresh;
			pieces.join();
		}

		/** @brief Remove the last element. @pre `!empty()`. @complexity expected amortized O(log n) @note Not constexpr (uses a shared_ptr node pool). */
		void pop_back() { erase(size() - 1); }

		/** @brief Remove the first element. @pre `!empty()`. @complexity expected amortized O(log n) @note Not constexpr (uses a shared_ptr node pool). */
		void pop_front() { erase(0); }

		/**
		 * @brief The value at @p i (plain reference — no tags exist to settle).
		 * @pre `i < size()` @complexity expected amortized O(log n)
		 * @note The reference is invalidated by any node allocation on a
		 *       handle sharing this pool (see the class note).
		 */
		[[nodiscard]] T const &at(std::size_t i) const
			requires(!has_tags)
		{
			atl_assert(pool_ && i < size());
			uint32 t = root_;
			auto k = uint32(i);
			[[maybe_unused]] bool is_flipped = false;
			for (;;) {
				node const &nd = pool_->nodes[t];
				if constexpr (IsReversible) is_flipped = is_flipped != nd.is_reversed;
				uint32 const lc = is_flipped ? nd.right : nd.left;
				uint32 const ls = pool_->nodes[lc].size;
				if (k < ls)
					t = lc;
				else if (k == ls)
					return nd.value;
				else
					k -= ls + 1, t = is_flipped ? nd.left : nd.right;
			}
		}

		/**
		 * @brief The value at @p i, with pending path tags folded in on the fly —
		 * read-only. @pre `i < size()` @complexity expected amortized O(log n)
		 * @note Not constexpr (uses a shared_ptr node pool).
		 */
		[[nodiscard]] T at(std::size_t i) const
			requires(has_tags)
		{
			atl_assert(pool_ && i < size());
			uint32 t = root_;
			auto k = uint32(i);
			F acc = pool_->tag_identity;
			[[maybe_unused]] bool is_flipped = false;
			for (;;) {
				node const &nd = pool_->nodes[t];
				if constexpr (IsReversible) is_flipped = is_flipped != nd.is_reversed;
				uint32 const lc = is_flipped ? nd.right : nd.left;
				uint32 const ls = pool_->nodes[lc].size;
				if (k == ls) return pool_->map_value(acc, nd.value);
				acc = pool_->compose_tags(acc, nd.tag); // descending: nd's tag is pending for its children
				if (k < ls)
					t = lc;
				else
					k -= ls + 1, t = is_flipped ? nd.left : nd.right;
			}
		}

		/** @brief Assign @p x to position @p i. @pre `i < size()` @complexity expected amortized O(log n) @note Not constexpr (uses a shared_ptr node pool). */
		void set(std::size_t i, T x) {
			atl_assert(pool_ && i < size());
			parts pieces(*this);
			pieces.split(i, i + 1);
			node &nd = pool_->nodes[pieces.middle];
			nd.value = std::move(x);
			if constexpr (has_op) nd.aggregate = nd.value;
			if constexpr (IsReversible && has_op) nd.reversed_aggregate = nd.value;
			pieces.join();
		}

		/**
		 * @brief Fold of `[l, r)`, or `s_identity` if empty. A read-only two-boundary
		 * descent (pending tags accumulated, never settled) — const, no
		 * restructuring. @pre `l <= r <= size()` @complexity expected amortized O(log n)
		 * @note Not constexpr (uses a shared_ptr node pool).
		 */
		[[nodiscard]] T fold(std::size_t l, std::size_t r) const
			requires(has_op)
		{
			atl_assert(pool_ && l <= r && r <= size());
			if (l == r) return pool_->element_identity;
			if constexpr (has_tags)
				return fold_range(root_, uint32(l), uint32(r), false, pool_->tag_identity);
			else
				return fold_range(root_, uint32(l), uint32(r), false);
		}

		/** @brief Fold of the whole sequence. @complexity O(1) @note Not constexpr (uses a shared_ptr node pool). */
		[[nodiscard]] T fold() const
			requires(has_op)
		{
			atl_assert(pool_);
			return root_ != 0 ? pool_->nodes[root_].aggregate : pool_->element_identity;
		}

		/**
		 * @brief Apply tag @p f to every element of `[l, r)`. @pre `l <= r <= size()`
		 * @complexity expected amortized O(log n)
		 * @note Not constexpr (uses a shared_ptr node pool).
		 */
		template<typename FArg = F>
			requires(has_tags && std::same_as<FArg, F>)
		void apply(std::size_t l, std::size_t r, std::type_identity_t<FArg> const f) {
			atl_assert(pool_ && l <= r && r <= size());
			if (l == r) return;
			parts pieces(*this);
			pieces.split(l, r);
			pool_->apply_tag(pieces.middle, f);
			pieces.join();
		}

		/**
		 * @brief Reverse the order of `[l, r)`. @pre `l <= r <= size()`
		 * @complexity expected amortized O(log n)
		 * @note Not constexpr (uses a shared_ptr node pool).
		 */
		void reverse(std::size_t l, std::size_t r)
			requires(IsReversible)
		{
			atl_assert(pool_ && l <= r && r <= size());
			if (r - l < 2) return;
			parts pieces(*this);
			pieces.split(l, r);
			pool_->flip(pieces.middle);
			pieces.join();
		}

		/**
		 * @brief Largest `r` in `[l, size()]` with `pred(fold(l, r))` true. Requires
		 * `pred` monotone and `pred(s_identity)`. @pre `l <= size()`
		 * @complexity expected amortized O(log n)
		 * @note Not constexpr (uses a shared_ptr node pool).
		 */
		template<typename Pred>
			requires std::predicate<Pred &, T const &>
		[[nodiscard]] std::size_t max_right(std::size_t l, Pred pred)
			requires(has_op)
		{
			atl_assert(pool_ && l <= size() && static_cast<bool>(std::invoke(pred, std::as_const(pool_->element_identity))));
			T acc = pool_->element_identity;
			std::size_t boundary = l;
			search_prefix(root_, 0, l, false, pool_->tag_identity, acc, boundary, pred);
			return boundary;
		}

		/**
		 * @brief Detach and return `[i, size())`; this sequence keeps `[0, i)`. The two
		 * share the pool (so `concat` between them stays O(log n)).
		 * @pre `i <= size()` @complexity expected amortized O(log n)
		 * @note Not constexpr (uses a shared_ptr node pool).
		 */
		[[nodiscard]] treap_sequence split(std::size_t i) {
			atl_assert(pool_ && i <= size());
			auto [l, r] = split_prefix(root_, i);
			root_ = l;
			return treap_sequence(pool_, r);
		}

		/**
		 * @brief An empty sequence sharing this one's pool — a valid `concat`
		 * partner, in O(1) (unlike copying-then-clearing).
		 * @note Not constexpr (uses a shared_ptr node pool).
		 */
		[[nodiscard]] treap_sequence sibling() const {
			atl_assert(pool_ != nullptr);
			return treap_sequence(pool_, 0);
		}

		/**
		 * @brief Append @p other (emptied by the call). @pre Distinct source on the same pool (a sequence
		 * derived from this one via split/copy). @complexity expected amortized O(log n)
		 * @note Not constexpr (uses a shared_ptr node pool).
		 */
		void concat(treap_sequence &&other) {
			atl_assert(this != std::addressof(other) && pool_ && other.pool_ == pool_);
			parts pieces(*this);
			pieces.middle = std::exchange(other.root_, 0);
			pieces.join();
		}

		/** @brief In-order visit of every element's current value. @complexity O(n) @note Not constexpr (uses a shared_ptr node pool). */
		template<typename Visit>
			requires std::invocable<Visit &, T const &>
		void for_each(Visit visit) const {
			if (!pool_ || root_ == 0) return;
			visit_subtree(root_, false, pool_->tag_identity, visit);
		}

		/** @brief Empty the sequence, recycling its nodes. @complexity O(n) @note Not constexpr (uses a shared_ptr node pool). */
		void clear() {
			if (pool_) pool_->recycle(root_);
			root_ = 0;
		}
	};

	/**
	 * @brief The reversible tier: same class, `reverse(l, r)` enabled (flip tags, and a
	 * second reversed aggregate per node when `Op` is present).
	 */
	template<typename T, typename Op = void, typename F = void, typename Mapping = void, typename Compose = void>
	using reversible_treap_sequence = treap_sequence<T, Op, F, Mapping, Compose, true>;

	/** @brief Deduce a plain non-reversible sequence from a sized range. */
	template<std::ranges::sized_range R>
	treap_sequence(R &&) -> treap_sequence<std::ranges::range_value_t<R>>;
	/** @brief Deduce the plain element type from the fill value. */
	template<typename T>
	treap_sequence(std::size_t, T) -> treap_sequence<T>;
	/** @brief Deduce the element and fold types from a count and identity. */
	template<typename T, binary_operation<T> Op>
	treap_sequence(std::size_t, T, Op) -> treap_sequence<T, Op>;
	/**
	 * @brief Deduces `T` from the identity; rejected if that would narrow the range's
	 * values (spell the class arguments explicitly if intended).
	 */
	template<std::ranges::sized_range R, typename T, binary_operation<T> Op>
		requires requires(std::ranges::range_value_t<R> v) { T{std::move(v)}; }
	treap_sequence(R &&, T, Op) -> treap_sequence<T, Op>;
	/** @brief Deduce a tagged sequence from a count and both identities. */
	template<typename T, typename F, binary_operation<T> Op, action<F, T> Mapping, binary_operation<F> Compose>
	treap_sequence(std::size_t, T, F, Op, Mapping, Compose) -> treap_sequence<T, Op, F, Mapping, Compose>;
	/** @brief Deduce a tagged sequence from a range, rejecting narrowing to the identity type. */
	template<std::ranges::sized_range R, typename T, typename F, binary_operation<T> Op, action<F, T> Mapping,
			 binary_operation<F> Compose>
		requires requires(std::ranges::range_value_t<R> v) { T{std::move(v)}; }
	treap_sequence(R &&, T, F, Op, Mapping, Compose) -> treap_sequence<T, Op, F, Mapping, Compose>;
}
