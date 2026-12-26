#pragma once
#include <atl/ds/detail/algebra.hpp>
#include <atl/ds/detail/forward_element.hpp>
#include <atl/ds/detail/move_reset.hpp>
#include <atl/ds/detail/persistent_arena.hpp>
#include <atl/ds/detail/treap_base.hpp>
#include <atl/types/algebraic.hpp>
#include <atl/types/alias.hpp>
#include <atl/utils/assert.hpp>
#include <functional>
// treap_base.hpp and hash.hpp are unused since AVL balancing; kept so this header still provides what it did.
#include <atl/utils/hash.hpp>
#include <algorithm>
#include <concepts>
#include <cstddef>
#include <iterator>
#include <limits>
#include <memory>
#include <ranges>
#include <type_traits>
#include <utility>
#include <vector>

namespace atl::detail {
	struct persistent_sequence_test_access;
}

namespace atl {
	/**
	 * @brief Fully persistent sequence with O(log n) structural work per edit; arena growth is amortized.
	 *
	 * The path-copying counterpart of @ref atl::treap_sequence. All tiers use
	 * deterministic AVL joins and splits. Mutators return new roots in a
	 * shared arena, so versions can branch, overlap and even concatenate with
	 * themselves. Copying a handle takes O(1). Reads (`at`, `fold`) carry
	 * pending tags and allocate no nodes.
	 *
	 * Tiers and algebra exactly as @ref atl::treap_sequence (plain / `Op` folds /
	 * `F` tags), minus reversal and `max_right` (add on demand).
	 *
	 * @note Not constexpr (versions own a std::shared_ptr pool); this applies to all members.
	 * @note Constructor algebra arguments are non-deduced; const-qualified callable
	 *       types accept ordinary callable arguments. Defaulted template parameters
	 *       keep disabled tiers from declaring void parameters.
	 *
	 * Allocating time bounds amortize arena growth across all versions. A call
	 * growing capacity can also relocate O(P) constructed slots, including old
	 * history. New-node counts remain structural bounds. Final-owner release
	 * destroys all retained slots, with O(P) additional cleanup.
	 *
	 * @tparam T       The element type.
	 * @tparam Op      Optional element fold.
	 * @tparam F       Optional tag type (requires `Op`).
	 * @tparam Mapping Tag application (with `F`).
	 * @tparam Compose Tag composition, newer first (with `F`).
	 */
	template<std::semiregular T, typename Op = void, typename F = void, typename Mapping = void,
			 typename Compose = void>
		requires((std::is_void_v<Op> || binary_operation<Op, T>)
				 && (std::is_void_v<F> == std::is_void_v<Mapping>)
				 && (std::is_void_v<F> == std::is_void_v<Compose>)
				 && (std::is_void_v<F> || (!std::is_void_v<Op> && std::semiregular<F>))
				 && (std::is_void_v<Mapping> || action<Mapping, F, T>)
				 && (std::is_void_v<Compose> || binary_operation<Compose, F>))
	class persistent_sequence {
		friend struct atl::detail::persistent_sequence_test_access;

		static constexpr bool has_op = !std::is_void_v<Op>;
		static constexpr bool has_tags = !std::is_void_v<F>;

		/**
		 * @brief Stored sizes cap here; logical sizes beyond it (repeated self-concat)
		 * are all reported as this value.
		 */
		static constexpr uint32 saturated = 0xFFFFFFFFu;

		struct no_slot {};

		struct no_agg_slot {};

		struct no_tag_slot {};

		struct aggregate_slot {
			T aggregate;
		};

		struct tag_slot {
			std::conditional_t<has_tags, F, no_slot> tag;
		};

		struct node : std::conditional_t<has_op, aggregate_slot, no_agg_slot>,
					  std::conditional_t<has_tags, tag_slot, no_tag_slot> {
			T value;
			uint32 left = 0, right = 0, size = 1;
			int32 height = 1; ///< Shared subtrees allow heights far beyond log2(size); a height overflowing int32 would need more nodes than uint32 ids address.
		};

		template<typename X>
		using slot = std::conditional_t<std::is_void_v<X>, no_slot, X>;

		// Keep only ids and local copies across allocations. Appending a node
		// can relocate the entire arena.
		struct pool {
			[[no_unique_address]] slot<Op> op{};
			[[no_unique_address]] slot<Mapping> mapping{};
			[[no_unique_address]] slot<Compose> compose{};
			[[no_unique_address]] std::conditional_t<has_op, T, no_slot> element_identity{};
			[[no_unique_address]] slot<F> tag_identity{};
			atl::detail::persistent_arena<node> nodes;

			pool()
				requires std::default_initializable<slot<Op>> && std::default_initializable<slot<Mapping>> && std::default_initializable<slot<Compose>>
				: nodes(sentinel()) {}

			pool(T identity, slot<Op> operation)
				requires has_op && (!has_tags)
				: op(atl::detail::move_or_copy(operation)),
				  element_identity(std::move(identity)), nodes(sentinel()) {
				nodes[0].aggregate = element_identity;
			}

			pool(T identity, slot<F> tag, slot<Op> operation, slot<Mapping> map, slot<Compose> composition)
				requires has_tags
				: op(atl::detail::move_or_copy(operation)), mapping(atl::detail::move_or_copy(map)),
				  compose(atl::detail::move_or_copy(composition)), element_identity(std::move(identity)), tag_identity(std::move(tag)), nodes(sentinel()) {
				nodes[0].aggregate = element_identity;
			}

			static node sentinel() {
				node nd{};
				nd.size = 0;
				nd.height = 0;
				return nd;
			}

			int height(uint32 t) const { return nodes[t].height; }

			// Only sizes saturate. Balance always uses the actual subtree heights.
			void pull_into(node &nd, node const &l, node const &r) const {
				int const lh = l.height, rh = r.height;
				atl_assert(lh <= rh + 1 && rh <= lh + 1);
				int const h = 1 + (std::max)(lh, rh);
				atl_assert(h <= (std::numeric_limits<int32>::max)());
				nd.height = int32(h);
				uint64 const total = 1 + uint64(l.size) + r.size;
				nd.size = total > uint64(saturated) ? saturated : uint32(total);
				if constexpr (has_op) {
					if constexpr (std::is_trivially_copyable_v<T>)
						nd.aggregate = atl::detail::invoke_algebra<T>(op, atl::detail::invoke_algebra<T>(op, l.aggregate, nd.value), r.aggregate);
					else
						nd.aggregate = atl::detail::evaluate_algebra<T>(op, [&]() -> decltype(auto) { return atl::detail::invoke_algebra<T>(op, l.aggregate, nd.value); }, [&]() -> decltype(auto) { return std::as_const(r.aggregate); });
				}
			}

			void pull_into(node &nd) const { pull_into(nd, nodes[nd.left], nodes[nd.right]); }

			uint32 store(node &&nd) {
				pull_into(nd);
				return nodes.make(std::move(nd));
			}

			/**
			 * @brief A copy of @p t with @p f folded in (value/aggregate now, tag composed
			 * for the subtree below).
			 */
			template<typename FArg = F>
				requires(has_tags && std::same_as<FArg, F>)
			uint32 with_tag(uint32 t, FArg const &f) {
				node nd = nodes[t];
				nd.value = atl::detail::invoke_algebra<T>(mapping, f, nd.value);
				if constexpr (has_op) nd.aggregate = atl::detail::invoke_algebra<T>(mapping, f, nd.aggregate);
				nd.tag = atl::detail::invoke_algebra<F>(compose, f, nd.tag);
				return nodes.make(std::move(nd));
			}

			node singleton(T &&value) const {
				node nd{};
				nd.value = std::move(value);
				if constexpr (has_op) nd.aggregate = nd.value;
				if constexpr (has_tags) nd.tag = tag_identity;
				return nd;
			}

			/**
			 * @brief Whether @p g is knowably the identity tag: detectable only when F
			 * is equality-comparable — otherwise every tag is treated as live,
			 * which is correct but settles more.
			 */
			template<typename FArg = F>
				requires(has_tags && std::same_as<FArg, F>)
			bool is_identity([[maybe_unused]] FArg const &g) const {
				if constexpr (std::equality_comparable<F>)
					return g == tag_identity;
				else
					return false;
			}

			/** @brief @p t with @p g absorbed when @p is_live (and @p t non-null). */
			template<typename FArg = F>
				requires(has_tags && std::same_as<FArg, F>)
			uint32 with_tag_if_live(uint32 t, FArg const &g, bool is_live) {
				return t == 0 || !is_live ? t : with_tag(t, g);
			}

			/**
			 * @brief Copy of subtree @p t with @p f folded over its `[l, r)` (non-empty,
			 * relative). Applies change no structure, so — exactly like a
			 * persistent lazy segment tree — nothing is settled: `acc` carries
			 * the composed ancestor tags into each path copy.
			 */
			template<typename FArg = F>
				requires(has_tags && std::same_as<FArg, F>)
			uint32 apply_range(uint32 t, uint32 l, uint32 r, FArg const &f, FArg const &acc, bool is_live) {
				node nd = nodes[t];
				if (is_live) {
					nd.value = atl::detail::invoke_algebra<T>(mapping, acc, nd.value);
					if constexpr (has_op) nd.aggregate = atl::detail::invoke_algebra<T>(mapping, acc, nd.aggregate);
					nd.tag = atl::detail::invoke_algebra<F>(compose, acc, nd.tag);
				}
				if (l == 0 && r == nd.size) {
					nd.value = atl::detail::invoke_algebra<T>(mapping, f, nd.value);
					if constexpr (has_op) nd.aggregate = atl::detail::invoke_algebra<T>(mapping, f, nd.aggregate);
					nd.tag = atl::detail::invoke_algebra<F>(compose, f, nd.tag);
					return nodes.make(std::move(nd));
				}
				F const down = nd.tag;
				bool const is_down_live = !is_identity(down);
				nd.tag = tag_identity;
				uint32 const ls = nodes[nd.left].size;
				if (r <= ls) {
					nd.left = apply_range(nd.left, l, r, f, down, is_down_live);
					nd.right = with_tag_if_live(nd.right, down, is_down_live);
				} else if (l > ls) {
					nd.right = apply_range(nd.right, l - ls - 1, r - ls - 1, f, down, is_down_live);
					nd.left = with_tag_if_live(nd.left, down, is_down_live);
				} else { // spans this node's own element (l <= ls < r)
					nd.left = l < ls ? apply_range(nd.left, l, ls, f, down, is_down_live) : with_tag_if_live(nd.left, down, is_down_live);
					nd.right = r > ls + 1 ? apply_range(nd.right, 0, r - ls - 1, f, down, is_down_live)
										  : with_tag_if_live(nd.right, down, is_down_live);
					nd.value = atl::detail::invoke_algebra<T>(mapping, f, nd.value);
				}
				return store(std::move(nd));
			}

			/**
			 * @brief One structural edit's temporary forest.
			 *
			 * Links above uint32 refer to drafts, never to arena nodes. Rotations relink
			 * these drafts in place; only the forest reachable from the results is
			 * published, so neither rotations nor a later join discard arena allocations.
			 */
			struct edit {
				/** @brief An arena id, or a draft index offset by `draft_base`. */
				using link = uint64;
				static constexpr link draft_base = link(1) << 32; ///< First temporary link, beyond all arena ids.

				/** @brief A mutable copy of a node, with children that may be drafts. */
				struct draft {
					node nd;			  ///< Payload and current metadata.
					link left;			  ///< Original or draft left child.
					link right;			  ///< Original or draft right child.
					uint32 published = 0; ///< Arena id after publication.
				};

				pool &owner;			 ///< Arena and algebra for this edit.
				std::vector<draft> work; ///< Unpublished copies, addressed by temporary links.

				/** @brief Start an edit of a tree of height @p h in @p p. */
				explicit edit(pool &p, int h) : owner(p) { work.reserve(2 * std::size_t(h) + 8); }

				/** @brief Whether @p t names a draft rather than an arena node. */
				bool is_draft(link t) const { return t >= draft_base; }

				/** @brief The draft named by @p t. */
				draft &local(link t) { return work[std::size_t(t - draft_base)]; }

				/** @brief The node data behind @p t, draft or arena. */
				node const &metadata(link t) const {
					return is_draft(t) ? work[std::size_t(t - draft_base)].nd : owner.nodes[uint32(t)];
				}

				/** @brief AVL height of the subtree at @p t. */
				int height(link t) const { return metadata(t).height; }

				/** @brief A new draft holding @p nd with children @p l and @p r. */
				link make(node nd, link l, link r) {
					work.push_back({std::move(nd), l, r});
					return draft_base + work.size() - 1;
				}

				/** @brief @p t itself if it is a draft, else a draft copy of the arena node. */
				link own(link t) {
					if (is_draft(t)) return t;
					node nd = owner.nodes[uint32(t)];
					link const l = nd.left, r = nd.right;
					return make(std::move(nd), l, r);
				}

				/** @brief A draft of @p t with tag @p f applied to its value, aggregate and pending tag. */
				template<typename FArg = F>
					requires(has_tags && std::same_as<FArg, F>)
				link tagged(link t, FArg const &f) {
					if (t == 0) return 0;
					t = own(t);
					node &nd = local(t).nd;
					nd.value = atl::detail::invoke_algebra<T>(owner.mapping, f, nd.value);
					nd.aggregate = atl::detail::invoke_algebra<T>(owner.mapping, f, nd.aggregate);
					nd.tag = atl::detail::invoke_algebra<F>(owner.compose, f, nd.tag);
					return t;
				}

				// No reference into work survives an own/make, which may relocate it.
				/** @brief A draft of @p t whose pending tag has moved into draft copies of its children. */
				link push(link t) {
					t = own(t);
					if constexpr (has_tags) {
						F const tag = local(t).nd.tag;
						if (!owner.is_identity(tag)) {
							link const l = local(t).left, r = local(t).right;
							link const next_l = tagged(l, tag);
							link const next_r = tagged(r, tag);
							local(t).left = next_l;
							local(t).right = next_r;
							local(t).nd.tag = owner.tag_identity;
						}
					}
					return t;
				}

				/** @brief Recompute size, height and aggregate of draft @p t from its children. */
				void pull(link t) {
					draft &d = local(t);
					owner.pull_into(d.nd, metadata(d.left), metadata(d.right));
				}

				// Each changed child differs in height by at most one. Push every
				// pivot before moving its children, then pull children before parents.
				/** @brief Restore the AVL invariant at draft @p t after one child changed height by at most one. */
				link rebalance(link t) {
					int const diff = height(local(t).left) - height(local(t).right);
					if (-1 <= diff && diff <= 1) {
						pull(t);
						return t;
					}
					atl_assert(diff == 2 || diff == -2);
					auto const outer = diff > 0 ? &draft::left : &draft::right;
					auto const inner = diff > 0 ? &draft::right : &draft::left;
					link const child = push(local(t).*outer);
					if (height(local(child).*outer) >= height(local(child).*inner)) {
						local(t).*outer = local(child).*inner;
						pull(t);
						local(child).*inner = t;
						pull(child);
						return child;
					}
					link const pivot = push(local(child).*inner);
					local(child).*inner = local(pivot).*outer;
					local(t).*outer = local(pivot).*inner;
					pull(child);
					pull(t);
					local(pivot).*outer = child;
					local(pivot).*inner = t;
					pull(pivot);
					return pivot;
				}

				/** @brief Join @p l ++ [@p middle] ++ @p r, descending only the height difference. */
				link join(link l, link middle, link r) {
					if (height(l) > height(r) + 1) {
						link const t = push(l);
						link const joined = join(local(t).right, middle, r);
						local(t).right = joined;
						return rebalance(t);
					}
					if (height(r) > height(l) + 1) {
						link const t = push(r);
						link const joined = join(l, middle, local(t).left);
						local(t).left = joined;
						return rebalance(t);
					}
					local(middle).left = l;
					local(middle).right = r;
					pull(middle);
					return middle;
				}

				/** @brief Detach the first or last node of @p t; returns it and the remaining tree. */
				std::pair<link, link> extract_end(link t, bool is_front) {
					t = push(t);
					link const edge = is_front ? local(t).left : local(t).right;
					if (edge == 0) {
						link const rest = is_front ? local(t).right : local(t).left;
						local(t).left = local(t).right = 0;
						pull(t);
						return {t, rest};
					}
					auto result = extract_end(edge, is_front);
					(is_front ? local(t).left : local(t).right) = result.second;
					result.second = rebalance(t);
					return result;
				}

				/** @brief Concatenate @p l and @p r. */
				link join2(link l, link r) {
					if (l == 0 || r == 0) return l == 0 ? r : l;
					if (height(l) <= height(r)) {
						auto const [middle, rest] = extract_end(l, false);
						return join(rest, middle, r);
					}
					auto const [middle, rest] = extract_end(r, true);
					return join(l, middle, rest);
				}

				// Join costs telescope along each result's increasing heights.
				/** @brief Split @p t into its first @p k elements and the rest. */
				std::pair<link, link> split(link t, uint32 k) {
					if (k == 0) return {0, t};
					if (k == metadata(t).size) return {t, 0};
					t = push(t);
					link const l = local(t).left, r = local(t).right;
					uint32 const ls = metadata(l).size;
					if (k <= ls) {
						auto const [a, b] = split(l, k);
						return {a, join(b, t, r)};
					}
					auto const [a, b] = split(r, k - ls - 1);
					return {join(l, t, a), b};
				}

				/** @brief Insert @p value before position @p k in one descent. */
				link insert(link t, uint32 k, T &&value) {
					if (height(t) <= 1) {
						link const single = make(owner.singleton(std::move(value)), k == 0 ? 0 : t, k == 0 ? t : 0);
						pull(single);
						return single;
					}
					t = push(t);
					uint32 const ls = metadata(local(t).left).size;
					if (k <= ls) {
						link const child = insert(local(t).left, k, std::move(value));
						local(t).left = child;
					} else {
						link const child = insert(local(t).right, k - ls - 1, std::move(value));
						local(t).right = child;
					}
					return rebalance(t);
				}

				/** @brief Insert @p value at the front or back along the end path. */
				link push_end(link t, T &&value, bool is_front) {
					if (height(t) <= 1) {
						link const single = make(owner.singleton(std::move(value)), is_front ? 0 : t, is_front ? t : 0);
						pull(single);
						return single;
					}
					t = push(t);
					link const child = push_end(is_front ? local(t).left : local(t).right, std::move(value), is_front);
					(is_front ? local(t).left : local(t).right) = child;
					return rebalance(t);
				}

				/** @brief Erase position @p k, through its successor when the node has two children. */
				link erase_one(link t, uint32 k) {
					t = push(t);
					link const l = local(t).left, r = local(t).right;
					uint32 const ls = metadata(l).size;
					if (k < ls) {
						link const child = erase_one(l, k);
						local(t).left = child;
					} else if (k > ls) {
						link const child = erase_one(r, k - ls - 1);
						local(t).right = child;
					} else {
						if (l == 0 || r == 0) return l == 0 ? r : l;
						auto const [middle, rest] = extract_end(r, true);
						local(t).nd.value = std::move(local(middle).nd.value);
						local(t).right = rest;
					}
					return rebalance(t);
				}

				/** @brief Erase positions [@p l, @p r), pruning covered subtrees. */
				link erase_range(link t, uint32 l, uint32 r) {
					if (l == r) return t;
					if (l == 0 && r == metadata(t).size) return 0;
					t = push(t);
					link const a = local(t).left, b = local(t).right;
					uint32 const ls = metadata(a).size;
					if (r <= ls) return join(erase_range(a, l, r), t, b);
					if (l > ls) return join(a, t, erase_range(b, l - ls - 1, r - ls - 1));
					link const prefix = erase_range(a, l, ls);
					link const suffix = erase_range(b, 0, r - ls - 1);
					return join2(prefix, suffix);
				}

				/** @brief Replace position @p k with @p value in one descent. */
				link set(link t, uint32 k, T &&value) {
					t = push(t);
					uint32 const ls = metadata(local(t).left).size;
					if (k < ls) {
						link const child = set(local(t).left, k, std::move(value));
						local(t).left = child;
					} else if (k > ls) {
						link const child = set(local(t).right, k - ls - 1, std::move(value));
						local(t).right = child;
					} else
						local(t).nd.value = std::move(value);
					pull(t);
					return t;
				}

				/** @brief Write the drafts reachable from @p t to the arena, children first; returns its arena id. */
				uint32 publish(link t) {
					if (!is_draft(t)) return uint32(t);
					if (local(t).published != 0) return local(t).published;
					node nd = std::move(local(t).nd);
					nd.left = publish(local(t).left);
					nd.right = publish(local(t).right);
					uint32 const result = owner.nodes.make(std::move(nd));
					local(t).published = result;
					return result;
				}
			};

			std::pair<uint32, uint32> split(uint32 t, uint32 k) {
				if (k == 0) return {0, t};
				if (k == nodes[t].size) return {t, 0};
				edit change(*this, height(t));
				auto const [l, r] = change.split(t, k);
				return {change.publish(l), change.publish(r)};
			}

			uint32 join2(uint32 l, uint32 r) {
				edit change(*this, (std::max)(height(l), height(r)));
				return change.publish(change.join2(l, r));
			}
		};

		std::shared_ptr<pool> pool_;
		uint32 root_ = 0;

		persistent_sequence(std::shared_ptr<pool> shared, uint32 root)
			: pool_(std::move(shared)), root_(root) {}

		/** @brief The root of `insert`'s result; the public overloads wrap it with a copied or moved pool. */
		uint32 insert_root(std::size_t i, T x) const {
			atl_assert(i <= size());
			atl_assert(!is_saturated());
			typename pool::edit change(*pool_, pool_->height(root_));
			return change.publish(change.insert(root_, uint32(i), std::move(x)));
		}

		/** @brief The root of `erase`'s result; the public overloads wrap it with a copied or moved pool. */
		uint32 erase_root(std::size_t l, std::size_t r) const {
			atl_assert(l <= r && r <= size());
			atl_assert(!is_saturated());
			if (l == r) return root_;
			typename pool::edit change(*pool_, pool_->height(root_));
			return change.publish(r == l + 1 ? change.erase_one(root_, uint32(l)) : change.erase_range(root_, uint32(l), uint32(r)));
		}

		/** @brief The root of `push_back`'s result; the public overloads wrap it with a copied or moved pool. */
		uint32 push_back_root(T x) const {
			atl_assert(pool_ != nullptr);
			typename pool::edit change(*pool_, pool_->height(root_));
			return change.publish(change.push_end(root_, std::move(x), false));
		}

		/** @brief The root of `push_front`'s result; the public overloads wrap it with a copied or moved pool. */
		uint32 push_front_root(T x) const {
			atl_assert(pool_ != nullptr);
			typename pool::edit change(*pool_, pool_->height(root_));
			return change.publish(change.push_end(root_, std::move(x), true));
		}

		/** @brief The root of `set`'s result; the public overloads wrap it with a copied or moved pool. */
		uint32 set_root(std::size_t i, T x) const {
			atl_assert(pool_ && i < size());
			atl_assert(!is_saturated());
			typename pool::edit change(*pool_, pool_->height(root_));
			return change.publish(change.set(root_, uint32(i), std::move(x)));
		}

		/** @brief The root of `apply`'s result; the public overloads wrap it with a copied or moved pool. */
		template<typename FArg = F>
			requires(has_tags && std::same_as<FArg, F>)
		uint32 apply_root(std::size_t l, std::size_t r, FArg const &f) const {
			atl_assert(l <= r && r <= size());
			atl_assert(!is_saturated());
			if (l == r) return root_;
			// A direct descent keeps the shape and composes tags into the path copies.
			return pool_->apply_range(root_, uint32(l), uint32(r), f, pool_->tag_identity, false);
		}

		// In-order consumption builds a midpoint tree in a single pass.
		template<std::ranges::input_range R, std::input_iterator It>
			requires std::constructible_from<T, atl::detail::forwarded_element_t<R>>
		uint32 build_tree(It &it, std::size_t count, std::size_t &remaining) {
			if (count == 0) return 0;
			std::size_t const half = count / 2;
			uint32 const l = build_tree<R>(it, half, remaining);
			node nd = pool_->singleton(static_cast<T>(atl::detail::forward_element<R>(*it)));
			if constexpr (std::ranges::forward_range<R>)
				++it;
			else if (--remaining != 0)
				++it;
			nd.left = l;
			nd.right = build_tree<R>(it, count - half - 1, remaining);
			return pool_->store(std::move(nd));
		}

		template<std::ranges::sized_range R>
		uint32 build_range(R &&values) {
			// begin() can consume the first element of a single-pass range.
			auto const count = std::ranges::size(values);
			atl_assert(count <= saturated);
			pool_->nodes.reserve_extra(std::size_t(count));
			if (count == 0) return 0;
			auto it = std::ranges::begin(values);
			std::size_t remaining = std::size_t(count);
			return build_tree<R>(it, std::size_t(count), remaining);
		}

		std::pair<uint32, uint32> split_off_end(uint32 t, bool is_front) const {
			typename pool::edit change(*pool_, pool_->height(t));
			auto const [single, rest] = change.extract_end(t, is_front);
			return {change.publish(single), change.publish(rest)};
		}

		/**
		 * @brief Whether this version's stored size has saturated: its logical
		 *        length may exceed 2^32 - 1, so positional descents would do
		 *        arithmetic on capped child sizes. (A version of exactly
		 *        2^32 - 1 elements also reports saturated.)
		 */
		bool is_saturated() const { return size() == saturated; }

		// Fold of the non-empty [l, r) inside subtree t — read-only, tags
		// accumulated (identical to treap_sequence's descent).
		template<typename... Acc>
			requires(sizeof...(Acc) <= 1 && (std::same_as<Acc, F> && ...))
		T fold_range(uint32 t, uint32 l, uint32 r, Acc const &...acc) const {
			node const &nd = pool_->nodes[t];
			if (l == 0 && r == nd.size) {
				if constexpr (has_tags)
					return atl::detail::invoke_algebra<T>(pool_->mapping, acc..., nd.aggregate);
				else
					return nd.aggregate;
			}
			uint32 const ls = pool_->nodes[nd.left].size;
			auto const fold = [&](uint32 child, uint32 cl, uint32 cr) {
				if constexpr (has_tags)
					return fold_range(child, cl, cr, atl::detail::invoke_algebra<F>(pool_->compose, acc..., nd.tag));
				else
					return fold_range(child, cl, cr);
			};
			if (r <= ls) return fold(nd.left, l, r);
			if (l > ls) return fold(nd.right, l - ls - 1, r - ls - 1);
			auto value_of = [&] {
				if constexpr (has_tags)
					return atl::detail::invoke_algebra<T>(pool_->mapping, acc..., nd.value);
				else
					return nd.value;
			};
			if (l == ls) {
				T v = value_of();
				return r > ls + 1 ? atl::detail::evaluate_algebra<T>(pool_->op, [&]() -> decltype(auto) { return std::move(v); }, [&]() -> decltype(auto) { return fold(nd.right, 0, r - ls - 1); }) : v;
			}
			T left_part = fold(nd.left, l, ls);
			T v = atl::detail::evaluate_algebra<T>(pool_->op, [&]() -> decltype(auto) { return std::move(left_part); }, [&]() -> decltype(auto) { return value_of(); });
			return r > ls + 1 ? atl::detail::evaluate_algebra<T>(pool_->op, [&]() -> decltype(auto) { return std::move(v); }, [&]() -> decltype(auto) { return fold(nd.right, 0, r - ls - 1); }) : v;
		}

	public:
		/** @brief Copy this version's state. */
		persistent_sequence(persistent_sequence const &) = default;
		/** @brief Copy this version's state. */
		persistent_sequence &operator=(persistent_sequence const &) = default;

		/** @brief Transfer this version, sharing the pool to keep configuration in the empty source. @note Not constexpr (runtime pool ownership). */
		persistent_sequence(persistent_sequence &&other) noexcept : pool_(other.pool_), root_(atl::detail::take_and_reset(other.root_)) {}

		/** @brief Transfer this version, keeping configuration in the source; self-move also becomes empty. @note Not constexpr (runtime pool ownership). */
		persistent_sequence &operator=(persistent_sequence &&other) noexcept {
			if (this != std::addressof(other)) pool_ = other.pool_;
			atl::detail::move_and_reset(root_, other.root_);

			return *this;
		}

		/** @brief Element type. */
		using value_type = T;
		/** @brief Lazy tag type. */
		using tag_type = F;
		/** @brief Type of element counts and positions. */
		using size_type = std::size_t;

		/** @brief An empty sequence (plain tier). */
		persistent_sequence()
			requires(!has_op)
			: pool_(std::make_shared<pool>()) {}

		/** @brief From initial values (plain tier). @complexity O(n) */
		template<std::ranges::sized_range R>
			requires(!has_op && std::ranges::input_range<R> && std::convertible_to<std::ranges::range_value_t<R>, T>
					 && requires { static_cast<T>(std::declval<atl::detail::forwarded_element_t<R>>()); })
		explicit persistent_sequence(R &&values) : pool_(std::make_shared<pool>()) {
			root_ = build_range(std::forward<R>(values));
		}

		/**
		 * @brief From initial values with a fold algebra (narrowing-guarded deduction).
		 * @complexity O(n)
		 */
		template<std::ranges::sized_range R, typename OpArg = Op>
			requires(has_op && !has_tags && std::same_as<OpArg, Op>
					 && std::ranges::input_range<R> && std::convertible_to<std::ranges::range_value_t<R>, T>
					 && requires { static_cast<T>(std::declval<atl::detail::forwarded_element_t<R>>()); })
		persistent_sequence(R &&values, std::type_identity_t<T> s_identity, std::type_identity_t<OpArg> op)
			: pool_(std::make_shared<pool>(std::move(s_identity), atl::detail::move_or_copy(op))) {
			root_ = build_range(std::forward<R>(values));
		}

		/** @brief From initial values with the full tag algebra. @complexity O(n) */
		template<std::ranges::sized_range R, typename OpArg = Op, typename FArg = F, typename MapArg = Mapping,
				 typename CompArg = Compose>
			requires(has_tags && std::same_as<OpArg, Op> && std::same_as<FArg, F> && std::same_as<MapArg, Mapping>
					 && std::same_as<CompArg, Compose> && std::ranges::input_range<R> && std::convertible_to<std::ranges::range_value_t<R>, T>
					 && requires { static_cast<T>(std::declval<atl::detail::forwarded_element_t<R>>()); })
		persistent_sequence(R &&values, std::type_identity_t<T> s_identity, std::type_identity_t<FArg> f_identity, std::type_identity_t<OpArg> op,
							std::type_identity_t<MapArg> mapping, std::type_identity_t<CompArg> compose)
			: pool_(std::make_shared<pool>(std::move(s_identity), std::move(f_identity), atl::detail::move_or_copy(op), atl::detail::move_or_copy(mapping), atl::detail::move_or_copy(compose))) {
			root_ = build_range(std::forward<R>(values));
		}

		/** @brief Number of elements; saturates at 2^32 - 1 (see the class notes). */
		std::size_t size() const noexcept { return root_ == 0 ? 0 : pool_->nodes[root_].size; }

		/** @brief Whether this version contains no elements. @complexity O(1) */
		bool empty() const noexcept { return size() == 0; }

		/**
		 * @brief The version with @p x inserted before position @p i.
		 * @pre `i <= size()`, and `size()` is not saturated (positions are
		 *      exact only below 2^32 - 1)
		 * @complexity Amortized O(log n) time; O(log n) new nodes worst case
		 */
		[[nodiscard]] persistent_sequence insert(std::size_t i, T x) const & {
			persistent_sequence out(pool_, root_);
			out.root_ = out.insert_root(i, std::move(x));
			return out;
		}

		/** @brief `insert` consuming this version: the pool is moved, not copied (no atomic refcount traffic), so `s = std::move(s).insert(...)` is the cheap linear idiom. The consumed sequence may only be destroyed or assigned to. Otherwise as the lvalue overload. */
		[[nodiscard]] persistent_sequence insert(std::size_t i, T x) && {
			uint32 const root = insert_root(i, std::move(x));
			root_ = 0;
			return {std::move(pool_), root};
		}

		/**
		 * @brief The version with `[l, r)` removed. @pre `l <= r <= size()`, `size()`
		 * not saturated @complexity O(log n)
		 */
		[[nodiscard]] persistent_sequence erase(std::size_t l, std::size_t r) const & {
			uint32 const root = erase_root(l, r);
			return {pool_, root};
		}

		/** @brief `erase` consuming this version: the pool is moved, not copied (no atomic refcount traffic), so `s = std::move(s).erase(...)` is the cheap linear idiom. The consumed sequence may only be destroyed or assigned to. Otherwise as the lvalue overload. */
		[[nodiscard]] persistent_sequence erase(std::size_t l, std::size_t r) && {
			uint32 const root = erase_root(l, r);
			root_ = 0;
			return {std::move(pool_), root};
		}

		/**
		 * @brief The version with element @p i removed.
		 * @pre `i < size()`, `size()` not saturated
		 * @complexity O(log n)
		 */
		[[nodiscard]] persistent_sequence erase(std::size_t i) const & { return erase(i, i + 1); }

		/** @brief `erase` of one element consuming this version (see the rvalue `erase`). */
		[[nodiscard]] persistent_sequence erase(std::size_t i) && { return std::move(*this).erase(i, i + 1); }

		/** @brief The version with @p x appended. @complexity O(log n) */
		[[nodiscard]] persistent_sequence push_back(T x) const & {
			persistent_sequence out(pool_, root_);
			out.root_ = out.push_back_root(std::move(x));
			return out;
		}

		/** @brief `push_back` consuming this version: the pool is moved, not copied (no atomic refcount traffic), so `s = std::move(s).push_back(...)` is the cheap linear idiom. The consumed sequence may only be destroyed or assigned to. Otherwise as the lvalue overload. */
		[[nodiscard]] persistent_sequence push_back(T x) && {
			uint32 const root = push_back_root(std::move(x));
			root_ = 0;
			return {std::move(pool_), root};
		}

		/** @brief The version with @p x prepended. @complexity O(log n) */
		[[nodiscard]] persistent_sequence push_front(T x) const & {
			persistent_sequence out(pool_, root_);
			out.root_ = out.push_front_root(std::move(x));
			return out;
		}

		/** @brief `push_front` consuming this version: the pool is moved, not copied (no atomic refcount traffic), so `s = std::move(s).push_front(...)` is the cheap linear idiom. The consumed sequence may only be destroyed or assigned to. Otherwise as the lvalue overload. */
		[[nodiscard]] persistent_sequence push_front(T x) && {
			uint32 const root = push_front_root(std::move(x));
			root_ = 0;
			return {std::move(pool_), root};
		}

		/**
		 * @brief The version with element @p i replaced. @pre `i < size()`, `size()`
		 * not saturated @complexity O(log n)
		 */
		[[nodiscard]] persistent_sequence set(std::size_t i, T x) const & {
			uint32 const root = set_root(i, std::move(x));
			return {pool_, root};
		}

		/** @brief `set` consuming this version: the pool is moved, not copied (no atomic refcount traffic), so `s = std::move(s).set(...)` is the cheap linear idiom. The consumed sequence may only be destroyed or assigned to. Otherwise as the lvalue overload. */
		[[nodiscard]] persistent_sequence set(std::size_t i, T x) && {
			uint32 const root = set_root(i, std::move(x));
			root_ = 0;
			return {std::move(pool_), root};
		}

		/**
		 * @brief The value at @p i (pending tags folded on the fly).
		 * @pre `i < size()`, `size()` not saturated
		 * @complexity O(log n), allocation-free
		 */
		[[nodiscard]] T at(std::size_t i) const {
			atl_assert(pool_ && i < size());
			atl_assert(!is_saturated());
			uint32 t = root_;
			auto k = uint32(i);
			[[maybe_unused]] slot<F> acc;
			if constexpr (has_tags) acc = pool_->tag_identity;
			for (;;) {
				node const &nd = pool_->nodes[t];
				uint32 const ls = pool_->nodes[nd.left].size;
				if (k == ls) {
					if constexpr (has_tags)
						return atl::detail::invoke_algebra<T>(pool_->mapping, acc, nd.value);
					else
						return nd.value;
				}
				if constexpr (has_tags) acc = atl::detail::invoke_algebra<F>(pool_->compose, acc, nd.tag);
				if (k < ls)
					t = nd.left;
				else
					k -= ls + 1, t = nd.right;
			}
		}

		/**
		 * @brief Fold of `[l, r)` in this version — const, allocation-free.
		 * @pre `l <= r <= size()`, `size()` not saturated @complexity O(log n)
		 */
		[[nodiscard]] T fold(std::size_t l, std::size_t r) const
			requires(has_op)
		{
			atl_assert(l <= r && r <= size());
			atl_assert(!is_saturated());
			if (l == r) return pool_->element_identity;
			if constexpr (has_tags)
				return fold_range(root_, uint32(l), uint32(r), pool_->tag_identity);
			else
				return fold_range(root_, uint32(l), uint32(r));
		}

		/** @brief Fold of the whole sequence. @complexity O(1) */
		[[nodiscard]] T fold() const
			requires(has_op)
		{
			return root_ != 0 ? pool_->nodes[root_].aggregate : pool_->element_identity;
		}

		/**
		 * @brief The version with tag @p f applied to `[l, r)`.
		 * @pre `l <= r <= size()`, `size()` not saturated @complexity O(log n)
		 */
		template<typename FArg = F>
			requires(has_tags && std::same_as<FArg, F>)
		[[nodiscard]] persistent_sequence apply(std::size_t l, std::size_t r, FArg const f) const & {
			uint32 const root = apply_root(l, r, f);
			return {pool_, root};
		}

		/** @brief `apply` consuming this version: the pool is moved, not copied (no atomic refcount traffic), so `s = std::move(s).apply(...)` is the cheap linear idiom. The consumed sequence may only be destroyed or assigned to. Otherwise as the lvalue overload. */
		template<typename FArg = F>
			requires(has_tags && std::same_as<FArg, F>)
		[[nodiscard]] persistent_sequence apply(std::size_t l, std::size_t r, FArg const f) && {
			uint32 const root = apply_root(l, r, f);
			root_ = 0;
			return {std::move(pool_), root};
		}

		/**
		 * @brief The versions `[first element]` and `[the rest]` — structural descent,
		 * valid regardless of how large the sequence's logical size is.
		 * @pre `!empty()` @complexity O(log n)
		 */
		[[nodiscard]] std::pair<persistent_sequence, persistent_sequence> split_first() const & {
			atl_assert(pool_ && !empty());
			auto [f, rest] = split_off_end(root_, true);
			return {persistent_sequence(pool_, f), persistent_sequence(pool_, rest)};
		}

		/** @brief `split_first` consuming this version: the pool is moved into the second result, copied into the first. The consumed sequence may only be destroyed or assigned to. */
		[[nodiscard]] std::pair<persistent_sequence, persistent_sequence> split_first() && {
			atl_assert(pool_ && !empty());
			auto [f, rest] = split_off_end(root_, true);
			// Copy the pool before moving it: MSVC does not keep the braced list's left-to-right order here.
			persistent_sequence first(pool_, f);
			root_ = 0;
			return {std::move(first), persistent_sequence(std::move(pool_), rest)};
		}

		/**
		 * @brief The versions `[all but last]` and `[the last element]` — structural.
		 * @pre `!empty()` @complexity O(log n)
		 */
		[[nodiscard]] std::pair<persistent_sequence, persistent_sequence> split_last() const & {
			atl_assert(pool_ && !empty());
			auto [l, rest] = split_off_end(root_, false);
			return {persistent_sequence(pool_, rest), persistent_sequence(pool_, l)};
		}

		/** @brief `split_last` consuming this version: the pool is moved into the second result, copied into the first. The consumed sequence may only be destroyed or assigned to. */
		[[nodiscard]] std::pair<persistent_sequence, persistent_sequence> split_last() && {
			atl_assert(pool_ && !empty());
			auto [l, rest] = split_off_end(root_, false);
			// Copy the pool before moving it: MSVC does not keep the braced list's left-to-right order here.
			persistent_sequence first(pool_, rest);
			root_ = 0;
			return {std::move(first), persistent_sequence(std::move(pool_), l)};
		}

		/**
		 * @brief The two versions `[0, i)` and `[i, size())` — this one is unchanged.
		 * @pre `i <= size()`, `size()` not saturated @complexity O(log n)
		 */
		[[nodiscard]] std::pair<persistent_sequence, persistent_sequence> split(std::size_t i) const & {
			atl_assert(i <= size());
			atl_assert(!is_saturated());
			auto [l, r] = pool_->split(root_, uint32(i));
			return {persistent_sequence(pool_, l), persistent_sequence(pool_, r)};
		}

		/** @brief `split` consuming this version: the pool is moved into the second result, copied into the first. The consumed sequence may only be destroyed or assigned to. */
		[[nodiscard]] std::pair<persistent_sequence, persistent_sequence> split(std::size_t i) && {
			atl_assert(i <= size());
			atl_assert(!is_saturated());
			auto [l, r] = pool_->split(root_, uint32(i));
			// Copy the pool before moving it: MSVC does not keep the braced list's left-to-right order here.
			persistent_sequence first(pool_, l);
			root_ = 0;
			return {std::move(first), persistent_sequence(std::move(pool_), r)};
		}

		/** @brief The version `this ++ other`. @pre Non-empty operands share an arena. @complexity O(log n) */
		[[nodiscard]] persistent_sequence concat(persistent_sequence const &other) const & {
			// Same order as the consuming overload: with both empty, the receiver's pool wins.
			if (other.empty()) return *this;
			if (empty()) return other;
			atl_assert(other.pool_ == pool_);
			return {pool_, pool_->join2(root_, other.root_)};
		}

		/** @brief `concat` consuming this version: the pool is moved, not copied. The consumed sequence may only be destroyed or assigned to. */
		[[nodiscard]] persistent_sequence concat(persistent_sequence const &other) && {
			if (other.empty()) return {std::move(pool_), atl::detail::take_and_reset(root_)};
			if (empty()) {
				pool_.reset();
				return other;
			}
			atl_assert(other.pool_ == pool_);
			uint32 const root = pool_->join2(root_, other.root_);
			root_ = 0;
			return {std::move(pool_), root};
		}

		/**
		 * @brief In-order visit of every element, `visit(element)`, with pending
		 *        tags composed down on the fly — const, never settles or copies
		 *        a node (an explicit stack, so long spines cannot overflow the
		 *        call stack).
		 * @complexity O(n)
		 */
		template<typename Visit>
			requires std::invocable<Visit &, T const &>
		void for_each(Visit visit) const {
			if (root_ == 0) return;

			struct frame {
				uint32 t;
				[[no_unique_address]] slot<F> acc; // composed tags of t's ancestors
			};

			std::vector<frame> stack;
			uint32 t = root_;
			slot<F> acc{};
			if constexpr (has_tags) acc = pool_->tag_identity;
			for (;;) {
				for (; t != 0; t = pool_->nodes[t].left) {
					stack.push_back({t, acc});
					if constexpr (has_tags) acc = atl::detail::invoke_algebra<F>(pool_->compose, acc, pool_->nodes[t].tag);
				}
				if (stack.empty()) return;
				frame const top = stack.back();
				stack.pop_back();
				node const &nd = pool_->nodes[top.t];
				t = nd.right;
				if constexpr (has_tags) {
					acc = atl::detail::invoke_algebra<F>(pool_->compose, top.acc, nd.tag);
					T const value = atl::detail::invoke_algebra<T>(pool_->mapping, top.acc, nd.value);
					std::invoke(visit, value);
				} else {
					std::invoke(visit, nd.value);
				}
			}
		}

		/**
		 * @brief This version rebuilt perfectly balanced, pending tags settled,
		 *        in a fresh arena of its own — sheds every dead path a long
		 *        history left in the shared arena (the old arena is freed once
		 *        no version references it). The result shares nothing with this
		 *        version, so it cannot be `concat`ed with it.
		 * @pre `size()` not saturated
		 * @pre Each active algebra callable satisfies std::copy_constructible (constrained).
		 * @complexity O(n)
		 */
		[[nodiscard]] persistent_sequence compacted() const
			requires((!has_op || std::copy_constructible<Op>) && (!has_tags || (std::copy_constructible<Mapping> && std::copy_constructible<Compose>)))
		{
			atl_assert(!is_saturated());
			if (!pool_) return {nullptr, 0};
			auto fresh = [&] {
				if constexpr (has_tags)
					return std::make_shared<pool>(pool_->element_identity, pool_->tag_identity, pool_->op, pool_->mapping, pool_->compose);
				else if constexpr (has_op)
					return std::make_shared<pool>(pool_->element_identity, pool_->op);
				else
					return std::make_shared<pool>();
			}();
			std::vector<T> values;
			values.reserve(size());
			for_each([&](T const &v) { values.push_back(v); });
			persistent_sequence out(std::move(fresh), 0);
			out.root_ = out.build_range(std::move(values));
			return out;
		}

		/**
		 * @brief Number of nodes in the shared arena — versions' total structural
		 * footprint (diagnostics / capacity planning).
		 */
		std::size_t arena_size() const noexcept { return pool_ ? pool_->nodes.size() : 0; }

		/** @brief Reserve arena headroom for @p ops further mutations. */
		void reserve(std::size_t ops) {
			std::size_t const levels = std::size_t(pool_->height(root_));
			atl_assert(ops <= (std::numeric_limits<std::size_t>::max)() / 6 / (levels + 1));
			pool_->nodes.reserve_extra(ops * 6 * (levels + 1));
		}
	};

	/** @brief Deduce the container types from constructor arguments and their algebra. */
	template<std::ranges::sized_range R>
	persistent_sequence(R &&) -> persistent_sequence<std::ranges::range_value_t<R>>;
	/** @brief Narrowing-guarded, as in @ref atl::treap_sequence. */
	template<std::ranges::sized_range R, typename T, binary_operation<T> Op>
		requires requires(std::ranges::range_value_t<R> v) { T{std::move(v)}; }
	persistent_sequence(R &&, T, Op) -> persistent_sequence<T, Op>;
	/** @brief Deduce the tagged tier while rejecting narrowing range values. */
	template<std::ranges::sized_range R, typename T, typename F, binary_operation<T> Op, action<F, T> Mapping,
			 binary_operation<F> Compose>
		requires requires(std::ranges::range_value_t<R> v) { T{std::move(v)}; }
	persistent_sequence(R &&, T, F, Op, Mapping, Compose) -> persistent_sequence<T, Op, F, Mapping, Compose>;
}
