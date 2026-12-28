#pragma once
#include <atl/config.hpp>
#include <atl/ds/detail/algebra.hpp>
#include <atl/ds/detail/forward_element.hpp>
#include <atl/ds/detail/persistent_arena.hpp>
#include <atl/ds/detail/persistent_pool.hpp>
#include <atl/ds/detail/radix.hpp>
#include <atl/types/alias.hpp>
#include <atl/utils/assert.hpp>
#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <memory>
#include <ranges>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace atl {
	namespace detail {
		struct persistent_vector_test_access;

		/** @brief Validate a logical vector size before allocating fill storage. */
		constexpr std::size_t checked_persistent_vector_size(std::size_t n) {
			atl_assert(n <= (std::numeric_limits<uint32>::max)());
			return n;
		}

		/** @brief Shift for a 64-bit radix digit. Mask even in unchecked builds. */
		template<std::size_t Radix>
		constexpr std::size_t vector_shift(std::size_t level) {
			constexpr std::size_t bits = radix_index<Radix>::bits;
			atl_assert(level <= 63 / bits);
			return (bits * level) & 63;
		}

		/**
		 * @brief A version handle into a growable trie.
		 *
		 * Holds the trie @c root, the @c tail leaf carrying the last <= Radix
		 * elements, the logical @c size, and the trie @c height. @c version is used
		 * only by the DSST pool. @c is_strict marks a canonical radix trie (no relaxed
		 * nodes), letting push_back take a fast strict path.
		 */
		struct version_handle {
			uint32 root = 0;		///< Trie root id, or zero for the empty trie.
			uint32 tail = 0;		///< Tail leaf id, or zero for the empty vector.
			uint32 size = 0;		///< Logical element count.
			std::size_t height = 0; ///< Branch levels above a leaf.
			int32 version = 0;		///< DSST timestamp.
			bool is_strict = true;	///< Whether strict append is available.
		};

		/**
		 * @brief A strict semi-persistent version. Its trie height is determined by
		 *        the size, so tail appends only carry node ids, size and timestamp.
		 */
		struct semi_version_handle {
			uint32 root = 0;   ///< Trie root.
			uint32 tail = 0;   ///< Tail leaf.
			uint32 size = 0;   ///< Logical element count.
			int32 version = 0; ///< Pool timestamp.
		};

		/**
		 * @brief Elements held in the trie (the tail holds the rest): the largest
		 *        multiple of Radix that is < @p size. Used by the strict DSST pool.
		 */
		template<std::size_t Radix>
			requires valid_radix<Radix>
		constexpr uint32 trie_count(uint32 size) {
			return size == 0 ? 0 : uint32(((size - 1) / Radix) * Radix);
		}

		/**
		 * @brief Fully persistent growable vector: a hybrid RRB trie + tail.
		 *
		 * Nodes stay strict (radix-addressed, fast) until concat/slice relaxes them
		 * (size-table). Surgery joins two trimmed tries and an optional
		 * intervening leaf, preserving the untouched interior.
		 */
		template<std::semiregular T, std::size_t Radix>
			requires atl::detail::not_bool_storage<T> && valid_radix<Radix>
		struct rrb_tree_pool {
			using radix = radix_index<Radix>;
			using handle = version_handle;

			/** @brief A leaf: up to Radix values, the first @c count of them live. */
			struct leaf {
				std::array<T, Radix> value; ///< Element slots.
				uint32 count;				///< Number of occupied slots.
			};

			/**
			 * @brief An internal node: @c count children of total @c size elements.
			 *        A relaxed node is navigated by its cumulative @c size_table, a
			 *        strict one by radix shifts.
			 */
			struct branch {
				std::array<uint32, Radix> child;	  ///< Child ids in sequence order.
				std::array<uint32, Radix> size_table; ///< Cumulative child sizes.
				uint32 count;						  ///< Number of occupied slots.
				uint32 size;						  ///< Total elements below this branch.
				bool is_relaxed;					  ///< Use the size table for navigation.
			};

			/** @brief A tailless subtree: root id, height and element count. */
			struct trie {
				uint32 root = 0;		///< Trie root id, or zero for the empty trie.
				std::size_t height = 0; ///< Branch levels above a leaf.
				uint32 size = 0;		///< Logical element count.
			};

			persistent_arena<leaf> leaves{leaf()};		 ///< Leaf arena with null id zero.
			persistent_arena<branch> branches{branch{}}; ///< Branch arena with null id zero.

			/** @brief A handle with the given fields and @c version left at 0 (unused by this pool). */
			static handle make_handle(uint32 root, uint32 tail, uint32 size, std::size_t height, bool is_strict = true) {
				handle v;
				v.root = root;
				v.tail = tail;
				v.size = size;
				v.height = height;
				v.is_strict = is_strict;
				return v;
			}

			/** @brief Element count of the subtree rooted at @p id at level @p height. */
			uint32 subtree_size(uint32 id, std::size_t height) const {
				return height == 0 ? leaves[id].count : branches[id].size;
			}

			/** @brief A fresh leaf holding only @p x. */
			uint32 new_singleton_leaf(T &&x) {
				leaf nd = leaf();
				nd.count = 1;
				nd.value[0] = std::move(x);
				return leaves.make(std::move(nd));
			}

			/** @brief A fresh leaf holding copies of the @p n values at @p src. */
			uint32 new_leaf(T const *src, uint32 n) {
				atl_assert(n <= Radix);
				leaf nd = leaf();
				nd.count = n;
				// The Radix bound is redundant with the assert; it tells GCC the copy stays in the leaf.
				for (uint32 j = 0; j < n && j < Radix; ++j) nd.value[j] = src[j];
				return leaves.make(std::move(nd));
			}

			/** @brief As `new_leaf`, but moves from @p src, for buffers the caller owns. */
			uint32 new_leaf_move(T *src, uint32 n) {
				atl_assert(n <= Radix);
				leaf nd = leaf();
				nd.count = n;
				for (uint32 j = 0; j < n && j < Radix; ++j) nd.value[j] = std::move(src[j]);
				return leaves.make(std::move(nd));
			}

			/**
			 * @brief Create an internal node; auto-detects strictness (all-but-last
			 *        children full => radix-navigable) so untouched subtrees stay
			 *        fast.
			 */
			uint32 new_branch(uint32 const *ch, uint32 n, std::size_t height) {
				branch nd{};
				nd.count = n;
				uint32 acc = 0;
				uint64 const full = uint64(1) << atl::detail::vector_shift<Radix>(height);
				for (uint32 j = 0; j < n; ++j) {
					nd.child[j] = ch[j];
					uint32 s = subtree_size(ch[j], height - 1);
					acc += s;
					nd.size_table[j] = acc;
				}
				nd.size = acc;
				// No child exceeds full, so the prefix has maximum size exactly
				// when every child before the last is full.
				nd.is_relaxed = n > 1 && nd.size_table[n - 2] != uint64(n - 1) * full;
				return branches.make(std::move(nd));
			}

			/** @brief Start at the radix estimate, then correct at most two slots to the right. */
			static uint32 locate(branch const &nd, std::size_t height, uint32 &i) {
				auto const shift = atl::detail::vector_shift<Radix>(height);
				uint32 k = uint32(uint64(i) >> shift);
				if (nd.is_relaxed) {
					while (nd.size_table[k] <= i) ++k;
					if (k) i -= nd.size_table[k - 1];
				} else {
					i -= uint32(uint64(k) << shift);
				}
				return k;
			}

			/**
			 * @brief Index into a tailless trie: radix shift on strict nodes,
			 *        size-table search on relaxed ones.
			 * @complexity O(log n)
			 */
			T const &trie_get(uint32 id, std::size_t height, uint32 i) const {
				while (height > 0) {
					branch const &nd = branches[id];
					uint32 const k = locate(nd, height, i);
					id = nd.child[k];
					--height;
				}
				return leaves[id].value[i];
			}

			/**
			 * @brief Path-copying point update of a tailless trie.
			 * @complexity O(log n), with arena growth amortised over allocations.
			 */
			uint32 trie_set(uint32 id, std::size_t height, uint32 i, T &&x) {
				if (height == 0) {
					leaf nd = leaves[id];
					nd.value[i] = std::move(x);
					return leaves.make(std::move(nd));
				}
				uint32 const k = locate(branches[id], height, i);
				uint32 nc = trie_set(branches[id].child[k], height - 1, i, std::move(x));
				branch nd = branches[id];
				nd.child[k] = nc;
				return branches.make(std::move(nd));
			}

			/**
			 * @brief Packs @p vals into full leaves (the last may be partial), moving
			 *        the elements out; every caller owns the buffer it passes.
			 */
			std::vector<uint32> chunk_leaves(std::vector<T> &vals) {
				std::vector<uint32> out;
				for (std::size_t i = 0; i < vals.size(); i += Radix)
					out.push_back(new_leaf_move(vals.data() + i, uint32(std::min<std::size_t>(Radix, vals.size() - i))));
				return out;
			}

			/** @brief Groups the level-(@p height - 1) ids @p ch into branches at level @p height. */
			std::vector<uint32> chunk_branches(std::vector<uint32> const &ch, std::size_t height) {
				std::vector<uint32> out;
				for (std::size_t i = 0; i < ch.size(); i += Radix)
					out.push_back(new_branch(ch.data() + i, uint32(std::min<std::size_t>(Radix, ch.size() - i)), height));
				return out;
			}

			// Separate partial nodes even across parent boundaries. In any run of
			// spacing nodes at a level at most one may have unused slots. See the
			// guide for the resulting two-step bound on relaxed radix searches.
			static constexpr std::size_t spacing = Radix == 2 ? 4 : 5 * Radix;	  ///< Minimum distance between partial nodes.
			static constexpr std::size_t window = Radix == 2 ? 12 : spacing + 12; ///< Nodes exposed per operand and level.

			// Omit one clipped node and up to a window of child slots. Even
			// with maximum slack the outer border still has spacing - 1 full
			// nodes. It also supplied a whole window to the next level down.
			static_assert(uint64(window - 1) * Radix - ((window - 1 + spacing - 1) / spacing) * (Radix - 1)
						  >= window + uint64(spacing - 1) * Radix);

			/** @brief Position and width of a partial node in a surgery window. */
			struct partial_node {
				std::size_t index; ///< Offset in the window's selected id span.
				uint32 width;	   ///< Number of occupied slots.
			};

			// Two windows and a bridge produce at most 2*window + 1 nodes.
			// Each higher merge replaces at most a+b children by a+b+1,
			// so this bound propagates up the entire surgery path.
			/** @brief Bounded surgery workspace; large radices use heap storage to limit stack use. */
			struct node_list {
				/** @brief Enough ids for two windows and an intervening leaf. */
				using storage_type = std::conditional_t<(window <= 256), std::array<uint32, 2 * window + 1>, std::vector<uint32>>;
				storage_type storage;												///< Node ids; only the selected run is initialized for small radices.
				std::size_t first = 0;												///< First selected slot, allowing left descents to fill backwards.
				std::size_t count = 0;												///< Number of selected ids.
				std::array<partial_node, (window + spacing - 1) / spacing> partial; ///< Sparse widths of partial nodes.
				std::size_t partial_count = 0;										///< Number of recorded partial nodes.

				/** @brief Allocate only when the fixed workspace would be too large for the stack. */
				node_list() {
					if constexpr (window > 256) storage.resize(2 * window + 1);
				}

				/** @brief Number of selected ids. */
				std::size_t size() const { return count; }

				/** @brief Whether the selected run is empty. */
				bool empty() const { return count == 0; }

				/** @brief Selected contiguous run. */
				uint32 *data() { return storage.data() + first; }

				/** @brief Read-only selected run. */
				std::span<uint32 const> view() const { return {storage.data() + first, count}; }

				/** @brief Select an id by position. */
				uint32 operator[](std::size_t i) const { return storage[first + i]; }

				/** @brief Append one id to an output run starting at slot zero. */
				void push_back(uint32 id) {
					atl_assert(first + count < storage.size());
					storage[first + count++] = id;
				}

				/** @brief Copy an already valid run without visiting its descendants. */
				void assign(std::span<uint32 const> ids) {
					atl_assert(ids.size() <= storage.size());
					first = 0;
					count = ids.size();
					std::copy(ids.begin(), ids.end(), storage.data());
				}
			};

			/** @brief Consecutive nodes on one side of a join, in sequence order. */
			struct fringe {
				std::span<uint32 const> ids;		   ///< Outer nodes stay shared outside this span.
				std::size_t height;					   ///< A shorter operand joins at its own level.
				uint32 trim;						   ///< Elements cut off the inner node, then slots replaced by the merge.
				std::size_t slots;					   ///< Sum of occupied slots in the selected nodes, before trimming.
				bool complete;						   ///< Whether the span reaches the operand's outer edge at this level.
				uint32 elements;					   ///< Sum of subtree sizes in the selected nodes, before trimming.
				std::span<partial_node const> partial; ///< Partial nodes in increasing position order.
			};

			/**
			 * @brief Expose up to window children nearest the cut. Only the
			 * innermost child may be cut partway through. Leave the other
			 * children's ids in their parents until we repack on the way up.
			 */
			fringe descend(fringe &side, bool left, std::size_t height, std::size_t limit, node_list &ids) const {
				if (side.height < height) return std::exchange(side, fringe{});
				uint32 trim = 0;
				if (side.trim) {
					auto const &nd = branches[left ? side.ids.back() : side.ids.front()];
					uint32 index = left ? nd.size - side.trim - 1 : side.trim;
					uint32 const k = locate(nd, height, index);
					trim = left ? nd.size_table[k] - (nd.size - side.trim) : index;
					side.trim = left ? nd.count - k - 1 : k;
				}
				std::size_t used = 0;
				std::size_t slots = 0;
				uint32 elements = 0;
				uint64 const full = uint64(1) << atl::detail::vector_shift<Radix>(height);
				auto record = [&](std::size_t pos, uint32 width) {
					if (width < Radix) {
						atl_assert(ids.partial_count < ids.partial.size());
						ids.partial[ids.partial_count++] = {pos, width};
					}
				};
				for (std::size_t i = 0; i < side.ids.size() && used < limit; ++i) {
					auto const &nd = branches[side.ids[left ? side.ids.size() - 1 - i : i]];
					uint32 const skip = i == 0 ? side.trim : 0;
					uint32 const n = uint32(std::min<std::size_t>(nd.count - skip, limit - used));
					uint32 const start = left ? nd.count - skip - n : skip;
					std::size_t const dest = left ? limit - used - n : used;
					std::copy_n(nd.child.data() + start, n, ids.storage.data() + dest);
					if (n) {
						uint32 const size = nd.size_table[start + n - 1] - (start ? nd.size_table[start - 1] : 0);
						elements += size;
						if (height == 1) {
							slots += size;
							if (nd.is_relaxed) {
								for (uint32 j = start; j < start + n; ++j)
									record(dest + j - start, nd.size_table[j] - (j ? nd.size_table[j - 1] : 0));
							} else if (start + n == nd.count) {
								record(dest + n - 1, uint32(nd.size - uint64(nd.count - 1) * Radix));
							}
						} else if (!nd.is_relaxed) {
							// Full subtrees have Radix occupied slots; only the last
							// child of a strict branch can need an arena lookup.
							slots += std::size_t(n) * Radix;
							if (start + n == nd.count && nd.size != uint64(nd.count) * full) {
								uint32 const width = branches[nd.child[nd.count - 1]].count;
								slots -= Radix - width;
								record(dest + n - 1, width);
							}
						} else {
							for (uint32 j = start; j < start + n; ++j) {
								uint32 const width = branches[nd.child[j]].count;
								slots += width;
								record(dest + j - start, width);
							}
						}
					}
					used += n;
				}
				ids.first = left ? limit - used : 0;
				ids.count = used;
				// Spacing permits at most one partial child per parent. Reverse
				// the parent runs to order their sparse widths along with the ids.
				if (left) std::reverse(ids.partial.begin(), ids.partial.begin() + std::ptrdiff_t(ids.partial_count));
				for (std::size_t i = 0; i < ids.partial_count; ++i) ids.partial[i].index -= ids.first;
				return {ids.view(), height - 1, trim, slots, side.complete && used == side.slots - side.trim, elements, {ids.partial.data(), ids.partial_count}};
			}

			/**
			 * @brief Stream the retained prefix, replacement and suffix into
			 * optimally packed nodes. Reuse aligned nodes and copy only the
			 * slots that actually change groups. At height zero the replacement
			 * is an optional leaf, otherwise it is the list of merged children.
			 */
			template<bool IsLeaf>
			void redistribute(fringe left, fringe right, std::span<uint32 const> middle, std::size_t height, node_list &out) {
				std::size_t const prefix = left.slots - left.trim;
				std::size_t const extra = IsLeaf && !middle.empty() ? leaves[middle.front()].count : middle.size();
				std::size_t const suffix = right.slots - right.trim;
				std::size_t const total = prefix + extra + suffix;

				// Keep the sole partial node at the join. If there are untouched
				// neighbours on either side, that window supplied at least
				// (spacing - 1) full nodes even after removing the cut node and
				// window child slots. Thus the next partial stays far enough away.
				std::size_t partial = (right.ids.empty() ? total : prefix) / Radix;
				uint32 const remainder = uint32(total % Radix);
				if (remainder) {
					// A replacement with the same width can keep its old offset
					// from the outer edge. Don't move a gap through unchanged
					// siblings just because some of their descendants changed.
					for (auto const &gap : left.partial) {
						if (gap.index > prefix / Radix) break;
						if (gap.width == remainder) {
							partial = gap.index;
							break;
						}
					}
					for (auto it = right.partial.rbegin(); it != right.partial.rend(); ++it) {
						std::size_t const i = right.ids.size() - 1 - it->index;
						if (i > suffix / Radix) break;
						if (it->width == remainder) {
							partial = total / Radix - i;
							break;
						}
					}
				}
				using buffer_type = std::conditional_t<IsLeaf, std::array<T, Radix>, branch>;
				buffer_type buffer = buffer_type();
				uint32 used = 0;
				auto emit = [&](uint32 id, uint32 start, uint32 n) {
					while (n) {
						uint32 const width = out.size() == partial && remainder ? remainder : uint32(Radix);
						uint32 const step = (std::min)(width - used, n);
						// Reacquire the source after each allocation in either arena.
						if constexpr (IsLeaf) {
							std::copy_n(std::as_const(leaves[id]).value.data() + start, step, buffer.data() + used);
						} else {
							if (id) {
								auto const &src = branches[id];
								uint32 const before = start ? src.size_table[start - 1] : 0;
								uint32 const base = buffer.size - before;
								std::copy_n(src.child.data() + start, step, buffer.child.data() + used);
								for (uint32 j = 0; j < step; ++j)
									buffer.size_table[used + j] = base + src.size_table[start + j];
								buffer.size = buffer.size_table[used + step - 1];
							} else {
								for (uint32 j = 0; j < step; ++j) {
									uint32 const child = middle[start + j];
									buffer.child[used + j] = child;
									buffer.size += subtree_size(child, height - 1);
									buffer.size_table[used + j] = buffer.size;
								}
							}
						}
						used += step;
						start += step;
						n -= step;
						if (used == width) {
							if constexpr (IsLeaf) {
								out.push_back(new_leaf_move(buffer.data(), used));
							} else {
								buffer.count = used;
								uint64 const full = uint64(1) << atl::detail::vector_shift<Radix>(height);
								buffer.is_relaxed = used > 1 && buffer.size_table[used - 2] != uint64(used - 1) * full;
								// Source table differences give the same child sizes as
								// rebuilding from the arena, without touching each child.
								out.push_back(branches.make(std::move(buffer)));
								buffer = branch{};
							}
							used = 0;
						}
					}
				};
				// Bypass the slot emitter for nodes that already have their final
				// width and position. The packing and partial-node position are
				// unchanged, so this preserves the same spacing as redistribution.
				std::size_t remaining = prefix;
				std::size_t pos = 0, gap = 0;
				for (uint32 id : left.ids) {
					if (!remaining) break;
					uint32 const occupied = gap < left.partial.size() && left.partial[gap].index == pos
											  ? left.partial[gap++].width
											  : uint32(Radix);
					++pos;
					uint32 const n = uint32(std::min<std::size_t>(remaining, occupied));
					uint32 const width = out.size() == partial && remainder ? remainder : uint32(Radix);
					if (!used && n == width && n == occupied)
						out.push_back(id);
					else
						emit(id, 0, n);
					remaining -= n;
				}
				if (extra) {
					if constexpr (IsLeaf) {
						uint32 const width = out.size() == partial && remainder ? remainder : uint32(Radix);
						if (!used && extra == width)
							out.push_back(middle.front());
						else
							emit(middle.front(), 0, uint32(extra));
					} else {
						emit(0, 0, uint32(extra));
					}
				}
				uint32 skip = right.trim;
				pos = 0;
				gap = 0;
				for (uint32 id : right.ids) {
					uint32 const n = gap < right.partial.size() && right.partial[gap].index == pos
									   ? right.partial[gap++].width
									   : uint32(Radix);
					++pos;
					uint32 const width = out.size() == partial && remainder ? remainder : uint32(Radix);
					if (!used && !skip && n == width)
						out.push_back(id);
					else if (skip < n)
						emit(id, skip, n - skip);
					skip -= (std::min)(skip, n);
				}
				atl_assert(used == 0);
			}

			/** @brief Grow the nearest existing partial leaf during insertion, keeping all leaf positions. */
			bool insert_leaf_gap(fringe left, fringe right, uint32 bridge, node_list &out) {
				bool const shared_cut = !left.ids.empty() && !right.ids.empty() && left.ids.back() == right.ids.front()
									 && uint64(left.trim) + right.trim == leaves[left.ids.back()].count;
				std::size_t const cut = left.ids.size() - (shared_cut ? 1u : 0u);
				std::size_t gap = 0;
				std::size_t distance = (std::numeric_limits<std::size_t>::max)();
				auto consider = [&](std::size_t index) {
					std::size_t const d = index < cut ? cut - index : index - cut;
					if (d < distance) gap = index, distance = d;
				};
				for (auto const &part : left.partial) consider(part.index);
				for (auto const &part : right.partial) consider(cut + part.index);
				if (distance == (std::numeric_limits<std::size_t>::max)()) return false;
				out.assign(left.ids);
				for (std::size_t i = shared_cut ? 1u : 0u; i < right.ids.size(); ++i) out.push_back(right.ids[i]);
				uint32 const offset = shared_cut ? right.trim : 0;
				T carry = leaves[bridge].value[0];
				if (gap >= cut) {
					for (std::size_t j = cut; j <= gap; ++j) {
						leaf lf = leaves[out[j]];
						uint32 const start = j == cut ? offset : 0;
						if (j == gap) {
							for (uint32 k = lf.count; k > start; --k) lf.value[k] = std::move(lf.value[k - 1]);
							lf.value[start] = std::move(carry);
							++lf.count;
						} else {
							T next = std::move(lf.value[Radix - 1]);
							for (uint32 k = uint32(Radix) - 1; k > start; --k) lf.value[k] = std::move(lf.value[k - 1]);
							lf.value[start] = std::move(carry);
							carry = std::move(next);
						}
						out.data()[j] = leaves.make(std::move(lf));
					}
				} else {
					if (offset) {
						leaf lf = leaves[out[cut]];
						T next = std::move(lf.value[0]);
						for (uint32 k = 1; k < offset; ++k) lf.value[k - 1] = std::move(lf.value[k]);
						lf.value[offset - 1] = std::move(carry);
						carry = std::move(next);
						out.data()[cut] = leaves.make(std::move(lf));
					}
					for (std::size_t j = cut; j > gap + 1;) {
						--j;
						leaf lf = leaves[out[j]];
						T next = std::move(lf.value[0]);
						for (std::size_t k = 1; k < Radix; ++k) lf.value[k - 1] = std::move(lf.value[k]);
						lf.value[Radix - 1] = std::move(carry);
						carry = std::move(next);
						out.data()[j] = leaves.make(std::move(lf));
					}
					leaf lf = leaves[out[gap]];
					lf.value[lf.count++] = std::move(carry);
					out.data()[gap] = leaves.make(std::move(lf));
				}
				// Both fringes come from one insertion cut. Growing an existing
				// gap leaves every leaf in its original position; the gap either
				// stays partial or becomes full. Spacing cannot decrease, and
				// the parent merge still receives the same number of children.
				return true;
			}

			/** @brief Repair the clipped leaves when full neighbours isolate the join. */
			bool merge_leaf_edges(fringe left, fringe right, uint32 bridge, node_list &out) {
				if ((!left.ids.empty() && left.height != 1) || (!right.ids.empty() && right.height != 1)) return false;
				if (right.ids.empty() && !left.trim && leaves[bridge].count == Radix) {
					// A full-leaf spill preserves every existing leaf and can only
					// increase their separation. It must not copy a partial leaf:
					// reserve relies on spills allocating only the new tail.
					redistribute<false>(left, right, {&bridge, 1}, 1, out);
					return true;
				}
				uint32 left_leaf = 0, left_count = 0;
				uint32 right_leaf = 0, right_start = 0, right_count = 0;
				if (!left.ids.empty()) {
					auto const &nd = branches[left.ids.back()];
					uint32 index = nd.size - left.trim - 1;
					uint32 const k = locate(nd, 1, index);
					left.trim = nd.count - k - 1;
					uint32 const id = nd.child[k];
					if (index + 1 != Radix) {
						left_leaf = id;
						left_count = index + 1;
						++left.trim;
					}
				}
				if (!right.ids.empty()) {
					auto const &nd = branches[right.ids.front()];
					uint32 index = right.trim;
					uint32 const k = locate(nd, 1, index);
					right.trim = k;
					uint32 const id = nd.child[k];
					if (index || leaves[id].count != Radix) {
						right_leaf = id;
						right_start = index;
						right_count = leaves[id].count - index;
						++right.trim;
					}
				}
				auto isolated = [&](fringe side, bool is_left) {
					if (side.ids.empty() || side.elements == uint64(side.slots) * Radix) return true;
					std::size_t full = 0;
					for (std::size_t i = 0; i < side.ids.size(); ++i) {
						auto const &nd = branches[side.ids[is_left ? side.ids.size() - 1 - i : i]];
						uint32 const skip = i == 0 ? side.trim : 0;
						if (nd.size == uint64(nd.count) * Radix) {
							full += nd.count - skip;
						} else {
							for (uint32 j = skip; j < nd.count && full < spacing - 1; ++j) {
								uint32 const id = nd.child[is_left ? nd.count - 1 - j : j];
								if (leaves[id].count != Radix) return false;
								++full;
							}
						}
						if (full >= spacing - 1) return true;
					}
					return side.complete;
				};
				if (!isolated(left, true) || !isolated(right, false)) return false;

				uint32 middle[3];
				uint32 count = 0;
				if (!left_count && !right_count) {
					if (bridge) middle[count++] = bridge;
				} else {
					std::array<T, 3 * Radix> values;
					uint32 used = 0;
					auto append = [&](uint32 id, uint32 start, uint32 n) {
						std::copy_n(std::as_const(leaves[id]).value.data() + start, n, values.data() + used);
						used += n;
					};
					if (left_count) append(left_leaf, 0, left_count);
					if (bridge) append(bridge, 0, leaves[bridge].count);
					if (right_count) append(right_leaf, right_start, right_count);
					atl_assert(used <= values.size());
					for (std::size_t i = 0; i < values.size() && i < used; i += Radix)
						middle[count++] = new_leaf_move(values.data() + i, uint32(std::min<std::size_t>(Radix, used - i)));
				}
				// Only the clipped inner leaves and bridge change. Each retained
				// side has spacing - 1 full leaves before any existing partial,
				// or ends at the operand's outer edge. The sole new partial is
				// therefore isolated without exposing or repacking the full runs.
				redistribute<false>(left, right, {middle, count}, 1, out);
				return true;
			}

			/** @brief Merge both boundary paths bottom up, one bounded window per level. */
			void concat_nodes(fringe left, fringe right, uint32 bridge, std::size_t height, std::size_t limit, bool insertion, node_list &out) {
				// A cut on a subtree boundary only discards whole nodes. The
				// retained consecutive run already satisfies spacing at every
				// level, so no descendant needs to be copied or redistributed.
				if (!bridge) {
					if (left.ids.empty() && !right.trim && right.height == height) {
						out.assign(right.ids);
						return;
					}
					if (right.ids.empty() && !left.trim && left.height == height) {
						out.assign(left.ids);
						return;
					}
				}
				if (height == 0) {
					if constexpr (Radix <= 32) {
						if (insertion && insert_leaf_gap(left, right, bridge, out)) return;
					}
					redistribute<true>(left, right, {&bridge, bridge ? 1u : 0u}, 0, out);
					return;
				}

				// Bound the value workspace too, in bytes: wider radices and large
				// elements keep using the general emitter, which holds only one leaf
				// at a time, so the fast path never puts more than a few KiB on the stack.
				if constexpr (Radix <= 32 && 3 * Radix * sizeof(T) <= 4096) {
					if (height == 1 && merge_leaf_edges(left, right, bridge, out)) return;
				}

				node_list a, b, merged;
				fringe const l = descend(left, true, height, limit, a);
				fringe const r = descend(right, false, height, limit, b);
				concat_nodes(l, r, bridge, height - 1, limit, insertion, merged);

				// An aligned child returned unchanged need not disturb its parent.
				std::span<uint32 const> middle = merged.view();
				std::size_t first = 0, last = b.size();
				while (first < a.size() && !middle.empty() && a[first] == middle.front()) {
					++first;
					middle = middle.subspan(1);
				}
				while (last && !middle.empty() && b[last - 1] == middle.back()) {
					--last;
					middle = middle.first(middle.size() - 1);
				}
				left.trim += uint32(a.size() - first);
				right.trim += uint32(last);
				redistribute<false>(left, right, middle, height, out);
			}

			/** @brief Strip unary roots left by a cut. */
			void canonicalize(uint32 &root, std::size_t &height) {
				while (height > 0 && branches[root].count == 1) root = branches[root].child[0], --height;
			}

			/**
			 * @brief Join a prefix of a, an optional bridge leaf and a suffix
			 * of b. A slice repairs its cut with the opposite operand empty.
			 */
			trie splice(trie a, uint32 prefix, uint32 bridge, trie b, uint32 suffix) {
				uint64 const size = uint64(prefix) + leaves[bridge].count + suffix;
				atl_assert(size <= (std::numeric_limits<uint32>::max)());
				if (size == 0) return {};
				if (!prefix) a = {};
				if (!suffix) b = {};
				if (!bridge && !suffix && prefix == a.size) return a;
				if (!bridge && !prefix && suffix == b.size) return b;
				std::size_t height = (std::max)(a.height, b.height);
				partial_node const left_partial{0, prefix ? (a.height ? branches[a.root].count : leaves[a.root].count) : 0};
				partial_node const right_partial{0, suffix ? (b.height ? branches[b.root].count : leaves[b.root].count) : 0};
				fringe const left{{&a.root, prefix ? 1u : 0u}, a.height, a.size - prefix, left_partial.width, true, a.size, {std::addressof(left_partial), prefix && left_partial.width < Radix ? 1u : 0u}};
				fringe const right{{&b.root, suffix ? 1u : 0u}, b.height, b.size - suffix, right_partial.width, true, b.size, {std::addressof(right_partial), suffix && right_partial.width < Radix ? 1u : 0u}};
				// Appending one full leaf cannot reduce any level's node
				// count. Only the final spacing nodes can conflict with a
				// new partial, and the leaf itself stays shared.
				bool const spill = !suffix && prefix == a.size && leaves[bridge].count == Radix;
				node_list roots;
				bool const insertion = a.root == b.root && a.height == b.height && a.size == b.size
									&& uint64(prefix) + suffix == a.size && leaves[bridge].count == 1;
				concat_nodes(left, right, bridge, height, spill ? spacing : window, insertion, roots);
				while (roots.size() > 1) {
					node_list next;
					++height;
					for (std::size_t i = 0; i < roots.size(); i += Radix)
						next.push_back(new_branch(roots.data() + i, uint32(std::min<std::size_t>(Radix, roots.size() - i)), height));
					roots.assign(next.view());
				}
				uint32 root = roots[0];
				canonicalize(root, height);
				return {root, height, uint32(size)};
			}

			/** @brief Copy the strict right path up to the last retained leaf. */
			uint32 take_strict(uint32 id, std::size_t height, uint32 n) {
				if (n == branches[id].size) return id;
				branch nd = branches[id];
				uint32 const k = uint32((uint64(n - 1) >> atl::detail::vector_shift<Radix>(height)) & radix::mask);
				if (nd.size_table[k] != n) {
					uint32 const rem = k ? n - nd.size_table[k - 1] : n;
					nd.child[k] = take_strict(nd.child[k], height - 1, rem);
				}
				// All retained children before k are still full. Reuse their
				// cumulative sizes; only the final child and total changed.
				// A strict prefix has one partial per level, at its outer edge.
				nd.count = k + 1;
				nd.size_table[k] = n;
				nd.size = n;
				return branches.make(std::move(nd));
			}

			/** @brief Bottom-up O(n) build of a tailless trie from a range; elements
			 *         are moved out of an rvalue range. */
			template<std::ranges::sized_range Range>
			trie trie_build(Range &&values) {
				atl_assert(std::ranges::size(values) <= (std::numeric_limits<uint32>::max)());
				std::vector<T> buf;
				buf.reserve(static_cast<std::size_t>(std::ranges::size(values)));
				atl::detail::for_each_range(values, [&](auto &&v) { buf.push_back(static_cast<T>(atl::detail::forward_element<Range>(std::forward<decltype(v)>(v)))); });
				if (buf.empty()) return {};
				std::vector<uint32> level = chunk_leaves(buf);
				std::size_t height = 0;
				while (level.size() > 1) level = chunk_branches(level, ++height);
				return {level[0], height, uint32(buf.size())};
			}

			/** @brief The trie part of @p v, without its tail. */
			trie trie_of(handle v) const { return {v.root, v.height, v.size - leaves[v.tail].count}; }

			/**
			 * @brief Normalise a tailless trie into a (trie, tail) vector by pulling
			 *        its rightmost leaf into the tail.
			 */
			handle extract_tail(trie t, bool is_strict = true) {
				if (t.size == 0) return make_handle(0, 0, 0, 0, is_strict);
				uint32 id = t.root;
				for (std::size_t h = t.height; h > 0; --h) id = branches[id].child[branches[id].count - 1];
				uint32 c = leaves[id].count;
				if (t.size == c) return make_handle(0, id, t.size, 0, is_strict);
				trie tt;
				if (is_strict) {
					tt = {take_strict(t.root, t.height, t.size - c), t.height, t.size - c};
					canonicalize(tt.root, tt.height);
				} else {
					tt = splice(t, t.size - c, 0, {}, 0);
				}
				return make_handle(tt.root, id, t.size, tt.height, is_strict);
			}

			/**
			 * @brief Id of the leaf holding element @p i, with its offset written
			 *        to @p offset (also used by the iterator's leaf reload).
			 * @complexity O(log_Radix n)
			 */
			uint32 leaf_id_at(handle v, uint32 i, uint32 &offset) const {
				uint32 const tc = v.size - leaves[v.tail].count;
				if (i >= tc) {
					offset = i - tc;
					return v.tail;
				}
				uint32 id = v.root;
				for (std::size_t height = v.height; height > 0; --height) {
					branch const &nd = branches[id];
					uint32 const k = locate(nd, height, i);
					id = nd.child[k];
				}
				offset = i;
				return id;
			}

			/** @brief The leaf holding element @p i, and its offset within the leaf. */
			leaf const &leaf_at(handle v, uint32 i, uint32 &offset) const {
				return leaves[leaf_id_at(v, i, offset)];
			}

			/** @brief Room for a linear run of pushes, including relaxed spills. */
			void reserve(handle v, std::size_t pushes) {
				atl_assert(pushes <= (std::numeric_limits<uint32>::max)() - v.size);
				leaves.reserve_extra(pushes);
				uint64 const tail = leaves[v.tail].count;
				if (pushes <= Radix - tail) return;
				uint64 const spills = (tail + uint64(pushes) - 1) / Radix;
				uint64 const total = uint64(v.size) + pushes;
				uint64 const dense = radix::height_for(total);
				// Exactly spills full tails enter the trie. Strict spills copy at most
				// dense + 2 branches each, including a new root and spine.
				uint64 needed = spills * (dense + 2);
				if (!v.is_strict) {
					// Appending a full leaf preserves its alignment and every
					// existing leaf, so each push allocates just its new tail.
					// At each branch level a spill repacks at most spacing old
					// nodes plus one new node: adding one leaf increases the
					// child count by at most one at each level. Counts cannot
					// decrease, so the output also bounds allocations.
					//
					// For k nodes, spacing gives at least k*Radix -
					// ceil(k/spacing)*(Radix-1) occupied slots. Using
					// ceil(k/spacing) <= (k+spacing-1)/spacing and inverting
					// bounds the nodes at each successive level from total
					// elements. This bounds every intermediate push as well.
					auto parent_bound = [](uint64 slots) {
						return (uint64(spacing) * slots + uint64(spacing - 1) * (Radix - 1))
							 / (uint64(spacing) * Radix - (Radix - 1));
					};
					uint64 nodes = parent_bound(total); // Leaves, excluding the tail only loosens the bound.
					// Each level multiplies occupancy by at least sqrt(Radix)
					// from two nodes, so 2*(dense+1) bounds branch height.
					uint64 const levels = 2 * (dense + 1);
					needed = 0;
					for (uint64 level = 0; level < levels; ++level) {
						nodes = parent_bound(nodes);
						needed += spills * (std::min)(uint64(spacing + 1), nodes + 1);
					}
					// One spare node per level covers root construction before
					// canonicalization. Summing the per-spill bounds and reserving
					// pushes leaves prevents either arena relocating during the run.
				}
				atl_assert(needed <= (std::numeric_limits<std::size_t>::max)());
				branches.reserve_extra(std::size_t(needed));
			}

			/**
			 * @brief Element at index @p i (tail fast-path, else trie).
			 * @complexity O(log_Radix n)
			 */
			T const &at(handle v, uint32 i) const {
				uint32 tc = v.size - leaves[v.tail].count;
				if (i >= tc) return leaves[v.tail].value[i - tc];
				return trie_get(v.root, v.height, i);
			}

			/**
			 * @brief Point update returning a new version.
			 * @complexity O(log_Radix n), with arena growth amortised over allocations.
			 */
			handle set(handle v, uint32 i, T &&x) {
				uint32 tc = v.size - leaves[v.tail].count;
				if (i >= tc) {
					leaf nd = leaves[v.tail];
					nd.value[i - tc] = std::move(x);
					return make_handle(v.root, leaves.make(std::move(nd)), v.size, v.height, v.is_strict);
				}
				return make_handle(trie_set(v.root, v.height, i, std::move(x)), v.tail, v.size, v.height, v.is_strict);
			}

			/** @brief Build a single-child spine down to @p leafid (push_leaf helper). */
			uint32 build_spine(std::size_t level, uint32 leafid) {
				if (level == 0) return leafid;
				uint32 c = build_spine(level - 1, leafid);
				return new_branch(&c, 1, level);
			}

			/** @brief Path-copy @p leafid into position @p leaf_no (push_leaf helper). */
			uint32 append_leaf(uint32 node, std::size_t level, uint32 leaf_no, uint32 leafid) {
				uint32 d = uint32((uint64(leaf_no) >> atl::detail::vector_shift<Radix>(level - 1)) & radix::mask);
				uint32 cnt = branches[node].count;
				uint32 kids[Radix];
				for (uint32 j = 0; j < cnt; ++j) kids[j] = branches[node].child[j];
				if (level == 1) {
					kids[d] = leafid;
					if (d == cnt) ++cnt;
				} else if (d < cnt) {
					kids[d] = append_leaf(kids[d], level - 1, leaf_no, leafid);
				} else {
					kids[d] = build_spine(level - 1, leafid);
					++cnt;
				}
				return new_branch(kids, cnt, level);
			}

			/**
			 * @brief Fast strict append of a full tail leaf into a canonical radix
			 *        trie (no relaxed nodes, no heap-vector churn) -- the common
			 *        push_back spill.
			 */
			std::pair<uint32, uint32> push_leaf(uint32 root, std::size_t height, uint32 tc, uint32 leafid) {
				atl_assert(height < (std::numeric_limits<uint32>::max)());
				if (tc == 0) return {leafid, 0};
				uint32 leaf_no = tc / uint32(Radix);
				if (uint64(leaf_no) == (uint64(1) << atl::detail::vector_shift<Radix>(height))) {
					uint32 kids[2] = {root, build_spine(height, leafid)};
					return {new_branch(kids, 2, height + 1), uint32(height + 1)};
				}
				return {append_leaf(root, height, leaf_no, leafid), uint32(height)};
			}

			/**
			 * @brief Append using the strict path or a relaxed boundary merge.
			 * @complexity O(log n) for fixed Radix, with arena growth amortised over allocations.
			 */
			handle push_back(handle v, T &&x) {
				if (v.size == 0) return make_handle(0, new_singleton_leaf(std::move(x)), 1, 0);
				atl_assert(v.size < (std::numeric_limits<uint32>::max)());
				uint32 tc = leaves[v.tail].count;
				if (tc < Radix) {
					leaf nd = leaves[v.tail];
					nd.value[tc] = std::move(x);
					nd.count = tc + 1;
					return make_handle(v.root, leaves.make(std::move(nd)), v.size + 1, v.height, v.is_strict);
				}
				if (v.is_strict) {
					auto [nr, nh] = push_leaf(v.root, v.height, v.size - uint32(Radix), v.tail);
					return make_handle(nr, new_singleton_leaf(std::move(x)), v.size + 1, nh, true);
				}
				trie t = splice(trie_of(v), v.size - tc, v.tail, {}, 0);
				return make_handle(t.root, new_singleton_leaf(std::move(x)), v.size + 1, t.height, false);
			}

			/**
			 * @brief Remove the last element (tail shrink, or pull the last trie
			 *        leaf back into the tail).
			 */
			handle pop_back(handle v) {
				uint32 tc = leaves[v.tail].count;
				if (tc > 1) {
					leaf nd = leaves[v.tail];
					nd.count = tc - 1;
					return make_handle(v.root, leaves.make(std::move(nd)), v.size - 1, v.height, v.is_strict);
				}
				if (v.size == 1) return make_handle(0, 0, 0, 0, v.is_strict);
				return extract_tail(trie_of(v), v.is_strict);
			}

			/** @brief O(n) build from a range. */
			template<std::ranges::sized_range Range>
			handle build(Range &&values) {
				return extract_tail(trie_build(std::forward<Range>(values)));
			}

			/** @brief The subrange [from, to), O(log n) with arena growth amortised over allocations. */
			handle slice(handle v, uint32 from, uint32 to) {
				if (from >= to) return {};
				if (!from && to == v.size) return v;
				uint32 offset;
				uint32 tail = leaf_id_at(v, to - 1, offset);
				uint32 const end = to - offset - 1;
				if (from >= end) {
					if (from != end || offset + 1 != leaves[tail].count)
						tail = new_leaf(leaves[tail].value.data() + (from - end), to - from);
					return make_handle(0, tail, to - from, 0);
				}
				if (offset + 1 != leaves[tail].count) tail = new_leaf(leaves[tail].value.data(), offset + 1);

				// Select the tail before repairing the trie, so removing it does
				// not require another boundary merge. The tail is outside spacing.
				trie t = trie_of(v);
				if (end < t.size) {
					if (v.is_strict) {
						// A strict prefix ending at a leaf boundary keeps full leaves
						// and only one partial branch per level, on its right edge.
						t = {take_strict(t.root, t.height, end), t.height, end};
						canonicalize(t.root, t.height);
					} else {
						t = splice(t, end, 0, {}, 0);
					}
				}
				t = splice({}, 0, 0, t, end - from);
				return make_handle(t.root, tail, to - from, t.height, v.is_strict && from == 0);
			}

			/** @brief Merge the two sides of the cut with a singleton between them. */
			handle insert(handle v, uint32 i, T &&x) {
				if (i == v.size) return push_back(v, std::move(x));
				atl_assert(v.size < (std::numeric_limits<uint32>::max)());
				trie t = trie_of(v);
				uint32 tail = v.tail;
				if (i <= t.size) {
					t = splice(t, i, new_singleton_leaf(std::move(x)), t, t.size - i);
				} else {
					leaf nd = leaves[tail];
					if (nd.count == Radix) {
						tail = new_singleton_leaf(std::move(nd.value[--nd.count]));
					}
					for (uint32 j = nd.count; j > i - t.size; --j) nd.value[j] = std::move(nd.value[j - 1]);
					nd.value[i - t.size] = std::move(x);
					++nd.count;
					uint32 const edited = leaves.make(std::move(nd));
					if (tail == v.tail)
						tail = edited;
					else
						t = splice(t, t.size, edited, {}, 0);
				}
				return make_handle(t.root, tail, v.size + 1, t.height, false);
			}

			/** @brief Join the two tries with the left tail between them. */
			handle concat(handle a, handle b) {
				if (a.size == 0) return b;
				if (b.size == 0) return a;
				atl_assert(uint64(a.size) + b.size <= (std::numeric_limits<uint32>::max)());
				trie const l = trie_of(a);
				trie const r = trie_of(b);
				trie const t = splice(l, l.size, a.tail, r, r.size);
				return make_handle(t.root, b.tail, a.size + b.size, t.height, false);
			}

			/**
			 * @brief Deep-copy the subtree @p id of @p src at level @p height into
			 *        this pool, returning its new id (the recursive core of
			 *        `copy_from`), O(subtree size).
			 */
			uint32 copy_node_from(rrb_tree_pool const &src, uint32 id, std::size_t height) {
				if (height == 0) return new_leaf(src.leaves[id].value.data(), src.leaves[id].count);
				uint32 kids[Radix];
				uint32 n = src.branches[id].count;
				for (uint32 j = 0; j < n; ++j) kids[j] = copy_node_from(src, src.branches[id].child[j], height - 1);
				return new_branch(kids, n, height);
			}

			/**
			 * @brief Deep-copy another pool's vector into this one (for concat
			 *        across arenas), O(size).
			 */
			handle copy_from(rrb_tree_pool const &src, handle b) {
				uint32 tc = b.size - src.leaves[b.tail].count;
				uint32 root = tc == 0 ? 0 : copy_node_from(src, b.root, b.height);
				uint32 tail = new_leaf(src.leaves[b.tail].value.data(), src.leaves[b.tail].count);
				return make_handle(root, tail, b.size, b.height, b.is_strict);
			}
		};

		/**
		 * @brief Semi-persistent growable trie + tail via DSST node-copying.
		 *
		 * Appends into fresh tail slots (past a high-water mark) mutate in place.
		 * A slot revisited after pop_back and every set are
		 * version-stamped in a mod box so past versions keep their value. Partial
		 * persistence (extend only the newest version).
		 */
		template<std::semiregular T, std::size_t Radix>
			requires valid_radix<Radix>
		struct semi_rrb_tree_pool {
			using radix = radix_index<Radix>;
			using handle = semi_version_handle;

			/** @brief A full-width leaf plus one mod box overriding slot @c box_field from @c box_version on. */
			struct leaf {
				std::array<T, Radix> value; ///< Element slots.
				int32 box_version;			///< First timestamp using the override, or -1.
				uint16 box_field;			///< Overridden slot.
				T box_value;				///< Replacement element.
			};

			/** @brief An internal node plus one mod box overriding child @c box_field from @c box_version on. */
			struct branch {
				std::array<uint32, Radix> child; ///< Child ids in sequence order.
				int32 box_version;				 ///< First timestamp using the override, or -1.
				uint16 box_field;				 ///< Overridden slot.
				uint32 box_value;				 ///< Replacement child id.
			};

			/** @brief A fresh node: value-initialized, with its mod box marked empty. */
			template<typename Node>
				requires std::same_as<Node, leaf> || std::same_as<Node, branch>
			static Node make_blank() {
				Node nd = Node();
				nd.box_version = -1;
				return nd;
			}

			persistent_arena<leaf> leaves{make_blank<leaf>()};		 ///< Leaf arena with null id zero.
			persistent_arena<branch> branches{make_blank<branch>()}; ///< Branch arena with null id zero.
			int32 latest_version = 0;								 ///< Most recent DSST timestamp.
			uint32 high_water = 0;									 ///< Number of element slots ever written.

			uint32 new_leaf() { return leaves.make(make_blank<leaf>()); }

			uint32 new_branch() { return branches.make(make_blank<branch>()); }

			/**
			 * @brief Box-aware read: the mod box overrides the stored field only for
			 *        versions >= its timestamp.
			 */
			T const &leaf_read(uint32 id, uint32 d, int32 version) const {
				leaf const &l = leaves[id];
				return (l.box_version >= 0 && l.box_field == d && version >= l.box_version) ? l.box_value : l.value[d];
			}

			/**
			 * @brief Box-aware read: the mod box overrides the stored field only for
			 *        versions >= its timestamp.
			 */
			uint32 branch_read(uint32 id, uint32 d, int32 version) const {
				branch const &b = branches[id];
				return (b.box_version >= 0 && b.box_field == d && version >= b.box_version) ? b.box_value : b.child[d];
			}

			/**
			 * @brief Element at index @p i as of this version (tail fast-path, else
			 *        trie).
			 * @complexity O(log_Radix n)
			 */
			T const &at(handle v, uint32 i) const {
				uint32 t = atl::detail::trie_count<Radix>(v.size);
				if (i >= t) return leaf_read(v.tail, uint32(i - t), v.version);
				uint32 node = v.root;
				for (std::size_t level = radix::height_for(atl::detail::trie_count<Radix>(v.size)); level >= 1; --level)
					node = branch_read(node, uint32(radix::digit(i, level)), v.version);
				return leaf_read(node, i & radix::mask, v.version);
			}

			/**
			 * @brief Store a child: fresh => write in place; else fill the one mod
			 *        box, copying on a second differing write.
			 */
			uint32 branch_set(uint32 id, uint32 d, uint32 val, int32 t, bool is_fresh) {
				if (is_fresh) {
					branches[id].child[d] = val;
					return id;
				}
				if (branches[id].box_version < 0) {
					branches[id].box_version = t;
					branches[id].box_field = uint16(d);
					branches[id].box_value = val;
					return id;
				}
				if (branches[id].box_field == d && branches[id].box_version == t) {
					branches[id].box_value = val;
					return id;
				}
				uint32 n = new_branch();
				branches[n].child = branches[id].child;
				branches[n].child[branches[id].box_field] = branches[id].box_value;
				branches[n].child[d] = val;
				return n;
			}

			/**
			 * @brief Store an element: fresh => write in place; else fill the one mod
			 *        box, copying on a second differing write.
			 */
			uint32 leaf_set(uint32 id, uint32 d, T &&val, int32 t, bool is_fresh) {
				if (is_fresh) {
					leaves[id].value[d] = std::move(val);
					return id;
				}
				if (leaves[id].box_version < 0) {
					leaves[id].box_version = t;
					leaves[id].box_field = uint16(d);
					leaves[id].box_value = std::move(val);
					return id;
				}
				if (leaves[id].box_field == d && leaves[id].box_version == t) {
					leaves[id].box_value = std::move(val);
					return id;
				}
				uint32 n = new_leaf();
				leaves[n].value = leaves[id].value;
				leaves[n].value[leaves[id].box_field] = leaves[id].box_value;
				leaves[n].value[d] = std::move(val);
				return n;
			}

			/** @brief A fresh single-child path of @p level branches down to @p leafid. */
			uint32 build_path(std::size_t level, uint32 leafid) {
				if (level == 0) return leafid;
				uint32 n = new_branch();
				branches[n].child[0] = build_path(level - 1, leafid);
				return n;
			}

			/**
			 * @brief Hangs @p leafid at leaf position @p leaf_no under @p node, stamping
			 *        each touched branch with version @p t; returns the node's
			 *        (possibly copied) id.
			 */
			uint32 insert_leaf(uint32 node, std::size_t level, uint32 leaf_no, uint32 leafid, int32 t) {
				uint32 d = uint32((uint64(leaf_no) >> atl::detail::vector_shift<Radix>(level - 1)) & radix::mask);
				if (level == 1) return branch_set(node, d, leafid, t, false);
				uint32 child = branch_read(node, d, t);
				uint32 nc = child ? insert_leaf(child, level - 1, leaf_no, leafid, t) : build_path(level - 1, leafid);
				// An unchanged link must not consume a version modification slot.
				if (nc == child) return node;
				return branch_set(node, d, nc, t, false);
			}

			/**
			 * @brief Spills the full tail @p leafid into the trie of @p t elements,
			 *        growing a new root when the trie is full; returns {root, height}.
			 */
			std::pair<uint32, uint32> push_leaf(uint32 root, std::size_t height, uint32 t, uint32 leafid, int32 ver) {
				atl_assert(height < (std::numeric_limits<uint32>::max)());
				if (t == 0) return {leafid, 0};
				uint32 leaf_no = t / uint32(Radix);
				if (uint64(leaf_no) == (uint64(1) << atl::detail::vector_shift<Radix>(height))) {
					uint32 n = new_branch();
					branches[n].child[0] = root;
					branches[n].child[1] = build_path(height, leafid);
					return {n, uint32(height + 1)};
				}
				return {insert_leaf(root, height, leaf_no, leafid, ver), uint32(height)};
			}

			/**
			 * @brief Append; fresh territory mutates in place, else version-stamps.
			 * @complexity O(log n) for fixed Radix, with arena growth amortised over allocations.
			 */
			handle push_back(handle v, T &&x) {
				atl_assert(v.size < (std::numeric_limits<uint32>::max)());
				atl_assert(v.version < (std::numeric_limits<int32>::max)());
				uint32 ts = v.size & uint32(Radix - 1);
				if (ts == 0 || v.size < high_water) return push_back_slow(v, std::move(x));
				// Write first: a throwing assignment leaves the pool's newest version unchanged.
				leaves[v.tail].value[ts] = std::move(x);
				int32 t = v.version + 1;
				latest_version = t;
				high_water = v.size + 1;
				return {v.root, v.tail, v.size + 1, t};
			}

			/** @brief Allocate a tail or version-stamp a previously written slot. */
			ATL_COLD_NOINLINE handle push_back_slow(handle v, T &&x) {
				atl_assert(v.size < (std::numeric_limits<uint32>::max)());
				atl_assert(latest_version < (std::numeric_limits<int32>::max)());
				uint32 tc = atl::detail::trie_count<Radix>(v.size), ts = v.size - tc;
				// Reserve the whole update before publishing timestamps or filling boxes.
				// With non-throwing elements, nothing after this point can allocate.
				if (v.size == 0 || ts == Radix || leaves[v.tail].box_version >= 0) leaves.reserve_extra(1);
				if (ts == Radix) branches.reserve_extra(radix::height_for(tc) + 1);
				int32 t = ++latest_version;
				bool is_fresh = v.size >= high_water;
				if (v.size >= high_water) high_water = v.size + 1;
				if (v.size == 0) {
					uint32 id = new_leaf();
					leaves[id].value[0] = std::move(x);
					return {0, id, 1, t};
				}
				if (ts < Radix) return {v.root, leaf_set(v.tail, ts, std::move(x), t, is_fresh), v.size + 1, t};
				uint32 nr = push_leaf(v.root, radix::height_for(atl::detail::trie_count<Radix>(v.size)), tc, v.tail, t).first;
				uint32 id = new_leaf();
				leaves[id].value[0] = std::move(x);
				return {nr, id, v.size + 1, t};
			}

			/** @brief The id of leaf number @p leaf_no as of @p version. */
			uint32 leaf_at(uint32 node, std::size_t height, uint32 leaf_no, int32 version) const {
				for (std::size_t level = height; level >= 1; --level)
					node = branch_read(node, uint32((uint64(leaf_no) >> atl::detail::vector_shift<Radix>(level - 1)) & radix::mask),
									   version);
				return node;
			}

			/**
			 * @brief Unhooks leaf number @p last (as of @p version), stamping each
			 *        touched branch with @p t; returns the node's (possibly copied) id.
			 */
			uint32 remove_leaf(uint32 node, std::size_t level, uint32 last, int32 t, int32 version) {
				uint32 d = uint32((uint64(last) >> atl::detail::vector_shift<Radix>(level - 1)) & radix::mask);
				if (level == 1) return branch_set(node, d, 0, t, false);
				uint32 nc = remove_leaf(branch_read(node, d, version), level - 1, last, t, version);
				return branch_set(node, d, nc, t, false);
			}

			/**
			 * @brief Remove the last element (tail shrink, or pull the last trie
			 *        leaf back into the tail).
			 */
			handle pop_back(handle v) {
				atl_assert(latest_version < (std::numeric_limits<int32>::max)());
				int32 t = latest_version + 1;
				uint32 tc = atl::detail::trie_count<Radix>(v.size), ts = v.size - tc;
				if (ts > 1) {
					latest_version = t;
					return {v.root, v.tail, v.size - 1, t};
				}
				if (tc == 0) {
					latest_version = t;
					return {0, 0, 0, t};
				}
				uint32 num_leaves = tc / uint32(Radix);
				std::size_t height = radix::height_for(tc);
				uint32 newtail = leaf_at(v.root, height, num_leaves - 1, v.version);
				if (num_leaves == 1) {
					latest_version = t;
					return {0, newtail, v.size - 1, t};
				}
				branches.reserve_extra(height);
				uint32 nr = remove_leaf(v.root, height, num_leaves - 1, t, v.version);
				std::size_t nh = height, target = 0;
				for (uint32 cap = 1; cap < num_leaves - 1; cap *= uint32(Radix)) ++target;
				while (nh > target) nr = branch_read(nr, 0, t), --nh;
				latest_version = t;
				return {nr, newtail, v.size - 1, t};
			}

			/**
			 * @brief Writes @p x at element @p i of the trie under @p node (read as of
			 *        @p version, stamped @p t); returns the node's (possibly copied) id.
			 */
			uint32 update_trie(uint32 node, std::size_t level, uint32 i, T &&x, int32 t, int32 version) {
				if (level == 0) return leaf_set(node, i & radix::mask, std::move(x), t, false);
				uint32 d = uint32(radix::digit(i, level));
				uint32 nc = update_trie(branch_read(node, d, version), level - 1, i, std::move(x), t, version);
				return branch_set(node, d, nc, t, false);
			}

			/** @brief Count copies only when capacity is low; reserve before any box is filled. */
			ATL_COLD_NOINLINE void reserve_set(handle v, uint32 i, std::size_t height) {
				std::size_t branch_copies = 0;
				uint32 node = v.root;
				for (std::size_t level = height; level > 0; --level) {
					branch_copies += std::size_t(branches[node].box_version >= 0);
					node = branch_read(node, uint32(radix::digit(i, level)), v.version);
				}
				leaves.reserve_extra(std::size_t(leaves[node].box_version >= 0));
				branches.reserve_extra(branch_copies);
			}

			/**
			 * @brief Point update returning a new version.
			 * @complexity O(log_Radix n), with arena growth amortised over allocations.
			 */
			handle set(handle v, uint32 i, T &&x) {
				atl_assert(latest_version < (std::numeric_limits<int32>::max)());
				uint32 tc = atl::detail::trie_count<Radix>(v.size);
				int32 t = latest_version + 1;
				if (i >= tc) {
					// A tail write cannot allocate after filling a box, so publish last.
					uint32 tail = leaf_set(v.tail, uint32(i - tc), std::move(x), t, false);
					latest_version = t;
					return {v.root, tail, v.size, t};
				}
				std::size_t height = radix::height_for(tc);
				if (leaves.size() == leaves.capacity() || branches.capacity() - branches.size() < height) [[unlikely]]
					reserve_set(v, i, height);
				uint32 root = update_trie(v.root, height, i, std::move(x), t, v.version);
				latest_version = t;
				return {root, v.tail, v.size, t};
			}

			/** @brief O(n) build from a range. */
			template<std::ranges::sized_range Range>
			handle build(Range &&values) {
				atl_assert(std::ranges::size(values) <= (std::numeric_limits<uint32>::max)());
				uint32 n = uint32(std::ranges::size(values));
				high_water = n;
				if (n == 0) return {};
				uint32 ts = ((n - 1) % uint32(Radix)) + 1, trie_n = n - ts;
				auto it = std::ranges::begin(values);
				std::vector<uint32> below;
				for (uint32 done = 0; done < trie_n;) {
					uint32 id = new_leaf();
					for (std::size_t j = 0; j < Radix; static_cast<void>(++j), static_cast<void>(++it), ++done)
						leaves[id].value[j] = static_cast<T>(atl::detail::forward_element<Range>(*it));
					below.push_back(id);
				}
				uint32 tail = new_leaf();
				for (uint32 j = 0; j < ts; ++j) {
					leaves[tail].value[j] = static_cast<T>(atl::detail::forward_element<Range>(*it));
					if constexpr (std::ranges::forward_range<Range>)
						++it;
					else if (j + 1 < ts)
						++it;
				}
				while (below.size() > 1) {
					std::vector<uint32> parents;
					for (std::size_t i = 0; i < below.size(); i += Radix) {
						uint32 id = new_branch();
						for (std::size_t j = 0; j < Radix && i + j < below.size(); ++j) branches[id].child[j] = below[i + j];
						parents.push_back(id);
					}
					below = std::move(parents);
				}
				return {below.empty() ? 0 : below[0], tail, n, 0};
			}
		};
	}

	/**
	 * @brief Fully persistent growable vector (hybrid RRB trie + tail).
	 *
	 * The Clojure/immer vector representation extended to a relaxed radix balanced
	 * (RRB) tree: elements live in Radix-way leaves with the last partial block
	 * kept as a directly-accessible "tail", so `push_back`/`pop_back` usually touch
	 * only the tail. Nodes stay strict (radix-addressed, fast index) until
	 * `concat`/`slice`/`insert` touches them, when they become relaxed (size-table)
	 * — so an un-spliced vector keeps full radix speed. Fully persistent — every
	 * version stays queryable and updatable, branch a new one off any version.
	 * Versions share one arena (uint32-id nodes); a value is a cheap `shared_ptr` +
	 * a compact handle, and the arena is freed once the last version dies.
	 *
	 * @tparam T     The element type.
	 * @tparam Radix Branching factor, a power of two from 2 to 65536 (default 16).
	 *
	 * @note Not constexpr (versions own a std::shared_ptr pool); this applies to all members. `operator[]`/`back` return a reference
	 *       into the arena, invalidated by a later mutation on any shared version.
	 * @note Constructing from a range builds in O(n) without per-element copies.
	 *
	 * @complexity For fixed Radix, push_back/pop_back, operator[]/set and
	 *             concat/slice/insert take O(log n), with arena growth amortised over
	 *             allocations. An allocation can relocate the entire shared arena. Cross-arena
	 *             concat additionally imports the other vector in O(its size).
	 *             Monotone strict growth costs O(Radix + log_Radix n) amortised.
	 *
	 */
	template<std::semiregular T, std::size_t Radix = 16>
		requires atl::detail::not_bool_storage<T> && detail::valid_radix<Radix>
	class persistent_vector {
		friend struct atl::detail::persistent_vector_test_access;
		using pool = detail::rrb_tree_pool<T, Radix>;
		std::shared_ptr<pool> pool_;
		detail::version_handle handle_;

		persistent_vector(std::shared_ptr<pool> shared, detail::version_handle handle)
			: pool_(std::move(shared)), handle_(handle) {}

		/** @brief `concat` with the pool passed by value, so the lvalue and rvalue overloads share one body. */
		static persistent_vector concat_in(std::shared_ptr<pool> shared, detail::version_handle handle, persistent_vector const &other) {
			if (!shared || handle.size == 0) return other;
			if (other.empty()) return {std::move(shared), handle};
			if (shared == other.pool_) {
				auto next = shared->concat(handle, other.handle_);
				return {std::move(shared), next};
			}
			detail::version_handle imported = shared->copy_from(*other.pool_, other.handle_);
			auto next = shared->concat(handle, imported);
			return {std::move(shared), next};
		}

		/** @brief `push_back` with the pool passed by value, so the lvalue and rvalue overloads share one body. */
		static persistent_vector push_back_in(std::shared_ptr<pool> shared, detail::version_handle handle, T value) {
			if (!shared) [[unlikely]] {
				atl::detail::ensure_persistent_pool(shared);
				handle = {};
			}
			auto next = shared->push_back(handle, std::move(value));
			return {std::move(shared), next};
		}

		/** @brief `pop_back` with the pool passed by value, so the lvalue and rvalue overloads share one body. */
		static persistent_vector pop_back_in(std::shared_ptr<pool> shared, detail::version_handle handle) {
			atl_assert(shared && handle.size > 0);
			auto next = shared->pop_back(handle);
			return {std::move(shared), next};
		}

		/** @brief `set` with the pool passed by value, so the lvalue and rvalue overloads share one body. */
		static persistent_vector set_in(std::shared_ptr<pool> shared, detail::version_handle handle, std::size_t i, T value) {
			atl_assert(shared && i < handle.size);
			auto next = shared->set(handle, uint32(i), std::move(value));
			return {std::move(shared), next};
		}

		/** @brief `slice` with the pool passed by value, so the lvalue and rvalue overloads share one body. */
		static persistent_vector slice_in(std::shared_ptr<pool> shared, detail::version_handle handle, std::size_t from, std::size_t to) {
			atl_assert(from <= to && to <= (shared ? handle.size : 0));
			if (from == to) return {std::move(shared), {}};
			auto next = shared->slice(handle, uint32(from), uint32(to));
			return {std::move(shared), next};
		}

		/** @brief `insert` with the pool passed by value, so the lvalue and rvalue overloads share one body. */
		static persistent_vector insert_in(std::shared_ptr<pool> shared, detail::version_handle handle, std::size_t i, T value) {
			atl_assert(i <= (shared ? handle.size : 0));
			if (!shared) {
				atl::detail::ensure_persistent_pool(shared);
				handle = {};
			}
			auto next = shared->insert(handle, uint32(i), std::move(value));
			return {std::move(shared), next};
		}

	public:
		/** @brief Copy this version's state. */
		persistent_vector(persistent_vector const &) = default;
		/** @brief Copy this version's state. */
		persistent_vector &operator=(persistent_vector const &) = default;

		/** @brief Transfer this version, leaving an empty reusable source. @note Not constexpr (runtime pool ownership). */
		persistent_vector(persistent_vector &&) noexcept = default;

		/** @brief Transfer this version; self-move also becomes empty. */
		persistent_vector &operator=(persistent_vector &&other) noexcept {
			// Resetting the swapped-out pool also empties an aliased source.
			pool_.swap(other.pool_);
			handle_ = other.handle_;
			other.pool_.reset();
			return *this;
		}

		/** @brief An empty vector. */
		persistent_vector() : pool_(std::make_shared<pool>()) {}

		/**
		 * @brief Build from `values` in O(n), copying lvalues/views and moving owning rvalues or yielded prvalues.
		 */
		template<std::ranges::sized_range Range>
			requires(!std::same_as<std::remove_cvref_t<Range>, persistent_vector>) && std::convertible_to<detail::forwarded_element_t<Range>, T>
		explicit persistent_vector(Range &&values) : pool_(std::make_shared<pool>()) {
			handle_ = pool_->build(std::forward<Range>(values));
		}

		/**
		 * @brief A vector of `n` copies of `value`.
		 * @complexity O(n)
		 */
		explicit persistent_vector(std::size_t n, T value = T{}) : persistent_vector(std::vector<T>(detail::checked_persistent_vector_size(n), std::move(value))) {}

		/** @brief Number of elements in this version. @complexity O(1) */
		std::size_t size() const noexcept { return pool_ ? handle_.size : 0; }

		/** @brief Whether this version contains no elements. @complexity O(1) */
		bool empty() const noexcept { return size() == 0; }

		/**
		 * @brief The element at `i`.
		 * @complexity O(log_Radix n)
		 */
		[[nodiscard]] T const &operator[](std::size_t i) const {
			atl_assert(i < size());
			return pool_->at(handle_, uint32(i));
		}

		/** @brief The first element. @pre Non-empty. */
		[[nodiscard]] T const &front() const { return (*this)[0]; }

		/** @brief The last element. @pre Non-empty. */
		[[nodiscard]] T const &back() const { return (*this)[handle_.size - 1]; }

		/**
		 * @brief Leaf-caching forward iterator: one descent per leaf (relaxed
		 *        leaves may be partial). A full scan takes
		 *        O(n + ceil(n/Radix) log_Radix n).
		 * @note Points into the arena like `operator[]`, so it is invalidated by
		 *       a later mutation on any version sharing the arena.
		 */
		class iterator {
			pool const *pool_ = nullptr;
			detail::version_handle handle_;
			uint32 index_ = 0;
			uint32 left_in_leaf_ = 0;
			T const *current_ = nullptr;

			friend class persistent_vector;

			iterator(pool const *p, detail::version_handle handle, uint32 index)
				: pool_(p), handle_(handle), index_(index) {
				load();
			}

			void load() {
				if (index_ >= handle_.size) return;
				uint32 offset;
				auto const &lf = pool_->leaf_at(handle_, index_, offset);
				current_ = lf.value.data() + offset;
				left_in_leaf_ = lf.count - offset;
			}

		public:
			/** @brief Forward traversal category. */
			using iterator_category = std::forward_iterator_tag;
			/** @brief Element type. */
			using value_type = T;
			/** @brief Signed iterator distance type. */
			using difference_type = std::int64_t;
			/** @brief Read-only element reference. */
			using reference = T const &;
			/** @brief Read-only element pointer. */
			using pointer = T const *;

			/** @brief Singular iterator; assign a version iterator before dereferencing. */
			iterator() = default;

			/** @brief Refer to the current element. @pre Not past the end. */
			[[nodiscard]] reference operator*() const { return *current_; }

			/** @brief Point to the current element. @pre Not past the end. */
			[[nodiscard]] pointer operator->() const { return current_; }

			/** @brief Advance to the next element. @pre Not past the end. @return This iterator. */
			iterator &operator++() {
				++index_;
				++current_;
				if (--left_in_leaf_ == 0) load();
				return *this;
			}

			/** @brief Advance and return the unadvanced iterator. @pre Not past the end. */
			iterator operator++(int) {
				iterator old = *this;
				++*this;
				return old;
			}

			/** @brief Iterators of one version compare by position. */
			[[nodiscard]] bool operator==(iterator const &o) const { return index_ == o.index_; }
		};

		/** @brief The first element. @complexity O(log_Radix n) */
		[[nodiscard]] iterator begin() const {
			if (!pool_) return {};
			return iterator(pool_.get(), handle_, 0);
		}

		/** @brief Past the last element. @complexity O(1) */
		[[nodiscard]] iterator end() const {
			if (!pool_) return {};
			return iterator(pool_.get(), handle_, handle_.size);
		}

		/**
		 * @brief Element-wise equality; O(1) for two handles of one version.
		 * @complexity O(n + ceil(n/Radix) log_Radix n)
		 */
		[[nodiscard]] friend bool operator==(persistent_vector const &a, persistent_vector const &b)
			requires std::equality_comparable<T>
		{
			if (a.size() != b.size()) return false;
			// Height zero indexes the leaf arena, positive heights the branch arena.
			if (a.pool_ == b.pool_ && a.handle_.height == b.handle_.height && a.handle_.root == b.handle_.root && a.handle_.tail == b.handle_.tail) return true;
			return std::ranges::equal(a, b);
		}

		/**
		 * @brief Reserve arena room for @p pushes further `push_back`s onto this
		 *        version, so a growth loop does not reallocate either arena mid-run.
		 * @pre Chain the returned versions without other mutations of the shared pool.
		 * @complexity O(shared pool entries) if an arena is relocated.
		 */
		void reserve(std::size_t pushes) {
			if (!pool_) {
				atl::detail::ensure_persistent_pool(pool_);
				handle_ = {};
			}
			pool_->reserve(handle_, pushes);
		}

		/**
		 * @brief The vector with `value` appended.
		 * @complexity O(log n) for fixed Radix, with arena growth amortised over allocations;
		 *             O(Radix + log_Radix n) amortised for monotone strict growth.
		 */
		[[nodiscard]] persistent_vector push_back(T value) const & {
			return push_back_in(pool_, handle_, std::move(value));
		}

		/**
		 * @brief `push_back` consuming this version: the pool is moved, not copied (no atomic refcount
		 *        traffic), so `v = std::move(v).push_back(...)` is the cheap linear idiom. The moved-from
		 *        vector is valid, empty and reusable. Otherwise as the lvalue overload.
		 */
		[[nodiscard]] persistent_vector push_back(T value) && {
			auto handle = handle_;
			return push_back_in(std::move(pool_), handle, std::move(value));
		}

		/**
		 * @brief The vector with its last element removed.
		 * @pre Non-empty.
		 * @complexity O(log n) for fixed Radix, with arena growth amortised over allocations.
		 */
		[[nodiscard]] persistent_vector pop_back() const & { return pop_back_in(pool_, handle_); }

		/**
		 * @brief `pop_back` consuming this version: the pool is moved, not copied (no atomic refcount
		 *        traffic), so `v = std::move(v).pop_back(...)` is the cheap linear idiom. The moved-from
		 *        vector is valid, empty and reusable. Otherwise as the lvalue overload.
		 */
		[[nodiscard]] persistent_vector pop_back() && {
			auto handle = handle_;
			return pop_back_in(std::move(pool_), handle);
		}

		/**
		 * @brief The vector with element `i` replaced by `value`.
		 * @complexity O(log_Radix n), with arena growth amortised over allocations.
		 */
		[[nodiscard]] persistent_vector set(std::size_t i, T value) const & { return set_in(pool_, handle_, i, std::move(value)); }

		/**
		 * @brief `set` consuming this version: the pool is moved, not copied (no atomic refcount
		 *        traffic), so `v = std::move(v).set(...)` is the cheap linear idiom. The moved-from
		 *        vector is valid, empty and reusable. Otherwise as the lvalue overload.
		 */
		[[nodiscard]] persistent_vector set(std::size_t i, T value) && {
			auto handle = handle_;
			return set_in(std::move(pool_), handle, i, std::move(value));
		}

		/**
		 * @brief The concatenation `*this ++ other`.
		 * @complexity O(log n) plus O(other.size()) when importing from a different arena,
		 *             with arena growth amortised over allocations.
		 */
		[[nodiscard]] persistent_vector concat(persistent_vector const &other) const & { return concat_in(pool_, handle_, other); }

		/**
		 * @brief `concat` consuming this version: the pool is moved, not copied. The moved-from
		 *        vector is valid, empty and reusable. `std::move(v).concat(v)` is
		 *        handled and also leaves `v` empty.
		 * @complexity O(log n) plus O(other.size()) when importing from a different arena,
		 *             with arena growth amortised over allocations.
		 */
		[[nodiscard]] persistent_vector concat(persistent_vector const &other) && {
			if (std::addressof(other) == this) {
				auto handle = handle_;
				auto shared = std::move(pool_);
				auto next = !shared || handle.size == 0 ? detail::version_handle{} : shared->concat(handle, handle);
				return {std::move(shared), next};
			}
			auto handle = handle_;
			return concat_in(std::move(pool_), handle, other);
		}

		/**
		 * @brief The subrange `[from, to)`.
		 * @complexity O(log n), with arena growth amortised over allocations.
		 */
		[[nodiscard]] persistent_vector slice(std::size_t from, std::size_t to) const & { return slice_in(pool_, handle_, from, to); }

		/**
		 * @brief `slice` consuming this version: the pool is moved, not copied (no atomic refcount
		 *        traffic), so `v = std::move(v).slice(...)` is the cheap linear idiom. The moved-from
		 *        vector is valid, empty and reusable. Otherwise as the lvalue overload.
		 */
		[[nodiscard]] persistent_vector slice(std::size_t from, std::size_t to) && {
			auto handle = handle_;
			return slice_in(std::move(pool_), handle, from, to);
		}

		/**
		 * @brief A copy with `value` inserted before index `i`.
		 * @complexity O(log n), with arena growth amortised over allocations.
		 */
		[[nodiscard]] persistent_vector insert(std::size_t i, T value) const & { return insert_in(pool_, handle_, i, std::move(value)); }

		/**
		 * @brief `insert` consuming this version: the pool is moved, not copied (no atomic refcount
		 *        traffic), so `v = std::move(v).insert(...)` is the cheap linear idiom. The moved-from
		 *        vector is valid, empty and reusable. Otherwise as the lvalue overload.
		 */
		[[nodiscard]] persistent_vector insert(std::size_t i, T value) && {
			auto handle = handle_;
			return insert_in(std::move(pool_), handle, i, std::move(value));
		}

		/**
		 * @brief `push_back` of an element constructed in place from `args`.
		 * @complexity O(log n) for fixed Radix, with arena growth amortised over allocations.
		 */
		template<typename... Args>
			requires std::constructible_from<T, Args...>
		[[nodiscard]] persistent_vector emplace_back(Args &&...args) const & {
			return push_back(T(std::forward<Args>(args)...));
		}

		/**
		 * @brief `emplace_back` consuming this version (see the rvalue `push_back`).
		 */
		template<typename... Args>
			requires std::constructible_from<T, Args...>
		[[nodiscard]] persistent_vector emplace_back(Args &&...args) && {
			return std::move(*this).push_back(T(std::forward<Args>(args)...));
		}

		/**
		 * @brief `insert` before index `i` of an element constructed from `args`.
		 * @complexity O(log n), with arena growth amortised over allocations.
		 */
		template<typename... Args>
			requires std::constructible_from<T, Args...>
		[[nodiscard]] persistent_vector emplace(std::size_t i, Args &&...args) const & {
			return insert(i, T(std::forward<Args>(args)...));
		}

		/**
		 * @brief `emplace` consuming this version (see the rvalue `insert`).
		 */
		template<typename... Args>
			requires std::constructible_from<T, Args...>
		[[nodiscard]] persistent_vector emplace(std::size_t i, Args &&...args) && {
			return std::move(*this).insert(i, T(std::forward<Args>(args)...));
		}
	};

	/** @brief Deduce the container types from constructor arguments and their algebra. */
	template<std::ranges::sized_range Range>
	persistent_vector(Range &&) -> persistent_vector<std::ranges::range_value_t<Range>>;

	/**
	 * @brief Semi-persistent growable vector (trie + tail, DSST node-copying).
	 *
	 * Same interface as @ref atl::persistent_vector, but tuned for a linear history:
	 * appends into fresh tail slots mutate in place. Revisits (a `set`, or
	 * a `push_back` after `pop_back`) are version-stamped.
	 * This makes incremental `push_back` close to an ephemeral vector's cost while
	 * keeping every past version readable.
	 *
	 * @tparam T     The element type.
	 * @tparam Radix Branching factor, a power of two from 2 to 65536 (default 16).
	 *
	 * @pre Partial persistence: you may read any past version but may only mutate
	 *      the newest one (`push_back`/`pop_back`/`set` on an older version is a
	 *      precondition violation). Chain mutations on the value each returns.
	 * @note Not constexpr (versions own a std::shared_ptr pool); this applies to all members; `operator[]`/`back` references are invalidated by a
	 *       later mutation.
	 * @note Mutation complexity bounds charge arena growth amortised over allocations;
	 *       an individual allocation can relocate the entire shared arena.
	 */
	template<std::semiregular T, std::size_t Radix = 16>
		requires detail::valid_radix<Radix>
	class semi_persistent_vector {
		using pool = detail::semi_rrb_tree_pool<T, Radix>;
		std::shared_ptr<pool> pool_;
		detail::semi_version_handle handle_;

		semi_persistent_vector(std::shared_ptr<pool> shared, detail::semi_version_handle handle)
			: pool_(std::move(shared)), handle_(handle) {}

		/** @brief `push_back` with the pool passed by value, so the lvalue and rvalue overloads share one body. */
		static semi_persistent_vector push_back_in(std::shared_ptr<pool> shared, detail::semi_version_handle handle, T value) {
			if (!shared) [[unlikely]] {
				atl::detail::ensure_persistent_pool(shared);
				handle = {};
			}
			atl_assert(handle.version == shared->latest_version);
			auto next = shared->push_back(handle, std::move(value));
			return {std::move(shared), next};
		}

		/** @brief `pop_back` with the pool passed by value, so the lvalue and rvalue overloads share one body. */
		static semi_persistent_vector pop_back_in(std::shared_ptr<pool> shared, detail::semi_version_handle handle) {
			atl_assert(shared && handle.size > 0);
			atl_assert(handle.version == shared->latest_version);
			auto next = shared->pop_back(handle);
			return {std::move(shared), next};
		}

		/** @brief `set` with the pool passed by value, so the lvalue and rvalue overloads share one body. */
		static semi_persistent_vector set_in(std::shared_ptr<pool> shared, detail::semi_version_handle handle, std::size_t i, T value) {
			atl_assert(shared && i < handle.size);
			atl_assert(handle.version == shared->latest_version);
			auto next = shared->set(handle, uint32(i), std::move(value));
			return {std::move(shared), next};
		}

	public:
		/** @brief Copy this version's state. */
		semi_persistent_vector(semi_persistent_vector const &) = default;
		/** @brief Copy this version's state. */
		semi_persistent_vector &operator=(semi_persistent_vector const &) = default;

		/** @brief Transfer this version, leaving an empty reusable source. @note Not constexpr (runtime pool ownership). */
		semi_persistent_vector(semi_persistent_vector &&) noexcept = default;

		/** @brief Transfer this version; self-move also becomes empty. */
		semi_persistent_vector &operator=(semi_persistent_vector &&other) noexcept {
			// Resetting the swapped-out pool also empties an aliased source.
			pool_.swap(other.pool_);
			handle_ = other.handle_;
			other.pool_.reset();
			return *this;
		}

		/** @brief An empty vector. */
		semi_persistent_vector() : pool_(std::make_shared<pool>()) {}

		/**
		 * @brief Build from `values` in O(n), copying lvalues/views and moving owning rvalues or yielded prvalues.
		 */
		template<std::ranges::sized_range Range>
			requires(!std::same_as<std::remove_cvref_t<Range>, semi_persistent_vector>) && std::convertible_to<detail::forwarded_element_t<Range>, T>
		explicit semi_persistent_vector(Range &&values) : pool_(std::make_shared<pool>()) {
			handle_ = pool_->build(std::forward<Range>(values));
		}

		/**
		 * @brief A vector of `n` copies of `value`.
		 * @complexity O(n)
		 */
		explicit semi_persistent_vector(std::size_t n, T value = T{})
			: semi_persistent_vector(std::vector<T>(detail::checked_persistent_vector_size(n), std::move(value))) {}

		/** @brief Number of elements in this version. @complexity O(1) */
		std::size_t size() const noexcept { return pool_ ? handle_.size : 0; }

		/** @brief Whether this version contains no elements. @complexity O(1) */
		bool empty() const noexcept { return size() == 0; }

		/**
		 * @brief The element at `i`, as of this version.
		 * @complexity O(log_Radix n)
		 */
		[[nodiscard]] T const &operator[](std::size_t i) const {
			atl_assert(i < size());
			return pool_->at(handle_, uint32(i));
		}

		/** @brief The first element. @pre Non-empty. */
		[[nodiscard]] T const &front() const { return (*this)[0]; }

		/** @brief The last element. @pre Non-empty. */
		[[nodiscard]] T const &back() const { return (*this)[handle_.size - 1]; }

		/**
		 * @brief The vector with `value` appended.
		 * @pre This must be the newest version (partial persistence).
		 * @complexity O(log n) for fixed Radix, with arena growth amortised over allocations. Fresh growth allocates O(1) amortised nodes.
		 */
		[[nodiscard]] semi_persistent_vector push_back(T value) const & {
			return push_back_in(pool_, handle_, std::move(value));
		}

		/**
		 * @brief `push_back` consuming this version: the pool is moved, not copied (no atomic refcount
		 *        traffic), so `v = std::move(v).push_back(...)` is the cheap linear idiom. The moved-from
		 *        vector is valid, empty and reusable. Otherwise as the lvalue overload.
		 */
		[[nodiscard]] semi_persistent_vector push_back(T value) && {
			auto handle = handle_;
			return push_back_in(std::move(pool_), handle, std::move(value));
		}

		/**
		 * @brief The vector with its last element removed.
		 * @pre Non-empty and the newest version (partial persistence).
		 * @complexity O(log n) for fixed Radix, with arena growth amortised over allocations.
		 */
		[[nodiscard]] semi_persistent_vector pop_back() const & { return pop_back_in(pool_, handle_); }

		/**
		 * @brief `pop_back` consuming this version: the pool is moved, not copied (no atomic refcount
		 *        traffic), so `v = std::move(v).pop_back(...)` is the cheap linear idiom. The moved-from
		 *        vector is valid, empty and reusable. Otherwise as the lvalue overload.
		 */
		[[nodiscard]] semi_persistent_vector pop_back() && {
			auto handle = handle_;
			return pop_back_in(std::move(pool_), handle);
		}

		/**
		 * @brief The vector with element `i` replaced by `value`.
		 * @pre This must be the newest version (partial persistence).
		 * @complexity O(log_Radix n), with arena growth amortised over allocations.
		 */
		[[nodiscard]] semi_persistent_vector set(std::size_t i, T value) const & { return set_in(pool_, handle_, i, std::move(value)); }

		/**
		 * @brief `set` consuming this version: the pool is moved, not copied (no atomic refcount
		 *        traffic), so `v = std::move(v).set(...)` is the cheap linear idiom. The moved-from
		 *        vector is valid, empty and reusable. Otherwise as the lvalue overload.
		 */
		[[nodiscard]] semi_persistent_vector set(std::size_t i, T value) && {
			auto handle = handle_;
			return set_in(std::move(pool_), handle, i, std::move(value));
		}

		/**
		 * @brief `push_back` of an element constructed in place from `args`.
		 * @pre This must be the newest version (partial persistence).
		 * @complexity O(log n) for fixed Radix, with arena growth amortised over allocations.
		 */
		template<typename... Args>
			requires std::constructible_from<T, Args...>
		[[nodiscard]] semi_persistent_vector emplace_back(Args &&...args) const & {
			return push_back(T(std::forward<Args>(args)...));
		}

		/**
		 * @brief `emplace_back` consuming this version (see the rvalue `push_back`).
		 */
		template<typename... Args>
			requires std::constructible_from<T, Args...>
		[[nodiscard]] semi_persistent_vector emplace_back(Args &&...args) && {
			return std::move(*this).push_back(T(std::forward<Args>(args)...));
		}
	};

	/** @brief Deduce the container types from constructor arguments and their algebra. */
	template<std::ranges::sized_range Range>
	semi_persistent_vector(Range &&) -> semi_persistent_vector<std::ranges::range_value_t<Range>>;
}
