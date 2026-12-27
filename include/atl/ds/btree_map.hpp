#pragma once
#include <atl/ds/detail/algebra.hpp>
#include <atl/ds/detail/forward_element.hpp>
#include <atl/ds/detail/heterogeneous_key.hpp>
#include <atl/ds/detail/key_value_entry.hpp>
#include <atl/types/algebraic.hpp>
#include <atl/types/tags.hpp>
#include <atl/utils/assert.hpp>
#include <algorithm>
#include <array>
#include <concepts>
#include <cstddef>
#include <cstdint>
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
	 * @brief Owning B-tree map with unique keys, subtree counts and optional ordered folds.
	 * @note Any mutation may invalidate every returned pointer and reference.
	 *       Runtime-only: nodes use explicitly managed, uninitialized storage.
	 * @note A failed aggregate evaluation leaves the entry change committed.
	 *       Clear, replace or successfully change an entry before folding again.
	 * @note Update and traversal callbacks may read this map, but must not insert into or erase from it during the operation.
	 * @tparam Key Key type, with nonthrowing moves.
	 * @tparam Value Mapped type with nonthrowing moves, or void for a set.
	 * @tparam Compare Strict weak ordering of const keys.
	 * @tparam Op Associative operation on mapped values (keys for a set), or void to disable folds.
	 */
	template<typename Key, typename Value = void, typename Compare = std::ranges::less, typename Op = void>
		requires((!std::is_void_v<Value> || atl::detail::not_bool_storage<Key>) && std::strict_weak_order<Compare const &, Key const &, Key const &>
				 && (std::is_void_v<Op> || (std::is_void_v<Value> ? binary_operation<Op, Key> : binary_operation<Op, Value>)))
	class btree_map {
		static constexpr bool has_value = !std::is_void_v<Value>;
		static constexpr bool has_op = !std::is_void_v<Op>;

	public:
		/** @brief Mapped values for a map, keys for a set. */
		using fold_type = std::conditional_t<has_value, Value, Key>;

	private:
		struct no_value {};

		using mapped = std::conditional_t<has_value, Value, no_value>;
		static_assert(std::is_nothrow_move_constructible_v<Key> && std::is_nothrow_move_assignable_v<Key>);
		static_assert(std::is_nothrow_move_constructible_v<mapped> && std::is_nothrow_move_assignable_v<mapped>);
		static constexpr std::size_t payload_bytes = sizeof(Key) + (has_value ? sizeof(mapped) : 0);
		static constexpr unsigned capacity = unsigned(256 / payload_bytes < 4 ? 4 : (256 / payload_bytes > 255 ? 255 : 256 / payload_bytes));
		static constexpr unsigned minimum = capacity / 2;
		static constexpr std::uint32_t leaf_bit = std::uint32_t(1) << 31;
		static constexpr unsigned block_size = 64;

		template<typename T>
		struct raw_slot {
			alignas(T) std::byte bytes[sizeof(T)];

			// Construction addresses raw storage; access launders a live object.
			T *storage() noexcept { return reinterpret_cast<T *>(bytes); }

			T *ptr() noexcept { return std::launder(storage()); }

			T const *ptr() const noexcept { return std::launder(reinterpret_cast<T const *>(bytes)); }
		};

		struct leaf_node {
			std::array<raw_slot<Key>, capacity + 1> keys;
			[[no_unique_address]] std::conditional_t<has_value, std::array<raw_slot<mapped>, capacity + 1>, no_value> values;
			std::uint32_t recycled = 0;
			unsigned used = 0;

			Key &key(unsigned i) noexcept { return *keys[i].ptr(); }

			Key const &key(unsigned i) const noexcept { return *keys[i].ptr(); }

			mapped &value(unsigned i) noexcept
				requires(has_value)
			{ return *values[i].ptr(); }

			mapped const &value(unsigned i) const noexcept
				requires(has_value)
			{ return *values[i].ptr(); }

			void destroy(unsigned i) noexcept {
				std::destroy_at(keys[i].ptr());
				if constexpr (has_value) std::destroy_at(values[i].ptr());
			}

			void reset() noexcept {
				while (used != 0) destroy(--used);
			}

			~leaf_node() noexcept { reset(); }

			void construct(unsigned i, Key &&k, mapped &&v) noexcept {
				std::construct_at(keys[i].storage(), std::move(k));
				if constexpr (has_value) std::construct_at(values[i].storage(), std::move(v));
			}

			void construct_from(unsigned i, leaf_node &other, unsigned j) noexcept {
				std::construct_at(keys[i].storage(), std::move(other.key(j)));
				if constexpr (has_value) std::construct_at(values[i].storage(), std::move(other.value(j)));
			}

			void assign_from(unsigned i, leaf_node &other, unsigned j) noexcept {
				key(i) = std::move(other.key(j));
				if constexpr (has_value) value(i) = std::move(other.value(j));
			}

			void open(unsigned pos) noexcept {
				if (pos < used) {
					construct_from(used, *this, used - 1);
					for (unsigned i = used - 1; i > pos; --i) assign_from(i, *this, i - 1);
					destroy(pos);
				}
				++used;
			}

			void remove(unsigned pos, unsigned count = 1) noexcept {
				for (unsigned i = pos; i + count < used; ++i) assign_from(i, *this, i + count);
				unsigned const remaining = used - count;
				while (used > remaining) destroy(--used);
			}
		};

		struct node_links : leaf_node {
			std::array<std::uint32_t, capacity + 2> children{};
			std::array<std::size_t, capacity + 2> counts{};
		};

		struct folded_node : node_links {
			std::array<std::optional<fold_type>, capacity + 2> aggregates;
		};

		using internal_node = std::conditional_t<has_op, folded_node, node_links>;

		// A disengaged aggregate marks an edge that needs a bottom-up pull.
		static void invalidate(internal_node &parent, unsigned pos) noexcept {
			if constexpr (has_op) parent.aggregates[pos].reset();
		}

		static void move_child(internal_node &dst, unsigned to, internal_node &src, unsigned from) noexcept {
			dst.children[to] = src.children[from];
			dst.counts[to] = src.counts[from];
			if constexpr (has_op) {
				dst.aggregates[to] = std::move(src.aggregates[from]);
				src.aggregates[from].reset();
			}
		}

		template<typename Node>
		struct node_pool {
			std::vector<std::unique_ptr<Node[]>> blocks;
			std::uint32_t free_head = 0;
			std::size_t free_size = 0;

			Node &get(std::uint32_t id) noexcept { return blocks[(id - 1) / block_size][(id - 1) % block_size]; }

			Node const &get(std::uint32_t id) const noexcept { return blocks[(id - 1) / block_size][(id - 1) % block_size]; }

			void ensure(std::size_t count) {
				while (free_size < count) {
					atl_assert(blocks.size() < (leaf_bit - 1) / block_size);
					auto block = std::make_unique<Node[]>(block_size);
					std::uint32_t const first = std::uint32_t(blocks.size() * block_size + 1);
					blocks.push_back(std::move(block));
					for (unsigned i = 0; i < block_size; ++i) {
						get(first + i).recycled = free_head;
						free_head = first + i;
					}
					free_size += block_size;
				}
			}

			std::uint32_t take() noexcept {
				std::uint32_t const id = free_head;
				free_head = get(id).recycled;
				--free_size;
				return id;
			}

			void release(std::uint32_t id) noexcept {
				get(id).reset();
				get(id).recycled = free_head;
				free_head = id;
				++free_size;
			}
		};

		using operation = std::conditional_t<has_op, Op, no_value>;

		struct fold_state {
			[[no_unique_address]] operation op;
			fold_type identity;
			std::optional<fold_type> whole;
		};

		struct state : std::conditional_t<has_op, fold_state, no_value> {
			[[no_unique_address]] Compare comp;
			node_pool<leaf_node> leaves;
			node_pool<internal_node> branches;
			std::uint32_t root = 0;
			std::size_t size = 0;

			explicit state(Compare compare)
				requires(!has_op)
				: comp(detail::move_or_copy(compare)) {}

			state(Compare compare, operation combine, fold_type identity_value)
				requires(has_op)
				: fold_state{detail::move_or_copy(combine), std::move(identity_value), {}}, comp(detail::move_or_copy(compare)) {}
		};

		std::unique_ptr<state> state_;

		static constexpr bool can_copy = std::copy_constructible<Key> && std::copy_constructible<mapped>
									  && std::copy_constructible<Compare> && std::is_copy_constructible_v<operation>;

		static std::unique_ptr<state> copy_settings(state const &other)
			requires(can_copy)
		{
			if constexpr (has_op)
				return std::make_unique<state>(other.comp, other.op, other.identity);
			else
				return std::make_unique<state>(other.comp);
		}

		static bool is_leaf(std::uint32_t id) noexcept { return (id & leaf_bit) != 0; }

		leaf_node &node(std::uint32_t id) noexcept {
			return is_leaf(id) ? state_->leaves.get(id & ~leaf_bit) : state_->branches.get(id);
		}

		leaf_node const &node(std::uint32_t id) const noexcept {
			return is_leaf(id) ? state_->leaves.get(id & ~leaf_bit) : state_->branches.get(id);
		}

		internal_node &branch(std::uint32_t id) noexcept { return state_->branches.get(id); }

		internal_node const &branch(std::uint32_t id) const noexcept { return state_->branches.get(id); }

		std::size_t total(std::uint32_t id) const noexcept {
			auto const &nd = node(id);
			std::size_t result = nd.used;
			if (!is_leaf(id))
				for (unsigned i = 0; i <= nd.used; ++i) result += branch(id).counts[i];
			return result;
		}

		void release(std::uint32_t id) noexcept {
			if (is_leaf(id))
				state_->leaves.release(id & ~leaf_bit);
			else {
				if constexpr (has_op) {
					auto &nd = branch(id);
					for (unsigned i = 0; i <= nd.used; ++i) invalidate(nd, i);
				}
				state_->branches.release(id);
			}
		}

		template<typename A, typename B>
		bool less(A const &a, B const &b) const { return std::invoke(std::as_const(state_->comp), a, b); }

		template<detail::ordered_lookup_key<Key, Compare> Lookup>
		static decltype(auto) as_lookup(Lookup const &k) {
			if constexpr (std::same_as<Lookup, Key> || detail::heterogeneous_key_for<Lookup, Key, Compare>)
				return (k);
			else
				return Key(k);
		}

		template<typename Lookup>
		unsigned lower(leaf_node const &nd, Lookup const &key) const {
			if constexpr (std::is_arithmetic_v<Key> && sizeof(Key) <= 8 && std::same_as<Compare, std::ranges::less>) {
				unsigned i = 0;
				while (i < nd.used && less(nd.key(i), key)) ++i;
				return i;
			} else {
				unsigned first = 0, last = nd.used;
				while (first < last) {
					unsigned const mid = first + (last - first) / 2;
					if (less(nd.key(mid), key))
						first = mid + 1;
					else
						last = mid;
				}
				return first;
			}
		}

		struct location {
			std::uint32_t id;
			unsigned pos;
		};

		struct path {
			std::array<location, 64> steps;
			unsigned depth = 0;
			bool found = false;
		};

		template<typename Lookup>
		path descend(Lookup const &key) const {
			path result;
			std::uint32_t id = state_ ? state_->root : 0;
			while (id != 0) {
				auto const &nd = node(id);
				unsigned const pos = lower(nd, key);
				result.steps[result.depth++] = {id, pos};
				if (pos < nd.used && !less(key, nd.key(pos))) {
					result.found = true;
					break;
				}
				if (is_leaf(id)) break;
				id = branch(id).children[pos];
			}
			return result;
		}

		template<typename Lookup>
		location locate(Lookup const &key) const {
			std::uint32_t id = state_ ? state_->root : 0;
			while (id != 0) {
				auto const &nd = node(id);
				unsigned const pos = lower(nd, key);
				if (pos < nd.used && !less(key, nd.key(pos))) return {id, pos};
				if (is_leaf(id)) break;
				id = branch(id).children[pos];
			}
			return {};
		}

		std::size_t path_rank(path const &route) const noexcept {
			std::size_t result = 0;
			for (unsigned level = 0; level < route.depth; ++level) {
				auto const [id, pos] = route.steps[level];
				result += pos;
				if (!is_leaf(id)) {
					for (unsigned i = 0; i < pos; ++i) result += branch(id).counts[i];
					if (route.found && level + 1 == route.depth) result += branch(id).counts[pos];
				}
			}
			return result;
		}

		fold_type const &operand(leaf_node const &nd, unsigned pos) const noexcept
			requires(has_op)
		{
			if constexpr (has_value)
				return nd.value(pos);
			else
				return nd.key(pos);
		}

		fold_type combine(fold_type const &a, fold_type const &b) const
			requires(has_op)
		{
			return std::invoke(std::as_const(state_->op), a, b);
		}

		// Only missing edges are traversed. Publish each subtotal after all
		// of its descendants succeed, so a later pull can resume after a throw.
		fold_type pull(std::uint32_t id)
			requires(has_op)
		{
			if (is_leaf(id)) {
				auto const &nd = node(id);
				auto result = combine(state_->identity, operand(nd, 0));
				for (unsigned i = 1; i < nd.used; ++i) result = combine(result, operand(nd, i));
				return result;
			}
			auto &nd = branch(id);
			auto child = [&](unsigned pos) -> fold_type const & {
				auto &cached = nd.aggregates[pos];
				if (!cached) cached.emplace(pull(nd.children[pos]));
				return *cached;
			};
			auto result = combine(child(0), operand(nd, 0));
			for (unsigned i = 1; i < nd.used; ++i) {
				result = combine(result, child(i));
				result = combine(result, operand(nd, i));
			}
			return combine(result, child(nd.used));
		}

		void refresh() {
			if constexpr (has_op) {
				state_->whole.reset();
				if (state_->root != 0) state_->whole.emplace(pull(state_->root));
			}
		}

		// Null bounds mean the entire corresponding side is included.
		template<typename Lo, typename Hi>
		void fold_range(std::uint32_t id, Lo const *lo, Hi const *hi, fold_type &result) const
			requires(has_op)
		{
			auto const &nd = node(id);
			unsigned const first = lo ? lower(nd, *lo) : 0;
			unsigned const last = hi ? lower(nd, *hi) : nd.used;
			if (first > last) return;
			if (is_leaf(id)) {
				for (unsigned i = first; i < last; ++i) result = combine(result, operand(nd, i));
				return;
			}
			auto const &parent = branch(id);
			for (unsigned i = first; i <= last; ++i) {
				auto const *low = i == first ? lo : nullptr;
				auto const *high = i == last ? hi : nullptr;
				if (low || high)
					fold_range(parent.children[i], low, high, result);
				else
					result = combine(result, *parent.aggregates[i]);
				if (i != last) result = combine(result, operand(nd, i));
			}
		}

		bool insert_prepared(path const &route, Key &key, mapped &value, bool assign) {
			if (route.found) {
				if constexpr (has_value)
					if (assign) {
						auto const at = route.steps[route.depth - 1];
						node(at.id).value(at.pos) = std::move(value);
						if constexpr (has_op) {
							for (unsigned level = 0; level + 1 < route.depth; ++level) {
								auto const [id, pos] = route.steps[level];
								invalidate(branch(id), pos);
							}
							refresh();
						}
					}
				return false;
			}
			// All allocations precede moves; these pools never relocate live nodes.
			unsigned splits = 0;
			for (unsigned level = route.depth; level != 0 && node(route.steps[level - 1].id).used == capacity; --level) ++splits;
			state_->leaves.ensure(route.depth == 0 || splits != 0 ? 1 : 0);
			state_->branches.ensure((splits > 0 ? splits - 1 : 0) + (splits == route.depth && splits != 0 ? 1 : 0));
			if (route.depth == 0) {
				state_->root = state_->leaves.take() | leaf_bit;
				auto &nd = node(state_->root);
				nd.construct(0, std::move(key), std::move(value));
				nd.used = 1;
			} else {
				auto const last = route.steps[route.depth - 1];
				auto &leaf = node(last.id);
				leaf.open(last.pos);
				leaf.construct(last.pos, std::move(key), std::move(value));
				bool child_split = false;
				for (unsigned level = route.depth; level != 0; --level) {
					std::uint32_t const id = route.steps[level - 1].id;
					auto &left = node(id);
					if (!is_leaf(id) && !child_split) {
						unsigned const child = route.steps[level - 1].pos;
						++branch(id).counts[child];
						invalidate(branch(id), child);
					}
					child_split = left.used > capacity;
					if (!child_split) continue;
					std::uint32_t const right_id = is_leaf(id) ? state_->leaves.take() | leaf_bit : state_->branches.take();
					auto &right = node(right_id);
					unsigned const mid = left.used / 2;
					for (unsigned i = mid + 1; i < left.used; ++i) right.construct_from(right.used++, left, i);
					if (!is_leaf(id)) {
						for (unsigned i = 0; i <= right.used; ++i) move_child(branch(right_id), i, branch(id), mid + 1 + i);
					}
					std::uint32_t const parent_id = level == 1 ? state_->branches.take() : route.steps[level - 2].id;
					auto &parent = branch(parent_id);
					unsigned const pos = level == 1 ? 0 : route.steps[level - 2].pos;
					parent.open(pos);
					parent.construct_from(pos, left, mid);
					for (unsigned i = parent.used; i > pos + 1; --i) move_child(parent, i, parent, i - 1);
					invalidate(parent, pos);
					invalidate(parent, pos + 1);
					parent.children[pos] = id;
					parent.children[pos + 1] = right_id;
					while (left.used > mid) left.destroy(--left.used);
					parent.counts[pos] = total(id);
					parent.counts[pos + 1] = total(right_id);
					if (level == 1) state_->root = parent_id;
				}
			}
			++state_->size;
			refresh();
			return true;
		}

		// Borrow one entry or merge with a sibling. Return the new slot of
		// the child being repaired, which may have moved to its left.
		unsigned rebalance(internal_node &parent, unsigned pos) noexcept {
			auto const id = parent.children[pos];
			auto &nd = node(id);
			invalidate(parent, pos);
			if (pos != 0 && node(parent.children[pos - 1]).used > minimum) {
				std::uint32_t const left_id = parent.children[pos - 1];
				auto &left = node(left_id);
				nd.open(0);
				nd.construct_from(0, parent, pos - 1);
				parent.assign_from(pos - 1, left, left.used - 1);
				if (!is_leaf(id)) {
					for (unsigned i = nd.used; i > 0; --i) move_child(branch(id), i, branch(id), i - 1);
					move_child(branch(id), 0, branch(left_id), left.used);
				}
				left.destroy(--left.used);
				parent.counts[pos - 1] = total(left_id);
				invalidate(parent, pos - 1);
				parent.counts[pos] = total(id);
			} else if (pos < parent.used && node(parent.children[pos + 1]).used > minimum) {
				std::uint32_t const right_id = parent.children[pos + 1];
				auto &right = node(right_id);
				nd.construct_from(nd.used++, parent, pos);
				parent.assign_from(pos, right, 0);
				if (!is_leaf(id)) {
					move_child(branch(id), nd.used, branch(right_id), 0);
					for (unsigned i = 0; i < right.used; ++i) move_child(branch(right_id), i, branch(right_id), i + 1);
				}
				right.remove(0);
				invalidate(parent, pos + 1);
				parent.counts[pos] = total(id);
				parent.counts[pos + 1] = total(right_id);
			} else {
				unsigned const separator = pos != 0 ? pos - 1 : pos;
				std::uint32_t const left_id = parent.children[separator], right_id = parent.children[separator + 1];
				auto &left = node(left_id);
				auto &right = node(right_id);
				left.construct_from(left.used++, parent, separator);
				unsigned const offset = left.used;
				for (unsigned i = 0; i < right.used; ++i) left.construct_from(left.used++, right, i);
				if (!is_leaf(left_id))
					for (unsigned i = 0; i <= right.used; ++i) move_child(branch(left_id), offset + i, branch(right_id), i);
				parent.remove(separator);
				invalidate(parent, separator);
				invalidate(parent, separator + 1);
				for (unsigned i = separator + 1; i <= parent.used; ++i) move_child(parent, i, parent, i + 1);
				parent.counts[separator] = total(left_id);
				release(right_id);
				return separator;
			}
			return pos;
		}

		void shrink_root() noexcept {
			while (state_->root != 0 && node(state_->root).used == 0) {
				std::uint32_t const old = state_->root;
				state_->root = is_leaf(old) ? 0 : branch(old).children[0];
				release(old);
			}
		}

		void repair_erase_path(path const &route) noexcept {
			for (unsigned level = route.depth; level > 1; --level) {
				std::uint32_t const id = route.steps[level - 1].id;
				auto const up = route.steps[level - 2];
				auto &parent = branch(up.id);
				if (node(id).used < minimum)
					rebalance(parent, up.pos);
				else {
					parent.counts[up.pos] = total(id);
					invalidate(parent, up.pos);
				}
			}
		}

		void erase_path(path const &route) noexcept {
			auto const at = route.steps[route.depth - 1];
			if (is_leaf(at.id))
				node(at.id).remove(at.pos);
			else {
				// Only the predecessor suffix needs a new path; the search prefix is unchanged.
				auto &parent = branch(at.id);
				std::uint32_t const child = parent.children[at.pos];
				auto const suffix = [&] {
					path result;
					std::uint32_t id = child;
					while (!is_leaf(id)) {
						auto const pos = node(id).used;
						result.steps[result.depth++] = {id, pos};
						id = branch(id).children[pos];
					}
					result.steps[result.depth++] = {id, node(id).used - 1};
					return result;
				}();
				auto const last = suffix.steps[suffix.depth - 1];
				node(at.id).assign_from(at.pos, node(last.id), last.pos);
				node(last.id).remove(last.pos);
				repair_erase_path(suffix);
				if (node(child).used < minimum)
					rebalance(parent, at.pos);
				else {
					parent.counts[at.pos] = total(child);
					invalidate(parent, at.pos);
				}
			}
			repair_erase_path(route);
			shrink_root();
			--state_->size;
		}

		// Locate a gap between entries, leaving the rank relative to its child.
		static unsigned child_at(internal_node const &nd, std::size_t &index) noexcept {
			unsigned pos = 0;
			while (pos < nd.used && index > nd.counts[pos]) {
				index -= nd.counts[pos] + 1;
				++pos;
			}
			return pos;
		}

		path select_from(std::uint32_t id, std::size_t index) const noexcept {
			path route;
			for (;;) {
				if (is_leaf(id)) {
					route.steps[route.depth++] = {id, unsigned(index)};
					break;
				}
				auto const &nd = branch(id);
				unsigned const pos = child_at(nd, index);
				route.steps[route.depth++] = {id, pos};
				if (pos < nd.used && index == nd.counts[pos]) break;
				id = nd.children[pos];
			}
			route.found = true;
			return route;
		}

		path select_path(std::size_t index) const noexcept { return select_from(state_->root, index); }

		void discard(std::uint32_t id) noexcept {
			if (!is_leaf(id)) {
				auto &nd = branch(id);
				for (unsigned i = 0; i <= nd.used; ++i) discard(nd.children[i]);
			}
			release(id);
		}

		// Drop contiguous children and the same number of separators. At
		// the right edge the first separator precedes the first dropped child.
		void drop_children(internal_node &nd, unsigned first, unsigned last) noexcept {
			if (first == last) return;
			for (unsigned i = first; i < last; ++i) {
				discard(nd.children[i]);
				invalidate(nd, i);
			}
			unsigned const count = last - first;
			for (unsigned i = last; i <= nd.used; ++i) move_child(nd, i - count, nd, i);
			nd.remove(last > nd.used ? first - 1 : first, count);
		}

		// A cut can leave a chain of zero-key branches, each with just one
		// child. Defer these until there is a sibling. Borrowing or merging
		// supplies a separator, so we can also repair the exposed child below.
		void repair_children(internal_node &nd) noexcept {
			unsigned pos = 0;
			while (nd.used != 0 && pos <= nd.used) {
				if (node(nd.children[pos]).used >= minimum) {
					++pos;
					continue;
				}
				pos = rebalance(nd, pos);
				auto const id = nd.children[pos];
				if (!is_leaf(id)) repair_children(branch(id));
			}
		}

		// Trim the two rank boundaries. Only their common ancestor needs
		// a new separator: promote the last surviving entry on the left.
		void erase_indices(std::uint32_t id, std::size_t first, std::size_t last, std::size_t count) noexcept {
			if (is_leaf(id)) {
				node(id).remove(unsigned(first), unsigned(last - first));
				return;
			}
			auto &nd = branch(id);
			auto trim = [&](unsigned pos, std::size_t lo, std::size_t hi) {
				if (lo == hi) return;
				erase_indices(nd.children[pos], lo, hi, nd.counts[pos]);
				nd.counts[pos] -= hi - lo;
				invalidate(nd, pos);
			};
			if (first == 0) {
				unsigned const end = child_at(nd, last);
				trim(end, 0, last);
				drop_children(nd, 0, end);
			} else if (last == count) {
				unsigned const start = child_at(nd, first);
				trim(start, first, nd.counts[start]);
				drop_children(nd, start + 1, nd.used + 1);
			} else {
				--first;
				unsigned const start = child_at(nd, first);
				unsigned const end = child_at(nd, last);
				if (start == end) {
					trim(start, first + 1, last);
				} else {
					if (first < nd.counts[start]) {
						auto const route = select_from(nd.children[start], first);
						auto const at = route.steps[route.depth - 1];
						nd.assign_from(start, node(at.id), at.pos);
						trim(start, first, nd.counts[start]);
					}
					trim(end, 0, last);
					drop_children(nd, start + 1, end);
				}
			}
			repair_children(nd);
		}

	public:
		/** @brief Stored key type. */
		using key_type = Key;
		/** @brief Type used for positions and element counts. */
		using size_type = std::size_t;

		/** @brief A key without a mapped value: what the set tier's `kth`/`next`/`prev` return. */
		struct set_entry {
			Key const &key; ///< Stored key; invalidated by any mutation of the map.
		};

		/** @brief A key with its mapped value: what the map tier's `kth`/`next`/`prev` return. */
		struct map_entry {
			Key const &key;		 ///< Stored key; invalidated by any mutation of the map.
			mapped const &value; ///< Mapped value; shares the key reference's lifetime.
		};

		/**
		 * @brief A stored entry, by reference into a node: `{key}` for a set,
		 *        `{key, value}` for a map. Invalidated by any mutation of the map.
		 */
		using entry = std::conditional_t<has_value, map_entry, set_entry>;

	private:
		entry entry_of(location at) const noexcept {
			if constexpr (has_value)
				return {node(at.id).key(at.pos), node(at.id).value(at.pos)};
			else
				return {node(at.id).key(at.pos)};
		}

		template<typename Visit>
		void visit_entry(location at, Visit &visit) const {
			if constexpr (has_value)
				std::invoke(visit, node(at.id).key(at.pos), node(at.id).value(at.pos));
			else
				std::invoke(visit, node(at.id).key(at.pos));
		}

		// An iterative in-order cursor; visits do not repeatedly descend from root.
		template<typename Visit>
		void visit_indices(std::size_t first, std::size_t last, Visit &visit) const {
			if (first >= last) return;
			auto route = select_path(first);
			for (std::size_t i = first; i < last; ++i) {
				auto &at = route.steps[route.depth - 1];
				visit_entry(at, visit);
				if (i + 1 == last) break;
				if (!is_leaf(at.id)) {
					std::uint32_t id = branch(at.id).children[++at.pos];
					while (!is_leaf(id)) {
						route.steps[route.depth++] = {id, 0};
						id = branch(id).children[0];
					}
					route.steps[route.depth++] = {id, 0};
				} else {
					++at.pos;
					while (route.steps[route.depth - 1].pos == node(route.steps[route.depth - 1].id).used) --route.depth;
				}
			}
		}

	public:
		/** @brief Construct an empty map. Runtime-only. */
		btree_map()
			requires(!has_op && std::default_initializable<Compare>)
			: btree_map(Compare{}) {}

		/** @brief Construct an empty map with the supplied order. */
		explicit btree_map(Compare comp)
			requires(!has_op)
			: state_(std::make_unique<state>(detail::move_or_copy(comp))) {}

		/** @brief Construct an empty fold tree with a two-sided identity and an associative operation. */
		template<typename OpArg = Op>
			requires(has_op && std::same_as<OpArg, Op>)
		btree_map(fold_type identity, std::type_identity_t<OpArg> op, Compare comp = {})
			: state_(std::make_unique<state>(detail::move_or_copy(comp), detail::move_or_copy(op), std::move(identity))) {}

		/** @brief Build sorted unique entries in O(n), moving owning rvalue ranges. */
		template<std::ranges::input_range R>
			requires(!has_op && (has_value ? detail::key_value_entry<detail::forwarded_element_t<R>, Key, mapped> : std::convertible_to<detail::forwarded_element_t<R>, Key>))
		btree_map(sorted_unique_t, R &&entries, Compare comp = {}) : btree_map(detail::move_or_copy(comp)) {
			build_sorted(std::forward<R>(entries));
		}

		/** @brief Build a fold tree from sorted unique entries in O(n). */
		template<std::ranges::input_range R, typename OpArg = Op>
			requires(has_op && std::same_as<OpArg, Op> && (has_value ? detail::key_value_entry<detail::forwarded_element_t<R>, Key, mapped> : std::convertible_to<detail::forwarded_element_t<R>, Key>))
		btree_map(sorted_unique_t, R &&entries, fold_type identity, std::type_identity_t<OpArg> op, Compare comp = {})
			: btree_map(std::move(identity), detail::move_or_copy(op), detail::move_or_copy(comp)) {
			build_sorted(std::forward<R>(entries));
		}

		/** @brief Copy into independent pools. */
		btree_map(btree_map const &other)
			requires(can_copy)
			: state_(other.state_ ? copy_settings(*other.state_) : nullptr) {
			if (!state_) return;
			std::vector<std::conditional_t<has_value, std::pair<Key, mapped>, Key>> entries;
			entries.reserve(other.size());
			if constexpr (has_value)
				other.for_each([&](Key const &key, mapped const &value) { entries.emplace_back(key, value); });
			else
				other.for_each([&](Key const &key) { entries.emplace_back(key); });
			build_sorted(std::move(entries));
		}

		/** @brief Transfer ownership; the source becomes empty. */
		btree_map(btree_map &&) noexcept = default;

		/** @brief Copy before replacing the destination. */
		btree_map &operator=(btree_map const &other)
			requires(can_copy)
		{
			if (this != std::addressof(other)) {
				btree_map copy(other);
				state_.swap(copy.state_);
			}
			return *this;
		}

		/** @brief Destroy old nodes and transfer ownership; self-move leaves the map empty. */
		btree_map &operator=(btree_map &&other) noexcept {
			if (this == std::addressof(other))
				state_.reset();
			else
				state_ = std::move(other.state_);
			return *this;
		}

		~btree_map() noexcept = default;

		/** @brief Number of entries. */
		[[nodiscard]] std::size_t size() const noexcept { return state_ ? state_->size : 0; }

		/** @brief Whether there are no entries. */
		[[nodiscard]] bool empty() const noexcept { return size() == 0; }

		/** @brief Release all nodes. */
		void clear() noexcept {
			if (state_) {
				state_->leaves.blocks.clear();
				state_->branches.blocks.clear();
				state_->leaves.free_head = state_->branches.free_head = 0;
				state_->leaves.free_size = state_->branches.free_size = 0;
				state_->root = 0;
				state_->size = 0;
				if constexpr (has_op) state_->whole.reset();
			}
		}

		/**
		 * @brief Reserve node space for n additional keys, including splits of existing full nodes.
		 * @param n Number of additional keys.
		 * @complexity O(new pool slots); existing entries are not moved.
		 * @pre `n < 2^31`, `size() + n` fits `size_t`, and the required pool ids are representable (asserted).
		 */
		void reserve(std::size_t n) {
			atl_assert(state_ && n < leaf_bit);
			atl_assert(n <= (std::numeric_limits<std::size_t>::max)() - state_->size);
			if (n == 0) return;
			std::size_t const total = state_->size + n;
			// Non-root leaves hold at least minimum keys; internal nodes have
			// at least minimum + 1 children, except the root which has at least two.
			std::size_t const leaf_limit = total / minimum + 1;
			std::size_t const branch_limit = leaf_limit / minimum + 1;
			std::size_t const live_leaves = state_->leaves.blocks.size() * block_size - state_->leaves.free_size;
			std::size_t const live_branches = state_->branches.blocks.size() * block_size - state_->branches.free_size;
			// One insertion adds at most one leaf and one branch per branch level
			// (plus a new root), so small requests on a dense tree stay small.
			std::size_t branch_levels = 1;
			for (std::size_t width = leaf_limit; width > 1; width /= minimum + 1) ++branch_levels;
			std::size_t const per_insert_branches =
				n <= (std::numeric_limits<std::size_t>::max)() / branch_levels ? n * branch_levels : (std::numeric_limits<std::size_t>::max)();
			std::size_t const leaf_deficit = leaf_limit > live_leaves ? leaf_limit - live_leaves : 0;
			std::size_t const branch_deficit = branch_limit > live_branches ? branch_limit - live_branches : 0;
			state_->leaves.ensure((std::min)(leaf_deficit, n));
			state_->branches.ensure((std::min)(branch_deficit, per_insert_branches));
		}

		/** @brief Test membership, without reading subtree counts. */
		template<detail::ordered_lookup_key<Key, Compare> Lookup = Key>
		[[nodiscard]] bool contains(Lookup const &k) const { return locate(as_lookup(k)).id != 0; }

		/** @brief Mapped value, or null; any mutation may invalidate it. */
		template<detail::ordered_lookup_key<Key, Compare> Lookup = Key, typename V = Value>
			requires(has_value && std::same_as<V, Value>)
		[[nodiscard]] V const *find(Lookup const &k) const {
			auto const at = locate(as_lookup(k));
			return at.id != 0 ? std::addressof(node(at.id).value(at.pos)) : nullptr;
		}

		/** @brief Mapped value. @pre contains(k). */
		template<detail::ordered_lookup_key<Key, Compare> Lookup = Key, typename V = Value>
			requires(has_value && std::same_as<V, Value>)
		[[nodiscard]] V const &at(Lookup const &k) const {
			auto const *value = find(k);
			atl_assert(value);
			return *value;
		}

		/** @brief Insert a set key; true when new. */
		bool insert(Key key)
			requires(!has_value)
		{
			atl_assert(state_);
			mapped value;
			return insert_prepared(descend(key), key, value, false);
		}

		/** @brief Insert an entry, keeping an existing value; true when new. */
		template<typename V = Value>
			requires(has_value && std::same_as<V, Value>)
		bool insert(Key key, std::type_identity_t<V> value) {
			atl_assert(state_);
			return insert_prepared(descend(key), key, value, false);
		}

		/** @brief Insert or overwrite an entry; true when new. */
		template<typename V = Value>
			requires(has_value && std::same_as<V, Value>)
		bool insert_or_assign(Key key, std::type_identity_t<V> value) {
			atl_assert(state_);
			return insert_prepared(descend(key), key, value, true);
		}

		/** @brief Apply f once to a const value, or Value{} on a miss; return the new value. */
		template<typename Update, typename V = Value>
			requires(has_value && std::same_as<V, Value> && std::default_initializable<V> && update_function<Update, V>)
		V const &update(Key key, Update &&f) {
			atl_assert(state_);
			auto const route = descend(key);
			std::size_t const index = path_rank(route);
			V value = [&]() -> V {
				if (route.found) {
					auto const loc = route.steps[route.depth - 1];
					return std::invoke(f, std::as_const(node(loc.id).value(loc.pos)));
				}
				V initial{};
				return std::invoke(f, std::as_const(initial));
			}();
			insert_prepared(route, key, value, true);
			return kth(index).value;
		}

		/** @brief Remove a key; true when present. Comparisons precede mutation. */
		template<detail::ordered_lookup_key<Key, Compare> Lookup = Key>
		bool erase(Lookup const &k) {
			atl_assert(state_);
			auto const route = descend(as_lookup(k));
			if (!route.found) return false;
			erase_path(route);
			refresh();
			return true;
		}

		/** @brief Remove [lo, hi); return the number removed. */
		template<detail::ordered_lookup_key<Key, Compare> Lo = Key, detail::ordered_lookup_key<Key, Compare> Hi = Key>
		std::size_t erase(Lo const &lo, Hi const &hi) {
			atl_assert(state_);
			std::size_t const first = rank(lo), last = rank(hi);
			if (first >= last) return 0;
			erase_indices(state_->root, first, last, state_->size);
			state_->size -= last - first;
			shrink_root();
			refresh();
			return last - first;
		}

		/** @brief Number of keys strictly before k. */
		template<detail::ordered_lookup_key<Key, Compare> Lookup = Key>
		[[nodiscard]] std::size_t rank(Lookup const &k) const { return path_rank(descend(as_lookup(k))); }

		/** @brief Entry at zero-based rank i. @pre i < size(). */
		[[nodiscard]] entry kth(std::size_t i) const {
			atl_assert(i < size());
			auto const route = select_path(i);
			return entry_of(route.steps[route.depth - 1]);
		}

		/** @brief Smallest key >= k under Compare. */
		template<detail::ordered_lookup_key<Key, Compare> Lookup = Key>
		[[nodiscard]] std::optional<entry> next(Lookup const &k) const {
			auto const &key = as_lookup(k);
			location best{};
			std::uint32_t id = state_ ? state_->root : 0;
			while (id != 0) {
				auto const &nd = node(id);
				unsigned const pos = lower(nd, key);
				if (pos < nd.used) best = {id, pos};
				if (is_leaf(id)) break;
				id = branch(id).children[pos];
			}
			if (best.id == 0) return std::nullopt;
			return entry_of(best);
		}

		/** @brief Largest key <= k under Compare (inclusive, as in treap_map). */
		template<detail::ordered_lookup_key<Key, Compare> Lookup = Key>
		[[nodiscard]] std::optional<entry> prev(Lookup const &k) const {
			auto const &key = as_lookup(k);
			location best{};
			std::uint32_t id = state_ ? state_->root : 0;
			while (id != 0) {
				auto const &nd = node(id);
				unsigned const pos = lower(nd, key);
				if (pos < nd.used && !less(key, nd.key(pos))) return entry_of({id, pos});
				if (pos != 0) best = {id, pos - 1};
				if (is_leaf(id)) break;
				id = branch(id).children[pos];
			}
			if (best.id == 0) return std::nullopt;
			return entry_of(best);
		}

		/** @brief Fold mapped values (set keys) in key order over [lo, hi) in O(log n) node visits. */
		template<detail::ordered_lookup_key<Key, Compare> Lo = Key, detail::ordered_lookup_key<Key, Compare> Hi = Key>
			requires(has_op && std::copy_constructible<fold_type>)
		[[nodiscard]] fold_type fold(Lo const &lo, Hi const &hi) const {
			atl_assert(state_ && (empty() || state_->whole));
			auto const &low = as_lookup(lo);
			auto const &high = as_lookup(hi);
			auto result = state_->identity;
			if (!empty()) fold_range(state_->root, std::addressof(low), std::addressof(high), result);
			return result;
		}

		/** @brief Whole-tree ordered fold in O(1), or the identity for an empty tree. */
		[[nodiscard]] fold_type fold() const
			requires(has_op && std::copy_constructible<fold_type>)
		{
			atl_assert(state_ && (empty() || state_->whole));
			return empty() ? state_->identity : *state_->whole;
		}

		/** @brief Visit every entry in key order. */
		template<typename Visit>
			requires((has_value && std::invocable<Visit &, Key const &, mapped const &>) || (!has_value && std::invocable<Visit &, Key const &>))
		void for_each(Visit visit) const { visit_indices(0, size(), visit); }

		/** @brief Visit just [lo, hi), in key order. */
		template<detail::ordered_lookup_key<Key, Compare> Lo, detail::ordered_lookup_key<Key, Compare> Hi, typename Visit>
			requires((has_value && std::invocable<Visit &, Key const &, mapped const &>) || (!has_value && std::invocable<Visit &, Key const &>))
		void for_each(Lo const &lo, Hi const &hi, Visit visit) const {
			auto const first = rank(lo), last = rank(hi);
			visit_indices(first, last, visit);
		}

	private:
		template<std::ranges::input_range R>
		void build_sorted(R &&entries) {
			using item = std::conditional_t<has_value, std::pair<Key, mapped>, Key>;
			std::vector<item> input;
			if constexpr (std::ranges::sized_range<R>) input.reserve(std::ranges::size(entries));
			atl::detail::for_each_range(entries, [&](auto &&e) {
				auto &&element = detail::forward_element<R>(std::forward<decltype(e)>(e));
				if constexpr (has_value)
					input.emplace_back(std::get<0>(std::forward<decltype(element)>(element)), std::get<1>(std::forward<decltype(element)>(element)));
				else
					input.emplace_back(std::forward<decltype(element)>(element));
			});
			auto key_at = [&](std::size_t i) -> Key & { if constexpr (has_value) return input[i].first; else return input[i]; };
			for (std::size_t i = 1; i < input.size(); ++i) atl_assert(less(key_at(i - 1), key_at(i)));
			if (input.empty()) return;
			// Choose height first, then distribute each level evenly. The stack
			// materializes children before their parent separators (bottom-up).
			std::array<std::size_t, 64> maximum{};
			maximum[0] = capacity;
			unsigned height = 0;
			while (maximum[height] < input.size()) {
				auto const limit = (std::numeric_limits<std::size_t>::max)();
				maximum[height + 1] = maximum[height] > (limit - capacity) / (capacity + 1)
										? limit
										: maximum[height] * (capacity + 1) + capacity;
				++height;
			}

			struct build_frame {
				std::uint32_t id;
				std::size_t count;
				unsigned height;
				unsigned child;
				unsigned child_count;
				std::size_t base;
				std::size_t extra;
				std::size_t start;
			};

			std::array<build_frame, 64> stack{};
			unsigned depth = 0;
			auto push = [&](std::size_t count, unsigned h, std::size_t start) {
				if (h == 0) {
					state_->leaves.ensure(1);
					auto const id = state_->leaves.take() | leaf_bit;
					stack[depth++] = {id, count, h, 0, 0, 0, 0, start};
				} else {
					state_->branches.ensure(1);
					auto const id = state_->branches.take();
					unsigned const children = unsigned(count / (maximum[h - 1] + 1) + 1);
					auto const remaining = count - (children - 1);
					stack[depth++] = {id, count, h, 0, children, remaining / children, remaining % children, start};
				}
			};
			auto append = [&](leaf_node &nd, std::size_t index) {
				if constexpr (has_value)
					nd.construct(nd.used++, std::move(input[index].first), std::move(input[index].second));
				else {
					mapped v;
					nd.construct(nd.used++, std::move(input[index]), std::move(v));
				}
			};
			push(input.size(), height, 0);
			state_->root = stack[0].id;
			while (depth != 0) {
				auto &frame = stack[depth - 1];
				if (frame.height == 0) {
					for (std::size_t i = 0; i < frame.count; ++i) append(node(frame.id), frame.start + i);
					--depth;
				} else if (frame.child < frame.child_count) {
					unsigned const child = frame.child++;
					auto const count = frame.base + (child < frame.extra ? 1 : 0);
					auto const parent_id = frame.id;
					auto const h = frame.height;
					auto const start = frame.start + child * (frame.base + 1) + (child < frame.extra ? child : frame.extra);
					push(count, h - 1, start);
					branch(parent_id).children[child] = stack[depth - 1].id;
					branch(parent_id).counts[child] = count;
				} else {
					for (unsigned i = 0; i + 1 < frame.child_count; ++i) {
						auto const index = frame.start + (i + 1) * frame.base + (i + 1 < frame.extra ? i + 1 : frame.extra) + i;
						append(node(frame.id), index);
					}
					--depth;
				}
			}
			state_->size = input.size();
			refresh();
		}
	};

	/** @brief Mapped-value-free B-tree with the same ordering operations. */
	template<typename Key, typename Compare = std::ranges::less, typename Op = void>
	using btree_set = btree_map<Key, void, Compare, Op>;
}
