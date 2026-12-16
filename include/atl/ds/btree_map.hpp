#pragma once
#include <atl/ds/detail/algebra.hpp>
#include <atl/ds/detail/forward_element.hpp>
#include <atl/ds/detail/heterogeneous_key.hpp>
#include <atl/ds/detail/key_value_entry.hpp>
#include <atl/types/algebraic.hpp>
#include <atl/types/tags.hpp>
#include <atl/utils/assert.hpp>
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
	 * @brief Owning B-tree map with unique keys and subtree order statistics.
	 * @note Any mutation may invalidate every returned pointer and reference.
	 *       Runtime-only: nodes use explicitly managed, uninitialized storage.
	 * @tparam Key Key type, with nonthrowing moves.
	 * @tparam Value Mapped type with nonthrowing moves, or void for a set.
	 * @tparam Compare Strict weak ordering of const keys.
	 */
	template<typename Key, typename Value = void, typename Compare = std::ranges::less>
		requires std::strict_weak_order<Compare const &, Key const &, Key const &>
	class btree_map {
		static constexpr bool has_value = !std::is_void_v<Value>;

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

			void remove(unsigned pos) noexcept {
				for (unsigned i = pos; i + 1 < used; ++i) assign_from(i, *this, i + 1);
				destroy(--used);
			}
		};

		struct internal_node : leaf_node {
			std::array<std::uint32_t, capacity + 2> children{};
			// Phase 2 can add an aggregate alongside each child count.
			std::array<std::size_t, capacity + 2> counts{};
		};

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

		struct state {
			[[no_unique_address]] Compare comp;
			node_pool<leaf_node> leaves;
			node_pool<internal_node> branches;
			std::uint32_t root = 0;
			std::size_t size = 0;

			explicit state(Compare compare) : comp(detail::move_or_copy(compare)) {}
		};

		std::unique_ptr<state> state_;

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
			else
				state_->branches.release(id);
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

		bool insert_prepared(path const &route, Key &key, mapped &value, bool assign) {
			if (route.found) {
				if constexpr (has_value)
					if (assign) {
						auto const at = route.steps[route.depth - 1];
						node(at.id).value(at.pos) = std::move(value);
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
					if (!is_leaf(id) && !child_split) ++branch(id).counts[route.steps[level - 1].pos];
					child_split = left.used > capacity;
					if (!child_split) continue;
					std::uint32_t const right_id = is_leaf(id) ? state_->leaves.take() | leaf_bit : state_->branches.take();
					auto &right = node(right_id);
					unsigned const mid = left.used / 2;
					for (unsigned i = mid + 1; i < left.used; ++i) right.construct_from(right.used++, left, i);
					if (!is_leaf(id)) {
						for (unsigned i = 0; i <= right.used; ++i) branch(right_id).children[i] = branch(id).children[mid + 1 + i];
						for (unsigned i = 0; i <= right.used; ++i) branch(right_id).counts[i] = branch(id).counts[mid + 1 + i];
					}
					std::uint32_t const parent_id = level == 1 ? state_->branches.take() : route.steps[level - 2].id;
					auto &parent = branch(parent_id);
					unsigned const pos = level == 1 ? 0 : route.steps[level - 2].pos;
					parent.open(pos);
					parent.construct_from(pos, left, mid);
					for (unsigned i = parent.used; i > pos + 1; --i) {
						parent.children[i] = parent.children[i - 1];
						parent.counts[i] = parent.counts[i - 1];
					}
					parent.children[pos] = id;
					parent.children[pos + 1] = right_id;
					while (left.used > mid) left.destroy(--left.used);
					parent.counts[pos] = total(id);
					parent.counts[pos + 1] = total(right_id);
					if (level == 1) state_->root = parent_id;
				}
			}
			++state_->size;
			return true;
		}

		void erase_path(path route) noexcept {
			auto at = route.steps[route.depth - 1];
			if (!is_leaf(at.id)) {
				// Replace an internal entry by its predecessor without comparisons.
				std::uint32_t id = branch(at.id).children[at.pos];
				while (!is_leaf(id)) {
					auto const pos = node(id).used;
					route.steps[route.depth++] = {id, pos};
					id = branch(id).children[pos];
				}
				auto const pos = node(id).used - 1;
				route.steps[route.depth++] = {id, pos};
				node(at.id).assign_from(at.pos, node(id), pos);
				at = {id, pos};
			}
			node(at.id).remove(at.pos);
			for (unsigned level = route.depth; level > 1; --level) {
				std::uint32_t const id = route.steps[level - 1].id;
				auto &nd = node(id);
				auto const up = route.steps[level - 2];
				auto &parent = branch(up.id);
				unsigned const pos = up.pos;
				parent.counts[pos] = total(id);
				if (nd.used >= minimum) continue;
				if (pos != 0 && node(parent.children[pos - 1]).used > minimum) {
					std::uint32_t const left_id = parent.children[pos - 1];
					auto &left = node(left_id);
					nd.open(0);
					nd.construct_from(0, parent, pos - 1);
					parent.assign_from(pos - 1, left, left.used - 1);
					if (!is_leaf(id)) {
						for (unsigned i = nd.used; i > 0; --i) {
							branch(id).children[i] = branch(id).children[i - 1];
							branch(id).counts[i] = branch(id).counts[i - 1];
						}
						branch(id).children[0] = branch(left_id).children[left.used];
						branch(id).counts[0] = branch(left_id).counts[left.used];
					}
					left.destroy(--left.used);
					parent.counts[pos - 1] = total(left_id);
					parent.counts[pos] = total(id);
				} else if (pos < parent.used && node(parent.children[pos + 1]).used > minimum) {
					std::uint32_t const right_id = parent.children[pos + 1];
					auto &right = node(right_id);
					nd.construct_from(nd.used++, parent, pos);
					parent.assign_from(pos, right, 0);
					if (!is_leaf(id)) {
						branch(id).children[nd.used] = branch(right_id).children[0];
						branch(id).counts[nd.used] = branch(right_id).counts[0];
						for (unsigned i = 0; i < right.used; ++i) {
							branch(right_id).children[i] = branch(right_id).children[i + 1];
							branch(right_id).counts[i] = branch(right_id).counts[i + 1];
						}
					}
					right.remove(0);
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
						for (unsigned i = 0; i <= right.used; ++i) {
							branch(left_id).children[offset + i] = branch(right_id).children[i];
							branch(left_id).counts[offset + i] = branch(right_id).counts[i];
						}
					parent.remove(separator);
					for (unsigned i = separator + 1; i <= parent.used; ++i) {
						parent.children[i] = parent.children[i + 1];
						parent.counts[i] = parent.counts[i + 1];
					}
					parent.counts[separator] = total(left_id);
					release(right_id);
				}
			}
			if (node(state_->root).used == 0) {
				std::uint32_t const old = state_->root;
				state_->root = is_leaf(old) ? 0 : branch(old).children[0];
				release(old);
			}
			--state_->size;
		}

		path select_path(std::size_t index) const noexcept {
			path route;
			std::uint32_t id = state_->root;
			for (;;) {
				if (is_leaf(id)) {
					route.steps[route.depth++] = {id, unsigned(index)};
					break;
				}
				auto const &nd = branch(id);
				unsigned pos = 0;
				while (pos < nd.used && index > nd.counts[pos]) {
					index -= nd.counts[pos] + 1;
					++pos;
				}
				route.steps[route.depth++] = {id, pos};
				if (pos < nd.used && index == nd.counts[pos]) break;
				id = nd.children[pos];
			}
			route.found = true;
			return route;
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
			requires std::default_initializable<Compare>
			: btree_map(Compare{}) {}

		/** @brief Construct an empty map with the supplied order. */
		explicit btree_map(Compare comp) : state_(std::make_unique<state>(detail::move_or_copy(comp))) {}

		/** @brief Build sorted unique entries in O(n), moving owning rvalue ranges. */
		template<std::ranges::input_range R>
			requires(has_value ? detail::key_value_entry<detail::forwarded_element_t<R>, Key, mapped> : std::convertible_to<detail::forwarded_element_t<R>, Key>)
		btree_map(sorted_unique_t, R &&entries, Compare comp = {}) : btree_map(detail::move_or_copy(comp)) {
			build_sorted(std::forward<R>(entries));
		}

		/** @brief Copy into independent pools. */
		btree_map(btree_map const &other)
			requires(std::copy_constructible<Key> && std::copy_constructible<mapped> && std::copy_constructible<Compare>)
			: state_(other.state_ ? std::make_unique<state>(other.state_->comp) : nullptr) {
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
			requires(std::copy_constructible<Key> && std::copy_constructible<mapped> && std::copy_constructible<Compare>)
		{
			if (this != &other) {
				btree_map copy(other);
				state_.swap(copy.state_);
			}
			return *this;
		}

		/** @brief Destroy old nodes and transfer ownership. */
		btree_map &operator=(btree_map &&) noexcept = default;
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
			}
		}

		/** @brief Reserve node space for n additional keys, including recycled nodes. */
		void reserve(std::size_t n) {
			atl_assert(state_ && n < leaf_bit);
			state_->leaves.ensure(n / minimum + (n != 0 ? 1 : 0));
			state_->branches.ensure(n / (std::size_t(minimum) * minimum) + (n != 0 ? 64 : 0));
		}

		/** @brief Test membership, without reading subtree counts. */
		template<detail::ordered_lookup_key<Key, Compare> Lookup = Key>
		[[nodiscard]] bool contains(Lookup const &k) const { return locate(as_lookup(k)).id != 0; }

		/** @brief Mapped value, or null; any mutation may invalidate it. */
		template<detail::ordered_lookup_key<Key, Compare> Lookup = Key, typename V = Value>
			requires(has_value && std::same_as<V, Value>)
		[[nodiscard]] V const *find(Lookup const &k) const {
			auto const at = locate(as_lookup(k));
			return at.id != 0 ? &node(at.id).value(at.pos) : nullptr;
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

		/** @brief Remove a key; true when present. Strong exception guarantee. */
		template<detail::ordered_lookup_key<Key, Compare> Lookup = Key>
		bool erase(Lookup const &k) {
			atl_assert(state_);
			auto const route = descend(as_lookup(k));
			if (!route.found) return false;
			erase_path(route);
			return true;
		}

		/** @brief Remove [lo, hi); return the number removed. */
		template<detail::ordered_lookup_key<Key, Compare> Lo = Key, detail::ordered_lookup_key<Key, Compare> Hi = Key>
		std::size_t erase(Lo const &lo, Hi const &hi) {
			atl_assert(state_);
			std::size_t const first = rank(lo), last = rank(hi);
			if (first >= last) return 0;
			for (std::size_t i = first; i < last; ++i) erase_path(select_path(first));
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
			for (auto &&e : entries) {
				auto &&element = detail::forward_element<R>(std::forward<decltype(e)>(e));
				if constexpr (has_value)
					input.emplace_back(std::get<0>(std::forward<decltype(element)>(element)), std::get<1>(std::forward<decltype(element)>(element)));
				else
					input.emplace_back(std::forward<decltype(element)>(element));
			}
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
		}
	};

	/** @brief Mapped-value-free B-tree with the same ordering operations. */
	template<typename Key, typename Compare = std::ranges::less>
	using btree_set = btree_map<Key, void, Compare>;
}
