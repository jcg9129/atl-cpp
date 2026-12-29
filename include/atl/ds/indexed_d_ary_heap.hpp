#pragma once
#include <atl/ds/detail/algebra.hpp>
#include <atl/ds/detail/move_reset.hpp>
#include <atl/types/alias.hpp>
#include <atl/utils/assert.hpp>
#include <algorithm>
#include <concepts>
#include <cstddef>
#include <functional>
#include <limits>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

namespace atl {
	/**
	 * @brief Indexed priority queue with at most one entry per id in [0, n); the top is the key that
	 *        compares before all others (the minimum with the default `std::less<>`).
	 * @tparam Key Movable priority; floating keys must not be NaN.
	 * @tparam Arity Number of children per node, at least two; defaults to four.
	 * @tparam Compare Strict weak order on keys; `std::greater<>` gives a max-heap.
	 * @complexity O(n) storage; push O(log_Arity n), pop O(Arity log_Arity n).
	 */
	template<typename Key, std::size_t Arity = 4, typename Compare = std::less<>>
		requires std::movable<Key> && (Arity >= 2) && std::strict_weak_order<Compare const &, Key const &, Key const &>
	class indexed_d_ary_heap {
		using entry = std::pair<Key, uint32>;
		static constexpr uint32 absent = uint32(-1);
		std::vector<entry> heap_;
		std::vector<uint32> position_;
		[[no_unique_address]] Compare compare_;

		[[nodiscard]] constexpr bool before(Key const &a, Key const &b) const { return std::invoke(compare_, a, b); }

		constexpr void put(std::size_t i, entry e) {
			position_[e.second] = uint32(i);
			heap_[i] = std::move(e);
		}

	public:
		/** @brief Copy the container state. */
		constexpr indexed_d_ary_heap(indexed_d_ary_heap const &) = default;

		/** @brief Copy the container state. */
		constexpr indexed_d_ary_heap &operator=(indexed_d_ary_heap const &other)
			requires(std::is_copy_constructible_v<Key> && std::is_copy_assignable_v<Key>
					 && std::is_copy_constructible_v<Compare> && std::is_copy_assignable_v<Compare>)
		{
			if (this != &other) {
				indexed_d_ary_heap copy(other);
				*this = std::move(copy);
			}
			return *this;
		}

		/** @brief Transfer storage, leaving the source valid and empty. */
		constexpr indexed_d_ary_heap(indexed_d_ary_heap &&other) noexcept(atl::detail::nothrow_keep_constructible<atl::detail::member_type<&indexed_d_ary_heap::compare_>>)
			requires(atl::detail::keep_constructible<atl::detail::member_type<&indexed_d_ary_heap::compare_>>)
			: heap_(atl::detail::take_and_reset(other.heap_)), position_(atl::detail::take_and_reset(other.position_)), compare_(atl::detail::keep_or_move(other.compare_)) {}

		/** @brief Transfer storage; self-move also leaves an empty container. */
		constexpr indexed_d_ary_heap &operator=(indexed_d_ary_heap &&other) noexcept(atl::detail::nothrow_keep_assignable<atl::detail::member_type<&indexed_d_ary_heap::compare_>>)
			requires(atl::detail::keep_assignable<atl::detail::member_type<&indexed_d_ary_heap::compare_>>)
		{
			if (this != std::addressof(other)) {
				compare_ = atl::detail::keep_or_move_for_assign(other.compare_);
			}
			atl::detail::move_and_reset(heap_, other.heap_);
			atl::detail::move_and_reset(position_, other.position_);
			return *this;
		}

		using key_type = Key;		 ///< Priority type.
		using key_compare = Compare; ///< Key order; the top compares before every other key.
		using id_type = uint32;		 ///< Id in [0, n).
		using entry_type = entry;	 ///< Returned key and id.

		/** @brief Empty queue over ids in [0, n). @pre n fits id_type (asserted). @complexity O(n). */
		constexpr explicit indexed_d_ary_heap(std::size_t n = 0, Compare compare = Compare())
			: compare_(atl::detail::move_or_copy(compare)) {
			reset(n);
		}

		/** @brief The key order. @complexity O(1). */
		[[nodiscard]] constexpr Compare const &key_comp() const & { return compare_; }

		/** @brief The comparator of an expiring queue, moved (or copied) out so it outlives the queue. */
		[[nodiscard]] constexpr Compare key_comp() && { return atl::detail::move_or_copy(compare_); }

		/** @brief A const expiring queue would hand out a dangling reference. */
		Compare const &key_comp() const && = delete;

		/** @brief Whether the queue is empty. @complexity O(1). */
		constexpr bool empty() const { return heap_.empty(); }

		/** @brief Number of present ids. @complexity O(1). */
		constexpr std::size_t size() const { return heap_.size(); }

		/** @brief Whether id is present. @pre id is in the domain (asserted). @complexity O(1). */
		[[nodiscard]] constexpr bool contains(id_type id) const {
			atl_assert(id < position_.size());
			return position_[id] != absent;
		}

		/** @brief Priority of a present id. @pre id is valid and present (asserted). @complexity O(1).
		 * @return Reference invalidated by a mutating operation.
		 */
		[[nodiscard]] constexpr Key const &key(id_type id) const {
			atl_assert(contains(id));
			return heap_[position_[id]].first;
		}

		/** @brief Insert id or move its key toward the top; keys that do not compare before the current one leave it unchanged.
		 * @pre id is in the domain (asserted). @complexity O(log_Arity n), amortized for allocation.
		 */
		constexpr void push(Key key, id_type id) {
			atl_assert(id < position_.size());
			auto i = std::size_t(position_[id]);
			if (i == absent) {
				i = heap_.size();
				heap_.emplace_back(std::move(key), id);
			} else {
				if (!before(key, heap_[i].first)) return;
				heap_[i].first = std::move(key);
			}
			auto e = std::move(heap_[i]);
			while (i && before(e.first, heap_[(i - 1) / Arity].first)) {
				put(i, std::move(heap_[(i - 1) / Arity]));
				i = (i - 1) / Arity;
			}
			put(i, std::move(e));
		}

		/** @brief Top key and id, equal-key order unspecified. @pre Nonempty (asserted). @complexity O(1).
		 * @return Reference invalidated by a mutating operation.
		 */
		[[nodiscard]] constexpr entry_type const &top() const {
			atl_assert(!empty());
			return heap_.front();
		}

		/** @brief Remove and return a top key and id. @pre Nonempty (asserted). @complexity O(Arity log_Arity n). */
		constexpr entry_type pop() {
			atl_assert(!empty());
			auto result = std::move(heap_.front());
			position_[result.second] = absent;
			if (heap_.size() == 1) {
				heap_.pop_back();
				return result;
			}
			auto e = std::move(heap_.back());
			heap_.pop_back();
			std::size_t i = 0;
			// Division bounds the multiplication even for a very large arity.
			while (i <= (heap_.size() - 1) / Arity && i * Arity + 1 < heap_.size()) {
				auto best = i * Arity + 1;
				auto end = best + (std::min)(Arity, heap_.size() - best);
				bool has_smaller_child;
				if constexpr (std::is_trivially_copyable_v<Key> && std::copyable<Key>) {
					auto best_key = heap_[best].first;
					for (auto j = best + 1; j < end; ++j) {
						auto const key = heap_[j].first;
						if (before(key, best_key)) {
							best = j;
							best_key = key;
						}
					}
					has_smaller_child = before(best_key, e.first);
				} else {
					for (auto j = best + 1; j < end; ++j)
						if (before(heap_[j].first, heap_[best].first)) best = j;
					has_smaller_child = before(heap_[best].first, e.first);
				}
				if (!has_smaller_child) break;
				put(i, std::move(heap_[best]));
				i = best;
			}
			put(i, std::move(e));
			return result;
		}

		/** @brief Empty the queue, retaining its id domain and capacity. @complexity O(size()). */
		constexpr void clear() {
			for (auto const &e : heap_) position_[e.second] = absent;
			heap_.clear();
		}

		/** @brief Empty the queue and set the id domain to [0, n). @pre n fits id_type (asserted). @complexity O(size()) for an unchanged domain, otherwise O(n + size()). */
		constexpr void reset(std::size_t n) {
			atl_assert(n <= (std::numeric_limits<id_type>::max)());
			if (n == position_.size())
				clear();
			else {
				// mark every id absent first: if the new table cannot be allocated, the
				// queue is empty over its old domain instead of keeping stale positions
				clear();
				position_.assign(n, absent);
			}
		}
	};
}
