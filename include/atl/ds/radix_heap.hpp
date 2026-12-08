#pragma once
#include <atl/utils/assert.hpp>
#include <array>
#include <bit>
#include <concepts>
#include <cstddef>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

namespace atl {
	/**
	 * @brief Monotone min-priority queue over integral keys; equal-key order is unspecified.
	 * @tparam Key Integral key other than bool, including signed keys.
	 * @tparam Value Movable payload; no ordering of values is required.
	 * @pre Every pushed key is at least the last popped key (asserted).
	 * @complexity Push O(1) amortized; pop O(b) amortized, b the key bit width.
	 * Retained bucket capacities use O((p + 1) b) storage for p pushes since construction.
	 */
	template<std::integral Key, std::movable Value>
		requires(!std::same_as<Key, bool>)
	class radix_heap {
		using unsigned_key = std::make_unsigned_t<Key>;
		using entry = std::pair<Key, Value>;
		static constexpr auto bits = std::numeric_limits<unsigned_key>::digits;
		std::array<std::vector<entry>, bits + 1> buckets_;
		unsigned_key last_ = 0;
		std::size_t size_ = 0;

		[[nodiscard]] static constexpr unsigned_key ordered(Key key) {
			if constexpr (std::is_signed_v<Key>)
				return unsigned_key(unsigned_key(key) ^ (unsigned_key(1) << (bits - 1)));
			else
				return key;
		}

		[[nodiscard]] constexpr std::size_t bucket(Key key) const {
			return std::size_t(std::bit_width(unsigned_key(ordered(key) ^ last_)));
		}

		[[nodiscard]] constexpr std::size_t first_bucket() const {
			std::size_t i = 0;
			while (buckets_[i].empty()) ++i;
			return i;
		}

		[[nodiscard]] constexpr std::size_t minimum(std::size_t i) const {
			std::size_t best = 0;
			for (std::size_t j = 1; j < buckets_[i].size(); ++j)
				if (buckets_[i][j].first < buckets_[i][best].first) best = j;
			return best;
		}

	public:
		using key_type = Key;	  ///< Priority type.
		using value_type = Value; ///< Payload type.
		using entry_type = entry; ///< Returned key and payload.

		/** @brief Construct an empty queue, accepting the entire key domain. */
		constexpr radix_heap() = default;

		/** @brief Whether the queue is empty. @complexity O(1). */
		constexpr bool empty() const { return size_ == 0; }

		/** @brief Number of entries, including duplicate keys and values. @complexity O(1). */
		constexpr std::size_t size() const { return size_; }

		/** @brief Insert a key and payload. @pre Key is at least the last popped key (asserted). @complexity O(1) amortized. */
		constexpr void push(Key key, Value value) {
			atl_assert(ordered(key) >= last_);
			buckets_[bucket(key)].emplace_back(key, std::move(value));
			++size_;
		}

		/** @brief Minimum key and payload, without changing the insertion bound.
		 * @pre Nonempty (asserted). @complexity O(b + k), k the first nonempty bucket's size.
		 * @return Reference invalidated by a mutating operation.
		 */
		[[nodiscard]] constexpr entry_type const &top() const {
			atl_assert(!empty());
			auto i = first_bucket();
			return i == 0 ? buckets_[0].back() : buckets_[i][minimum(i)];
		}

		/** @brief Remove and return a minimum key and payload. @pre Nonempty (asserted). @complexity O(b) amortized. */
		constexpr entry_type pop() {
			atl_assert(!empty());
			if (buckets_[0].empty()) {
				auto i = first_bucket();
				last_ = ordered(buckets_[i][minimum(i)].first);
				for (auto &e : buckets_[i]) buckets_[bucket(e.first)].push_back(std::move(e));
				buckets_[i].clear();
			}
			auto result = std::move(buckets_[0].back());
			buckets_[0].pop_back();
			--size_;
			return result;
		}

		/** @brief Empty the queue and restore the entire key domain; retain capacity. @complexity O(b + size()). */
		constexpr void clear() {
			for (auto &bucket_entries : buckets_) bucket_entries.clear();
			last_ = 0;
			size_ = 0;
		}

		/** @brief Clear for a new search; the id domain size n is unused. @complexity As clear(). */
		constexpr void reset(std::size_t n) {
			(void)n;
			clear();
		}
	};
}
