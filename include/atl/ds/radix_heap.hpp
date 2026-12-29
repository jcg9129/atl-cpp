#pragma once
#include <atl/config.hpp>
#include <atl/ds/detail/move_reset.hpp>
#include <atl/utils/assert.hpp>
#include <algorithm>
#include <array>
#include <bit>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

namespace atl {
	namespace detail {
		/** @brief An unqualified non-Boolean integer or a supported IEEE binary floating key. */
		template<typename Key>
		concept radix_key = std::same_as<Key, std::remove_cv_t<Key>> && ((std::integral<Key> && !std::same_as<Key, bool>) || (std::floating_point<Key> && std::numeric_limits<Key>::is_iec559 && std::numeric_limits<Key>::radix == 2 && ((sizeof(Key) == sizeof(std::uint32_t) && std::numeric_limits<Key>::digits == 24 && std::numeric_limits<Key>::max_exponent == 128) || (sizeof(Key) == sizeof(std::uint64_t) && std::numeric_limits<Key>::digits == 53 && std::numeric_limits<Key>::max_exponent == 1024))));
	}

	/**
	 * @brief Monotone min-priority queue; equal-key order is unspecified.
	 * @tparam Key Unqualified integral other than bool, or IEEE binary floating type of 32 or 64 bits.
	 * Floating keys must not be NaN; signed zeros compare equal.
	 * @tparam Value Movable payload; no ordering of values is required.
	 * @pre Every pushed key is at least the last popped key (asserted).
	 * @complexity For p pushes, O(pb) total redistribution work, b the key bit width,
	 * even for prefixes leaving entries queued. Push insertion work is O(1) amortized.
	 * Charging O(b) per pop assumes a sequence that drains the queue.
	 * Retained bucket capacities use O((p + 1) b) storage for p pushes since construction,
	 * even after draining or clear/reset; destroying or replacing the heap releases them.
	 */
	template<detail::radix_key Key, std::movable Value>
	class radix_heap {
		using unsigned_key = std::make_unsigned_t<std::conditional_t<std::integral<Key>, Key,
																	 std::conditional_t<sizeof(Key) == sizeof(std::uint32_t), std::uint32_t, std::uint64_t>>>;
		using entry = std::pair<Key, Value>;
		static constexpr auto bits = std::numeric_limits<unsigned_key>::digits;
		std::array<std::vector<entry>, bits + 1> buckets_;
		std::array<unsigned_key, bits + 1> minimum_ = [] {
			std::array<unsigned_key, bits + 1> result{};
			result.fill((std::numeric_limits<unsigned_key>::max)());
			return result;
		}();
		unsigned_key occupied_ = 0;
		unsigned_key last_ = 0;
		std::size_t size_ = 0;

		[[nodiscard]] static constexpr unsigned_key ordered(Key key) {
			if constexpr (std::floating_point<Key>) {
				auto raw = std::bit_cast<unsigned_key>(key == 0 ? Key(0) : key);
				auto sign = unsigned_key(1) << (bits - 1);
				return (raw & sign) != 0 ? unsigned_key(~raw) : unsigned_key(raw ^ sign);
			} else if constexpr (std::is_signed_v<Key>)
				return unsigned_key(unsigned_key(key) ^ (unsigned_key(1) << (bits - 1)));
			else
				return key;
		}

		[[nodiscard]] constexpr std::size_t bucket(Key key) const {
			return std::size_t(std::bit_width(unsigned_key(ordered(key) ^ last_)));
		}

		[[nodiscard]] constexpr std::size_t first_bucket() const {
			return buckets_[0].empty() ? std::size_t(std::countr_zero(occupied_)) + 1 : 0;
		}

		/**
		 * @brief Undo a redistribution of bucket @p i that failed to allocate after
		 *        processing its first @p done entries, restoring the insertion bound
		 *        @p previous_last.
		 *
		 * The lower buckets were empty before, so they hold exactly the entries moved
		 * so far. Dropping the processed prefix (moved-from or rejected entries) frees
		 * room for them in bucket @p i, so the restore does not allocate.
		 */
		ATL_COLD_NOINLINE constexpr void undo_redistribution(std::size_t i, std::size_t done, unsigned_key previous_last) {
			auto &home = buckets_[i];
			home.erase(home.begin(), home.begin() + static_cast<std::ptrdiff_t>(done));
			for (std::size_t j = 0; j < i; ++j) {
				for (auto &e : buckets_[j]) home.push_back(std::move(e));
				buckets_[j].clear();
				minimum_[j] = (std::numeric_limits<unsigned_key>::max)();
				if (j != 0) occupied_ &= unsigned_key(~(unsigned_key(1) << (j - 1)));
			}
			last_ = previous_last;
			minimum_[i] = (std::numeric_limits<unsigned_key>::max)();
			for (auto const &e : home) minimum_[i] = (std::min)(minimum_[i], ordered(e.first));
			if (home.empty()) occupied_ &= unsigned_key(~(unsigned_key(1) << (i - 1)));
		}

		[[nodiscard]] constexpr std::size_t minimum(std::size_t i) const {
			std::size_t best = 0;
			for (std::size_t j = 1; j < buckets_[i].size(); ++j)
				if (buckets_[i][j].first < buckets_[i][best].first) best = j;
			return best;
		}

	public:
		/** @brief Copy the container state. */
		constexpr radix_heap(radix_heap const &) = default;

		/** @brief Copy the container state. */
		constexpr radix_heap &operator=(radix_heap const &other)
			requires(std::is_copy_constructible_v<Value> && std::is_copy_assignable_v<Value>)
		{
			if (this != &other) {
				radix_heap copy(other);
				*this = std::move(copy);
			}
			return *this;
		}

		/** @brief Transfer storage, leaving the source valid and empty. */
		constexpr radix_heap(radix_heap &&other) noexcept(std::is_nothrow_move_constructible_v<atl::detail::member_type<&radix_heap::minimum_>>)
			: buckets_(atl::detail::take_and_reset(other.buckets_)), minimum_(std::move(other.minimum_)), occupied_(atl::detail::take_and_reset(other.occupied_)), last_(atl::detail::take_and_reset(other.last_)), size_(atl::detail::take_and_reset(other.size_)) { other.minimum_.fill((std::numeric_limits<unsigned_key>::max)()); }

		/** @brief Transfer storage; self-move also leaves an empty container. */
		constexpr radix_heap &operator=(radix_heap &&other) noexcept(std::is_nothrow_move_assignable_v<atl::detail::member_type<&radix_heap::minimum_>>) {
			if (this != std::addressof(other)) {
				minimum_ = std::move(other.minimum_);
			}
			atl::detail::move_and_reset(buckets_, other.buckets_);
			atl::detail::move_and_reset(occupied_, other.occupied_);
			atl::detail::move_and_reset(last_, other.last_);
			atl::detail::move_and_reset(size_, other.size_);
			other.minimum_.fill((std::numeric_limits<unsigned_key>::max)());
			return *this;
		}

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
		ATL_ALWAYS_INLINE constexpr void push(Key key, Value value) {
			if constexpr (std::floating_point<Key>) atl_assert(key == key);
			atl_assert(ordered(key) >= last_);
			auto i = bucket(key);
			buckets_[i].emplace_back(key, std::move(value));
			minimum_[i] = (std::min)(minimum_[i], ordered(key));
			if (i != 0) occupied_ |= unsigned_key(unsigned_key(1) << (i - 1));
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

		/** @brief Remove and return a minimum key and payload. @pre Nonempty (asserted). @complexity O(b) amortized for draining sequences; otherwise see the aggregate class bound. */
		constexpr entry_type pop() {
			atl_assert(!empty());
			if (buckets_[0].empty()) {
				auto i = first_bucket();
				if (buckets_[i].size() == 1) {
					auto result = std::move(buckets_[i].back());
					buckets_[i].pop_back();
					minimum_[i] = (std::numeric_limits<unsigned_key>::max)();
					occupied_ &= unsigned_key(~(unsigned_key(1) << (i - 1)));
					last_ = ordered(result.first);
					--size_;
					return result;
				}
				auto const previous_last = last_;
				last_ = minimum_[i];
				std::size_t done = 0;
				try {
					for (auto &e : buckets_[i]) {
						auto j = bucket(e.first);
						minimum_[j] = (std::min)(minimum_[j], ordered(e.first));
						if (j != 0) occupied_ |= unsigned_key(unsigned_key(1) << (j - 1));
						buckets_[j].push_back(std::move(e));
						++done;
					}
				} catch (std::bad_alloc const &) {
					undo_redistribution(i, done, previous_last);
					throw;
				}
				buckets_[i].clear();
				minimum_[i] = (std::numeric_limits<unsigned_key>::max)();
				occupied_ &= unsigned_key(~(unsigned_key(1) << (i - 1)));
			}
			auto result = std::move(buckets_[0].back());
			buckets_[0].pop_back();
			--size_;
			return result;
		}

		/** @brief Discard rejected entries and extract the next accepted minimum, or nullopt.
		 * Discarded bucket minima may advance the insertion bound as extraction does.
		 * @complexity O(pb) aggregate redistribution for p pushes, plus predicate calls;
		 * predicates may also run on retained entries.
		 */
		template<typename Predicate>
			requires std::predicate<Predicate &, entry_type const &>
		ATL_ALWAYS_INLINE constexpr std::optional<entry_type> pop_valid(Predicate accepts) {
			while (!empty()) {
				if (buckets_[0].empty()) {
					auto i = first_bucket();
					auto const previous_last = last_;
					last_ = minimum_[i];
					std::size_t done = 0;
					try {
						for (auto &e : buckets_[i]) {
							if (!static_cast<bool>(std::invoke(accepts, std::as_const(e)))) {
								--size_;
								++done;
								continue;
							}
							auto j = bucket(e.first);
							minimum_[j] = (std::min)(minimum_[j], ordered(e.first));
							if (j != 0) occupied_ |= unsigned_key(unsigned_key(1) << (j - 1));
							buckets_[j].push_back(std::move(e));
							++done;
						}
					} catch (std::bad_alloc const &) {
						undo_redistribution(i, done, previous_last);
						throw;
					}
					buckets_[i].clear();
					minimum_[i] = (std::numeric_limits<unsigned_key>::max)();
					occupied_ &= unsigned_key(~(unsigned_key(1) << (i - 1)));
					continue;
				}
				auto result = std::move(buckets_[0].back());
				buckets_[0].pop_back();
				--size_;
				if (std::invoke(accepts, std::as_const(result))) return result;
			}
			return std::nullopt;
		}

		/** @brief Empty the queue and restore the entire key domain; retain capacity. @complexity O(b + size()). */
		constexpr void clear() {
			for (auto &bucket_entries : buckets_) bucket_entries.clear();
			minimum_.fill((std::numeric_limits<unsigned_key>::max)());
			occupied_ = 0;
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
