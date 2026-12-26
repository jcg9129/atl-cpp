#pragma once

/** @file
 * @brief Semi-online convex hull without adaptive floating predicates.
 */
#include <atl/geometry/convex_polygon_contains_core.hpp>
#include <atl/geometry/convex_polygon_tangents_core.hpp>
#include <atl/geometry/point.hpp>
#include <atl/geometry/polygon_core.hpp>
#include <atl/geometry/predicates_core.hpp>
#include <atl/types/alias.hpp>
#include <atl/utils/assert.hpp>
#include <algorithm>
#include <compare>
#include <concepts>
#include <cstddef>
#include <iterator>
#include <ranges>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace atl::geometry {
	namespace detail {
		template<typename Value>
		concept monotone_hull_element = is_point<Value>::value || std::same_as<Value, vertex_index>;

		// Becomes std::views::concat once atl targets C++26: lower followed
		// by the reversed upper interior, with shared endpoints emitted once.
		template<monotone_hull_element Value>
		class monotone_polygon_view : public std::ranges::view_interface<monotone_polygon_view<Value>> {
			struct state {
				std::span<Value const> lower, upper;
#ifdef ATL_ASSERT // the generation check is a diagnostic: no release-mode state or work
				std::size_t const *generation = nullptr;
				std::size_t expected = 0;
#endif

				constexpr void check() const {
#ifdef ATL_ASSERT
					atl_assert(generation == nullptr || *generation == expected);
#endif
				}

				constexpr std::size_t size() const {
					check();
					return lower.size() <= 1 ? lower.size() : lower.size() + upper.size() - 2;
				}

				constexpr Value at(std::size_t const i) const {
					atl_assert(i < size());
					check();
					return i < lower.size() ? lower[i] : upper[upper.size() - 2 - (i - lower.size())];
				}
			} state_;

		public:
			constexpr monotone_polygon_view() = default;

			constexpr monotone_polygon_view(std::span<Value const> lower, std::span<Value const> upper,
											[[maybe_unused]] std::size_t const &generation)
#ifdef ATL_ASSERT
				: state_{lower, upper, &generation, generation} {}
#else
				: state_{lower, upper} {
			}
#endif

				  class iterator {
				state state_;
				std::ptrdiff_t position_ = 0;

			public:
				using value_type = Value;
				using difference_type = std::ptrdiff_t;
				using iterator_concept = std::random_access_iterator_tag;
				using iterator_category = std::input_iterator_tag;
				constexpr iterator() = default;

				constexpr iterator(state snapshot, difference_type position) : state_(snapshot), position_(position) {}

				[[nodiscard]] constexpr Value operator*() const { return state_.at(std::size_t(position_)); }

				[[nodiscard]] constexpr Value operator[](difference_type n) const { return *(*this + n); }

				constexpr iterator &operator++() { return *this += 1; }

				constexpr iterator operator++(int) {
					auto copy = *this;
					++*this;
					return copy;
				}

				constexpr iterator &operator--() { return *this -= 1; }

				constexpr iterator operator--(int) {
					auto copy = *this;
					--*this;
					return copy;
				}

				constexpr iterator &operator+=(difference_type n) {
					state_.check();
					position_ += n;
					return *this;
				}

				constexpr iterator &operator-=(difference_type n) { return *this += -n; }

				[[nodiscard]] friend constexpr iterator operator+(iterator it, difference_type n) { return it += n; }

				[[nodiscard]] friend constexpr iterator operator+(difference_type n, iterator it) { return it += n; }

				[[nodiscard]] friend constexpr iterator operator-(iterator it, difference_type n) { return it -= n; }

				[[nodiscard]] friend constexpr difference_type operator-(iterator const &a, iterator const &b) {
					a.state_.check();
					b.state_.check();
					return a.position_ - b.position_;
				}

				[[nodiscard]] friend constexpr bool operator==(iterator const &a, iterator const &b) {
					a.state_.check();
					b.state_.check();
					return a.position_ == b.position_;
				}

				[[nodiscard]] friend constexpr auto operator<=>(iterator const &a, iterator const &b) {
					a.state_.check();
					b.state_.check();
					return a.position_ <=> b.position_;
				}
			};

			[[nodiscard]] constexpr std::size_t size() const { return state_.size(); }

			[[nodiscard]] constexpr iterator begin() const {
				state_.check();
				return {state_, 0};
			}

			[[nodiscard]] constexpr iterator end() const { return {state_, std::ptrdiff_t(size())}; }
		};
	}

	/**
	 * @brief Strict convex hull of points pushed in nondecreasing x order, with logarithmic queries.
	 * @tparam T Coordinate type.
	 * @tparam Policy Sign policy; strict convexity and query monotonicity are supported under exact.
	 * @pre For int64, all coordinates and query directions have absolute value below 2^62.
	 *      Floating input satisfies the finite, normal product bounds of exact.
	 * @note Equal x permits any y order. Duplicate positions retain their earliest insertion id.
	 *      Const queries have no mutable state and may run concurrently.
	 *      push, reserve, assignment, move and destruction invalidate all views and spans.
	 *      Generation checks catch push/reserve/assignment/move, but cannot catch destruction.
	 * @complexity Amortized O(1) push, O(h) live entries; retained capacity O(max h),
	 *      excluding explicit reserve. No history of interior points is retained.
	 */
	template<coordinate T, sign_policy<T> Policy = exact>
	class monotone_hull {
		std::vector<point<T>> lower_, upper_;
		std::vector<uint32> lower_ids_, upper_ids_;
#if defined(_MSC_VER)
		[[msvc::no_unique_address]]
#else
		[[no_unique_address]]
#endif
		Policy policy_{};
		std::size_t points_pushed_ = 0;
#ifdef ATL_ASSERT
		std::size_t generation_ = 0;
#else
		static constexpr std::size_t unchecked_generation = 0; // views keep no generation without ATL_ASSERT
#endif

		/** @brief The checked generation counter, or the release-mode constant. */
		[[nodiscard]] constexpr std::size_t const &view_generation() const noexcept {
#ifdef ATL_ASSERT
			return generation_;
#else
			return unchecked_generation;
#endif
		}

		// Counts a mutation for the view diagnostics; nothing happens without ATL_ASSERT.
		constexpr void invalidate_views() noexcept {
#ifdef ATL_ASSERT
			++generation_;
#endif
		}

		// All four allocations precede chain edits. Geometric growth keeps
		// repeated pushes amortized constant and point/id sizes synchronized.
		template<typename Value>
			requires std::same_as<Value, point<T>> || std::same_as<Value, uint32>
		static constexpr void secure_capacity(std::vector<Value> &v, std::size_t const needed) {
			if (needed > v.capacity()) v.reserve((std::max)(needed, v.capacity() + v.capacity() / 2));
		}

		constexpr std::size_t chain_end(std::vector<point<T>> const &chain, std::size_t end, point<T> const q, bool const is_upper) const {
			while (end >= 2) {
				int const turn = policy_.orientation(chain[end - 2], chain[end - 1], q);
				if (is_upper ? turn < 0 : turn > 0) break;
				--end;
			}
			return end;
		}

		static constexpr void append(std::vector<point<T>> &chain, std::vector<uint32> &ids, std::size_t const end, point<T> const q, uint32 const id) {
			chain.resize(end);
			ids.resize(end);
			chain.push_back(q);
			ids.push_back(id);
		}

		// Invalidate before moving a user policy, which itself may throw.
		static constexpr Policy &&move_policy(monotone_hull &other) noexcept {
			other.invalidate_views();
			return std::move(other.policy_);
		}

	public:
		/** @brief Creates an empty hull. @complexity O(1). */
		constexpr monotone_hull() = default;

		/** @brief Creates an empty hull using p. @param p Predicate policy. @complexity O(1). */
		constexpr explicit monotone_hull(Policy p) : policy_(std::move(p)) {}

		/** @brief Pushes a range in order. @param points Input points. @param p Predicate policy.
		 * @pre Nondecreasing x; size and coordinates satisfy push's bounds.
		 * @complexity O(n) time, O(max h) retained storage.
		 */
		template<vertex_range R>
			requires std::same_as<vertex_coordinate_t<R>, T>
		constexpr explicit monotone_hull(R &&points, Policy p = {}) : policy_(std::move(p)) {
			auto const last = std::ranges::end(points);
			for (auto it = std::ranges::begin(points); it != last; ++it) {
				point<T> const q(*it); // each element is read once, as a point<T>
				push(q);
			}
		}

		/** @brief Copies the hull; source views remain valid. @complexity O(h). */
		constexpr monotone_hull(monotone_hull const &) = default;

		/** @brief Moves the hull and invalidates source views/spans; source becomes empty. @complexity O(1). */
		constexpr monotone_hull(monotone_hull &&other) noexcept(std::is_nothrow_move_constructible_v<Policy>) : policy_(move_policy(other)) {
			lower_ = std::move(other.lower_);
			upper_ = std::move(other.upper_);
			lower_ids_ = std::move(other.lower_ids_);
			upper_ids_ = std::move(other.upper_ids_);
			points_pushed_ = std::exchange(other.points_pushed_, 0);
		}

		/** @brief Copies through a temporary; invalidates destination views/spans. @complexity O(h). */
		constexpr monotone_hull &operator=(monotone_hull const &other) {
			monotone_hull copy(other);
			return *this = std::move(copy);
		}

		/** @brief Moves and invalidates both owners' views/spans. @complexity O(h_destination). */
		constexpr monotone_hull &operator=(monotone_hull &&other) noexcept(std::is_nothrow_move_assignable_v<Policy>) {
			invalidate_views();
			if (this != &other) {
				other.invalidate_views();
				policy_ = std::move(other.policy_);
				lower_ = std::move(other.lower_);
				upper_ = std::move(other.upper_);
				lower_ids_ = std::move(other.lower_ids_);
				upper_ids_ = std::move(other.upper_ids_);
				points_pushed_ = std::exchange(other.points_pushed_, 0);
			}
			return *this;
		}

		/** @brief Destroys the owner, invalidating all views/spans without a generation diagnostic. @complexity O(h). */
		constexpr ~monotone_hull() = default;

		/**
		 * @brief Adds q, invalidating all views/spans even for duplicate or interior points.
		 * @param q Next point; any y order within an equal-x column.
		 * @pre q.x >= the preceding x; total pushes after this call < 2^32 (asserted).
		 * @pre Coordinates satisfy the class bounds (asserted magnitude checks).
		 * @note Allocations precede mutation; allocation failure preserves points, ids and push count.
		 *      Views/spans are invalidated even if allocation or a predicate throws.
		 * @complexity Amortized O(1); O(h) worst case, O(max h) retained capacity.
		 */
		constexpr void push(point<T> const q) {
			detail::check_difference_bounds(q);
			detail::check_floating_magnitude(q);
			atl_assert(points_pushed_ + uint64(1) < (uint64(1) << 32));
			atl_assert(empty() || q.x >= lower_.back().x);
			invalidate_views();
			uint32 const id = uint32(points_pushed_);
			// Compute the surviving prefixes before mutating either chain;
			// a throwing policy cannot leave only one chain updated.
			std::size_t lo = lower_.size(), up = upper_.size();
			bool should_add_low = true, should_add_up = true, has_high = false;
			point<T> high{};
			uint32 high_id = 0;
			if (!empty() && q.x == lower_.front().x) {
				if (q.y < lower_.front().y) {
					high = lower_.back();
					high_id = lower_ids_.back();
					has_high = true;
					lo = up = 0;
				} else if (q.y > lower_.back().y) {
					lo = up = 1;
				} else
					should_add_low = should_add_up = false;
			} else {
				if (!empty() && q.x == lower_.back().x) {
					high = lower_.back();
					high_id = lower_ids_.back();
					std::size_t const column = lo >= 2 && lower_[lo - 2].x == q.x ? lo - 2 : lo - 1;
					if (q.y < lower_[column].y) {
						lo = column;
						has_high = true;
					} else if (q.y > high.y)
						lo = column + 1;
					else
						should_add_low = false;
					if (q.y > upper_.back().y)
						--up;
					else
						should_add_up = false;
				}
				if (should_add_low) lo = chain_end(lower_, lo, q, false);
				if (should_add_up) up = chain_end(upper_, up, q, true);
			}
			std::size_t const lower_needed = should_add_low ? lo + 1 + std::size_t(has_high) : lo;
			std::size_t const upper_needed = should_add_up ? up + 1 + std::size_t(has_high && up == 0) : up;
			secure_capacity(lower_, lower_needed);
			secure_capacity(lower_ids_, lower_needed);
			secure_capacity(upper_, upper_needed);
			secure_capacity(upper_ids_, upper_needed);
			if (should_add_low) {
				append(lower_, lower_ids_, lo, q, id);
				if (has_high) append(lower_, lower_ids_, lower_.size(), high, high_id);
			}
			if (should_add_up) {
				append(upper_, upper_ids_, up, q, id);
				if (has_high && up == 0) append(upper_, upper_ids_, upper_.size(), high, high_id);
			}
			++points_pushed_;
		}

		/** @brief Reserves n vertices in each chain and id array; invalidates all views/spans.
		 * @param n Vertex capacity per chain. @complexity O(h + n) at most.
		 */
		constexpr void reserve(std::size_t const n) {
			invalidate_views();
			lower_.reserve(n);
			upper_.reserve(n);
			lower_ids_.reserve(n);
			upper_ids_.reserve(n);
		}

		/** @brief Number of pushes, including duplicates and interior points. @complexity O(1). */
		[[nodiscard]] constexpr std::size_t points_pushed() const { return points_pushed_; }

		/** @brief Strict hull vertex count, equal to polygon().size(). @complexity O(1). */
		[[nodiscard]] constexpr std::size_t size() const { return lower_.size() <= 1 ? lower_.size() : lower_.size() + upper_.size() - 2; }

		/** @brief Whether no point has been pushed. @complexity O(1). */
		[[nodiscard]] constexpr bool empty() const { return lower_.empty(); }

		/** @brief Upper chain left to right, including shared endpoints; invalidation as the class. @complexity O(1). */
		[[nodiscard]] constexpr std::span<point<T> const> upper() const { return upper_; }

		/** @brief Lower chain left to right, including shared endpoints; invalidation as the class. @complexity O(1). */
		[[nodiscard]] constexpr std::span<point<T> const> lower() const { return lower_; }

		/** @brief Insertion ids parallel to upper(); invalidation as the class. @complexity O(1). */
		[[nodiscard]] constexpr std::span<uint32 const> upper_ids() const { return upper_ids_; }

		/** @brief Insertion ids parallel to lower(); invalidation as the class. @complexity O(1). */
		[[nodiscard]] constexpr std::span<uint32 const> lower_ids() const { return lower_ids_; }

		/** @brief Sized random-access view yielding points by value, CCW from lexicographic minimum.
		 * @return An unspecified std::ranges::view modeling vertex_range; invalidation as the class.
		 * @complexity O(1) creation/copy, no allocation.
		 */
		[[nodiscard]] constexpr auto polygon() const noexcept { return detail::monotone_polygon_view<point<T>>(lower_, upper_, view_generation()); }

		/** @brief Sized random-access view yielding insertion ids as vertex_index values in polygon order.
		 * @return An unspecified std::ranges::view; invalidation as the class.
		 * @complexity O(1) creation/copy, no allocation.
		 */
		[[nodiscard]] constexpr auto polygon_ids() const noexcept { return detail::monotone_polygon_view<vertex_index>(lower_ids_, upper_ids_, view_generation()); }

		/** @brief Index into polygon() maximizing the dot product with direction; lexicographically smallest on ties.
		 * @param direction Nonzero support direction, with the class coordinate bounds.
		 * @pre !empty() and direction != (0,0) (asserted).
		 * @return Polygon position, mapped to an insertion id through polygon_ids().
		 * @complexity O(log h) time, O(1) space; does not invalidate views/spans.
		 */
		[[nodiscard]] constexpr std::size_t extreme(point<T> const direction) const {
			atl_assert(!empty() && (direction.x != 0 || direction.y != 0));
			detail::check_difference_bounds(direction);
			detail::check_floating_magnitude(direction);
			if (direction.y == 0) {
				if (direction.x < 0) return 0;
				return lower_.size() >= 2 && lower_[lower_.size() - 2].x == lower_.back().x ? lower_.size() - 2 : lower_.size() - 1;
			}
			bool const is_upper = direction.y > 0;
			auto const &chain = is_upper ? upper_ : lower_;
			// The perpendicular is a difference of two original-coordinate anchors.
			// No negation can overflow a narrow integer, and floating differences
			// remain inside the exact predicate instead of rounding in T first.
			point<T> const anchor_a{direction.y, 0}, anchor_b{0, direction.x};
			std::size_t low = 0, high = chain.size() - 1;
			while (low < high) {
				std::size_t const mid = low + (high - low) / 2;
				int const order = policy_.cross_sign(anchor_a, anchor_b, chain[mid], chain[mid + 1]);
				if (order < 0)
					low = mid + 1;
				else
					high = mid;
			}
			return !is_upper || low == 0 ? low : (low + 1 == upper_.size() ? lower_.size() - 1 : lower_.size() + upper_.size() - 2 - low);
		}

		/** @brief Tangents with tangents_from's degenerate and tie rules.
		 * @param q Query satisfying the class bounds. @return tangents_from(polygon(), q, policy).
		 * @pre Class coordinate bounds. @complexity O(log h), O(h) with ATL_ASSERT; no invalidation.
		 */
		[[nodiscard]] constexpr convex_tangents tangents(point<T> const q) const {
			detail::check_difference_bounds(q);
			detail::check_floating_magnitude(q);
			return atl::geometry::tangents_from(polygon(), q, policy_);
		}

		/** @brief Containment with contains_convex's degenerate and boundary rules.
		 * @param q Query satisfying the class bounds. @return contains_convex(polygon(), q, policy).
		 * @pre Class coordinate bounds. @complexity O(log h), O(h) with ATL_ASSERT; no invalidation.
		 */
		[[nodiscard]] constexpr containment contains(point<T> const q) const {
			detail::check_difference_bounds(q);
			detail::check_floating_magnitude(q);
			return atl::geometry::contains_convex(polygon(), q, policy_);
		}
	};
}
