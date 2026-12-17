#pragma once
#include <atl/graph/concepts.hpp>
#include <atl/types/alias.hpp>
#include <atl/utils/assert.hpp>
#include <atl/utils/counting_sort.hpp>
#include <algorithm>
#include <compare>
#include <cstddef>
#include <iterator>
#include <limits>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace atl::graph {
	/**
	 * @brief Disjoint vertex lists ("groups") in one flat array: group `g` is
	 *        `members[offsets[g] .. offsets[g + 1])`. The same layout as a
	 *        @ref atl::graph::csr row table, minus the graph interface — at most two allocations
	 *        independent of the number of groups.
	 * @pre Public arrays preserve the stated offsets invariant; group slices
	 * are invalidated by copy assignment, reallocation or destruction of members storage,
	 * and mutations that destroy or replace their elements, even if the allocation is reused.
	 */
	struct vertex_groups {
		std::vector<uint32> offsets{0}; ///< `count() + 1` non-decreasing entries starting at 0; empty allowed only with empty members
		std::vector<vertex_id> members; ///< all groups back to back; `offsets.back() == members.size()` when offsets is nonempty

		/** @brief Empty groups with an initial zero offset. */
		constexpr vertex_groups() = default;

		/** @brief Own the flat group arrays, which obey the offsets invariant. */
		constexpr vertex_groups(std::vector<uint32> group_offsets, std::vector<vertex_id> group_members)
			: offsets(std::move(group_offsets)), members(std::move(group_members)) {}

		/** @brief Independent copy of both arrays. */
		constexpr vertex_groups(vertex_groups const &) = default;

		/** @brief Transfer the arrays, leaving the source empty. */
		constexpr vertex_groups(vertex_groups &&other) noexcept
			: offsets(std::move(other.offsets)), members(std::move(other.members)) {
			other.offsets.clear();
			other.members.clear();
		}

		/** @brief Copy with the basic exception guarantee; failure leaves empty groups.
		 * Invalidates spans into members, even when its allocation is reused.
		 */
		constexpr vertex_groups &operator=(vertex_groups const &other) {
			if (this == std::addressof(other)) return *this;
			try {
				offsets = other.offsets;
				members = other.members;
			} catch (...) {
				offsets.clear();
				members.clear();
				throw;
			}
			return *this;
		}

		/** @brief Transfer the storage, leaving both source arrays empty. */
		constexpr vertex_groups &operator=(vertex_groups &&other) noexcept {
			if (this == std::addressof(other)) return *this;
			offsets = std::move(other.offsets);
			members = std::move(other.members);
			other.offsets.clear();
			other.members.clear();
			return *this;
		}

		/** @brief Number of groups. */
		[[nodiscard]] constexpr std::size_t count() const noexcept { return offsets.empty() ? 0 : offsets.size() - 1; }

		/** @brief Number of groups, as for a sized range. */
		[[nodiscard]] constexpr std::size_t size() const noexcept { return count(); }

		/** @brief Whether there are no groups. */
		[[nodiscard]] constexpr bool empty() const noexcept { return size() == 0; }

		/** @brief Random-access iterator yielding read-only group spans by value.
		 * @pre Arithmetic and comparisons use positions in the same owner.
		 * Iterators are invalidated by mutation or destruction of the owner.
		 */
		struct iterator {
			using value_type = std::span<vertex_id const>;			  ///< A borrowed group slice.
			using difference_type = std::ptrdiff_t;					  ///< Signed group distance.
			using iterator_concept = std::random_access_iterator_tag; ///< C++20 iterator category.
			using iterator_category = std::input_iterator_tag;		  ///< Dereference returns a value.

			vertex_groups const *owner = nullptr; ///< Owning range, which must outlive the iterator.
			difference_type position = 0;		  ///< Position in the owner's group table.

			/** @brief Read the current group. */
			[[nodiscard]] constexpr value_type operator*() const { return (*owner)[std::size_t(position)]; }

			/** @brief Read a group at relative position @p n. */
			[[nodiscard]] constexpr value_type operator[](difference_type n) const { return *(*this + n); }

			/** @brief Advance one group. */
			constexpr iterator &operator++() {
				++position;
				return *this;
			}

			/** @brief Advance one group, returning the old position. */
			constexpr iterator operator++(int) {
				auto old = *this;
				++*this;
				return old;
			}

			/** @brief Retreat one group. */
			constexpr iterator &operator--() {
				--position;
				return *this;
			}

			/** @brief Retreat one group, returning the old position. */
			constexpr iterator operator--(int) {
				auto old = *this;
				--*this;
				return old;
			}

			/** @brief Advance by @p n groups. */
			constexpr iterator &operator+=(difference_type n) {
				position += n;
				return *this;
			}

			/** @brief Retreat by @p n groups. */
			constexpr iterator &operator-=(difference_type n) {
				position -= n;
				return *this;
			}

			/** @brief Offset an iterator. */
			friend constexpr iterator operator+(iterator it, difference_type n) { return it += n; }

			/** @brief Offset an iterator. */
			friend constexpr iterator operator+(difference_type n, iterator it) { return it += n; }

			/** @brief Offset an iterator backwards. */
			friend constexpr iterator operator-(iterator it, difference_type n) { return it -= n; }

			/** @brief Signed distance in groups. */
			friend constexpr difference_type operator-(iterator a, iterator b) { return a.position - b.position; }

			/** @brief Compare positions within the same owner. */
			friend constexpr auto operator<=>(iterator const &, iterator const &) = default;
		};

		/** @brief Iterator to the first group. */
		[[nodiscard]] constexpr iterator begin() const noexcept { return {this, 0}; }

		/** @brief Iterator past the last group. */
		[[nodiscard]] constexpr iterator end() const noexcept { return {this, std::ptrdiff_t(size())}; }

		/** @brief The vertices of group @p g. @pre `g < count()` */
		[[nodiscard]] constexpr std::span<vertex_id const> operator[](std::size_t g) const {
			atl_assert(g < count());
			return std::span<vertex_id const>(members).subspan(offsets[g], offsets[g + 1] - offsets[g]);
		}
	};

	/**
	 * @brief A partition of the vertices into bounded component ids plus
	 *        read-only conveniences over it — the result shape shared by the
	 *        connectivity algorithms (@ref atl::graph::scc,
	 *        @ref atl::graph::two_edge_connected_components).
	 *
	 * Whether ids are dense or carry an order is each algorithm's promise:
	 * see the returning function.
	 */
	struct vertex_partition {
		std::vector<uint32> component; ///< component id per vertex, in `[0, count())`

		/** @brief Empty partition with zero vertices and zero components. */
		constexpr vertex_partition() = default;

		/**
		 * @brief Wraps @p component_ids, whose ids lie in `[0, component_count)`; unused ids are allowed.
		 * @pre Vertex and component counts fit `uint32`; `component_count + 1` fits `size_t`.
		 * Every id is `< component_count` (an O(n) scan, run only under `ATL_ASSERT`)
		 */
		constexpr vertex_partition(std::vector<uint32> component_ids, std::size_t component_count)
			: component(std::move(component_ids)), count_(component_count) {
			atl_assert(component.size() <= none && component_count <= none
					   && component_count < (std::numeric_limits<std::size_t>::max)());
			atl_assert(std::ranges::all_of(component, [component_count](uint32 c) { return c < component_count; }));
		}

		/** @brief Independent copy. */
		constexpr vertex_partition(vertex_partition const &) = default;

		/** @brief Transfer ownership, leaving the source empty. */
		constexpr vertex_partition(vertex_partition &&other) noexcept
			: component(std::move(other.component)), count_(std::exchange(other.count_, 0)) { other.component.clear(); }

		/** @brief Copy with the basic exception guarantee; failure leaves an empty partition. */
		constexpr vertex_partition &operator=(vertex_partition const &other) {
			if (this == std::addressof(other)) return *this;
			try {
				component = other.component;
				count_ = other.count_;
			} catch (...) {
				component.clear();
				count_ = 0;
				throw;
			}
			return *this;
		}

		/** @brief Transfer ownership, leaving the source empty. */
		constexpr vertex_partition &operator=(vertex_partition &&other) noexcept {
			if (this == std::addressof(other)) return *this;
			component = std::move(other.component);
			other.component.clear();
			count_ = std::exchange(other.count_, 0);
			return *this;
		}

		/** @brief Number of components; invariant `component[v] < count()` for every v. */
		[[nodiscard]] constexpr std::size_t count() const noexcept { return count_; }

		/** @brief Whether two vertices share a component.
		 * @pre Both ids are below `component.size()` (asserted). @complexity O(1)
		 */
		[[nodiscard]] constexpr bool same(vertex_id u, vertex_id v) const {
			atl_assert(u < component.size() && v < component.size());
			return component[u] == component[v];
		}

		/**
		 * @brief The vertices of every component, bucketed by id and ascending within a
		 *        component, as one flat array of read-only spans (no per-component
		 *        allocation). @complexity O(n + count())
		 */
		[[nodiscard]] constexpr vertex_groups groups() const {
			vertex_groups out{std::vector<uint32>(count() + 1), std::vector<vertex_id>(component.size())};
			atl::detail::bucket_by_key(
				count(), [&](std::size_t v) { return std::size_t(component[v]); }, out.offsets, out.members);
			return out;
		}

	private:
		// Storing the count avoids a scan of component on every query.
		std::size_t count_ = 0;
	};
}
