#pragma once

/** @file
 * @brief Logarithmic convex polygon location without adaptive floating predicates.
 */
#include <atl/geometry/point.hpp>
#include <atl/geometry/polygon_core.hpp>
#include <atl/geometry/predicates_core.hpp>
#include <atl/geometry/segment_core.hpp>
#include <atl/utils/assert.hpp>
#include <concepts>
#include <cstddef>
#include <ranges>
#include <utility>

namespace atl::geometry {
	namespace detail {
		/** @brief Boundary endpoints, or a visible/nonvisible edge pair for an outside query (n >= 3). */
		struct convex_fan_location {
			containment where;
			std::size_t first;
			std::size_t last;
		};

		template<vertex_range R, sign_policy<vertex_coordinate_t<R>> Policy>
		[[nodiscard]] constexpr convex_fan_location locate_convex_fan(R &&poly, point<vertex_coordinate_t<R>> const q, Policy const p) {
			using T = vertex_coordinate_t<R>;
			std::size_t const n = std::ranges::size(poly);
			if (n == 0) return {containment::outside, 0, 0};
			auto const begin = std::ranges::begin(poly);
			auto const at = [&](std::size_t const i) -> point<T> { return detail::value_at(begin, i); };
			auto const boundary = [&](std::size_t const i, std::size_t const j) -> convex_fan_location {
				if (p.equal(at(i), q)) return {containment::boundary, i, i};
				if (p.equal(at(j), q)) return {containment::boundary, j, j};
				return {containment::boundary, i, j};
			};
			if (n == 1) return {p.equal(at(0), q) ? containment::boundary : containment::outside, 0, 0};
			if (n == 2) {
				if (atl::geometry::contains(segment<T>{at(0), at(1)}, q, p)) return boundary(0, 1);
				if (p.orientation(at(0), at(1), q) != 0) return {containment::outside, 0, 1};
				// Outside a collinear segment, ordering alone picks the nearer end.
				std::size_t const i = at(0) < at(1) ? (q < at(0) ? 0 : 1) : (q < at(1) ? 1 : 0);
				return {containment::outside, i, i};
			}
			atl_assert((atl::geometry::convexity_of(poly, p) == convexity{true, true, winding::counterclockwise}));
			int const a = p.orientation(at(0), at(1), q);
			int const b = p.orientation(at(n - 1), at(0), q);
			if (a < 0 || b < 0) {
				if (a >= 0) return {containment::outside, n - 1, 0};
				if (b >= 0) return {containment::outside, 0, n - 1};
				// Both incident edges are visible. The ray opposite q crosses the
				// fan: its sector's edge is nonvisible, without constructing that ray.
				std::size_t low = 1, high = n - 1;
				while (high - low > 1) {
					std::size_t const mid = low + (high - low) / 2;
					if (p.orientation(at(0), at(mid), q) < 0)
						low = mid;
					else
						high = mid;
				}
				return {containment::outside, 0, low};
			}
			if (a == 0 && atl::geometry::contains(segment<T>{at(0), at(1)}, q, p)) return boundary(0, 1);
			if (b == 0 && atl::geometry::contains(segment<T>{at(n - 1), at(0)}, q, p)) return boundary(n - 1, 0);
			// Last fan diagonal strictly before q; cap at n-2 so a query beyond
			// either incident edge still tests the adjacent polygon edge.
			std::size_t low = 1, high = n - 2;
			while (low < high) {
				std::size_t const mid = low + (high - low + 1) / 2;
				if (p.orientation(at(0), at(mid), q) > 0)
					low = mid;
				else
					high = mid - 1;
			}
			int const side = p.orientation(at(low), at(low + 1), q);
			if (side == 0) return boundary(low, low + 1);
			if (side < 0) return {containment::outside, low, 0};
			return {containment::inside, 0, 0};
		}
	}

	/**
	 * @brief Locates a point in a strict CCW convex polygon by orientation predicates.
	 * @param poly Vertices in CCW order, closing edge implicit; empty, point and segment inputs are legal.
	 * @param q Query in the polygon's coordinate type; braced queries are accepted.
	 * @param p Sign policy, exact by default for both integer and floating coordinates.
	 * @pre For n >= 3, strictly convex CCW with no repeated or straight vertices;
	 *      run normalized_polygon first. Asserted with convexity_of only under ATL_ASSERT.
	 * @pre Coordinates, including q, satisfy the orientation bounds: for int64,
	 *      absolute values below 2^62; floating products finite and normal unless a factor is zero.
	 * @return Outside, boundary (edge or vertex), or inside; empty inputs give outside.
	 * @complexity O(log n) time, O(1) memory; O(n) with ATL_ASSERT validation enabled.
	 */
	template<vertex_range R, sign_policy<vertex_coordinate_t<R>> Policy = exact>
	[[nodiscard]] constexpr containment contains_convex(R &&poly, point<vertex_coordinate_t<R>> const q, Policy const p = {}) {
		return detail::locate_convex_fan(std::forward<R>(poly), q, p).where;
	}

	/**
	 * @brief Convex containment with losslessly widened integer query coordinates.
	 * @pre As the polygon-coordinate overload of contains_convex.
	 * @return The query's containment class.
	 * @complexity O(log n) time, O(1) memory; O(n) under ATL_ASSERT.
	 */
	template<vertex_range R, coordinate Query, sign_policy<vertex_coordinate_t<R>> Policy = exact>
		requires std::signed_integral<Query> && std::signed_integral<vertex_coordinate_t<R>>
			  && (!std::same_as<Query, vertex_coordinate_t<R>>)
			  && (sizeof(Query) <= sizeof(vertex_coordinate_t<R>))
	[[nodiscard]] constexpr containment contains_convex(R &&poly, point<Query> const q, Policy const p = {}) {
		using T = vertex_coordinate_t<R>;
		return atl::geometry::contains_convex(std::forward<R>(poly), point<T>{T(q.x), T(q.y)}, p);
	}
}
