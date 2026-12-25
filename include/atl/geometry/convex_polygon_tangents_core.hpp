#pragma once

/** @file
 * @brief Logarithmic convex polygon tangents without adaptive floating predicates.
 */
#include <atl/geometry/convex_polygon_contains_core.hpp>
#include <atl/geometry/point.hpp>
#include <atl/geometry/polygon_core.hpp>
#include <atl/geometry/predicates_core.hpp>
#include <concepts>
#include <cstddef>
#include <ranges>
#include <utility>

namespace atl::geometry {
	/** @brief Containment and endpoints of the strictly visible CCW edge chain. */
	struct convex_tangents {
		containment where; ///< Query's containment class.
		std::size_t first; ///< First visible-chain vertex, or boundary feature's first endpoint.
		std::size_t last;  ///< Last visible-chain vertex, or boundary feature's last endpoint.
	};

	/**
	 * @brief Finds the two tangent vertices from a point, with exact orientation decisions under exact.
	 * @param poly Strict CCW polygon, closing edge implicit; empty, point and segment inputs are legal.
	 * @param q Query in the polygon's coordinate type.
	 * @param p Sign policy, exact by default for integer and floating coordinates.
	 * @pre For n >= 3, strictly convex CCW with no repeated or straight vertices;
	 *      run normalized_polygon first. Asserted with convexity_of only under ATL_ASSERT.
	 * @pre Coordinates, including q, satisfy the orientation bounds: int64 absolute
	 *      values below 2^62; floating products finite and normal unless a factor is zero.
	 * @return Outside: endpoints of the CCW chain of edges with orientation < 0.
	 *      Collinear tangent edges are excluded, choosing their nearer endpoints.
	 *      Boundary: edge endpoints in CCW order, or the vertex index twice.
	 *      Inside: indices unspecified (returns 0, 0). Empty: outside, 0, 0.
	 *      One point: boundary iff equal, indices 0, 0. Segment: boundary endpoints
	 *      (a query endpoint twice); outside gives 0, 1, or the nearer endpoint
	 *      twice when collinear with the segment's line.
	 * @complexity O(log n) time, O(1) memory; O(n) with ATL_ASSERT validation enabled.
	 */
	template<vertex_range R, sign_policy<vertex_coordinate_t<R>> Policy = exact>
	[[nodiscard]] constexpr convex_tangents tangents_from(R &&poly, point<vertex_coordinate_t<R>> const q, Policy const p = {}) {
		auto const location = detail::locate_convex_fan(poly, q, p);
		std::size_t const n = std::ranges::size(poly);
		if (location.where != containment::outside || n < 3) return {location.where, location.first, location.last};
		using T = vertex_coordinate_t<R>;
		auto const begin = std::ranges::begin(poly);
		auto const next = [&](std::size_t const i) { return i == n - 1 ? 0 : i + 1; };
		auto const is_visible = [&](std::size_t const i) { return p.orientation(point<T>(detail::value_at(begin, i)), point<T>(detail::value_at(begin, next(i))), q) < 0; };
		std::size_t const visible = location.first, hidden = location.last;
		// Unwrap each arc between opposite visibility seeds. Each contains one
		// transition, even when the visible chain crosses vertex zero.
		auto const advance = [&](std::size_t const i, std::size_t const offset) {
			return offset < n - i ? i + offset : offset - (n - i);
		};
		std::size_t low = 0, high = hidden > visible ? hidden - visible : n - (visible - hidden);
		while (high - low > 1) {
			std::size_t const mid = low + (high - low) / 2;
			if (is_visible(advance(visible, mid)))
				low = mid;
			else
				high = mid;
		}
		std::size_t const last = next(advance(visible, low));
		low = 0;
		high = visible > hidden ? visible - hidden : n - (hidden - visible);
		while (high - low > 1) {
			std::size_t const mid = low + (high - low) / 2;
			if (is_visible(advance(hidden, mid)))
				high = mid;
			else
				low = mid;
		}
		return {containment::outside, advance(hidden, high), last};
	}

	/**
	 * @brief Tangent query with losslessly widened integer query coordinates.
	 * @pre As the polygon-coordinate overload of tangents_from.
	 * @return Containment and tangent or boundary endpoint indices.
	 * @complexity O(log n) time, O(1) memory; O(n) under ATL_ASSERT.
	 */
	template<vertex_range R, coordinate Query, sign_policy<vertex_coordinate_t<R>> Policy = exact>
		requires std::signed_integral<Query> && std::signed_integral<vertex_coordinate_t<R>>
			  && (!std::same_as<Query, vertex_coordinate_t<R>>)
			  && (sizeof(Query) <= sizeof(vertex_coordinate_t<R>))
	[[nodiscard]] constexpr convex_tangents tangents_from(R &&poly, point<Query> const q, Policy const p = {}) {
		using T = vertex_coordinate_t<R>;
		return atl::geometry::tangents_from(std::forward<R>(poly), point<T>{T(q.x), T(q.y)}, p);
	}
}
