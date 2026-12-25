#pragma once

#include <atl/ds/static_vector.hpp>
#include <atl/geometry/circle_core.hpp>
#include <atl/geometry/detail/incircle_floating.hpp>
#include <atl/geometry/line.hpp>
#include <atl/geometry/point.hpp>
#include <atl/geometry/polygon.hpp>
#include <atl/geometry/predicates.hpp>
#include <atl/geometry/predicates_floating.hpp>
#include <atl/types/alias.hpp>
#include <atl/utils/assert.hpp>
#include <atl/utils/hash.hpp>

namespace atl::geometry {
	namespace detail {
		/** @brief Estimate an exact expansion from its most significant component down. */
		constexpr float64 circumcircle_estimate(int const length, float64 const *expansion) {
			float64 result = expansion[length - 1];
			for (int i = length - 2; i >= 0; --i)
				result = atl::geometry::detail::rounded_binary64(result + expansion[i]);
			return result;
		}

		/**
		 * @brief Circumcenter offset with exact difference, determinant and numerator expansions.
		 * @pre Non-collinear supports; expansion products normal unless zero and sums finite.
		 */
		template<coordinate T>
		[[nodiscard]] point<float64> circumcenter_offset(point<T> const origin, point<T> const b,
														 point<T> const c) {
			auto const u = atl::geometry::detail::float64_difference(origin, b);
			auto const v = atl::geometry::detail::float64_difference(origin, c);
			float64 ux[2]{0, u.x}, uy[2]{0, u.y}, vx[2]{0, v.x}, vy[2]{0, v.y};
			if constexpr (std::floating_point<T>) {
				ux[1] = atl::geometry::detail::two_diff(float64(b.x), float64(origin.x), ux[0]);
				uy[1] = atl::geometry::detail::two_diff(float64(b.y), float64(origin.y), uy[0]);
				vx[1] = atl::geometry::detail::two_diff(float64(c.x), float64(origin.x), vx[0]);
				vy[1] = atl::geometry::detail::two_diff(float64(c.y), float64(origin.y), vy[0]);
			} else {
				// Preserve subtraction before conversion, including any bits lost
				// when a widened integral difference itself exceeds 53 bits.
				using D = product_t<T>;
				ux[0] = float64(D(D(b.x) - D(origin.x)) - D(u.x));
				uy[0] = float64(D(D(b.y) - D(origin.y)) - D(u.y));
				vx[0] = float64(D(D(c.x) - D(origin.x)) - D(v.x));
				vy[0] = float64(D(D(c.y) - D(origin.y)) - D(v.y));
			}
			float64 scratch[64]{}, scaled[32]{};
			auto const product = [&](int const en, float64 const *e, int const fn,
									 float64 const *f, float64 *out) {
				return atl::geometry::detail::expansion_product(en, e, fn, f, out, scratch, scaled);
			};
			auto const lift = [&](float64 const *x, float64 const *y, float64 *out) {
				float64 xx[8]{}, yy[8]{};
				int const xn = product(2, x, 2, x, xx);
				int const yn = product(2, y, 2, y, yy);
				return atl::geometry::detail::expansion_sum(xn, xx, yn, yy, out);
			};
			auto const difference = [](int const ln, float64 const *left, int const rn,
									   float64 *right, float64 *out) {
				for (int i = 0; i < rn; ++i) right[i] = -right[i];
				return atl::geometry::detail::expansion_sum(ln, left, rn, right, out);
			};
			float64 left[64]{}, right[64]{}, determinant[16]{}, numerator[128]{};
			int const ln = product(2, ux, 2, vy, left);
			int const rn = product(2, uy, 2, vx, right);
			int const dn = difference(ln, left, rn, right, determinant);
			float64 const denominator = 2 * atl::geometry::detail::circumcircle_estimate(dn, determinant);
			float64 u2[16]{}, v2[16]{};
			int const un = lift(ux, uy, u2), vn = lift(vx, vy, v2);
			auto const quotient = [&](float64 const *p, float64 const *q) {
				int const pn = product(un, u2, 2, p, left);
				int const qn = product(vn, v2, 2, q, right);
				int const nn = difference(pn, left, qn, right, numerator);
				return atl::geometry::detail::circumcircle_estimate(nn, numerator) / denominator;
			};
			return {quotient(vy, uy), -quotient(vx, ux)};
		}
	}

	/**
	 * @brief The circle through three non-collinear points, constructed in `double`.
	 *        A vertex of the shortest edge is the origin. Coordinate differences,
	 *        the determinant and both center numerators are evaluated exactly with
	 *        expansions, then rounded before division and addition of the origin.
	 *        The center error is a few ulps on the scale of the circumradius plus
	 *        the origin magnitude, including near-collinear triples. The radius is
	 *        the maximum rounded distance from that center to the converted supports.
	 * @pre `orientation(a, b, c) != 0` (asserted with the exact policy).
	 * @pre Expansion intermediates finite, nonzero products normal; center and
	 *      divisions representable in `double`. Round-to-nearest, no unsafe reassociation.
	 * @note Center, distances and radius remain rounded constructions. Include
	 *       `circle.hpp` for this construction, including integral coordinates.
	 * @note Not constexpr (uses runtime math).
	 * @ingroup circle_geometry
	 */
	template<coordinate T>
	[[nodiscard]] circle<float64> circumcircle(point<T> const a, point<T> const b, point<T> const c) {
		atl_assert(atl::geometry::orientation(a, b, c) != 0);
		std::array vertices{a, b, c};
		auto const length2 = [](point<T> const from, point<T> const to) {
			auto const d = atl::geometry::detail::float64_difference(from, to);
			return d.x * d.x + d.y * d.y;
		};
		float64 const bc = length2(b, c);
		if (bc < length2(a, b) && bc < length2(a, c))
			std::swap(vertices[0], vertices[1]);
		auto const offset = atl::geometry::detail::circumcenter_offset(vertices[0], vertices[1], vertices[2]);
		point<float64> const center{float64(vertices[0].x) + offset.x, float64(vertices[0].y) + offset.y};
		return {center, (std::max)({atl::geometry::distance(center, atl::geometry::to_float64(a)),
									atl::geometry::distance(center, atl::geometry::to_float64(b)),
									atl::geometry::distance(center, atl::geometry::to_float64(c))})};
	}

	/**
	 * @brief The minimum enclosing circle of a non-empty point set —
	 *        Randomized incremental construction, expected O(n) with a
	 *        deterministic seeded shuffle (`atl::set_hash_seed` pins it).
	 *        The result is a `double` construction; containment in the
	 *        nested loops uses exact support predicates. The returned radius is
	 *        expanded about the rounded center to cover every converted input
	 *        within squared-distance slack `1e-12 * radius^2 + 1e-30`.
	 *        Three-support centers use exact circumcircle expansions and have
	 *        a few ulps of error on the scale of radius plus origin magnitude.
	 *        The center and covering radius remain rounded; converting large
	 *        integers or rounding a center can dominate a small radius. No recursion.
	 * @pre Floating intermediates must remain finite and nonzero products normal.
	 *      Integer inputs are converted to `double` first; differences may lose bits.
	 * @pre `size(points) >= 1` (asserted).
	 * @complexity Expected O(n) time with random order, O(n^3) worst case, O(n) heap storage.
	 *
	 * @note Not constexpr (uses runtime math or seeded random state).
	 * @ingroup circle_geometry
	 */
	template<vertex_range R>
	[[nodiscard]] circle<float64> minimum_enclosing_circle(R &&points) {
		atl_assert(std::ranges::size(points) >= 1);
		auto const first = std::ranges::begin(points);
		std::vector<point<float64>> pts;
		pts.reserve(std::ranges::size(points));
		for (auto const &q : std::ranges::subrange(first, std::ranges::end(points)))
			pts.push_back(atl::geometry::to_float64(q));
		std::mt19937_64 rng(atl::detail::hash_seed() ^ 0x0c1cc1e5eedULL);
		std::ranges::shuffle(pts, rng);

		// Rebuild decisions use the exact disk defined by its supports, never
		// its rounded center/radius. Thus a support is always covered and the
		// usual backwards analysis applies to every input: at most three
		// boundary witnesses, violation probability <= 3/i, expected O(n).
		std::array<point<float64>, 3> support{pts[0], pts[0], pts[0]};
		unsigned support_count = 1;
		auto const covers = [&](point<float64> const q) {
			if (support_count == 1) return q == support[0];
			if (support_count == 2)
				return atl::geometry::detail::dot_sign(q, support[0], q, support[1]) <= 0;
			return atl::geometry::detail::adaptive_incircle(support[0], support[1], support[2], q)
					 * atl::geometry::orientation(support[0], support[1], support[2])
				>= 0;
		};
		circle<float64> best{pts[0], 0};
		for (std::size_t i = 1; i < pts.size(); ++i) {
			if (covers(pts[i])) continue;
			support = {pts[i], pts[i], pts[i]};
			support_count = 1;
			best = {pts[i], 0};
			for (std::size_t j = 0; j < i; ++j) {
				if (covers(pts[j])) continue;
				support = {pts[i], pts[j], pts[j]};
				support_count = 2;
				best = atl::geometry::diametral_circle(pts[i], pts[j]);
				for (std::size_t k = 0; k < j; ++k) {
					if (covers(pts[k])) continue;
					// With exact containment a violating third point cannot be
					// collinear: the two fixed boundary points are extremes.
					atl_assert(atl::geometry::orientation(pts[i], pts[j], pts[k]) != 0);
					support = {pts[i], pts[j], pts[k]};
					support_count = 3;
					best = atl::geometry::circumcircle(pts[i], pts[j], pts[k]);
					best.radius = (std::max)({atl::geometry::distance(best.center, pts[i]),
											  atl::geometry::distance(best.center, pts[j]),
											  atl::geometry::distance(best.center, pts[k])});
				}
			}
		}
		// Rounding the center can also move nonsupport points outside. One
		// final linear pass certifies coverage using the same distance as the
		// support constructions, without feeding rounding back into rebuilds.
		for (auto const q : pts)
			best.radius = (std::max)(best.radius, atl::geometry::distance(best.center, q));
		return best;
	}
}
