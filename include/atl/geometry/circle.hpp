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
		/**
		 * @brief Concentric inner/outer disks filtering exact support containment.
		 * Use r=rounded_distance(center, one support), independently of the
		 * public covering radius. With u=2^-53, the per-coordinate center
		 * bound 16u*(R+M) and R<=|center-exact_center|+r/(1-4u) imply
		 * center error in norm <=32u*(r+M). The diameter construction obeys
		 * the same bound. The rounded support distance then gives
		 * |r-R| <=40u*(r+M). Thus 128u*(r+M) safely bounds the sum of center
		 * and radius errors, including rounding of this bound. Squared
		 * distances have relative error <=gamma(4); the additional 16u factors
		 * cover that error and all rounding of the cached endpoints. Queries
		 * strictly between the endpoints must use the exact support predicate.
		 */
		struct enclosing_circle_filter {
			point<float64> center{};								   ///< Rounded support-circle center.
			float64 inner2{};										   ///< Strictly below this squared distance implies inside.
			float64 outer2 = std::numeric_limits<float64>::infinity(); ///< Strictly above implies outside.

			/** @brief A point disk; zero rounded distances defer to exact identity. */
			explicit enclosing_circle_filter(point<float64> const support) : center(support), outer2(0) {}

			/** @brief Cache a constructed center, one support, and maximum support magnitude M. */
			enclosing_circle_filter(point<float64> const rounded_center, point<float64> const support, float64 const magnitude) : center(rounded_center) {
				float64 const radius = atl::geometry::distance(center, support);
				float64 const error = 0x1p-46 * (radius + magnitude);
				float64 const inner = (std::max)(0.0, radius - error), outer = radius + error;
				float64 const upper = (outer * outer) * (1 + 0x1p-49);
				if (std::isnormal(upper)) {
					inner2 = (inner * inner) * (1 - 0x1p-49);
					outer2 = upper;
				}
			}

			/** @brief Return +1 inside, -1 outside, or zero when exact evaluation is needed. */
			[[nodiscard]] int classify(point<float64> const q) const {
				float64 const d2 = atl::geometry::squared_distance(center, q);
				return d2 < inner2 ? 1 : d2 > outer2 ? -1
													 : 0;
			}
		};

		/** @brief Resolve only the uncertain band, keeping exact predicates out of the scan loops. */
		[[nodiscard]] ATL_COLD_NOINLINE inline bool enclosing_circle_covers_exact(std::array<point<float64>, 3> const &support,
																				  unsigned const support_count, point<float64> const q) {
			if (support_count == 1) return q == support[0];
			if (support_count == 2)
				return atl::geometry::detail::dot_sign(q, support[0], q, support[1]) <= 0;
			return atl::geometry::detail::adaptive_incircle(support[0], support[1], support[2], q)
					 * atl::geometry::orientation(support[0], support[1], support[2])
				>= 0;
		}

		/** @brief Estimate an exact expansion from its most significant component down. */
		constexpr float64 circumcircle_estimate(int const length, float64 const *expansion) {
			float64 result = expansion[length - 1];
			for (int i = length - 2; i >= 0; --i)
				result = atl::geometry::detail::rounded_binary64(result + expansion[i]);
			return result;
		}

		/**
		 * @brief Floating disk clipping using exact difference and degree-four expansions.
		 * @pre Finite intermediates with representable exact residuals, including
		 *      subtraction tails and degree-four products; see geometry.md,
		 *      "Floating expansion bounds", for a sufficient lower bound and input
		 *      envelope. Normal principal products alone are insufficient.
		 */
		template<coordinate T>
			requires std::floating_point<T>
		struct disk_edge_construction<T> {
			/**
			 * @brief Make exact clipping decisions, then use foot numerators rounded
			 * from exact values, within a few ulps, before division. Expansion estimates
			 * are not guaranteed correctly rounded.
			 */
			[[nodiscard]] static disk_edge_frame make(circle<T> const c, point<T> const from, point<T> const to) {
				float64 ax[2]{}, ay[2]{}, bx[2]{}, by[2]{}, dx[2]{}, dy[2]{};
				ax[1] = atl::geometry::detail::two_diff(float64(from.x), float64(c.center.x), ax[0]);
				ay[1] = atl::geometry::detail::two_diff(float64(from.y), float64(c.center.y), ay[0]);
				bx[1] = atl::geometry::detail::two_diff(float64(to.x), float64(c.center.x), bx[0]);
				by[1] = atl::geometry::detail::two_diff(float64(to.y), float64(c.center.y), by[0]);
				dx[1] = atl::geometry::detail::two_diff(float64(to.x), float64(from.x), dx[0]);
				dy[1] = atl::geometry::detail::two_diff(float64(to.y), float64(from.y), dy[0]);
				float64 scratch[512]{}, scaled[32]{};
				auto const product = [&](int const en, float64 const *e, int const fn, float64 const *f, float64 *out) {
					return atl::geometry::detail::expansion_product(en, e, fn, f, out, scratch, scaled);
				};
				auto const difference = [](int const ln, float64 const *left, int const rn, float64 *right, float64 *out) {
					for (int i = 0; i < rn; ++i) right[i] = -right[i];
					return atl::geometry::detail::expansion_sum(ln, left, rn, right, out);
				};
				auto const bilinear = [&](float64 const *ux, float64 const *uy, float64 const *vx, float64 const *vy,
										  bool const subtract, float64 *out) {
					float64 left[8]{}, right[8]{};
					int const ln = product(2, ux, 2, vx, left), rn = product(2, uy, 2, vy, right);
					if (subtract) return difference(ln, left, rn, right, out);
					return atl::geometry::detail::expansion_sum(ln, left, rn, right, out);
				};
				auto const estimate = [](int const n, float64 const *e) {
					return atl::geometry::detail::circumcircle_estimate(n, e);
				};
				float64 determinant[16]{}, dot[16]{}, length2[16]{}, start_dot[16]{}, end_dot[16]{};
				int const kn = bilinear(ax, ay, by, bx, true, determinant);
				int const dn = bilinear(ax, ay, bx, by, false, dot);
				int const ln = bilinear(dx, dy, dx, dy, false, length2);
				int const sn = bilinear(ax, ay, dx, dy, false, start_dot);
				int const en = bilinear(bx, by, dx, dy, false, end_dot);
				float64 radius2[2]{}, start2[16]{}, end2[16]{}, start_gap[18]{}, end_gap[18]{};
				radius2[1] = atl::geometry::detail::two_product(float64(c.radius), float64(c.radius), radius2[0]);
				int const an = bilinear(ax, ay, ax, ay, false, start2), bn = bilinear(bx, by, bx, by, false, end2);
				float64 negative_radius2[2]{-radius2[0], -radius2[1]};
				int const agn = atl::geometry::detail::expansion_sum(an, start2, 2, negative_radius2, start_gap);
				int const bgn = atl::geometry::detail::expansion_sum(bn, end2, 2, negative_radius2, end_gap);
				disk_edge_frame out{{estimate(2, ax), estimate(2, ay)}, {estimate(2, bx), estimate(2, by)}, {}, {}, estimate(kn, determinant), estimate(dn, dot), start_gap[agn - 1] <= 0, end_gap[bgn - 1] <= 0, false};
				if (length2[ln - 1] == 0) return out;
				if (out.inside_a && out.inside_b) return out;
				float64 left[64]{}, right[512]{}, discriminant[576]{};
				int const leftn = product(ln, length2, 2, radius2, left);
				int const rightn = product(kn, determinant, kn, determinant, right);
				int const zn = difference(leftn, left, rightn, right, discriminant);
				if (discriminant[zn - 1] <= 0 || (start_gap[agn - 1] >= 0 && start_dot[sn - 1] >= 0)
					|| (end_gap[bgn - 1] >= 0 && end_dot[en - 1] <= 0)) return out;
				float64 const denominator = estimate(ln, length2);
				int const nx = product(kn, determinant, 2, dy, left);
				float64 const foot_x = estimate(nx, left) / denominator;
				int const ny = product(kn, determinant, 2, dx, left);
				float64 const foot_y = -estimate(ny, left) / denominator;
				float64 const half = std::sqrt(estimate(zn, discriminant)) / denominator;
				point<float64> const offset{half * estimate(2, dx), half * estimate(2, dy)};
				out.enter = out.inside_a ? out.a : point<float64>{foot_x - offset.x, foot_y - offset.y};
				out.leave = out.inside_b ? out.b : point<float64>{foot_x + offset.x, foot_y + offset.y};
				out.clipped = true;
				return out;
			}
		};

		/**
		 * @brief Circumcenter offset with exact difference, determinant and numerator expansions.
		 * @pre Non-collinear supports; finite expansion intermediates with
		 *      representable residuals, as in geometry.md, "Floating expansion bounds".
		 */
		template<coordinate T>
			requires std::floating_point<T>
		struct circumcenter_construction<T> {
			/** @brief Whether BC is uniquely shortest, comparing exact squared-length expansions. */
			[[nodiscard]] ATL_COLD_NOINLINE static bool opposite_edge_shortest(point<T> const a, point<T> const b, point<T> const c) {
				auto const length2 = [](point<T> const from, point<T> const to, float64 *out) {
					float64 x[2]{}, y[2]{}, xx[8]{}, yy[8]{}, scratch[8]{}, scaled[4]{};
					x[1] = atl::geometry::detail::two_diff(float64(to.x), float64(from.x), x[0]);
					y[1] = atl::geometry::detail::two_diff(float64(to.y), float64(from.y), y[0]);
					int const xn = atl::geometry::detail::expansion_product(2, x, 2, x, xx, scratch, scaled);
					int const yn = atl::geometry::detail::expansion_product(2, y, 2, y, yy, scratch, scaled);
					return atl::geometry::detail::expansion_sum(xn, xx, yn, yy, out);
				};
				float64 bc[16]{}, other[16]{}, difference[32]{};
				int const bcn = length2(b, c, bc);
				for (auto const q : {b, c}) {
					int const n = length2(a, q, other);
					for (int i = 0; i < n; ++i) other[i] = -other[i];
					int const dn = atl::geometry::detail::expansion_sum(bcn, bc, n, other, difference);
					if (difference[dn - 1] >= 0) return false;
				}
				return true;
			}

			/** @brief Floating center offset from exact expansions. */
			[[nodiscard]] ATL_COLD_NOINLINE static point<float64> offset(point<T> const origin, point<T> const b,
																		 point<T> const c) {
				atl_assert(atl::geometry::orientation(origin, b, c) != 0);
				auto const u = atl::geometry::detail::float64_difference(origin, b);
				auto const v = atl::geometry::detail::float64_difference(origin, c);
				float64 ux[2]{0, u.x}, uy[2]{0, u.y}, vx[2]{0, v.x}, vy[2]{0, v.y};
				ux[1] = atl::geometry::detail::two_diff(float64(b.x), float64(origin.x), ux[0]);
				uy[1] = atl::geometry::detail::two_diff(float64(b.y), float64(origin.y), uy[0]);
				vx[1] = atl::geometry::detail::two_diff(float64(c.x), float64(origin.x), vx[0]);
				vy[1] = atl::geometry::detail::two_diff(float64(c.y), float64(origin.y), vy[0]);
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
		};
	}

	/**
	 * @brief The minimum enclosing circle of a non-empty point set —
	 *        Randomized incremental construction, expected O(n) with a
	 *        deterministic seeded shuffle (`atl::set_hash_seed` pins it).
	 *        The result is a `double` construction; containment in the
	 *        nested loops uses exact support predicates. The returned radius is
	 *        expanded about the rounded center so the returned circle contains
	 *        every input converted to `double`, using the default policy of contains.
	 *        The radius is within a few ulps of the smallest radius at least as large
	 *        as the support radius that contains accepts, robustly to FMA contraction.
	 *        Three-support centers use the filtered circumcircle construction
	 *        with the same center accuracy bound as circumcircle.
	 *        The center and covering radius remain rounded; converting large
	 *        integers or rounding a center can dominate a small radius. No recursion.
	 * @pre Floating intermediates must remain finite with representable exact
	 *      residuals, including the support predicates' degree-four products;
	 *      see geometry.md, "Floating expansion bounds".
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
		auto const last = std::ranges::end(points);
		for (auto it = first; it != last; ++it) {
			point<vertex_coordinate_t<R>> const value(*it); // converted once, from the reference itself
			pts.push_back(atl::geometry::to_float64(value));
		}
		std::mt19937_64 rng(atl::detail::hash_seed() ^ 0x0c1cc1e5eedULL);
		std::ranges::shuffle(pts, rng);

		// Rebuild decisions use the exact disk defined by its supports, never
		// its rounded center/radius. Thus a support is always covered and the
		// usual backwards analysis applies to every input: at most three
		// boundary witnesses, violation probability <= 3/i, expected O(n).
		std::array<point<float64>, 3> support{pts[0], pts[0], pts[0]};
		unsigned support_count = 1;
		circle<float64> best{pts[0], 0};
		atl::geometry::detail::enclosing_circle_filter filter{support[0]};
		auto const cache_filter = [&] {
			float64 magnitude = 0;
			for (auto const q : support)
				magnitude = (std::max)({magnitude, std::abs(q.x), std::abs(q.y)});
			filter = atl::geometry::detail::enclosing_circle_filter{best.center, support[0], magnitude};
		};
		auto const covers = [&](point<float64> const q) {
			float64 const d2 = atl::geometry::squared_distance(filter.center, q);
			if (d2 < filter.inner2) return true;
			if (d2 > filter.outer2) return false;
			return atl::geometry::detail::enclosing_circle_covers_exact(support, support_count, q);
		};
		auto const begin = pts.cbegin(), end = pts.cend();
		for (auto i = begin + 1; i != end; ++i) {
			if (covers(*i)) continue;
			support = {*i, *i, *i};
			support_count = 1;
			best = {*i, 0};
			filter = atl::geometry::detail::enclosing_circle_filter{*i};
			for (auto j = begin; j != i; ++j) {
				if (covers(*j)) continue;
				support = {*i, *j, *j};
				support_count = 2;
				best = atl::geometry::diametral_circle(*i, *j);
				cache_filter();
				for (auto k = begin; k != j; ++k) {
					if (covers(*k)) continue;
					// With exact containment a violating third point cannot be
					// collinear: the two fixed boundary points are extremes.
					atl_assert(atl::geometry::orientation(*i, *j, *k) != 0);
					support = {*i, *j, *k};
					support_count = 3;
					best = atl::geometry::circumcircle(*i, *j, *k);
					cache_filter();
				}
			}
		}
		// Rounding the center can also move nonsupport points outside. One
		// final linear pass finds the largest rounded squared distance. Roots
		// and radius stepping happen once, outside the scan, with a margin for
		// FMA contraction in both squared distances and contains radius gaps.
		float64 farthest2 = 0;
		for (auto const q : pts)
			farthest2 = (std::max)(farthest2, atl::geometry::squared_distance(best.center, q));
		atl::geometry::detail::circle_cover_radius(best.radius, farthest2);
		return best;
	}
}
