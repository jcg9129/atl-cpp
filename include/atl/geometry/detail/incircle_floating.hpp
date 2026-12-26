#pragma once

/** @file
 * @brief Shared adaptive exact floating incircle predicate.
 */
#include <atl/geometry/predicates_floating.hpp>

namespace atl::geometry::detail {
	/**
	 * @brief Stage-A static filter bound for the adaptive incircle filter, in
	 *        units of the determinant's permanent.
	 */
	inline constexpr float64 incircle_bound_a = (10.0 + 96.0 * epsilon) * epsilon;
	/**
	 * @brief Stage-B bound for the adaptive incircle filter (the exact
	 *        determinant of the rounded differences), in units of the
	 *        permanent.
	 */
	inline constexpr float64 incircle_bound_b = (4.0 + 48.0 * epsilon) * epsilon;

	/** @brief Sign of a non-overlapping increasing-magnitude expansion. */
	constexpr int expansion_sign(int const len, float64 const *h) {
		float64 const top = h[len - 1];
		return top > 0 ? 1 : top < 0 ? -1
									 : 0;
	}

	/**
	 * @brief EXACT incircle sign for `double` points, `pd` the query —
	 *        the staged evaluation described at the incircle sign evaluation.
	 * @pre Finite intermediates with representable exact residuals, including
	 *      subtraction tails and degree-four products. Normal principal products
	 *      alone are insufficient; see geometry.md, "Floating expansion bounds",
	 *      for a sufficient lower product bound and input envelope.
	 */
	inline int adaptive_incircle(point<float64> const pa, point<float64> const pb,
								 point<float64> const pc, point<float64> const pd) {
		atl::geometry::detail::check_floating_magnitude(pa);
		atl::geometry::detail::check_floating_magnitude(pb);
		atl::geometry::detail::check_floating_magnitude(pc);
		atl::geometry::detail::check_floating_magnitude(pd);
		float64 const adx = atl::geometry::detail::rounded_binary64(pa.x - pd.x), ady = atl::geometry::detail::rounded_binary64(pa.y - pd.y);
		float64 const bdx = atl::geometry::detail::rounded_binary64(pb.x - pd.x), bdy = atl::geometry::detail::rounded_binary64(pb.y - pd.y);
		float64 const cdx = atl::geometry::detail::rounded_binary64(pc.x - pd.x), cdy = atl::geometry::detail::rounded_binary64(pc.y - pd.y);
		float64 const alift = adx * adx + ady * ady;
		float64 const blift = bdx * bdx + bdy * bdy;
		float64 const clift = cdx * cdx + cdy * cdy;
		float64 const bdxcdy = bdx * cdy, cdxbdy = cdx * bdy;
		float64 const cdxady = cdx * ady, adxcdy = adx * cdy;
		float64 const adxbdy = adx * bdy, bdxady = bdx * ady;
		float64 const det = alift * (bdxcdy - cdxbdy) + blift * (cdxady - adxcdy)
						  + clift * (adxbdy - bdxady);
		float64 const permanent = (std::abs(bdxcdy) + std::abs(cdxbdy)) * alift
								+ (std::abs(cdxady) + std::abs(adxcdy)) * blift
								+ (std::abs(adxbdy) + std::abs(bdxady)) * clift;
		atl_assert(atl::geometry::detail::is_finite(permanent));
		atl_assert(atl::geometry::detail::normal_product(alift, std::abs(bdxcdy) + std::abs(cdxbdy)));
		atl_assert(atl::geometry::detail::normal_product(blift, std::abs(cdxady) + std::abs(adxcdy)));
		atl_assert(atl::geometry::detail::normal_product(clift, std::abs(adxbdy) + std::abs(bdxady)));
		float64 bound = incircle_bound_a * permanent;
		if (det > bound) return 1;
		if (-det > bound) return -1;

		// stage B: the exact determinant of the ROUNDED differences
		auto const cross_expansion = [](float64 const x1, float64 const y2,
										float64 const x2, float64 const y1,
										float64 *out4) {
			float64 l0 = 0, r0 = 0;
			float64 const l1 = atl::geometry::detail::two_product(x1, y2, l0);
			float64 const r1 = atl::geometry::detail::two_product(x2, y1, r0);
			atl::geometry::detail::two_two_diff(l1, l0, r1, r0, out4[3], out4[2], out4[1], out4[0]);
		};
		auto const lift_term = [](float64 const *cross4, float64 const dx,
								  float64 const dy, float64 *out32) {
			float64 sx[8]{}, sxx[16]{}, sy[8]{}, syy[16]{};
			int const sxl = atl::geometry::detail::scale_expansion(4, cross4, dx, sx);
			int const sxxl = atl::geometry::detail::scale_expansion(sxl, sx, dx, sxx);
			int const syl = atl::geometry::detail::scale_expansion(4, cross4, dy, sy);
			int const syyl = atl::geometry::detail::scale_expansion(syl, sy, dy, syy);
			return atl::geometry::detail::expansion_sum(sxxl, sxx, syyl, syy, out32);
		};
		float64 bc4[4]{}, ca4[4]{}, ab4[4]{};
		cross_expansion(bdx, cdy, cdx, bdy, bc4);
		cross_expansion(cdx, ady, adx, cdy, ca4);
		cross_expansion(adx, bdy, bdx, ady, ab4);
		float64 adet[32]{}, bdet[32]{}, cdet[32]{}, abdet[64]{}, fin[96]{};
		int const alen = lift_term(bc4, adx, ady, adet);
		int const blen = lift_term(ca4, bdx, bdy, bdet);
		int const clen = lift_term(ab4, cdx, cdy, cdet);
		int const ablen = atl::geometry::detail::expansion_sum(alen, adet, blen, bdet, abdet);
		int const finlen = atl::geometry::detail::expansion_sum(ablen, abdet, clen, cdet, fin);
		float64 estimate = 0;
		for (int k = 0; k < finlen; ++k) estimate += fin[k];
		// non-strict on purpose, so estimate 0 under bound 0 (a repeated
		// point: every product vanishes, the determinant is exactly zero)
		// certifies sign 0 instead of falling through
		bound = incircle_bound_b * permanent;
		if (estimate >= bound || -estimate >= bound)
			return estimate > 0 ? 1 : estimate < 0 ? -1
												   : 0;

		float64 const adxt = atl::geometry::detail::two_diff_tail(pa.x, pd.x, adx);
		float64 const adyt = atl::geometry::detail::two_diff_tail(pa.y, pd.y, ady);
		float64 const bdxt = atl::geometry::detail::two_diff_tail(pb.x, pd.x, bdx);
		float64 const bdyt = atl::geometry::detail::two_diff_tail(pb.y, pd.y, bdy);
		float64 const cdxt = atl::geometry::detail::two_diff_tail(pc.x, pd.x, cdx);
		float64 const cdyt = atl::geometry::detail::two_diff_tail(pc.y, pd.y, cdy);
		if (adxt == 0 && adyt == 0 && bdxt == 0 && bdyt == 0 && cdxt == 0 && cdyt == 0)
			return atl::geometry::detail::expansion_sign(finlen, fin); // differences exact: done

		// fully exact: generic expansion arithmetic over the exact
		// two-component differences (tail first: increasing magnitude)
		float64 const ax[2]{adxt, adx}, ay[2]{adyt, ady};
		float64 const bx[2]{bdxt, bdx}, by[2]{bdyt, bdy};
		float64 const cx[2]{cdxt, cdx}, cy[2]{cdyt, cdy};
		float64 scratch[1600]{}, scaled[64]{};
		auto const mul22 = [&](float64 const *e, float64 const *f, float64 *out8) {
			return atl::geometry::detail::expansion_product(2, e, 2, f, out8, scratch, scaled);
		};
		auto const cross_exact = [&](float64 const *x1, float64 const *y2,
									 float64 const *x2, float64 const *y1,
									 float64 *out16) {
			float64 left[8]{}, right[8]{};
			int const ll = mul22(x1, y2, left);
			int const rl = mul22(x2, y1, right);
			for (int k = 0; k < rl; ++k) right[k] = -right[k];
			return atl::geometry::detail::expansion_sum(ll, left, rl, right, out16);
		};
		auto const lift_exact = [&](float64 const *dx, float64 const *dy,
									float64 *out16) {
			float64 xx[8]{}, yy[8]{};
			int const xl = mul22(dx, dx, xx);
			int const yl = mul22(dy, dy, yy);
			return atl::geometry::detail::expansion_sum(xl, xx, yl, yy, out16);
		};
		float64 bce[16]{}, cae[16]{}, abe[16]{}, alifte[16]{}, blifte[16]{}, clifte[16]{};
		int const bcel = cross_exact(bx, cy, cx, by, bce);
		int const cael = cross_exact(cx, ay, ax, cy, cae);
		int const abel = cross_exact(ax, by, bx, ay, abe);
		int const aliftl = lift_exact(ax, ay, alifte);
		int const bliftl = lift_exact(bx, by, blifte);
		int const cliftl = lift_exact(cx, cy, clifte);
		static thread_local float64 term_a[600], term_b[600], term_c[600],
			sum_ab[1200], total[1800];
		int const tal = atl::geometry::detail::expansion_product(aliftl, alifte, bcel, bce, term_a, scratch,
																 scaled);
		int const tbl = atl::geometry::detail::expansion_product(bliftl, blifte, cael, cae, term_b, scratch,
																 scaled);
		int const tcl = atl::geometry::detail::expansion_product(cliftl, clifte, abel, abe, term_c, scratch,
																 scaled);
		int const sl = atl::geometry::detail::expansion_sum(tal, term_a, tbl, term_b, sum_ab);
		int const tl = atl::geometry::detail::expansion_sum(sl, sum_ab, tcl, term_c, total);
		return atl::geometry::detail::expansion_sign(tl, total);
	}

}
