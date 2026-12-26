#pragma once

/** @file
 * @brief Shared circle implementation without adaptive floating predicates.
 */
#include <atl/config.hpp>
#include <atl/ds/static_vector.hpp>
#include <atl/geometry/line_core.hpp>
#include <atl/geometry/point.hpp>
#include <atl/geometry/polygon_core.hpp>
#include <atl/geometry/predicates_core.hpp>
#include <atl/types/alias.hpp>
#include <atl/types/detail/int256.hpp>
#include <atl/utils/assert.hpp>
#include <atl/utils/hash_seed.hpp>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <random>
#include <ranges>
#include <type_traits>
#include <utility>
#include <vector>

namespace atl::geometry {
	/**
	 * @defgroup circle_geometry Circle geometry
	 * @brief Integral circle predicates are exact within their asserted bounds;
	 * floating circle predicates generally evaluate rounded expressions, even with `exact`.
	 * Disk-polygon area instead uses exact floating clipping decisions.
	 * Intersection and tangent constructions have no uniform error bound near
	 * tangency or collinearity.
	 * @pre Floating inputs are finite, nonzero products normal, and sums finite.
	 * @complexity O(1) time and space unless stated otherwise.
	 * @{
	 */
	/**
	 * @brief A circle as center and radius (`radius >= 0`; a point circle
	 *        is legal). Storing the RADIUS rather than its square is what
	 *        keeps the circle-circle relation exact for integers:
	 *        `(r1 + r2)^2` and `(r1 - r2)^2` are computable in the widened
	 *        types, while recovering `r1 * r2` from stored squares is not.
	 *        Circles with irrational radii (circumcircles) are
	 *        `circle<float64>` constructions.
	 */
	template<coordinate T>
	struct circle {
		using coordinate_type = T; ///< Coordinate and radius type.

		point<T> center{}; ///< Center of the closed disk.
		T radius{};		   ///< Non-negative radius.

		/** @brief Representational equality of all stored fields. */
		[[nodiscard]] friend constexpr bool operator==(circle const &, circle const &) = default;
	};

	namespace detail {
		/**
		 * @brief Preconditions shared by the exact circle predicates: non-negative
		 * radius, and for 64-bit coordinates the usual `< 2^62` bound so
		 * radius sums square inside `int128`.
		 */
		template<coordinate T>
		constexpr void check_radius([[maybe_unused]] T const radius) {
			atl_assert(radius >= T(0));
			if constexpr (std::floating_point<T>)
				atl_assert(normal_product(float64(radius), float64(radius)));
			if constexpr (std::signed_integral<T> && sizeof(T) == 8)
				atl_assert(radius < T(1) << 62);
		}
	}

	/**
	 * @brief Where @p q sits relative to the circle: the sign of
	 *        `radius^2 - |q - center|^2`, exact for integral coordinates
	 *        (both squares in the widened types).
	 * @pre `radius >= 0`; for `int64`: `|x|, |y|, radius < 2^62` (asserted).
	 */
	template<coordinate T, sign_policy<T> Policy = exact>
	[[nodiscard]] constexpr containment contains(circle<T> const c, point<T> const q, Policy const p = {}) {
		detail::check_radius(c.radius);
		using P2 = difference_product_t<T>;
		P2 const gap = P2(c.radius) * P2(c.radius) - squared_distance(c.center, q);
		return containment(p.sign(gap));
	}

	/** @brief How two circles relate; ordered from far apart to coinciding. */
	enum class circle_relation {
		disjoint,			///< no common point, neither inside the other
		externally_tangent, ///< one common point, touching from outside
		overlapping,		///< two common points
		internally_tangent, ///< one common point, one circle inside the other
		nested,				///< no common point, one strictly inside the other
		coincident			///< the same circle (infinitely many common points)
	};

	/**
	 * @brief Classifies two circles by comparing the squared center
	 *        distance with `(r1 + r2)^2` and `(r1 - r2)^2` — exact for
	 *        integral coordinates.
	 * @pre As @ref atl::geometry::contains, for both circles.
	 */
	template<coordinate T, sign_policy<T> Policy = exact>
	[[nodiscard]] constexpr circle_relation relation(circle<T> const a, circle<T> const b, Policy const p = {}) {
		detail::check_radius(a.radius);
		detail::check_radius(b.radius);
		detail::check_difference_bounds(a.center, b.center);
		using P2 = difference_product_t<T>;
		if (p.equal(a.center, b.center) && p.sign(P2(P2(a.radius) - P2(b.radius))) == 0)
			return circle_relation::coincident;
		P2 const d2 = squared_distance(a.center, b.center);
		P2 const sum = P2(a.radius) + P2(b.radius);
		P2 const diff = a.radius >= b.radius ? P2(a.radius) - P2(b.radius)
											 : P2(b.radius) - P2(a.radius);
		int const versus_outer = p.sign(d2 - sum * sum);
		if (versus_outer > 0) return circle_relation::disjoint;
		if (versus_outer == 0) return circle_relation::externally_tangent;
		int const versus_inner = p.sign(d2 - diff * diff);
		if (versus_inner < 0) return circle_relation::nested;
		if (versus_inner == 0) return circle_relation::internally_tangent;
		return circle_relation::overlapping;
	}

	namespace detail {
		/**
		 * @brief Enlarge a radius to cover a rounded squared distance under any FMA contraction.
		 * The relative margin exceeds differences between fused and unfused
		 * squared distances and radius gaps. The result is within a few ulps of
		 * the smallest covering radius at least as large as the old radius.
		 * A rounded square root needs at most two successor steps under the
		 * circle floating preconditions. Call outside per-point scans.
		 */
		inline void circle_cover_radius(float64 &radius, float64 const d2) {
			float64 const target = d2 * (1 + 0x1p-50);
			if (std::fma(radius, radius, -target) < 0) {
				radius = (std::max)(radius, std::sqrt(target));
				for (int step = 0; step < 2 && std::fma(radius, radius, -target) < 0; ++step)
					radius = std::nextafter(radius, std::numeric_limits<float64>::infinity());
			}
			atl_assert(std::fma(radius, radius, -target) >= 0);
		}

		/** @brief Cover a converted support robustly to FMA contraction. */
		inline void circle_cover_support(circle<float64> &c, point<float64> const q) {
			atl::geometry::detail::circle_cover_radius(c.radius, atl::geometry::squared_distance(c.center, q));
		}
	}

	/** @brief The circle with segment `a b` as diameter — a `double` construction.
	 * The returned circle contains its supports converted to `double`, using the
	 * default policy of contains, robustly to FMA contraction. Its radius is within
	 * a few ulps of the smallest radius that contains accepts for every support.
	 * @note Not constexpr (uses runtime math or seeded random state).
	 */
	template<coordinate T>
	[[nodiscard]] circle<float64> diametral_circle(point<T> const a, point<T> const b) {
		point<float64> const center{(float64(a.x) + float64(b.x)) / 2,
									(float64(a.y) + float64(b.y)) / 2};
		circle<float64> result{center, 0};
		atl::geometry::detail::circle_cover_support(result, atl::geometry::to_float64(a));
		atl::geometry::detail::circle_cover_support(result, atl::geometry::to_float64(b));
		return result;
	}

	namespace detail {
		/**
		 * @brief Once-rounded differences for circle filters.
		 * The asserted int64 bound makes differences fit int64, so conversion
		 * uses the native instruction rather than a software int128 conversion.
		 * Smaller integers still subtract in their widened type.
		 */
		template<coordinate T>
		[[nodiscard]] point<float64> circumcircle_difference(point<T> const from, point<T> const to) {
			atl::geometry::detail::check_difference_bounds(from, to);
			if constexpr (std::signed_integral<T> && sizeof(T) == 8)
				return {float64(to.x - from.x), float64(to.y - from.y)};
			else
				return atl::geometry::detail::float64_difference(from, to);
		}

		/** @brief Rounded edge data shared by the length and center filters. */
		struct circumcircle_rounded_triangle {
			point<float64> u, v, w; ///< Once-rounded AB, AC and BC differences.
			float64 u2, v2, w2;		///< Rounded squared edge lengths.

			/** @brief Prepare differences before converting integral coordinates. */
			template<coordinate T>
			circumcircle_rounded_triangle(point<T> const a, point<T> const b, point<T> const c)
				: u(atl::geometry::detail::circumcircle_difference(a, b)),
				  v(atl::geometry::detail::circumcircle_difference(a, c)),
				  w(atl::geometry::detail::circumcircle_difference(b, c)),
				  u2(u.x * u.x + u.y * u.y), v2(v.x * v.x + v.y * v.y), w2(w.x * w.x + w.y * w.y) {}

			/**
			 * @brief Filter the uniquely-shortest-edge test; -1 means uncertain.
			 * With u=2^-53, a squared length has relative error <=gamma(4).
			 * A 16u times maximum-length band covers both length errors and
			 * rounding of the band endpoints. Non-finite/underflowed bands defer.
			 */
			[[nodiscard]] int shortest_filter() const {
				float64 const band = 0x1p-49 * (std::max)({w2, u2, v2});
				if (!std::isnormal(band)) return -1;
				int const shorter_u = w2 + band < u2, shorter_v = w2 + band < v2;
				int const longer_u = w2 - band > u2, longer_v = w2 - band > v2;
				// These outcomes are disjoint; encode them without an early exit.
				return 2 * (shorter_u & shorter_v) + (longer_u | longer_v) - 1;
			}

			/** @brief Select either origin without repeating any difference or length evaluation. */
			void select_origin(bool const second) {
				u = {second ? -u.x : u.x, second ? -u.y : u.y};
				v = {second ? w.x : v.x, second ? w.y : v.y};
				v2 = second ? w2 : v2;
			}

			/**
			 * @brief Try a binary64 offset with a forward-error certificate.
			 * A semi-static first test uses S=|AB|^2+|AC|^2 and M=max|origin|.
			 * If |2*det| >= S/4, the offset is bounded by 4*sqrt(S); the
			 * determinant/numerator/division bounds below then give offset
			 * error <128u*sqrt(S) per component, including rounding of this
			 * test. If also M >=16*sqrt(S), adding the converted origin gives
			 * center error <11u*M, within the promised 16u*(R+M). Restricting
			 * S to [2^-500,2^500] bounds the cubic magnitudes and inverse
			 * determinant away from overflow; other scales use the residual
			 * certificate. Nonzero products obey the construction preconditions.
			 *
			 * Differences are rounded once, including integer differences. For
			 * u=2^-53, determinant error is <=gamma(4) times its permanent and
			 * numerator error <=gamma(7) times its permanent. The computed
			 * permanents give conservative bounds 4.5u and 7.5u, including their
			 * own rounding. Division contributes <=1.5u*|offset*denominator|.
			 * The residual test uses 12u; including its own rounding it certifies
			 * |offset-exact_offset| <13u*(max|offset| + max|origin|) per component.
			 * Adding the converted origin gives <16u*(R + max|origin|) center
			 * error per component. Uncertain, non-finite or underflowed
			 * certificates defer to the exact construction.
			 */
			[[nodiscard]] bool fast_offset(point<float64> const origin, point<float64> &offset) const {
				float64 const left = u.x * v.y, right = u.y * v.x;
				float64 const denominator = 2 * (left - right);
				if (!std::isfinite(denominator)) return false;
				float64 const determinant_error = 0x1.2p-50 * (std::abs(left) + std::abs(right));
				float64 const lower = std::abs(denominator) - determinant_error;
				// Certify a finite, nonzero denominator before either division.
				if (!(lower > 0) || !std::isnormal(determinant_error)) return false;
				float64 const nx_left = u2 * v.y, nx_right = v2 * u.y;
				float64 const ny_left = v2 * u.x, ny_right = u2 * v.x;
				offset = {(nx_left - nx_right) / denominator, (ny_left - ny_right) / denominator};
				float64 const origin_magnitude = (std::max)(std::abs(origin.x), std::abs(origin.y));
				float64 const origin_scale = 0x1p-4 * origin_magnitude;
				float64 const sum = u2 + v2;
				if (sum >= 0x1p-500 && sum <= 0x1p500 && std::abs(denominator) >= 0.25 * sum && sum <= origin_scale * origin_scale)
					return true;
				float64 const magnitude = (std::max)(std::abs(offset.x), std::abs(offset.y));
				float64 const allowance = 0x1.8p-50 * (magnitude + origin_magnitude) * lower;
				float64 const division_error = determinant_error + 0x1.8p-53 * std::abs(denominator);
				float64 const x_error = 0x1.ep-51 * (std::abs(nx_left) + std::abs(nx_right)) + std::abs(offset.x) * division_error;
				float64 const y_error = 0x1.ep-51 * (std::abs(ny_left) + std::abs(ny_right)) + std::abs(offset.y) * division_error;
				return std::isnormal(allowance) && x_error < allowance && y_error < allowance;
			}
		};

		/**
		 * @brief Round a signed int256 to binary64, to nearest with ties to even.
		 * The leading 53 bits, guard bit and all discarded sticky bits decide one
		 * rounding; converting the resulting significand and scaling are exact.
		 */
		[[nodiscard]] inline float64 circumcircle_round_int256(atl::detail::int256 const value) {
			bool const negative = value.sign() < 0;
			auto const magnitude = negative ? -value : value;
			int bits = 0;
			for (std::size_t i = 4; i > 0; --i) {
				if (magnitude.limb[i - 1] == 0) continue;
				bits = int((i - 1) * 64) + int(std::bit_width(magnitude.limb[i - 1]));
				break;
			}
			if (bits <= 53) {
				float64 const result = float64(magnitude.limb[0]);
				return negative ? -result : result;
			}
			int const shift = bits - 53;
			std::size_t const word = std::size_t(shift / 64);
			int const offset = shift % 64;
			uint64 significand = magnitude.limb[word] >> offset;
			if (offset != 0 && word + 1 < 4)
				significand |= magnitude.limb[word + 1] << (64 - offset);
			std::size_t const guard_word = std::size_t((shift - 1) / 64);
			uint64 const guard_mask = uint64(1) << ((shift - 1) % 64);
			bool const guard = (magnitude.limb[guard_word] & guard_mask) != 0;
			bool sticky = (magnitude.limb[guard_word] & (guard_mask - 1)) != 0;
			for (std::size_t i = 0; i < guard_word; ++i)
				sticky = sticky || magnitude.limb[i] != 0;
			if (guard && (sticky || (significand & 1) != 0)) ++significand;
			float64 const result = std::ldexp(float64(significand), shift);
			return negative ? -result : result;
		}

		/** @brief Optional circumcenter kernel; circle.hpp installs the floating implementation. */
		template<coordinate T>
		struct circumcenter_construction {
			static_assert(sizeof(T) == 0, "Include <atl/geometry/circle.hpp> before using floating circumcircle");
		};

		/** @brief Integral circumcenter kernel with exact degree-two and degree-three arithmetic. */
		template<coordinate T>
			requires std::signed_integral<T>
		struct circumcenter_construction<T> {
			/** @brief Whether BC is uniquely shortest, comparing exact widened squared lengths. */
			[[nodiscard]] ATL_COLD_NOINLINE static bool opposite_edge_shortest(point<T> const a, point<T> const b, point<T> const c) {
				auto const bc = atl::geometry::squared_distance(b, c);
				return bc < atl::geometry::squared_distance(a, b) && bc < atl::geometry::squared_distance(a, c);
			}

			/**
			 * @brief Center offset, rounding each exact numerator and determinant once before division.
			 * @pre Non-collinear supports; for int64, `|x|, |y| < 2^62` (asserted).
			 * Differences have magnitude below 2^63, lifts below 2^127 and cubic
			 * numerators below 2^191, fitting int128 factors and signed int256 sums.
			 */
			[[nodiscard]] ATL_COLD_NOINLINE static point<float64> offset(point<T> const origin, point<T> const b,
																		 point<T> const c) {
				atl::geometry::detail::check_difference_bounds(origin, b, c);
				using D = product_t<T>;
				using W = atl::int128;
				using Wide = atl::detail::int256;
				W const ux = W(D(b.x) - D(origin.x)), uy = W(D(b.y) - D(origin.y));
				W const vx = W(D(c.x) - D(origin.x)), vy = W(D(c.y) - D(origin.y));
				W const u2 = ux * ux + uy * uy, v2 = vx * vx + vy * vy;
				Wide const determinant = Wide::product(ux, vy) - Wide::product(uy, vx);
				atl_assert(determinant.sign() != 0);
				Wide const nx = Wide::product(u2, vy) - Wide::product(v2, uy);
				Wide const ny = Wide::product(v2, ux) - Wide::product(u2, vx);
				float64 const denominator = 2 * atl::geometry::detail::circumcircle_round_int256(determinant);
				return {atl::geometry::detail::circumcircle_round_int256(nx) / denominator,
						atl::geometry::detail::circumcircle_round_int256(ny) / denominator};
			}
		};

		/** @brief Rounded circumcenter and its offset before absorbing the origin. */
		struct circumcircle_frame {
			point<float64> center; ///< Absolute center.
			point<float64> offset; ///< Center relative to the selected support.
		};

		/**
		 * @brief Shared filtered center construction, without computing a radius.
		 * Keeping exact kernels out of line lets center-only users (the Voronoi
		 * dual) share precisely the same construction without radius work.
		 */
		template<coordinate T>
		[[nodiscard]] ATL_ALWAYS_INLINE inline circumcircle_frame construct_circumcenter(point<T> const a, point<T> const b, point<T> const c) {
			atl::geometry::detail::circumcircle_rounded_triangle rounded{a, b, c};
			int const filtered = rounded.shortest_filter();
			bool const swap_origin = filtered < 0
									   ? atl::geometry::detail::circumcenter_construction<T>::opposite_edge_shortest(a, b, c)
									   : filtered != 0;
			rounded.select_origin(swap_origin);
			point<T> const origin_support{swap_origin ? b.x : a.x, swap_origin ? b.y : a.y};
			point<float64> offset;
			point<float64> const origin = atl::geometry::to_float64(origin_support);
			if (!rounded.fast_offset(origin, offset)) {
				point<T> const other{swap_origin ? a.x : b.x, swap_origin ? a.y : b.y};
				offset = atl::geometry::detail::circumcenter_construction<T>::offset(origin_support, other, c);
			}
			return {{origin.x + offset.x, origin.y + offset.y}, offset};
		}

	}

	/**
	 * @brief The circle through three non-collinear points, constructed in `double`.
	 *        A vertex of the shortest edge is the origin. A filtered double
	 *        construction certifies center error <= 8*epsilon*(R + M) per
	 *        coordinate, where epsilon is binary64 machine epsilon, R is the
	 *        exact circumradius and M the largest absolute origin coordinate.
	 *        Otherwise coordinate differences, the
	 *        determinant and both center numerators are evaluated exactly, then
	 *        rounded before division and addition of the origin. Integral inputs use
	 *        widened integers and int256, floating inputs use exact expansions;
	 *        the same error bound holds, including near-collinear triples.
	 *        Edge comparisons are filtered with exact fallback. The radius preserves
	 *        the geometric radius (the length of the center offset) and is within
	 *        a few ulps of the smallest radius at least that large that contains
	 *        accepts for all supports converted to `double`, using its default
	 *        policy, robustly to FMA contraction.
	 * @pre `orientation(a, b, c) != 0` (asserted with the exact policy).
	 * @pre For `int64`: `|x|, |y| < 2^62` (asserted); smaller integers use their full range.
	 * @pre Floating expansion intermediates finite with representable exact residuals
	 *      (see geometry.md, "Floating expansion bounds"); center and
	 *      divisions representable in `double`. Round-to-nearest, no unsafe reassociation.
	 * @note Center, distances and radius remain rounded constructions. Include
	 *       `circle_core.hpp` for integral inputs and `circle.hpp` for floating inputs.
	 * @note Not constexpr (uses runtime math).
	 * @ingroup circle_geometry
	 */
	template<coordinate T>
	[[nodiscard]] circle<float64> circumcircle(point<T> const a, point<T> const b, point<T> const c) {
		auto const frame = atl::geometry::detail::construct_circumcenter(a, b, c);
		circle<float64> result{frame.center, std::hypot(frame.offset.x, frame.offset.y)};
		for (auto const q : {a, b, c})
			atl::geometry::detail::circle_cover_support(result, atl::geometry::to_float64(q));
		return result;
	}

	/** @brief How a circle and a line relate. */
	enum class tangency {
		disjoint, ///< no common point
		tangent,  ///< exactly one common point
		secant	  ///< two common points
	};

	/**
	 * @brief Classifies a circle against a line by the sign of the
	 *        discriminant `radius^2 * |direction|^2 - cross^2` — EXACT for
	 *        integral coordinates within `|x|, |y|, radius < 2^30` for
	 *        `int32`/`int64`, `2^14` for `int16` (the
	 *        squared products then fit @ref atl::geometry::difference_product_t; asserted).
	 *        Floating inputs classify on rounded values.
	 */
	template<coordinate T, sign_policy<T> Policy = exact>
	[[nodiscard]] constexpr tangency relation(circle<T> const c, line<T> const l, Policy const p = {}) {
		atl_assert(l.a != l.b);
		detail::check_radius(c.radius);
		using W = std::conditional_t<std::floating_point<T>, float64, difference_product_t<T>>;
		if constexpr (std::signed_integral<T>) {
			[[maybe_unused]] constexpr T bound = T(1) << (sizeof(T) == 8 ? 30 : sizeof(T) * 8 - 2);
			[[maybe_unused]] auto const is_bounded = [&](point<T> const q) {
				return -bound < q.x && q.x < bound && -bound < q.y && q.y < bound;
			};
			atl_assert(is_bounded(l.a) && is_bounded(l.b) && is_bounded(c.center) && c.radius < bound);
		}
		W const doubled = W(cross(l.a, l.b, c.center));
		W const disc = W(c.radius) * W(c.radius) * W(squared_distance(l.a, l.b))
					 - doubled * doubled;
		int const sign = p.sign(disc);
		return sign < 0 ? tangency::disjoint : sign == 0 ? tangency::tangent
														 : tangency::secant;
	}

	/** @brief Symmetric line-circle relation; same integral bounds and floating rounding. */
	template<coordinate T, sign_policy<T> Policy = exact>
	[[nodiscard]] constexpr tangency relation(line<T> const l, circle<T> const c, Policy const p = {}) {
		return atl::geometry::relation(c, l, p);
	}

	/**
	 * @brief Intersection points of a circle and a line, 0 to 2 of them.
	 *        The COUNT comes from @ref atl::geometry::relation — exact for integral
	 *        coordinates (within its bound); the points are `double`
	 *        constructions. A point circle on the line yields its center.
	 *
	 * @note Not constexpr (uses runtime math or seeded random state).
	 */
	template<coordinate T>
	[[nodiscard]] static_vector<point<float64>, 2> intersection(circle<T> const c, line<T> const l) {
		auto const rel = atl::geometry::relation(c, l);
		static_vector<point<float64>, 2> out;
		if (rel == tangency::disjoint) return out;
		if (c.radius == T(0)) { // a point circle on the line: exactly its center
			out.push_back(atl::geometry::to_float64(c.center));
			return out;
		}
		// everything relative to the center: the foot of the perpendicular
		// is `center + (fx, fy)`, formed from exact coordinate differences
		auto const d = detail::float64_difference(l.a, l.b), w = detail::float64_difference(l.a, c.center);
		float64 const len2 = d.x * d.x + d.y * d.y;
		float64 const t = (w.x * d.x + w.y * d.y) / len2;
		float64 const fx = t * d.x - w.x, fy = t * d.y - w.y;
		point<float64> const foot{float64(c.center.x) + fx, float64(c.center.y) + fy};
		if (rel == tangency::tangent) {
			out.push_back(foot);
			return out;
		}
		float64 const gap2 =
			(std::max)(0.0, float64(c.radius) * float64(c.radius) - (fx * fx + fy * fy));
		float64 const scale = std::sqrt(gap2 / len2);
		out.push_back({foot.x - scale * d.x, foot.y - scale * d.y});
		out.push_back({foot.x + scale * d.x, foot.y + scale * d.y});
		return out;
	}

	/** @brief Symmetric line-circle boundary crossings; same bounds and point order.
	 * @note Not constexpr (uses runtime math or seeded random state).
	 */
	template<coordinate T>
	[[nodiscard]] static_vector<point<float64>, 2> intersection(line<T> const l, circle<T> const c) {
		return atl::geometry::intersection(c, l);
	}

	/**
	 * @brief Intersection points of the circle's BOUNDARY and a CLOSED
	 *        segment, 0 to 2, ordered along the segment. The COUNT is exact
	 *        for integral coordinates (root-counting of the quadratic
	 *        `|s(t) - center|^2 - r^2` on `[0, 1]` from exact signs: the
	 *        line tangency, endpoint containments, and the vertex-parameter
	 *        position); the points are `double` constructions. Disk queries
	 *        are @ref atl::geometry::contains on the endpoints — this is the curve.
	 * @pre As the circle-line relation for integral exactness.
	 *
	 * @note Not constexpr (uses runtime math or seeded random state).
	 */
	template<coordinate T>
	[[nodiscard]] static_vector<point<float64>, 2> intersection(circle<T> const c, segment<T> const s) {
		static_vector<point<float64>, 2> out;
		detail::check_radius(c.radius);
		if (s.a == s.b) { // a point segment has no spanning line
			if (atl::geometry::contains(c, s.a) == containment::boundary)
				out.push_back(atl::geometry::to_float64(s.a));
			return out;
		}
		line<T> const spanned{s.a, s.b};
		auto const line_rel = atl::geometry::relation(c, spanned);
		if (line_rel == tangency::disjoint) return out;
		exact const ex{};
		// sign of dot(s.b - s.a, to - from) via dot(u, w) = -cross(perp(u), w)
		auto const dot_sign = [&](point<T> const from, point<T> const to) {
			return -ex.cross_sign(perp(s.a), perp(s.b), from, to);
		};
		int const after_start = dot_sign(s.a, c.center); // sign of the vertex parameter t*
		int const before_end = -dot_sign(s.b, c.center); // sign of 1 - t*
		std::size_t count = 0;
		if (line_rel == tangency::tangent)
			count = after_start >= 0 && before_end >= 0 ? 1 : 0;
		else {
			int const start_gap = -int(atl::geometry::contains(c, s.a)); // sign of f(0)
			int const end_gap = -int(atl::geometry::contains(c, s.b));	 // sign of f(1)
			if (start_gap < 0 && end_gap < 0)
				count = 0; // both endpoints strictly inside: convexity keeps f < 0
			else if (start_gap * end_gap < 0)
				count = 1; // one sign change
			else if (start_gap == 0 && end_gap == 0)
				count = 2; // the endpoints themselves are the roots
			else if (start_gap == 0)
				count = end_gap < 0 ? 1 : 1 + std::size_t(after_start > 0);
			else if (end_gap == 0)
				count = start_gap < 0 ? 1 : 1 + std::size_t(before_end > 0);
			else // both strictly outside: two roots iff the vertex is interior
				count = after_start > 0 && before_end > 0 ? 2 : 0;
		}
		if (count == 0) return out;
		auto const on_line = atl::geometry::intersection(c, spanned);
		if (on_line.size() == std::size_t(1) || count == 2) {
			for (auto const q : on_line) out.push_back(q);
			return out;
		}
		// one of two candidates: keep the one whose parameter lies in [0, 1]
		auto const d = detail::float64_difference(s.a, s.b);
		float64 const len2 = d.x * d.x + d.y * d.y;
		auto const off_range = [&](point<float64> const q) {
			float64 const t =
				((q.x - float64(s.a.x)) * d.x + (q.y - float64(s.a.y)) * d.y) / len2;
			return t < 0 ? -t : t > 1 ? t - 1
									  : 0.0;
		};
		out.push_back(off_range(on_line[0]) <= off_range(on_line[1]) ? on_line[0] : on_line[1]);
		return out;
	}

	/** @brief Symmetric segment-circle boundary crossings; same bounds and point order.
	 * @note Not constexpr (uses runtime math or seeded random state).
	 */
	template<coordinate T>
	[[nodiscard]] static_vector<point<float64>, 2> intersection(segment<T> const s, circle<T> const c) {
		return atl::geometry::intersection(c, s);
	}

	/**
	 * @brief Intersection points of two circles, 0 to 2. The COUNT comes
	 *        from @ref atl::geometry::relation — exact for integral coordinates; the
	 *        points are `double` constructions via the radical line.
	 *        Coincident circles return none (the intersection is not a
	 *        finite point set — classify first).
	 *
	 * @note Not constexpr (uses runtime math or seeded random state).
	 */
	template<coordinate T>
	[[nodiscard]] static_vector<point<float64>, 2> intersection(circle<T> const a, circle<T> const b) {
		auto const rel = atl::geometry::relation(a, b);
		static_vector<point<float64>, 2> out;
		if (rel == circle_relation::disjoint || rel == circle_relation::nested
			|| rel == circle_relation::coincident)
			return out;
		auto const [dx, dy] = detail::float64_difference(a.center, b.center);
		float64 const d2 = dx * dx + dy * dy;
		float64 const ra = float64(a.radius), rb = float64(b.radius);
		// distance from a.center to the radical line, times d
		float64 const along = (d2 + ra * ra - rb * rb) / 2;
		point<float64> const foot{float64(a.center.x) + along / d2 * dx,
								  float64(a.center.y) + along / d2 * dy};
		if (rel != circle_relation::overlapping) { // either tangency
			out.push_back(foot);
			return out;
		}
		float64 const gap2 = (std::max)(0.0, ra * ra * d2 - along * along);
		float64 const scale = std::sqrt(gap2) / d2;
		out.push_back({foot.x - scale * dy, foot.y + scale * dx});
		out.push_back({foot.x + scale * dy, foot.y - scale * dx});
		return out;
	}

	/**
	 * @brief The points where the tangents from @p q touch the circle —
	 *        empty when @p q is strictly inside, @p q itself when it lies
	 *        ON the boundary (the tangent touches there), and two points
	 *        when outside, the one on the LEFT of the directed line
	 *        `c.center -> q` first (the circle-circle convention). The
	 *        COUNT is exact for integral inputs (the power of the point);
	 *        the points are rounded constructions.
	 * @pre `radius >= 0`; for `int64`: `|x|, |y|, radius < 2^62` (asserted).
	 *
	 * @note Not constexpr (uses runtime math or seeded random state).
	 */
	template<coordinate T, sign_policy<T> Policy = exact>
	[[nodiscard]] static_vector<point<float64>, 2> tangent_points(circle<T> const c, point<T> const q,
																  Policy const p = {}) {
		static_vector<point<float64>, 2> out;
		containment const at = atl::geometry::contains(c, q, p);
		if (at == containment::inside) return out;
		if (at == containment::boundary) {
			out.push_back(atl::geometry::to_float64(q));
			return out;
		}
		auto const [dx, dy] = detail::float64_difference(c.center, q);
		float64 const d2 = float64(squared_distance(c.center, q));
		float64 const r = float64(c.radius);
		// the tangent chord's foot sits r^2/d2 along the center line; the
		// half-chord is r * tangent_length / d
		float64 const foot = r * r / d2;
		float64 const half = r * std::sqrt((std::max)(d2 - r * r, 0.0)) / d2;
		float64 const fx = float64(c.center.x) + foot * dx;
		float64 const fy = float64(c.center.y) + foot * dy;
		out.push_back({fx - half * dy, fy + half * dx}); // left of center -> q
		out.push_back({fx + half * dy, fy - half * dx});
		return out;
	}

	/**
	 * @brief The common tangent LINES of two circles: 4 for disjoint
	 *        circles, emitted in side-sign order `(+,+), (-,-), (+,-),
	 *        (-,+)` — so the two OUTER tangents (both centers on one side)
	 *        first, then the two INNER ones; 3 when
	 *        externally tangent (the inner pair collapses into the tangent
	 *        at the touch point, last), 2 when overlapping (outer only), 1 when
	 *        internally tangent, 0 nested, and 0 for COINCIDENT circles
	 *        (infinitely many — the documented representational limit).
	 *        Counts are decided EXACTLY for integral inputs (the
	 *        discriminant `d^2 - (s2 r_b - s1 r_a)^2` per sign pair in the
	 *        widened type); the lines are rounded constructions. Point
	 *        circles are legal (tangents through the point).
	 * @pre Radii `>= 0`; for `int64`: `|x|, |y|, radius < 2^62` (asserted).
	 *
	 * @note Not constexpr (uses runtime math or seeded random state).
	 */
	template<coordinate T>
	[[nodiscard]] static_vector<line<float64>, 4> common_tangents(circle<T> const a, circle<T> const b) {
		detail::check_radius(a.radius);
		detail::check_radius(b.radius);
		detail::check_difference_bounds(a.center, b.center);
		static_vector<line<float64>, 4> out;
		if (a == b) return out; // coincident: infinitely many tangents
		using P2 = difference_product_t<T>;
		P2 const d2 = squared_distance(a.center, b.center);
		if (a.radius == T(0) && b.radius == T(0)) {
			auto const from = atl::geometry::to_float64(a.center);
			auto const to = atl::geometry::to_float64(b.center);
			// far centers that differ by less than an ulp convert to one point:
			// build that line from the exact integral difference instead
			if (from == to)
				out.push_back(atl::geometry::line_from_coefficients(atl::geometry::line_coefficients(line<T>{a.center, b.center})));
			else
				out.push_back({from, to});
			return out;
		}
		auto const [dx, dy] = detail::float64_difference(a.center, b.center);
		// a tangent A x + B y + C = 0 with A^2 + B^2 = 1 signs its distance
		// s1 r_a at a and s2 r_b at b; subtracting pins the direction. A
		// ZERO radius makes its sign vacuous: only one sign is enumerated,
		// or every line would appear twice
		constexpr std::array<std::array<int, 2>, 4> sign_pairs{{{1, 1}, {-1, -1}, {1, -1}, {-1, 1}}};
		for (auto const [s1, s2] : sign_pairs) {
			if ((s1 < 0 && a.radius == T(0)) || (s2 < 0 && b.radius == T(0))) continue;
			P2 const rr = P2(s2) * P2(b.radius) - P2(s1) * P2(a.radius);
			P2 const z = d2 - rr * rr; // exact discriminant
			if (z < 0) continue;
			// a tangency line repeats under the global sign flip; keep the
			// first enumerated of each pair (a point circle enumerates
			// only s1 = 1, so there the flip is the other s2)
			if (z == 0 && (s1 != 1 || (a.radius == T(0) && s2 != 1))) continue;
			float64 const sq = std::sqrt((std::max)(float64(z), 0.0));
			float64 const big_a = (dx * float64(rr) + dy * sq) / float64(d2);
			float64 const big_b = (dy * float64(rr) - dx * sq) / float64(d2);
			float64 const big_c = float64(s1) * float64(a.radius)
								- big_a * float64(a.center.x)
								- big_b * float64(a.center.y);
			out.push_back(atl::geometry::line_from_coefficients(big_a, big_b, big_c));
		}
		return out;
	}

	namespace detail {
		/** @brief Exact clipping decisions and rounded points in the disk's local frame. */
		struct disk_edge_frame {
			point<float64> a{}, b{};		 ///< Endpoints relative to the center, rounded after subtraction.
			point<float64> enter{}, leave{}; ///< Clipped endpoints, constructed about the perpendicular foot.
			float64 determinant{}, dot{};	 ///< Rounded exact endpoint cross and dot values; floating estimates within a few ulps.
			bool inside_a{}, inside_b{};	 ///< Exact closed-disk endpoint classifications.
			bool clipped{};					 ///< Whether crossing endpoints are needed to clip the edge.
		};

		/** @brief Optional disk-edge kernel; circle.hpp installs the floating implementation. */
		template<coordinate T>
		struct disk_edge_construction {
			static_assert(sizeof(T) == 0, "Include <atl/geometry/circle.hpp> before using floating intersection_area");
		};

		/** @brief Integral disk clipping with exact quadratic and quartic expressions. */
		template<coordinate T>
			requires std::signed_integral<T>
		struct disk_edge_construction<T> {
			/**
			 * @brief Classify the chord exactly and construct crossings without subtracting large positions.
			 * @pre For int64, all coordinate magnitudes and radius are below 2^62 (asserted).
			 * Differences are below 2^63; dot products, lifts and determinants below 2^127
			 * fit int128. Quartic terms are below 2^254, their difference fits int256;
			 * perpendicular-foot numerators are below 2^190. Smaller integers need no bound.
			 */
			[[nodiscard]] static disk_edge_frame make(circle<T> const c, point<T> const from, point<T> const to) {
				atl::geometry::detail::check_radius(c.radius);
				atl::geometry::detail::check_difference_bounds(c.center, from, to);
				using D = product_t<T>;
				using W = atl::int128;
				using Wide = atl::detail::int256;
				W const ax = W(D(from.x) - D(c.center.x)), ay = W(D(from.y) - D(c.center.y));
				W const bx = W(D(to.x) - D(c.center.x)), by = W(D(to.y) - D(c.center.y));
				W const dx = W(D(to.x) - D(from.x)), dy = W(D(to.y) - D(from.y));
				W const length2 = dx * dx + dy * dy, radius2 = W(c.radius) * W(c.radius);
				// cross(a,b) = cross(a,d), without a rounded subtraction.
				W const determinant = ax * by - ay * bx, dot = ax * bx + ay * by;
				W const start_dot = ax * dx + ay * dy, end_dot = bx * dx + by * dy;
				W const start_gap = ax * ax + ay * ay - radius2, end_gap = bx * bx + by * by - radius2;
				auto const rounded = [](W const value) {
					return atl::geometry::detail::circumcircle_round_int256(Wide::product(value, 1));
				};
				disk_edge_frame out{{rounded(ax), rounded(ay)}, {rounded(bx), rounded(by)}, {}, {}, rounded(determinant), rounded(dot), start_gap <= 0, end_gap <= 0, false};
				if (length2 == 0) return out;
				if (out.inside_a && out.inside_b) return out;
				Wide const discriminant = Wide::product(radius2, length2) - Wide::product(determinant, determinant);
				// With positive discriminant the interior interval is (-sqrt(D),sqrt(D))
				// in dot-product coordinates. An outside start must precede the foot;
				// an outside end must follow it. Gaps include boundary endpoints exactly.
				if (discriminant.sign() <= 0 || (start_gap >= 0 && start_dot >= 0) || (end_gap >= 0 && end_dot <= 0))
					return out;
				float64 const denominator = rounded(length2);
				point<float64> const foot{
					atl::geometry::detail::circumcircle_round_int256(Wide::product(determinant, dy)) / denominator,
					-atl::geometry::detail::circumcircle_round_int256(Wide::product(determinant, dx)) / denominator};
				float64 const half = std::sqrt(atl::geometry::detail::circumcircle_round_int256(discriminant)) / denominator;
				point<float64> const offset{half * rounded(dx), half * rounded(dy)};
				out.enter = out.inside_a ? out.a : point<float64>{foot.x - offset.x, foot.y - offset.y};
				out.leave = out.inside_b ? out.b : point<float64>{foot.x + offset.x, foot.y + offset.y};
				out.clipped = true;
				return out;
			}
		};

		/**
		 * @brief Signed disk-triangle area using exact clipping and local crossing constructions.
		 * Unsplit endpoint cross/dot products are rounded from exact values. Partial
		 * sectors use the exact orientation to preserve the angle's branch at pi.
		 */
		template<coordinate T>
		[[nodiscard]] float64 disk_triangle_area(circle<T> const c, point<T> const a, point<T> const b) {
			auto const edge = atl::geometry::detail::disk_edge_construction<T>::make(c, a, b);
			if (edge.determinant == 0) return 0;
			if (edge.inside_a && edge.inside_b) return edge.determinant / 2;
			float64 const radius2 = float64(c.radius) * float64(c.radius);
			if (!edge.clipped) return radius2 * std::atan2(edge.determinant, edge.dot) / 2;
			auto const sector = [&](point<float64> const u, point<float64> const v) {
				float64 const determinant = u.x * v.y - u.y * v.x;
				float64 const dot = u.x * v.x + u.y * v.y;
				return radius2 * std::copysign(std::atan2(std::abs(determinant), dot), edge.determinant) / 2;
			};
			float64 total = (edge.enter.x * edge.leave.y - edge.enter.y * edge.leave.x) / 2;
			if (!edge.inside_a) total += sector(edge.a, edge.enter);
			if (!edge.inside_b) total += sector(edge.leave, edge.b);
			return total;
		}
	}

	/**
	 * @brief The area of the intersection of a disk and a SIMPLE polygon,
	 *        either winding — a rounded `float64` construction: the
	 *        polygon's signed triangle fan about the circle's center, each
	 *        triangle clipped against the disk into straight and sector
	 *        pieces. Crossing and endpoint decisions are exact: widened integers
	 *        for integral T, exact expansions installed by circle.hpp for floating T.
	 *        Crossings are constructed about the perpendicular foot from exact
	 *        numerators, avoiding cancellation from large edge coordinates.
	 *        For floating T the numerators are rounded from exact values, within
	 *        a few ulps, before division; expansion estimates are not guaranteed
	 *        correctly rounded.
	 *        Fan pieces are summed with compensation.
	 *        Binary64 arithmetic and transcendental functions still round the area;
	 *        absolute error is on the scale of n * epsilon * radius^2 (with usual
	 *        libm rounding). There is no uniform relative bound for tiny overlap
	 *        areas because signed pieces can cancel. Exactly representable common
	 *        translations do not introduce error proportional to the center's magnitude.
	 * @pre A simple polygon (documented only); `radius >= 0` (asserted). Fewer than 3
	 *      vertices or a zero radius give 0. For int64, every coordinate magnitude
	 *      and radius is below 2^62 (asserted); smaller integral T has no extra bound.
	 *      Floating expansion intermediates must be finite with representable exact
	 *      residuals, including subtraction-tail and degree-four products; see
	 *      geometry.md, "Floating expansion bounds". Normal products alone do not suffice.
	 * @complexity O(n)
	 *
	 * @note Not constexpr (uses runtime math or seeded random state).
	 */
	template<coordinate T, vertex_range R>
		requires std::same_as<vertex_coordinate_t<R>, T>
	[[nodiscard]] float64 intersection_area(circle<T> const c, R &&poly) {
		atl::geometry::detail::check_radius(c.radius);
		atl::geometry::detail::check_difference_bounds(c.center);
		auto const n = std::ranges::size(poly);
		if (n < 3 || c.radius == T(0)) return 0;
		auto const first = std::ranges::begin(poly);
		float64 sum = 0, correction = 0;
		for (std::size_t i = 0; i < n; ++i) {
			float64 const piece = atl::geometry::detail::disk_triangle_area(c, detail::value_at(first, i), detail::value_at(first, (i + 1) % n));
			float64 const next = sum + piece;
			// Neumaier summation preserves small fan pieces when sectors cancel.
			correction += std::abs(sum) >= std::abs(piece) ? (sum - next) + piece : (piece - next) + sum;
			sum = next;
		}
		return std::abs(sum + correction);
	}

	/** @brief Symmetric polygon-disk intersection area; same simple-polygon precondition.
	 * @note Not constexpr (uses runtime math or seeded random state).
	 */
	template<coordinate T, vertex_range R>
		requires std::same_as<vertex_coordinate_t<R>, T>
	[[nodiscard]] float64 intersection_area(R &&poly, circle<T> const c) {
		return atl::geometry::intersection_area(c, std::forward<R>(poly));
	}

	/** @} */
}
