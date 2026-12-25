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
	/**
	 * @brief The minimum enclosing circle of a non-empty point set —
	 *        Randomized incremental construction, expected O(n) with a
	 *        deterministic seeded shuffle (`atl::set_hash_seed` pins it).
	 *        The result is a `double` construction; containment in the
	 *        nested loops uses exact support predicates. The returned radius is
	 *        expanded about the rounded center to cover every converted input
	 *        within squared-distance slack `1e-12 * radius^2 + 1e-30`.
	 *        Radius accuracy has no uniform relative error bound for
	 *        ill-conditioned inputs. No recursion.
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
