#pragma once

/** @file
 * @brief Exact floating segment-intersection sweeps with symbolic events and expansion fallbacks.
 */
#include <atl/geometry/predicates_floating.hpp>
#include <atl/geometry/segment_intersections_core.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <span>
#include <vector>

namespace atl::geometry {
	namespace detail {
		/** @brief Sufficient expansion-safe sweep coordinate envelope; called only inside assertions. */
		template<std::floating_point T>
		[[nodiscard]] constexpr bool sweep_coordinate_in_bounds(T const value) {
			return value == 0 || (0x1p-100 <= std::abs(value) && std::abs(value) <= 0x1p100);
		}

		/**
		 * @brief A polynomial approximation and its absolute-term permanent.
		 * Each sweep expression has degree <= 5, <= 128 expanded monomials,
		 * and at most 39 operations in its unrolled scalar expression. Standard
		 * round-to-nearest analysis bounds its error by gamma(64) times the exact
		 * permanent; the computed permanent differs by at most gamma(64)
		 * relatively. The loose 2^-40 bound exceeds gamma(64)/(1-gamma(64)), with FMA
		 * contraction. See docs/segment-intersections.md for the exponent bounds.
		 */
		struct sweep_filter {
			float64 value{};	 ///< Rounded polynomial value.
			float64 permanent{}; ///< Rounded sum of absolute monomials.

			/** @brief The exact zero polynomial. */
			sweep_filter() = default;

			/** @brief An exact input scalar. */
			explicit sweep_filter(float64 const v) : value(v), permanent(std::abs(v)) {}

			/** @brief An arithmetic result and its permanent. */
			sweep_filter(float64 const v, float64 const p) : value(v), permanent(p) {}

			/** @brief Certified sign, or 2 when exact arithmetic is needed. */
			[[nodiscard]] int sign() const {
				float64 const bound = 0x1p-40 * permanent;
				return value > bound ? 1 : value < -bound ? -1
														  : 2;
			}

			/** @brief Polynomial sum. */
			friend sweep_filter operator+(sweep_filter const a, sweep_filter const b) {
				return {a.value + b.value, a.permanent + b.permanent};
			}

			/** @brief Polynomial difference. */
			friend sweep_filter operator-(sweep_filter const a, sweep_filter const b) {
				return {a.value - b.value, a.permanent + b.permanent};
			}

			/** @brief Polynomial product. */
			friend sweep_filter operator*(sweep_filter const a, sweep_filter const b) {
				return {a.value * b.value, a.permanent * b.permanent};
			}

			/** @brief Exact negation. */
			friend sweep_filter operator-(sweep_filter const a) { return {-a.value, a.permanent}; }
		};

		/** @brief Exact polynomial scalar, using the shared error-free expansion primitives. */
		class sweep_expansion {
			std::vector<float64> components_; ///< Non-overlapping components, least significant first.

			/** @brief Tag for a result buffer of a given size, filled by an expansion primitive. */
			struct sized {};

			/** @brief A zero-filled buffer of @p n components, sized once (no regrowth). */
			sweep_expansion(sized, std::size_t const n) : components_(n) {}

		public:
			/** @brief An exact input scalar. */
			explicit sweep_expansion(float64 const v = 0) : components_{v} {}

			/** @brief Exact sign of the expansion. */
			[[nodiscard]] int sign() const {
				float64 const v = components_.back();
				return v > 0 ? 1 : v < 0 ? -1
										 : 0;
			}

			/** @brief Rounded construction, never used for a predicate. */
			[[nodiscard]] float64 estimate() const {
				float64 result = 0;
				for (float64 const v : components_) result += v;
				return result;
			}

			/** @brief Exact sum, dropping zero components. */
			friend sweep_expansion operator+(sweep_expansion const &a, sweep_expansion const &b) {
				sweep_expansion result(sized{}, a.components_.size() + b.components_.size());
				int const size = atl::geometry::detail::expansion_sum(
					static_cast<int>(a.components_.size()), a.components_.data(),
					static_cast<int>(b.components_.size()), b.components_.data(), result.components_.data());
				result.components_.resize(static_cast<std::size_t>(size));
				return result;
			}

			/** @brief Exact negation. */
			friend sweep_expansion operator-(sweep_expansion a) {
				for (float64 &v : a.components_) v = -v;
				return a;
			}

			/** @brief Exact difference. */
			friend sweep_expansion operator-(sweep_expansion const &a, sweep_expansion const &b) {
				return a + -b;
			}

			/** @brief Exact product through scale_expansion and expansion_sum. */
			friend sweep_expansion operator*(sweep_expansion const &a, sweep_expansion const &b) {
				std::size_t const capacity = 2 * a.components_.size() * b.components_.size();
				sweep_expansion result(sized{}, capacity);
				std::vector<float64> scratch(capacity), scaled(2 * a.components_.size());
				int const size = atl::geometry::detail::expansion_product(
					static_cast<int>(a.components_.size()), a.components_.data(),
					static_cast<int>(b.components_.size()), b.components_.data(), result.components_.data(),
					scratch.data(), scaled.data());
				result.components_.resize(static_cast<std::size_t>(size));
				return result;
			}
		};

		/** @brief Evaluate a polynomial with a certified filter, then exact expansions if needed. */
		template<typename Expression>
		[[nodiscard]] int sweep_sign(Expression const &expression) {
			int const filtered = expression.template operator()<sweep_filter>().sign();
			return filtered != 2 ? filtered : expression.template operator()<sweep_expansion>().sign();
		}

		/** @brief Exact supporting-line coefficients (dy, -dx, bx*ay-by*ax). */
		template<typename Scalar, coordinate T>
		[[nodiscard]] std::array<Scalar, 3> floating_sweep_line(segment<T> const s) {
			Scalar const ax(static_cast<float64>(s.a.x)), ay(static_cast<float64>(s.a.y));
			Scalar const bx(static_cast<float64>(s.b.x)), by(static_cast<float64>(s.b.y));
			return {by - ay, ax - bx, bx * ay - by * ax};
		}

		/**
		 * @brief A symbolic homogeneous floating event: an input rational or the
		 * intersection of two original segments. Cached filters serve ordinary
		 * comparisons; uncertain signs rebuild expansions from original inputs.
		 */
		class floating_sweep_point {
			std::array<float64, 8> source_{};		 ///< Original coordinates, or the three input rational scalars.
			std::array<sweep_filter, 3> filtered_{}; ///< Cached homogeneous coordinate filters.
			bool crossing_ = false;					 ///< Whether source_ describes two supporting lines.
			int denominator_sign_ = 1;				 ///< Sign before normalization; zero for parallel lines.

			/** @brief Rebuild unnormalized homogeneous coordinates from the source values. */
			template<typename Scalar>
			[[nodiscard]] std::array<Scalar, 3> unnormalized() const {
				if (!crossing_) return {Scalar(source_[0]), Scalar(source_[1]), Scalar(source_[2])};
				auto const s = atl::geometry::detail::floating_sweep_line<Scalar>(
					segment<float64>{{source_[0], source_[1]}, {source_[2], source_[3]}});
				auto const t = atl::geometry::detail::floating_sweep_line<Scalar>(
					segment<float64>{{source_[4], source_[5]}, {source_[6], source_[7]}});
				return {s[1] * t[2] - t[1] * s[2], s[2] * t[0] - t[2] * s[0],
						s[0] * t[1] - t[0] * s[1]};
			}

		public:
			/** @brief An exact rational triple; sweep endpoints use d = 1. @pre d > 0. */
			explicit floating_sweep_point(float64 const nx = 0, float64 const ny = 0, float64 const d = 1)
				: source_{nx, ny, d}, filtered_{sweep_filter(nx), sweep_filter(ny), sweep_filter(d)} {}

			/** @brief Symbolic crossing; parallel lines have denominator_sign() == 0. */
			template<coordinate T>
			floating_sweep_point(segment<T> const s, segment<T> const t)
				: source_{static_cast<float64>(s.a.x), static_cast<float64>(s.a.y),
						  static_cast<float64>(s.b.x), static_cast<float64>(s.b.y),
						  static_cast<float64>(t.a.x), static_cast<float64>(t.a.y),
						  static_cast<float64>(t.b.x), static_cast<float64>(t.b.y)},
				  crossing_(true) {
				filtered_ = unnormalized<sweep_filter>();
				int const filtered_sign = filtered_[2].sign();
				denominator_sign_ = filtered_sign != 2 ? filtered_sign : unnormalized<sweep_expansion>()[2].sign();
				if (denominator_sign_ < 0)
					for (auto &v : filtered_) v = -v;
			}

			/** @brief Sign of the unnormalized denominator (zero means parallel). */
			[[nodiscard]] int denominator_sign() const { return denominator_sign_; }

			/** @brief Whether the source representation itself proves incidence with this segment. */
			template<coordinate T>
			[[nodiscard]] bool on_source(segment<T> const s) const {
				if (!crossing_)
					return source_[2] == 1
						&& ((source_[0] == s.a.x && source_[1] == s.a.y)
							|| (source_[0] == s.b.x && source_[1] == s.b.y));
				return (source_[0] == s.a.x && source_[1] == s.a.y
						&& source_[2] == s.b.x && source_[3] == s.b.y)
					|| (source_[4] == s.a.x && source_[5] == s.a.y
						&& source_[6] == s.b.x && source_[7] == s.b.y);
			}

			/** @brief Homogeneous coordinates with positive denominator, filtered or exact. */
			template<typename Scalar>
			[[nodiscard]] std::array<Scalar, 3> values() const {
				if constexpr (std::same_as<Scalar, sweep_filter>) {
					return filtered_;
				} else {
					auto result = unnormalized<Scalar>();
					if (denominator_sign_ < 0)
						for (auto &v : result) v = -v;
					return result;
				}
			}

			/** @brief Exact sign of a*b-c*d on four input scalars. */
			[[nodiscard]] static int scaled_compare(float64 const a, float64 const b,
													float64 const c, float64 const d) {
				return atl::geometry::detail::sweep_sign([&]<typename Scalar> {
					return Scalar(a) * Scalar(b) - Scalar(c) * Scalar(d);
				});
			}

			/** @brief Exact order of one rational coordinate, independent of rounded outputs. */
			template<std::size_t Axis>
			[[nodiscard]] static int compare_axis(floating_sweep_point const &l, floating_sweep_point const &r) {
				return atl::geometry::detail::sweep_sign([&]<typename Scalar> {
					auto const a = l.values<Scalar>();
					auto const b = r.values<Scalar>();
					return a[Axis] * b[2] - b[Axis] * a[2];
				});
			}

			/** @brief Exact lexicographic rational order, including all endpoint/crossing ties. */
			friend bool operator<(floating_sweep_point const &l, floating_sweep_point const &r) {
				if (!l.crossing_ && !r.crossing_ && l.source_[2] == 1 && r.source_[2] == 1)
					return l.source_[0] != r.source_[0] ? l.source_[0] < r.source_[0]
														: l.source_[1] < r.source_[1];
				if (l.crossing_ == r.crossing_ && l.source_ == r.source_) return false;
				auto const compare = [&]<std::size_t Axis> {
					return atl::geometry::detail::sweep_sign([&]<typename Scalar> {
						auto const a = l.values<Scalar>();
						auto const b = r.values<Scalar>();
						return a[Axis] * b[2] - b[Axis] * a[2];
					});
				};
				int const by_x = compare.template operator()<0>();
				return by_x != 0 ? by_x < 0 : compare.template operator()<1>() < 0;
			}

			/** @brief Rounded output construction; endpoint coordinates remain unchanged. */
			[[nodiscard]] point<float64> rounded() const {
				if (!crossing_) return {source_[0] / source_[2], source_[1] / source_[2]};
				auto const exact = values<sweep_expansion>();
				float64 const d = exact[2].estimate();
				return {exact[0].estimate() / d, exact[1].estimate() / d};
			}
		};

		/** @brief Exact floating slab decisions on original endpoints and symbolic crossings. */
		template<coordinate T>
			requires std::floating_point<T>
		struct floating_point_location_kernel {
			using W = float64;										 ///< Exact widening of a floating query coordinate.
			using rat = atl::geometry::detail::floating_sweep_point; ///< Symbolic exact vertex.
			using line = segment<T>;								 ///< Original segment, oriented to normalize its supporting line.

			/** @brief Orient original endpoints so b > 0, or a > 0 for verticals. */
			[[nodiscard]] static line make_line(segment<T> sg) {
				if (sg.a.x < sg.b.x || (sg.a.x == sg.b.x && sg.b.y < sg.a.y)) std::swap(sg.a, sg.b);
				return sg;
			}

			/** @brief Whether original supporting lines are exactly parallel. */
			[[nodiscard]] static bool parallel(line const &a, line const &b) {
				return rat(a, b).denominator_sign() == 0;
			}

			/** @brief Preserve both original segments as the symbolic crossing source. */
			[[nodiscard]] static rat crossing(line const &a, line const &b) { return rat(a, b); }

			/** @brief Endpoint outputs retain their original binary coordinates exactly. */
			[[nodiscard]] static rat endpoint(point<float64> const p) { return rat(p.x, p.y); }

			/** @brief Compare selected exact vertex coordinates. */
			template<std::size_t Axis>
			[[nodiscard]] static int compare_axis(rat const &a, rat const &b) {
				return rat::template compare_axis<Axis>(a, b);
			}

			/** @brief Compare a selected symbolic coordinate with an exact query scalar. */
			template<std::size_t Axis>
			[[nodiscard]] static int compare_query(rat const &a, W const q) {
				return rat::template compare_axis<Axis>(a, Axis == 0 ? rat(q, 0) : rat(0, q));
			}

			/** @brief Exact query side, positive above the normalized nonvertical line. */
			[[nodiscard]] static int line_side(line const &s, W const qx, W const qy) {
				return atl::geometry::detail::sweep_sign([&]<typename Scalar> {
					auto const l = atl::geometry::detail::floating_sweep_line<Scalar>(s);
					return l[0] * Scalar(qx) + l[1] * Scalar(qy) + l[2];
				});
			}

			/** @brief Order supporting lines by their crossing relative to the exact left boundary. */
			[[nodiscard]] static bool edge_less(line const &s, line const &t, rat const &left) {
				rat const intersection(s, t);
				int const d = intersection.denominator_sign();
				if (d == 0) {
					return atl::geometry::detail::sweep_sign([&]<typename Scalar> {
							   auto const a = atl::geometry::detail::floating_sweep_line<Scalar>(s);
							   auto const b = atl::geometry::detail::floating_sweep_line<Scalar>(t);
							   return b[2] * a[1] - a[2] * b[1];
						   })
						 < 0;
				}
				return rat::compare_axis<0>(intersection, left) <= 0 ? d > 0 : d < 0;
			}

			/** @brief Assert the same expansion-safe envelope for endpoints and queries. */
			static void check_query([[maybe_unused]] point<T> const q) {
				atl_assert(atl::geometry::detail::sweep_coordinate_in_bounds(q.x)
						   && atl::geometry::detail::sweep_coordinate_in_bounds(q.y));
			}
		};

		/** @brief Exact floating sweep operations installed by the full geometry headers. */
		template<coordinate T>
			requires std::floating_point<T>
		struct segment_sweep_kernel<T> {
			/** @brief Symbolic rational event representation. */
			using sweep_point = floating_sweep_point;

			/** @brief Assert the expansion-safe coordinate envelope for every input endpoint. */
			static void check_bounds([[maybe_unused]] std::span<segment<T> const> const segments) {
				atl_assert(std::ranges::all_of(segments, [](segment<T> const &s) {
					return atl::geometry::detail::sweep_coordinate_in_bounds(s.a.x)
						&& atl::geometry::detail::sweep_coordinate_in_bounds(s.a.y)
						&& atl::geometry::detail::sweep_coordinate_in_bounds(s.b.x)
						&& atl::geometry::detail::sweep_coordinate_in_bounds(s.b.y);
				}));
			}

			/** @brief Exact sign of a nonvertical segment's height minus the event height. */
			[[nodiscard]] static int compare_height_to_point(segment<T> const s, sweep_point const &p) {
				if (p.on_source(s)) return 0;
				int const value = atl::geometry::detail::sweep_sign([&]<typename Scalar> {
					auto const l = atl::geometry::detail::floating_sweep_line<Scalar>(s);
					auto const q = p.template values<Scalar>();
					return l[0] * q[0] + l[1] * q[1] + l[2] * q[2];
				});
				return s.a.x < s.b.x ? value : -value;
			}

			/** @brief Exact height order of two nonvertical segments at the event's x coordinate. */
			[[nodiscard]] static int compare_heights(segment<T> const first, segment<T> const second, sweep_point const &p) {
				int const value = atl::geometry::detail::sweep_sign([&]<typename Scalar> {
					auto const s = atl::geometry::detail::floating_sweep_line<Scalar>(first);
					auto const t = atl::geometry::detail::floating_sweep_line<Scalar>(second);
					auto const q = p.template values<Scalar>();
					return (t[0] * s[1] - s[0] * t[1]) * q[0]
						 + (t[2] * s[1] - s[2] * t[1]) * q[2];
				});
				bool const same_direction = (first.a.x < first.b.x)
										 == (second.a.x < second.b.x);
				return same_direction ? value : -value;
			}

			/** @brief Exact slope order of sweep-oriented segments, with verticals last. */
			[[nodiscard]] static int compare_slopes(point<T> const sa, point<T> const sb, point<T> const ta, point<T> const tb) {
				if (sa.x == sb.x) return ta.x == tb.x ? 0 : 1;
				if (ta.x == tb.x) return -1;
				return -atl::geometry::detail::adaptive_cross_sign(
					atl::geometry::to_float64(sa), atl::geometry::to_float64(sb),
					atl::geometry::to_float64(ta), atl::geometry::to_float64(tb));
			}
		};
	}
}
