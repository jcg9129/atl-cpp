#pragma once

#include <atl/config.hpp>
#include <atl/geometry/point.hpp>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <random>
#include <type_traits>
#include <vector>
#include "fuzz_support.hpp"

namespace atl_test::geometry_fuzz {
	namespace geo = atl::geometry;

	// Test-owned signed schoolbook integers, base 2^32, least significant limb
	// first. Zero has no limbs and sign 0. No production wide arithmetic is used.
	struct integer {
		int polarity = 0;
		std::vector<std::uint32_t> limbs;

		integer() = default;

		explicit integer(std::int64_t value) {
			polarity = int(value > 0) - int(value < 0);
			auto magnitude = value < 0 ? std::uint64_t(0) - std::uint64_t(value) : std::uint64_t(value);
			while (magnitude != 0) {
				limbs.push_back(std::uint32_t(magnitude));
				magnitude >>= 32;
			}
		}

		void trim() {
			while (!limbs.empty() && limbs.back() == 0) limbs.pop_back();
			if (limbs.empty()) polarity = 0;
		}

		friend bool operator==(integer const &, integer const &) = default;

		friend integer operator-(integer value) {
			value.polarity = -value.polarity;
			return value;
		}

		static int magnitude_compare(integer const &first, integer const &second) {
			if (first.limbs.size() != second.limbs.size()) return first.limbs.size() < second.limbs.size() ? -1 : 1;
			for (std::size_t index = first.limbs.size(); index != 0; --index)
				if (first.limbs[index - 1] != second.limbs[index - 1]) return first.limbs[index - 1] < second.limbs[index - 1] ? -1 : 1;
			return 0;
		}

		friend integer operator+(integer const &first, integer const &second) {
			if (first.polarity == 0) return second;
			if (second.polarity == 0) return first;
			integer result;
			if (first.polarity == second.polarity) {
				result.polarity = first.polarity;
				std::uint64_t carry = 0;
				for (std::size_t index = 0; index < (std::max)(first.limbs.size(), second.limbs.size()); ++index) {
					auto const total = carry + (index < first.limbs.size() ? first.limbs[index] : 0u)
									 + (index < second.limbs.size() ? second.limbs[index] : 0u);
					result.limbs.push_back(std::uint32_t(total));
					carry = total >> 32;
				}
				if (carry != 0) result.limbs.push_back(std::uint32_t(carry));
			} else {
				auto const ordering = magnitude_compare(first, second);
				if (ordering == 0) return result;
				auto const &larger = ordering > 0 ? first : second;
				auto const &smaller = ordering > 0 ? second : first;
				result.polarity = larger.polarity;
				std::uint64_t borrow = 0;
				for (std::size_t index = 0; index < larger.limbs.size(); ++index) {
					auto const subtrahend = borrow + (index < smaller.limbs.size() ? smaller.limbs[index] : 0u);
					result.limbs.push_back(std::uint32_t(std::uint64_t(larger.limbs[index]) - subtrahend));
					borrow = std::uint64_t(larger.limbs[index]) < subtrahend ? 1u : 0u;
				}
				result.trim();
			}
			return result;
		}

		friend integer operator-(integer const &first, integer const &second) { return first + -second; }

		friend integer operator*(integer const &first, integer const &second) {
			integer result;
			result.polarity = first.polarity * second.polarity;
			result.limbs.resize(first.limbs.size() + second.limbs.size());
			for (std::size_t row = 0; row < first.limbs.size(); ++row) {
				std::uint64_t carry = 0;
				for (std::size_t column = 0; column < second.limbs.size(); ++column) {
					// (2^32-1)^2 + (2^32-1) + (2^32-1) fits uint64.
					auto const total = std::uint64_t(first.limbs[row]) * second.limbs[column] + result.limbs[row + column] + carry;
					result.limbs[row + column] = std::uint32_t(total);
					carry = total >> 32;
				}
				result.limbs[row + second.limbs.size()] = std::uint32_t(carry);
			}
			result.trim();
			return result;
		}

		integer shifted(int bits) const {
			if (polarity == 0) return {};
			integer result;
			result.polarity = polarity;
			result.limbs.resize(std::size_t(bits / 32), 0);
			std::uint64_t carry = 0;
			for (auto const limb : limbs) {
				auto const total = (std::uint64_t(limb) << (bits % 32)) | carry;
				result.limbs.push_back(std::uint32_t(total));
				carry = total >> 32;
			}
			if (carry != 0) result.limbs.push_back(std::uint32_t(carry));
			return result;
		}
	};

	// Exact rationals with power-of-two denominators: coefficient * 2^exponent.
	// Aligning exponents for addition and schoolbook multiplication suffice for
	// every polynomial predicate; no floating expansion or division is involved.
	struct dyadic {
		integer coefficient;
		int exponent = 0;

		friend dyadic operator-(dyadic value) {
			value.coefficient = -value.coefficient;
			return value;
		}

		friend dyadic operator+(dyadic const &first, dyadic const &second) {
			int const exponent = (std::min)(first.exponent, second.exponent);
			return {first.coefficient.shifted(first.exponent - exponent) + second.coefficient.shifted(second.exponent - exponent), exponent};
		}

		friend dyadic operator-(dyadic const &first, dyadic const &second) { return first + -second; }

		friend dyadic operator*(dyadic const &first, dyadic const &second) { return {first.coefficient * second.coefficient, first.exponent + second.exponent}; }
	};

	inline int sign(dyadic const &value) { return value.coefficient.polarity; }

	inline bool equal(dyadic const &first, dyadic const &second) { return sign(first - second) == 0; }

	template<typename Scalar>
	dyadic number(Scalar value) {
		if constexpr (std::floating_point<Scalar>) {
			static_assert(std::same_as<Scalar, float> || std::same_as<Scalar, double>);
			// float converts without loss. Decode binary64 including signed zero
			// and subnormals, avoiding any out-of-range floating-to-integer cast.
			auto const bits = std::bit_cast<std::uint64_t>(double(value));
			auto mantissa = bits & ((std::uint64_t(1) << 52) - 1);
			int const field = int((bits >> 52) & 2047u);
			REQUIRE(field != 2047);
			if (field != 0) mantissa |= std::uint64_t(1) << 52;
			if (mantissa == 0) return {};
			int const trailing = std::countr_zero(mantissa);
			integer coefficient{std::int64_t(mantissa >> trailing)};
			if ((bits >> 63) != 0) coefficient = -coefficient;
			return {coefficient, (field == 0 ? -1074 : field - 1023 - 52) + trailing};
		} else if constexpr (sizeof(Scalar) <= 8) {
			return {integer{std::int64_t(value)}, 0};
		} else {
			// Also reads the software int128 alias, solely for checking library
			// results. Expected values are computed by our own limb operations.
			integer coefficient;
			coefficient.polarity = int(value > Scalar(0)) - int(value < Scalar(0));
			atl::uint128 magnitude = value < Scalar(0) ? atl::uint128(0) - atl::uint128(value) : atl::uint128(value);
			for (int index = 0; index < 4; ++index) {
				coefficient.limbs.push_back(std::uint32_t(magnitude));
				magnitude >>= 32;
			}
			coefficient.trim();
			return {coefficient, 0};
		}
	}

	inline long double rounded(dyadic const &value) {
		long double result = 0;
		for (auto it = value.coefficient.limbs.rbegin(); it != value.coefficient.limbs.rend(); ++it) result = std::ldexp(result, 32) + *it;
		return std::ldexp(result * value.coefficient.polarity, value.exponent);
	}

	struct exact_point {
		dyadic x, y;

		friend exact_point operator-(exact_point const &first, exact_point const &second) { return {first.x - second.x, first.y - second.y}; }
	};

	template<geo::coordinate Coord>
	exact_point lift(geo::point<Coord> value) { return {number(value.x), number(value.y)}; }

	inline dyadic determinant(exact_point const &first, exact_point const &second) { return first.x * second.y - first.y * second.x; }

	inline dyadic inner(exact_point const &first, exact_point const &second) { return first.x * second.x + first.y * second.y; }

	inline dyadic norm(exact_point const &value) { return inner(value, value); }

	template<geo::coordinate Coord>
	dyadic turn(geo::point<Coord> origin, geo::point<Coord> first, geo::point<Coord> second) { return determinant(lift(first) - lift(origin), lift(second) - lift(origin)); }

	template<geo::coordinate Coord>
	dyadic edge_cross(geo::point<Coord> first, geo::point<Coord> second, geo::point<Coord> third, geo::point<Coord> fourth) { return determinant(lift(second) - lift(first), lift(fourth) - lift(third)); }

	// A deliberately direct Leibniz determinant of [x,y,x^2+y^2,1].
	// This does not share the translated 3x3 formula of the production kernel.
	template<geo::coordinate Coord>
	int incircle(std::array<geo::point<Coord>, 4> const &points) {
		std::array<std::array<dyadic, 4>, 4> matrix;
		for (std::size_t row = 0; row < 4; ++row) {
			auto const value = lift(points[row]);
			matrix[row] = {value.x, value.y, norm(value), number(1)};
		}
		dyadic sum;
		std::array<std::size_t, 4> permutation{0, 1, 2, 3};
		do {
			auto term = number(1);
			int inversions = 0;
			for (std::size_t row = 0; row < 4; ++row) {
				term = term * matrix[row][permutation[row]];
				for (std::size_t column = row + 1; column < 4; ++column) inversions += int(permutation[row] > permutation[column]);
			}
			sum = sum + (inversions % 2 == 0 ? term : -term);
		} while (std::next_permutation(permutation.begin(), permutation.end()));
		return sign(sum);
	}

	inline std::int64_t small(std::mt19937_64 &random, int radius = 8) { return std::int64_t(random() % std::uint64_t(2 * radius + 1)) - radius; }

	template<geo::coordinate Coord>
	geo::point<Coord> grid_point(std::mt19937_64 &random) { return {Coord(small(random)), Coord(small(random))}; }

	template<geo::coordinate Coord>
	Coord random_coordinate(std::mt19937_64 &random, std::uint64_t step, int limit_bits = 62) {
		if constexpr (std::floating_point<Coord>) {
			// Entirely inside the conservative expansion envelope, including
			// one-ulp perturbations. Mixed exponents force subtraction tails.
			return Coord(std::ldexp(double(small(random, 16)), int(step % 61) - 30));
		} else {
			std::int64_t const high = sizeof(Coord) == 8 ? std::int64_t((std::uint64_t(1) << limit_bits) - 1) : std::int64_t((std::numeric_limits<Coord>::max)());
			std::int64_t const low = sizeof(Coord) == 8 ? -high : std::int64_t((std::numeric_limits<Coord>::min)());
			switch (step % 4) {
			case 0:
				return Coord(high - std::int64_t(random() % 8));
			case 1:
				return Coord(low + std::int64_t(random() % 8));
			case 2:
				return Coord(small(random));
			default:
				return Coord(std::int64_t(random() % std::uint64_t(high)) * (random() % 2 == 0 ? 1 : -1));
			}
		}
	}

	template<geo::coordinate Coord>
	std::array<geo::point<Coord>, 4> shape(std::mt19937_64 &random, std::uint64_t step, int limit_bits = 62) {
		std::array<geo::point<Coord>, 4> result;
		for (std::size_t index = 0; index < result.size(); ++index)
			result[index] = {random_coordinate<Coord>(random, step + index, limit_bits), random_coordinate<Coord>(random, step + 3 * index + 1, limit_bits)};
		switch (step % 8) {
		case 0:
			for (auto &value : result) value = grid_point<Coord>(random);
			break;
		case 1:
			result[2] = result[0];
			break;
		case 2:
			result[3] = {};
			break;
		case 3: // Exactly collinear, with mixed magnitudes for floating input.
			for (auto &value : result) value.y = value.x;
			break;
		case 4: // One ulp off the diagonal, never nextafter(0) into subnormals.
			if constexpr (std::floating_point<Coord>) {
				for (auto &value : result) value.y = value.x;
				if (result[2].y != Coord(0)) result[2].y = std::nextafter(result[2].y, std::numeric_limits<Coord>::infinity());
			}
			break;
		case 5: // A translated square is cocircular (also duplicate-free).
		{
			auto const origin = grid_point<Coord>(random);
			Coord const side = Coord(1 + random() % 8);
			result = {origin, origin + geo::point<Coord>{side, 0}, origin + geo::point<Coord>{side, side}, origin + geo::point<Coord>{0, side}};
			if constexpr (std::floating_point<Coord>)
				if (step % 16 == 5 && result[3].y != Coord(0)) result[3].y = std::nextafter(result[3].y, std::numeric_limits<Coord>::infinity());
		} break;
		case 6:
			result[1] = result[0];
			result[3] = result[2];
			break;
		default:
			break;
		}
		return result;
	}

	// General parametric paths a+t(b-a). Bounds are independent of geometric
	// orientation casework: t is free, nonnegative, or in the closed unit interval.
	enum class domain { line,
						ray,
						segment };

	template<geo::coordinate Coord>
	struct path {
		geo::point<Coord> a, b;
		domain extent;
	};

	inline bool parameter_in(dyadic const &numerator, dyadic const &denominator, domain extent) {
		if (extent == domain::line) return true;
		int const direction = sign(denominator);
		return sign(numerator) * direction >= 0 && (extent != domain::segment || sign(numerator - denominator) * direction <= 0);
	}

	template<geo::coordinate Coord>
	bool on(path<Coord> const &object, geo::point<Coord> query) {
		if (object.a == object.b) return query == object.a;
		auto const delta = lift(object.b) - lift(object.a), offset = lift(query) - lift(object.a);
		if (sign(determinant(delta, offset)) != 0) return false;
		return sign(delta.x) != 0 ? parameter_in(offset.x, delta.x, object.extent) : parameter_in(offset.y, delta.y, object.extent);
	}

	enum class contact_kind { empty,
							  point,
							  segment,
							  ray,
							  line };

	struct rational_point {
		dyadic x, y, denominator;
	};

	template<geo::coordinate Coord>
	struct contact {
		contact_kind kind = contact_kind::empty;
		rational_point at{};
		geo::point<Coord> low{}, high{};
	};

	template<geo::coordinate Coord>
	contact<Coord> single(geo::point<Coord> value) { return {contact_kind::point, {number(value.x), number(value.y), number(1)}, value, value}; }

	template<geo::coordinate Coord>
	contact<Coord> meet(path<Coord> const &first, path<Coord> const &second) {
		if (first.a == first.b) return on(second, first.a) ? single(first.a) : contact<Coord>{};
		if (second.a == second.b) return on(first, second.a) ? single(second.a) : contact<Coord>{};
		auto const anchor = lift(first.a), delta = lift(first.b) - anchor, other_delta = lift(second.b) - lift(second.a);
		auto const offset = lift(second.a) - anchor;
		auto const denominator = determinant(delta, other_delta);
		if (sign(denominator) != 0) {
			auto const first_parameter = determinant(offset, other_delta), second_parameter = determinant(offset, delta);
			if (!parameter_in(first_parameter, denominator, first.extent) || !parameter_in(second_parameter, denominator, second.extent)) return {};
			return {contact_kind::point, {anchor.x * denominator + first_parameter * delta.x, anchor.y * denominator + first_parameter * delta.y, denominator}, {}, {}};
		}
		if (sign(determinant(offset, delta)) != 0) return {};
		// Collinear sets become intervals of an absolute x (or y) coordinate.
		bool const use_x = first.a.x != first.b.x;
		auto const axis = [&](geo::point<Coord> value) { return use_x ? value.x : value.y; };

		struct interval {
			std::optional<Coord> low, high;
		};

		auto const bounds = [&](path<Coord> const &object) -> interval {
			if (object.extent == domain::line) return {};
			if (object.extent == domain::ray) return axis(object.a) < axis(object.b) ? interval{axis(object.a), {}} : interval{{}, axis(object.a)};
			return {(std::min)(axis(object.a), axis(object.b)), (std::max)(axis(object.a), axis(object.b))};
		};
		auto merged = bounds(first);
		auto const other = bounds(second);
		if (other.low && (!merged.low || *merged.low < *other.low)) merged.low = other.low;
		if (other.high && (!merged.high || *merged.high > *other.high)) merged.high = other.high;
		if (merged.low && merged.high && *merged.low > *merged.high) return {};
		auto const source = [&](Coord value) {
			for (auto const endpoint : {first.a, first.b, second.a, second.b})
				if (axis(endpoint) == value) return endpoint;
			FAIL("interval endpoint must come from an input endpoint");
			return first.a;
		};
		if (merged.low && merged.high) {
			auto low = source(*merged.low), high = source(*merged.high);
			if (low == high) return single(low);
			if (high < low) std::swap(low, high);
			return {contact_kind::segment, {}, low, high};
		}
		if (!merged.low && !merged.high) return {contact_kind::line, {}, {}, {}};
		auto const origin = source(merged.low ? *merged.low : *merged.high);
		return {contact_kind::ray, {}, origin, {}};
	}

	inline long double quotient(dyadic const &numerator, dyadic const &denominator) { return rounded(numerator) / rounded(denominator); }

	// Constructions tested on small integer/binary grids have exact products.
	// The slack is an arithmetic error budget in ulps at the supplied scale,
	// not an epsilon applied to an exact predicate or an assumed global contract.
	inline void close(double actual, long double expected, long double scale, int ulps = 64) {
		INFO("actual=" << actual << " expected=" << expected << " scale=" << scale);
		REQUIRE(std::isfinite(actual));
		REQUIRE(std::abs(static_cast<long double>(actual) - expected) <= ulps * std::numeric_limits<double>::epsilon() * (std::max)(1.0L, scale));
	}

	template<geo::coordinate Coord>
	long double point_distance(path<Coord> const &object, geo::point<Coord> query) {
		auto const delta = lift(object.b) - lift(object.a), offset = lift(query) - lift(object.a);
		auto const square = norm(delta), along = inner(delta, offset);
		if (sign(square) == 0 || (object.extent != domain::line && sign(along) <= 0)) return std::sqrt(rounded(norm(offset)));
		if (object.extent == domain::segment && sign(along - square) >= 0) return std::sqrt(rounded(norm(lift(query) - lift(object.b))));
		return std::abs(rounded(determinant(delta, offset))) / std::sqrt(rounded(square));
	}
}

namespace atl_test::geometry_fuzz {
	// Absolute-coordinate circumcenter formula, independent of the production
	// shortest-edge/translated-offset construction. A common denominator makes
	// squared distances and support-circle containment integer comparisons.
	template<geo::coordinate Coord>
	rational_point circumcenter(std::array<geo::point<Coord>, 3> const &points) {
		auto const first = lift(points[0]), second = lift(points[1]), third = lift(points[2]);
		auto const first_norm = norm(first), second_norm = norm(second), third_norm = norm(third);
		auto const denominator = number(2) * (first.x * (second.y - third.y) + second.x * (third.y - first.y) + third.x * (first.y - second.y));
		return {first_norm * (second.y - third.y) + second_norm * (third.y - first.y) + third_norm * (first.y - second.y),
				first_norm * (third.x - second.x) + second_norm * (first.x - third.x) + third_norm * (second.x - first.x), denominator};
	}

	template<geo::coordinate Coord>
	dyadic distance_numerator(rational_point const &center, geo::point<Coord> query) {
		auto const offset = exact_point{center.x - number(query.x) * center.denominator, center.y - number(query.y) * center.denominator};
		return norm(offset);
	}
}
