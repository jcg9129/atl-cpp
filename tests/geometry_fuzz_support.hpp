#pragma once

#include <atl/config.hpp>
#include <atl/geometry/point.hpp>
#include <atl/geometry/segment_core.hpp>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <ranges>
#include <type_traits>
#include <utility>
#include <vector>
#include "fuzz_support.hpp"

namespace atl_test::geometry_fuzz {
	// Small test-owned components: merging relabels every vertex. This keeps
	// the complete-graph oracle independent of the production DSU and sweeps.
	struct components {
		std::vector<std::size_t> labels;

		explicit components(std::size_t count) : labels(count) {
			for (std::size_t index = 0; index < count; ++index) labels[index] = index;
		}

		bool join(std::size_t first, std::size_t second) {
			auto const old = labels[second], replacement = labels[first];
			if (old == replacement) return false;
			for (auto &label : labels)
				if (label == old) label = replacement;
			return true;
		}
	};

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

namespace atl_test::geometry_fuzz {
	// Short replayable clouds. The limit mode deliberately uses original
	// coordinates, never point subtraction in a possibly narrow storage type.
	template<geo::coordinate Coord>
	std::vector<geo::point<Coord>> cloud(std::mt19937_64 &random, std::uint64_t step, std::size_t maximum = 7, bool limits = true, int limit_bits = 62) {
		std::vector<geo::point<Coord>> result;
		std::size_t const count = std::size_t(random() % (maximum + 1));
		std::size_t const circle_offset = std::size_t(random() % 8);
		constexpr std::array<std::array<int, 2>, 8> circle{{{5, 0}, {3, 4}, {0, 5}, {-3, 4}, {-5, 0}, {-3, -4}, {0, -5}, {3, -4}}};
		for (std::size_t index = 0; index < count; ++index) {
			auto value = grid_point<Coord>(random);
			switch (step % 8) {
			case 0: // Dense grid and duplicates.
				value = {Coord(small(random, 1)), Coord(small(random, 1))};
				break;
			case 1:
				value.y = value.x;
				break;
			case 2:
				value = {Coord(index), Coord(index * index)};
				break;
			case 3: {
				auto const &entry = circle[(index + circle_offset) % 8];
				value = {Coord(entry[0]), Coord(entry[1])};
				break;
			}
			case 4:
				if (limits) value = {random_coordinate<Coord>(random, step + index, limit_bits), random_coordinate<Coord>(random, step + index + 1, limit_bits)};
				break;
			case 5:
				value = {Coord(2), Coord(-3)};
				break;
			case 6:
				if constexpr (std::floating_point<Coord>) {
					value.y = value.x;
					if (index % 2 == 0 && value.y != Coord(0)) value.y = std::nextafter(value.y, std::numeric_limits<Coord>::infinity());
				}
				break;
			default:
				break;
			}
			result.push_back(value);
		}
		std::shuffle(result.begin(), result.end(), random);
		return result;
	}

	// Jarvis wrapping with exact test-owned arithmetic; unlike the production
	// monotone chain it chooses a supporting line by scanning all sites.
	// Sorting is used only for duplicates and ordering a straight boundary edge.
	template<geo::coordinate Coord>
	std::vector<geo::point<Coord>> hull(std::vector<geo::point<Coord>> points, bool keep = false) {
		std::ranges::sort(points);
		points.erase(std::unique(points.begin(), points.end()), points.end());
		if (points.size() <= 2) return points;
		std::vector<geo::point<Coord>> strict;
		std::size_t current = 0;
		do {
			strict.push_back(points[current]);
			std::size_t next = current == 0 ? 1 : 0;
			for (std::size_t candidate = 0; candidate < points.size(); ++candidate) {
				if (candidate == current) continue;
				int const side = sign(turn(points[current], points[next], points[candidate]));
				if (side < 0 || (side == 0 && sign(norm(lift(points[candidate]) - lift(points[current])) - norm(lift(points[next]) - lift(points[current]))) > 0)) next = candidate;
			}
			current = next;
		} while (current != 0);
		if (!keep) return strict;
		if (strict.size() == 2) return points; // Entirely collinear.
		std::vector<geo::point<Coord>> boundary;
		for (std::size_t index = 0; index < strict.size(); ++index) {
			auto const first = strict[index], last = strict[(index + 1) % strict.size()];
			std::vector<geo::point<Coord>> edge;
			for (auto const value : points)
				if (value != last && on(path<Coord>{first, last, domain::segment}, value)) edge.push_back(value);
			if (last < first) std::ranges::reverse(edge);
			boundary.insert(boundary.end(), edge.begin(), edge.end());
		}
		return boundary;
	}

	template<geo::coordinate Coord>
	std::vector<geo::vertex_index> hull_ids(std::vector<geo::point<Coord>> const &points, bool keep = false) {
		std::vector<geo::vertex_index> result;
		for (auto const vertex : hull(points, keep)) result.push_back(geo::vertex_index(std::ranges::find(points, vertex) - points.begin()));
		return result;
	}

	// -1 outside, 0 boundary, +1 inside; all edges are checked, no fan search.
	template<geo::coordinate Coord>
	int location(std::vector<geo::point<Coord>> const &polygon, geo::point<Coord> query) {
		if (polygon.empty()) return -1;
		if (polygon.size() <= 2) return on(path<Coord>{polygon.front(), polygon.back(), domain::segment}, query) ? 0 : -1;
		bool boundary = false;
		for (std::size_t index = 0; index < polygon.size(); ++index) {
			int const side = sign(turn(polygon[index], polygon[(index + 1) % polygon.size()], query));
			if (side < 0) return -1;
			boundary |= side == 0;
		}
		return boundary ? 0 : 1;
	}

	// Visible-edge transitions encode the documented nearer-end tangent rule.
	// The pair is unspecified inside, and is represented here by {0,0}.
	template<geo::coordinate Coord>
	std::array<std::size_t, 2> tangent_indices(std::vector<geo::point<Coord>> const &polygon, geo::point<Coord> query) {
		auto const count = polygon.size();
		int const where = location(polygon, query);
		if (count == 0 || where > 0) return {0, 0};
		for (std::size_t index = 0; index < count; ++index)
			if (polygon[index] == query) return {index, index};
		if (count == 1) return {0, 0};
		if (where == 0) {
			for (std::size_t index = 0; index < count; ++index)
				if (on(path<Coord>{polygon[index], polygon[(index + 1) % count], domain::segment}, query)) return {index, (index + 1) % count};
		}
		if (count == 2) {
			if (sign(turn(polygon[0], polygon[1], query)) != 0) return {0, 1};
			std::size_t const nearest = sign(norm(lift(query) - lift(polygon[0])) - norm(lift(query) - lift(polygon[1]))) < 0 ? 0u : 1u;
			return {nearest, nearest};
		}
		std::array<std::size_t, 2> result{count, count};
		for (std::size_t index = 0; index < count; ++index) {
			bool const visible = sign(turn(polygon[index], polygon[(index + 1) % count], query)) < 0;
			bool const previous = sign(turn(polygon[(index + count - 1) % count], polygon[index], query)) < 0;
			if (visible && !previous) result[0] = index;
			if (!visible && previous) result[1] = index;
		}
		return result;
	}

	inline rational_point rational(exact_point const &value) { return {value.x, value.y, number(1)}; }

	inline rational_point positive_denominator(rational_point value) {
		if (sign(value.denominator) < 0) return {-value.x, -value.y, -value.denominator};
		return value;
	}

	inline exact_point rational_delta(rational_point const &first, rational_point const &second) {
		return {first.x * second.denominator - second.x * first.denominator, first.y * second.denominator - second.y * first.denominator};
	}

	inline int rational_turn(rational_point const &origin, rational_point const &first, rational_point const &second) {
		return sign(determinant(rational_delta(first, origin), rational_delta(second, origin)));
	}

	inline bool rational_equal(rational_point const &first, rational_point const &second) {
		auto const delta = rational_delta(first, second);
		return sign(delta.x) == 0 && sign(delta.y) == 0;
	}

	inline std::vector<rational_point> rational_hull(std::vector<rational_point> candidates) {
		std::ranges::sort(candidates, [](auto const &left, auto const &right) {
			auto const delta = rational_delta(left, right);
			return sign(delta.x) != 0 ? sign(delta.x) < 0 : sign(delta.y) < 0;
		});
		candidates.erase(std::unique(candidates.begin(), candidates.end(), rational_equal), candidates.end());
		if (candidates.size() <= 2) return candidates;
		std::vector<rational_point> lower, upper;
		auto const append = [](auto &chain, auto const &value) {
			while (chain.size() >= 2 && rational_turn(chain[chain.size() - 2], chain.back(), value) <= 0) chain.pop_back();
			chain.push_back(value);
		};
		for (auto const &value : candidates) append(lower, value);
		for (auto it = candidates.rbegin(); it != candidates.rend(); ++it) append(upper, *it);
		lower.pop_back();
		upper.pop_back();
		lower.insert(lower.end(), upper.begin(), upper.end());
		return lower;
	}

	// Every intersection vertex is an input vertex in the other hull, or an
	// edge/edge crossing. Enumerate these with homogeneous exact coordinates,
	// then order them by a tiny rational monotone chain. No clipping/deque or
	// production predicates are involved. Collinear overlaps need only endpoints.
	template<geo::coordinate Coord>
	std::vector<rational_point> intersection_vertices(std::vector<geo::point<Coord>> const &first, std::vector<geo::point<Coord>> const &second) {
		std::vector<rational_point> candidates;
		for (auto const value : first)
			if (location(second, value) >= 0) candidates.push_back(rational(lift(value)));
		for (auto const value : second)
			if (location(first, value) >= 0) candidates.push_back(rational(lift(value)));
		for (std::size_t one = 0; one < first.size(); ++one)
			for (std::size_t two = 0; two < second.size(); ++two) {
				auto const hit = meet(path<Coord>{first[one], first[(one + 1) % first.size()], domain::segment}, path<Coord>{second[two], second[(two + 1) % second.size()], domain::segment});
				if (hit.kind == contact_kind::point) candidates.push_back(positive_denominator(hit.at));
			}
		return rational_hull(std::move(candidates));
	}

	inline long double rational_area(std::vector<rational_point> const &polygon) {
		long double result = 0;
		for (std::size_t index = 0; index < polygon.size(); ++index) {
			auto const &first = polygon[index], &second = polygon[(index + 1) % polygon.size()];
			result += quotient(first.x * second.y - first.y * second.x, first.denominator * second.denominator) / 2;
		}
		return result;
	}

	struct squared_ratio {
		dyadic numerator = number(0), denominator = number(1);
	};

	inline bool less(squared_ratio const &first, squared_ratio const &second) {
		return sign(first.numerator * second.denominator - second.numerator * first.denominator) < 0;
	}

	// Closest points on two disjoint convex polygons occur at a vertex and
	// its clamped projection onto an edge. Scan every vertex/edge combination.
	template<geo::coordinate Coord>
	squared_ratio hull_distance_squared(std::vector<geo::point<Coord>> const &first, std::vector<geo::point<Coord>> const &second, bool overlaps) {
		if (overlaps) return {};
		std::optional<squared_ratio> best;
		auto const scan = [&](auto const &vertices, auto const &edges) {
			for (auto const query : vertices)
				for (std::size_t index = 0; index < edges.size(); ++index) {
					auto const anchor = lift(edges[index]), end = lift(edges[(index + 1) % edges.size()]);
					auto const delta = end - anchor, offset = lift(query) - anchor;
					auto const square = norm(delta), along = inner(delta, offset);
					squared_ratio candidate;
					if (sign(square) == 0 || sign(along) <= 0)
						candidate.numerator = norm(offset);
					else if (sign(along - square) >= 0)
						candidate.numerator = norm(lift(query) - end);
					else {
						auto const area = determinant(delta, offset);
						candidate = {area * area, square};
					}
					if (!best || less(candidate, *best)) best = candidate;
				}
		};
		scan(first, second);
		scan(second, first);
		REQUIRE(best.has_value());
		return *best;
	}

	// A result-owning sweep never copy-assigns a test vector while allocation
	// injection is active: libc++/MSVC may discard its old contents on failure.
	// Re-run outside injection, then call a model-based verifier on both results.
	template<typename Operation, typename Verify>
	void allocation_result(Operation operation, Verify verify) {
		using Result = std::invoke_result_t<Operation &>;
		fuzz::allocation_sweep([] { return std::optional<Result>{}; },
							   [&](auto &state) { auto local = operation(); state.emplace(std::move(local)); },
							   [&](auto const &state, bool failed) {
								   if (failed)
									   REQUIRE_FALSE(state.has_value());
								   else {
									   REQUIRE(state.has_value());
									   verify(*state);
								   }
								   auto const repeated = operation();
								   verify(repeated);
							   });
	}
}

namespace atl_test::geometry_fuzz {
	inline bool rational_less(rational_point const &first, rational_point const &second) {
		auto const delta = rational_delta(first, second);
		return sign(delta.x) != 0 ? sign(delta.x) < 0 : sign(delta.y) < 0;
	}

	inline void unique_points(std::vector<rational_point> &points) {
		std::ranges::sort(points, rational_less);
		points.erase(std::unique(points.begin(), points.end(), rational_equal), points.end());
	}

	inline bool rational_on(rational_point const &first, rational_point const &last, rational_point const &query) {
		return rational_turn(first, last, query) == 0
			&& sign(inner(rational_delta(query, first), rational_delta(query, last))) <= 0;
	}

	// Signed winding, using half-open upward/downward crossings. Unlike the
	// production parity ray this also works on CW hole cycles and slit walks.
	inline int winding_number(std::vector<rational_point> const &polygon, rational_point const &query) {
		int result = 0;
		for (std::size_t index = 0; index < polygon.size(); ++index) {
			auto const &first = polygon[index], &last = polygon[(index + 1) % polygon.size()];
			int const low = sign(rational_delta(first, query).y), high = sign(rational_delta(last, query).y);
			int const side = rational_turn(first, last, query);
			if (low <= 0 && high > 0 && side > 0) ++result;
			if (low > 0 && high <= 0 && side < 0) --result;
		}
		return result;
	}

	template<geo::coordinate Coord>
	std::vector<rational_point> rational_polygon(std::vector<geo::point<Coord>> const &polygon) {
		std::vector<rational_point> result;
		for (auto const value : polygon) result.push_back(rational(lift(value)));
		return result;
	}

	inline int polygon_location(std::vector<rational_point> const &polygon, rational_point const &query) {
		for (std::size_t index = 0; index < polygon.size(); ++index)
			if (rational_on(polygon[index], polygon[(index + 1) % polygon.size()], query)) return 0;
		return winding_number(polygon, query) == 0 ? -1 : 1;
	}

	template<geo::coordinate Coord>
	dyadic area2(std::vector<geo::point<Coord>> const &polygon) {
		dyadic result;
		for (std::size_t index = 0; index < polygon.size(); ++index)
			result = result + determinant(lift(polygon[index]), lift(polygon[(index + 1) % polygon.size()]));
		return result;
	}

	template<geo::coordinate Coord>
	bool simple_polygon(std::vector<geo::point<Coord>> const &polygon) {
		if (polygon.size() < 3) return false;
		for (std::size_t first = 0; first < polygon.size(); ++first) {
			auto const next = (first + 1) % polygon.size();
			if (polygon[first] == polygon[next]) return false;
			for (std::size_t second = first + 1; second < polygon.size(); ++second) {
				auto const hit = meet(path<Coord>{polygon[first], polygon[next], domain::segment},
									  path<Coord>{polygon[second], polygon[(second + 1) % polygon.size()], domain::segment});
				bool const adjacent = second == next || (first == 0 && second + 1 == polygon.size());
				if (adjacent) {
					auto const shared = rational(lift(polygon[second == next ? second : 0]));
					if (hit.kind != contact_kind::point || !rational_equal(positive_denominator(hit.at), shared)) return false;
				} else if (hit.kind != contact_kind::empty)
					return false;
			}
		}
		return true;
	}

	// Eight distinct rays spaced by 45 degrees: every edge remains in its
	// own sector. Random radii give convex and concave simple boundaries
	// without rejection based on the implementation being tested.
	template<geo::coordinate Coord>
	std::vector<geo::point<Coord>> radial_polygon(std::mt19937_64 &random) {
		constexpr std::array<std::array<int, 2>, 8> rays{{{1, 0}, {1, 1}, {0, 1}, {-1, 1}, {-1, 0}, {-1, -1}, {0, -1}, {1, -1}}};
		auto const center = grid_point<Coord>(random);
		std::vector<geo::point<Coord>> result;
		for (auto const &ray : rays) {
			int const radius = 1 + int(random() % 4);
			result.push_back({Coord(center.x + Coord(ray[0] * radius)), Coord(center.y + Coord(ray[1] * radius))});
		}
		return result;
	}

	template<geo::coordinate Coord>
	std::vector<geo::segment<Coord>> segments(std::mt19937_64 &random, std::uint64_t step, std::size_t maximum = 5) {
		std::vector<geo::segment<Coord>> result;
		for (std::size_t index = 0, count = std::size_t(random() % (maximum + 1)); index < count; ++index) {
			auto first = grid_point<Coord>(random), last = grid_point<Coord>(random);
			switch (step % 6) {
			case 0:
				first.x = last.x = Coord(0);
				break;
			case 1:
				first.y = first.x;
				last.y = last.x;
				break;
			case 2:
				first = {};
				break;
			case 3:
				last = first;
				break;
			case 4:
				if (!result.empty()) {
					first = result.front().b;
					last = result.front().a;
				}
				break;
			default:
				break;
			}
			result.push_back({first, last});
		}
		return result;
	}

	// All endpoints plus isolated pair crossings. Overlap endpoints are
	// already endpoints; splitting each input at this set handles every
	// overlap and duplicate with no special sweep/event logic.
	template<geo::coordinate Coord>
	std::vector<rational_point> segment_vertices(std::vector<geo::segment<Coord>> const &input) {
		std::vector<rational_point> result;
		for (auto const &value : input) {
			result.push_back(rational(lift(value.a)));
			result.push_back(rational(lift(value.b)));
		}
		for (std::size_t first = 0; first < input.size(); ++first)
			for (std::size_t second = first + 1; second < input.size(); ++second) {
				auto const hit = meet(path<Coord>{input[first].a, input[first].b, domain::segment}, path<Coord>{input[second].a, input[second].b, domain::segment});
				if (hit.kind == contact_kind::point) result.push_back(positive_denominator(hit.at));
			}
		unique_points(result);
		return result;
	}

	struct model_event {
		rational_point at;
		std::vector<std::uint32_t> starting, ending, passing;
	};

	template<geo::coordinate Coord>
	std::vector<model_event> segment_events(std::vector<geo::segment<Coord>> const &input) {
		std::vector<model_event> result;
		for (auto const &value : segment_vertices(input)) {
			model_event event{value, {}, {}, {}};
			std::size_t incident = 0;
			for (std::size_t index = 0; index < input.size(); ++index) {
				auto const low = rational(lift((std::min)(input[index].a, input[index].b)));
				auto const high = rational(lift((std::max)(input[index].a, input[index].b)));
				if (!rational_on(low, high, value)) continue;
				++incident;
				bool const at_low = rational_equal(low, value), at_high = rational_equal(high, value);
				if (at_low) event.starting.push_back(std::uint32_t(index));
				if (at_high) event.ending.push_back(std::uint32_t(index));
				if (!at_low && !at_high) event.passing.push_back(std::uint32_t(index));
			}
			if (incident >= 2) result.push_back(std::move(event));
		}
		return result;
	}

	struct model_piece {
		std::size_t first, last;
		std::vector<std::uint32_t> supports;
	};

	struct subdivision {
		std::vector<rational_point> vertices;
		std::vector<model_piece> pieces;
		std::size_t components = 0;
	};

	template<geo::coordinate Coord>
	subdivision subdivide(std::vector<geo::segment<Coord>> const &input) {
		subdivision result{segment_vertices(input), {}, 0};
		for (std::size_t index = 0; index < input.size(); ++index) {
			std::optional<std::size_t> previous;
			for (std::size_t vertex = 0; vertex < result.vertices.size(); ++vertex) {
				if (!rational_on(rational(lift(input[index].a)), rational(lift(input[index].b)), result.vertices[vertex])) continue;
				if (previous) {
					auto found = std::ranges::find_if(result.pieces, [&](auto const &piece) { return piece.first == *previous && piece.last == vertex; });
					if (found == result.pieces.end())
						result.pieces.push_back({*previous, vertex, {std::uint32_t(index)}});
					else
						found->supports.push_back(std::uint32_t(index));
				}
				previous = vertex;
			}
		}
		// Tiny flood fill, including isolated vertices; no production DSU.
		std::vector<bool> reached(result.vertices.size(), false);
		for (std::size_t vertex = 0; vertex < reached.size(); ++vertex) {
			if (reached[vertex]) continue;
			++result.components;
			reached[vertex] = true;
			std::vector<std::size_t> pending{vertex};
			while (!pending.empty()) {
				auto const current = pending.back();
				pending.pop_back();
				for (auto const &piece : result.pieces) {
					if (piece.first != current && piece.last != current) continue;
					auto const other = piece.first == current ? piece.last : piece.first;
					if (!reached[other]) {
						reached[other] = true;
						pending.push_back(other);
					}
				}
			}
		}
		return result;
	}
}

namespace atl_test::geometry_fuzz {
	// Use symbolic vertices, never rounded arrangement positions, for face
	// membership. Bounded faces are outer CCW walks plus CW holes/slits.
	template<typename Arrangement>
	std::vector<rational_point> cycle_points(Arrangement const &arr, std::vector<rational_point> const &vertices, std::uint32_t start) {
		std::vector<rational_point> result;
		auto current = start;
		do {
			REQUIRE(current < arr.next.size());
			REQUIRE(arr.origin[current] < vertices.size());
			result.push_back(vertices[arr.origin[current]]);
			REQUIRE(result.size() <= arr.next.size());
			current = arr.next[current];
		} while (current != start);
		return result;
	}

	template<typename Arrangement>
	std::uint32_t containing_face(Arrangement const &arr, std::vector<rational_point> const &vertices, rational_point const &query) {
		std::uint32_t result = 0;
		for (std::size_t face_index = 1; face_index < arr.faces.size(); ++face_index) {
			auto const &face = arr.faces[face_index];
			int winding_sum = winding_number(cycle_points(arr, vertices, face.outer), query);
			for (auto const start : face.holes) winding_sum += winding_number(cycle_points(arr, vertices, start), query);
			if (winding_sum == 0) continue;
			REQUIRE(result == 0);
			result = std::uint32_t(face_index);
		}
		return result;
	}
}

namespace atl_test::geometry_fuzz {
	inline dyadic absolute(dyadic value) { return sign(value) < 0 ? -value : value; }

	template<geo::coordinate Coord>
	dyadic metric_key(geo::point<Coord> first, geo::point<Coord> second, bool manhattan) {
		auto const delta = lift(first) - lift(second);
		return manhattan ? absolute(delta.x) + absolute(delta.y) : norm(delta);
	}

	// All pairs, exact keys, and deliberately quadratic component relabeling.
	// Euclidean MSTs have the same sorted squared-edge keys, even on ties:
	// Kruskal takes a fixed number of edges from every equal-weight class.
	template<geo::coordinate Coord>
	std::vector<dyadic> kruskal_keys(std::vector<geo::point<Coord>> const &points, bool manhattan) {
		struct weighted_pair {
			std::size_t first, second;
			dyadic key;
		};

		std::vector<weighted_pair> pairs;
		for (std::size_t first = 0; first < points.size(); ++first)
			for (std::size_t second = first + 1; second < points.size(); ++second)
				pairs.push_back({first, second, metric_key(points[first], points[second], manhattan)});
		std::ranges::sort(pairs, [](auto const &first, auto const &second) { return sign(first.key - second.key) < 0; });
		components groups(points.size());
		std::vector<dyadic> result;
		for (auto const &pair : pairs)
			if (groups.join(pair.first, pair.second)) result.push_back(pair.key);
		return result;
	}

	template<geo::coordinate Coord>
	std::vector<dyadic> tree_keys(std::vector<geo::point<Coord>> const &points, std::vector<std::array<geo::vertex_index, 2>> const &edges, bool manhattan) {
		REQUIRE(!points.empty());
		REQUIRE(edges.size() == points.size() - 1);
		components groups(points.size());
		std::vector<dyadic> result;
		for (auto const &edge : edges) {
			REQUIRE(edge[0] < points.size());
			REQUIRE(edge[1] < points.size());
			bool const joined = groups.join(edge[0], edge[1]);
			REQUIRE(joined);
			result.push_back(metric_key(points[edge[0]], points[edge[1]], manhattan));
		}
		REQUIRE(std::ranges::all_of(groups.labels, [&](auto label) { return label == groups.labels[0]; }));
		return result;
	}

	using mesh_edge = std::pair<geo::vertex_index, geo::vertex_index>;
	using mesh_incidence = std::map<mesh_edge, std::vector<std::array<std::size_t, 2>>>;

	inline mesh_edge undirected(geo::vertex_index first, geo::vertex_index second) { return {(std::min)(first, second), (std::max)(first, second)}; }

	// Record triangle/slot owners, verifying exact positive orientation and
	// opposite directions on each interior edge. Boundary is checked by callers.
	template<geo::coordinate Coord>
	mesh_incidence mesh(std::vector<geo::point<Coord>> const &points, std::vector<std::array<geo::vertex_index, 3>> const &triangles, dyadic const &expected_area) {
		mesh_incidence result;
		dyadic total;
		for (std::size_t index = 0; index < triangles.size(); ++index) {
			auto const &triangle = triangles[index];
			for (auto vertex : triangle) REQUIRE(vertex < points.size());
			auto const area = turn(points[triangle[0]], points[triangle[1]], points[triangle[2]]);
			REQUIRE(sign(area) > 0);
			total = total + area;
			for (std::size_t slot = 0; slot < 3; ++slot)
				result[undirected(triangle[slot], triangle[(slot + 1) % 3])].push_back({index, slot});
		}
		REQUIRE(equal(total, absolute(expected_area)));
		for (auto const &[edge, owners] : result) {
			REQUIRE(owners.size() <= 2);
			if (owners.size() != 2) continue;
			auto const &first = triangles[owners[0][0]], &second = triangles[owners[1][0]];
			REQUIRE(first[owners[0][1]] == second[(owners[1][1] + 1) % 3]);
			REQUIRE(first[(owners[0][1] + 1) % 3] == second[owners[1][1]]);
		}
		return result;
	}

	// Separating-axis certificate: interiors of two positive CCW triangles
	// are disjoint iff an edge of either has the other entirely on its right.
	template<geo::coordinate Coord>
	bool separated(std::vector<geo::point<Coord>> const &points, std::array<geo::vertex_index, 3> const &first, std::array<geo::vertex_index, 3> const &second) {
		for (int side = 0; side < 2; ++side) {
			auto const &one = side == 0 ? first : second, &two = side == 0 ? second : first;
			for (std::size_t slot = 0; slot < 3; ++slot) {
				bool outside = true;
				for (auto vertex : two)
					outside &= sign(turn(points[one[slot]], points[one[(slot + 1) % 3]], points[vertex])) <= 0;
				if (outside) return true;
			}
		}
		return false;
	}

	// A rectangle with downward notches. Distinct x intervals keep all teeth
	// disjoint; varying their depths yields many reflex and straight vertices.
	template<geo::coordinate Coord>
	std::vector<geo::point<Coord>> comb_polygon(std::mt19937_64 &random, std::size_t teeth, bool straight = false) {
		std::vector<geo::point<Coord>> result{{0, 0}, {Coord(4 * teeth + 2), 0}, {Coord(4 * teeth + 2), 8}};
		for (std::size_t index = teeth; index != 0; --index) {
			Coord const right = Coord(4 * index), left = Coord(4 * index - 2), depth = Coord(2 + random() % 4);
			result.push_back({right, 8});
			if (straight) result.push_back({right, 6});
			result.push_back({right, depth});
			result.push_back({left, depth});
			result.push_back({left, 8});
		}
		result.push_back({0, 8});
		return result;
	}
}
