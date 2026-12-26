#pragma once

/** @file
 * @brief Exact expansion arithmetic for floating convex closest-feature decisions.
 */
#include <atl/geometry/detail/closest_arithmetic.hpp>
#include <atl/geometry/predicates_floating.hpp>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <memory>
#include <utility>
#include <variant>
#include <vector>

namespace atl::geometry::detail {
	/**
	 * @brief Exact polynomial scalar built from the shared error-free expansion primitives.
	 * @pre Finite intermediates with representable exact residuals, including
	 * subtraction-tail products; see geometry.md, "Floating expansion bounds".
	 * closest_floating selects this path within its sufficient input envelope
	 * and exact dyadic arithmetic outside it.
	 */
	class closest_expansion {
		std::vector<float64> components_; ///< Non-overlapping components, least significant first.

		/** @brief Tag for a result buffer of a given size, filled by an expansion primitive. */
		struct sized {};

		/** @brief A zero-filled buffer of @p n components, sized once (no regrowth). */
		closest_expansion(sized, std::size_t const n) : components_(n) {}

	public:
		/** @brief An exact input scalar. */
		explicit closest_expansion(float64 const v = 0) : components_{v} {}

		/** @brief Exact sign of the expansion. */
		[[nodiscard]] int sign() const {
			float64 const v = components_.back();
			return v > 0 ? 1 : v < 0 ? -1
									 : 0;
		}

		/** @brief Exact components, least significant first. */
		std::vector<float64> const &components() const { return components_; }

		/** @brief Rounded construction, never used for a predicate. */
		[[nodiscard]] float64 estimate() const {
			float64 result = 0;
			for (float64 const v : components_) result += v;
			return result;
		}

		/** @brief Exact sum, dropping zero components. */
		friend closest_expansion operator+(closest_expansion const &a, closest_expansion const &b) {
			closest_expansion result(sized{}, a.components_.size() + b.components_.size());
			int const size = atl::geometry::detail::expansion_sum(
				static_cast<int>(a.components_.size()), a.components_.data(),
				static_cast<int>(b.components_.size()), b.components_.data(), result.components_.data());
			result.components_.resize(static_cast<std::size_t>(size));
			return result;
		}

		/** @brief Exact negation. */
		friend closest_expansion operator-(closest_expansion a) {
			for (float64 &v : a.components_) v = -v;
			return a;
		}

		/** @brief Exact difference. */
		friend closest_expansion operator-(closest_expansion const &a, closest_expansion const &b) {
			return a + -b;
		}

		/** @brief Exact product through scale_expansion and expansion_sum. */
		friend closest_expansion operator*(closest_expansion const &a, closest_expansion const &b) {
			std::size_t const capacity = 2 * a.components_.size() * b.components_.size();
			closest_expansion result(sized{}, capacity);
			std::vector<float64> scratch(capacity), scaled(2 * a.components_.size());
			int const size = atl::geometry::detail::expansion_product(
				static_cast<int>(a.components_.size()), a.components_.data(),
				static_cast<int>(b.components_.size()), b.components_.data(), result.components_.data(),
				scratch.data(), scaled.data());
			result.components_.resize(static_cast<std::size_t>(size));
			return result;
		}

		/** @brief Correctly rounded exact rational construction, ties to even. */
		static float64 quotient(closest_expansion const &numerator, closest_expansion const &denominator) {
			if (numerator.sign() == 0) return 0;
			if (numerator.sign() < 0) return -quotient(-numerator, denominator);
			float64 lower = numerator.estimate() / denominator.estimate();
			while ((numerator - closest_expansion(lower) * denominator).sign() < 0)
				lower = std::nextafter(lower, 0.0);
			float64 upper = std::nextafter(lower, (std::numeric_limits<float64>::infinity)());
			while ((numerator - closest_expansion(upper) * denominator).sign() >= 0) {
				lower = upper;
				upper = std::nextafter(lower, (std::numeric_limits<float64>::infinity)());
			}
			int const midpoint = (numerator * closest_expansion(2) - (closest_expansion(lower) + closest_expansion(upper)) * denominator).sign();
			return midpoint > 0 || (midpoint == 0 && (std::bit_cast<uint64>(lower) & 1) != 0) ? upper : lower;
		}
	};

	/**
	 * @brief Exact dyadic fallback outside the sufficient expansion envelope.
	 * A binary64 scalar is an integer times 2^exponent. Degree-six polynomials
	 * span fewer than 12600 bits over the entire finite binary64 exponent range;
	 * 16384 bits also cover midpoint comparisons and quotient normalization.
	 */
	class closest_dyadic {
		using integer = closest_integer_storage<256>;
		integer value_;	   ///< Signed integer significand.
		int exponent_ = 0; ///< Power of two multiplying value_.

		/** @brief Exact arithmetic result. */
		closest_dyadic(integer const &value, int const exponent) : value_(value), exponent_(exponent) {}

	public:
		/** @brief Exact binary64 decomposition, including subnormal values. */
		explicit closest_dyadic(float64 const value = 0) {
			uint64 const bits = std::bit_cast<uint64>(value);
			int const field = int((bits >> 52) & 2047);
			int64 const significand = int64((bits & ((uint64(1) << 52) - 1)) | (field == 0 ? 0 : uint64(1) << 52));
			value_ = integer((bits >> 63) != 0 ? -significand : significand);
			exponent_ = field == 0 ? -1074 : field - 1075;
		}

		/** @brief Exact sign. */
		int sign() const { return value_.sign(); }

		/** @brief Exact negation. */
		friend closest_dyadic operator-(closest_dyadic const &a) { return {-a.value_, a.exponent_}; }

		/** @brief Exact sum after aligning binary exponents. */
		friend closest_dyadic operator+(closest_dyadic const &a, closest_dyadic const &b) {
			if (a.sign() == 0) return b;
			if (b.sign() == 0) return a;
			int const exponent = (std::min)(a.exponent_, b.exponent_);
			return {a.value_.shifted(a.exponent_ - exponent) + b.value_.shifted(b.exponent_ - exponent), exponent};
		}

		/** @brief Exact difference. */
		friend closest_dyadic operator-(closest_dyadic const &a, closest_dyadic const &b) { return a + -b; }

		/** @brief Exact product. */
		friend closest_dyadic operator*(closest_dyadic const &a, closest_dyadic const &b) {
			return {a.value_ * b.value_, a.exponent_ + b.exponent_};
		}

		/** @brief Correctly rounded exact rational construction, including subnormals. */
		static float64 quotient(closest_dyadic const &n, closest_dyadic const &d) {
			return integer::quotient(n.value_, d.value_, n.exponent_ - d.exponent_);
		}
	};

	/** @brief Expansions in the ordinary envelope; exact dyadics for the remaining exponents. */
	class closest_floating {
		using fallback = std::shared_ptr<closest_dyadic const>;
		std::variant<closest_expansion, fallback> value_; ///< Immutable exact value.

		/** @brief Wrap an expansion result. */
		explicit closest_floating(closest_expansion value) : value_(std::move(value)) {}

		/** @brief Wrap a dyadic result without a large inline accumulator. */
		explicit closest_floating(closest_dyadic const &value) : value_(std::make_shared<closest_dyadic const>(value)) {}

		/** @brief Exact conversion of a small expansion to a dyadic integer. */
		closest_dyadic dyadic() const {
			if (auto const *p = std::get_if<fallback>(&value_)) return **p;
			closest_dyadic out;
			for (float64 const component : std::get<closest_expansion>(value_).components()) out = out + closest_dyadic(component);
			return out;
		}

	public:
		/** @brief An exact input coordinate; no floating operation on extreme exponents. */
		explicit closest_floating(float64 const value = 0) : value_(closest_expansion(value)) {
			if (value != 0 && (std::abs(value) < 0x1p-100 || std::abs(value) > 0x1p100))
				value_ = std::make_shared<closest_dyadic const>(value);
		}

		/** @brief Exact sign. */
		int sign() const {
			if (auto const *p = std::get_if<closest_expansion>(&value_)) return p->sign();
			return std::get<fallback>(value_)->sign();
		}

		/** @brief Exact negation. */
		friend closest_floating operator-(closest_floating const &a) {
			if (auto const *p = std::get_if<closest_expansion>(&a.value_)) return closest_floating(-*p);
			return closest_floating(-a.dyadic());
		}

		/** @brief Exact addition. */
		friend closest_floating operator+(closest_floating const &a, closest_floating const &b) {
			if (a.value_.index() == 0 && b.value_.index() == 0)
				return closest_floating(std::get<closest_expansion>(a.value_) + std::get<closest_expansion>(b.value_));
			return closest_floating(a.dyadic() + b.dyadic());
		}

		/** @brief Exact subtraction. */
		friend closest_floating operator-(closest_floating const &a, closest_floating const &b) { return a + -b; }

		/** @brief Exact multiplication. */
		friend closest_floating operator*(closest_floating const &a, closest_floating const &b) {
			if (a.value_.index() == 0 && b.value_.index() == 0)
				return closest_floating(std::get<closest_expansion>(a.value_) * std::get<closest_expansion>(b.value_));
			return closest_floating(a.dyadic() * b.dyadic());
		}

		/** @brief Round only the final exact quotient, ties to even. */
		static float64 quotient(closest_floating const &n, closest_floating const &d) {
			if (n.value_.index() == 0 && d.value_.index() == 0)
				return closest_expansion::quotient(std::get<closest_expansion>(n.value_), std::get<closest_expansion>(d.value_));
			return closest_dyadic::quotient(n.dyadic(), d.dyadic());
		}
	};

	/** @brief Floating closest-feature arithmetic is supplied only by the full header. */
	template<std::floating_point T>
		requires coordinate<T>
	struct closest_arithmetic<T> {
		using scalar = closest_floating;
	};
}
