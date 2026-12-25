#pragma once

/** @file
 * @brief Exact degree-six arithmetic for convex closest-feature decisions.
 */
#include <atl/geometry/point.hpp>
#include <atl/types/alias.hpp>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>

namespace atl::geometry::detail {
	/**
	 * @brief Fixed-size signed magnitude accumulator, using portable uint128 products.
	 * Closest-feature comparisons have degree six in coordinates below 2^61:
	 * all magnitudes are below 2^390, including rational cross multiplication.
	 * Eight limbs cover integral inputs; 256 limbs cover floating dyadic fallbacks.
	 * @tparam Limbs Number of 64-bit magnitude limbs.
	 */
	template<std::size_t Limbs>
	class closest_integer_storage {
		std::array<uint64, Limbs> words_{}; ///< Magnitude, least significant limb first.
		int sign_ = 0;						///< -1, 0, or 1; zero has an empty magnitude.

	public:
		/** @brief Compare unsigned magnitudes. */
		static int magnitude_order(closest_integer_storage const &a, closest_integer_storage const &b) {
			for (std::size_t i = Limbs; i != 0; --i)
				if (a.words_[i - 1] != b.words_[i - 1]) return a.words_[i - 1] < b.words_[i - 1] ? -1 : 1;
			return 0;
		}

		/** @brief Number of significant magnitude bits. */
		int bits() const {
			for (std::size_t i = Limbs; i != 0; --i)
				if (words_[i - 1] != 0) return int(64 * (i - 1)) + 64 - std::countl_zero(words_[i - 1]);
			return 0;
		}

		/** @brief Exact left shift; the result must fit the accumulator. */
		closest_integer_storage shifted(int const count) const {
			closest_integer_storage out;
			out.sign_ = sign_;
			std::size_t const whole = std::size_t(count / 64);
			unsigned const part = unsigned(count % 64);
			for (std::size_t i = whole; i < Limbs; ++i) {
				out.words_[i] = words_[i - whole] << part;
				if (part != 0 && i > whole) out.words_[i] |= words_[i - whole - 1] >> (64 - part);
			}
			return out;
		}

		/** @brief An exact input integer. */
		template<std::signed_integral T>
		explicit closest_integer_storage(T const value) : sign_(value > 0 ? 1 : value < 0 ? -1
																						  : 0) {
			uint64 const unsigned_value = uint64(value);
			words_[0] = value < 0 ? uint64(0) - unsigned_value : unsigned_value;
		}

		/** @brief The exact integer zero. */
		closest_integer_storage() = default;

		/** @brief Exact sign. */
		int sign() const { return sign_; }

		/** @brief Exact negation. */
		friend closest_integer_storage operator-(closest_integer_storage a) {
			a.sign_ = -a.sign_;
			return a;
		}

		/** @brief Exact sum within the degree-six envelope. */
		friend closest_integer_storage operator+(closest_integer_storage const &a, closest_integer_storage const &b) {
			if (a.sign_ == 0) return b;
			if (b.sign_ == 0) return a;
			closest_integer_storage out;
			if (a.sign_ == b.sign_) {
				out.sign_ = a.sign_;
				uint64 carry = 0;
				for (std::size_t i = 0; i < Limbs; ++i) {
					uint128 const sum = uint128(a.words_[i]) + b.words_[i] + carry;
					out.words_[i] = uint64(sum);
					carry = uint64(sum >> 64);
				}
			} else {
				int const order = magnitude_order(a, b);
				if (order == 0) return out;
				auto const &large = order > 0 ? a : b;
				auto const &lesser = order > 0 ? b : a;
				out.sign_ = large.sign_;
				uint64 borrow = 0;
				for (std::size_t i = 0; i < Limbs; ++i) {
					uint128 const difference = uint128(large.words_[i]) - lesser.words_[i] - borrow;
					out.words_[i] = uint64(difference);
					borrow = uint64(difference >> 64) & 1;
				}
			}
			return out;
		}

		/** @brief Exact difference. */
		friend closest_integer_storage operator-(closest_integer_storage const &a, closest_integer_storage const &b) { return a + -b; }

		/** @brief Exact product within the degree-six envelope. */
		friend closest_integer_storage operator*(closest_integer_storage const &a, closest_integer_storage const &b) {
			closest_integer_storage out;
			if (a.sign_ == 0 || b.sign_ == 0) return out;
			out.sign_ = a.sign_ * b.sign_;
			std::size_t const an = std::size_t((a.bits() + 63) / 64), bn = std::size_t((b.bits() + 63) / 64);
			for (std::size_t i = 0; i < an; ++i) {
				uint64 carry = 0;
				for (std::size_t j = 0; j < bn && i + j < Limbs; ++j) {
					uint128 const product = uint128(a.words_[i]) * b.words_[j] + out.words_[i + j] + carry;
					out.words_[i + j] = uint64(product);
					carry = uint64(product >> 64);
				}
				if (i + bn < Limbs) out.words_[i + bn] = carry;
			}
			return out;
		}

		/** @brief Correctly rounded binary64 quotient, ties to even; positive denominator. */
		static float64 quotient(closest_integer_storage numerator, closest_integer_storage denominator, int const binary_exponent = 0) {
			if (numerator.sign_ == 0) return 0;
			int const result_sign = numerator.sign_;
			numerator.sign_ = 1;
			int exponent = numerator.bits() - denominator.bits();
			if (exponent >= 0)
				denominator = denominator.shifted(exponent);
			else
				numerator = numerator.shifted(-exponent);
			if (magnitude_order(numerator, denominator) < 0) {
				numerator = numerator.shifted(1);
				--exponent;
			}
			exponent += binary_exponent;
			if (exponent < -1075) return float64(result_sign) * 0.0;
			if (exponent == -1075)
				return float64(result_sign) * (magnitude_order(numerator, denominator) > 0 ? 0x1p-1074 : 0.0);
			int const digits = (std::min)(53, exponent + 1075);
			uint64 significand = 0;
			for (int i = 0; i < digits; ++i) {
				significand <<= 1;
				if (magnitude_order(numerator, denominator) >= 0) {
					numerator = numerator - denominator;
					++significand;
				}
				if (i + 1 != digits) numerator = numerator.shifted(1);
			}
			int const rounding = magnitude_order(numerator.shifted(1), denominator);
			if (rounding > 0 || (rounding == 0 && (significand & 1) != 0)) ++significand;
			return float64(result_sign) * std::scalbn(float64(significand), exponent - digits + 1);
		}
	};

	/** @brief Integral degree-six accumulator. */
	using closest_integer = closest_integer_storage<8>;

	/** @brief Optional exact floating arithmetic, installed by the operations umbrella. */
	template<coordinate T>
	struct closest_arithmetic {
		static_assert(sizeof(T) == 0, "Include <atl/geometry/convex_polygon_operations.hpp> before using floating closest points");
	};

	/** @brief Integral closest-feature decisions use widened integer polynomials. */
	template<coordinate T>
		requires std::signed_integral<T>
	struct closest_arithmetic<T> {
		using scalar = closest_integer;
	};
}
