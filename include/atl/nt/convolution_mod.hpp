#pragma once

/** @file
 * @brief Modular convolution with the full transform and fallback algorithms.
 */
#include <atl/nt/fft.hpp>
#include <atl/nt/mod_int_core.hpp>
#include <atl/nt/modular.hpp>
#include <atl/nt/montgomery.hpp>
#include <atl/nt/ntt_engine_core.hpp>
#include <atl/nt/power.hpp>
#include <atl/nt/primality.hpp>
#include <atl/types/alias.hpp>
#include <atl/types/concepts.hpp>
#include <atl/utils/assert.hpp>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstddef>
#include <limits>
#include <memory>
#include <ranges>
#include <type_traits>
#include <utility>
#include <vector>

#include <atl/nt/detail/convolution_base.hpp>

namespace atl {
	namespace detail {
		/**
		 * @brief The three NTT primes behind the CRT paths (all with primitive root
		 *        3; product ~ 7.8·10^25). Their 2-adic headroom is 2^25, 2^26 and
		 *        2^23 (998244353 = 119·2^23 + 1), so a CRT transform is capped at
		 *        2^23 points.
		 */
		inline constexpr uint32 crt_primes[3] = {167772161, 469762049, 998244353};

		/**
		 * @brief Measured numerical bound for split FFTs, with a 2x margin to
		 *        the half-integer rounding threshold.
		 */
		inline constexpr std::size_t fft_split_size_limit = std::size_t(1) << 17;

		/**
		 * @brief Largest planned size for the three-digit split (and its
		 *        assertion): the measured speed crossover with scalar three-prime
		 *        Garner for distinct operands. Its measured rounding error keeps a
		 *        2x margin to the half-integer threshold well beyond this.
		 */
		inline constexpr std::size_t fft_split3_size_limit = std::size_t(1) << 20;

		/**
		 * @brief Largest planned size at which the driver squares through the
		 *        three-digit split: scalar Garner squares save more transforms.
		 */
		inline constexpr std::size_t fft_split3_square_size_limit = std::size_t(1) << 18;

		/**
		 * @brief Whether every true coefficient of `a * b` stays below the product
		 *        of `crt_primes`, determined from the inputs' maxima: the
		 *        precondition of the Garner tier.
		 */
		template<mod_int_range A, mod_int_range B>
		bool garner_fits(A const &a, B const &b) {
			using ZA = std::ranges::range_value_t<A const>;
			using ZB = std::ranges::range_value_t<B const>;
			uint64 top_a = 0, top_b = 0;
			for (auto first = std::ranges::begin(a); first != std::ranges::end(a); ++first)
				top_a = (std::max)(top_a, uint64(ZA(*first).value()));
			for (auto first = std::ranges::begin(b); first != std::ranges::end(b); ++first)
				top_b = (std::max)(top_b, uint64(ZB(*first).value()));
			uint128 const bound = uint128(crt_primes[0]) * crt_primes[1] * crt_primes[2];
			return top_a == 0 || top_b == 0
				|| uint128(top_a) <= (bound - 1) / (std::min)(std::size_t(std::ranges::size(a)), std::size_t(std::ranges::size(b))) / top_b;
		}

		/**
		 * @brief Balanced 15-bit FFT split with overlap-add for lopsided inputs.
		 * @pre Nonzero lengths, modulus <= 2^30, planned size <= 2^17 (asserted).
		 * Centered residues split into signed halves bounded by 2^14. Anchored
		 * roots limit accumulated phase error; integer recovery rounds each of
		 * the ll, lh, hl and hh products separately. The size limit is a measured
		 * numerical bound with a 2x margin to the half-integer rounding threshold.
		 */
		template<static_mod_int Z, residue_accessor<Z> GetA, residue_accessor<Z> GetB>
			requires(Z::mod() <= (uint64(1) << 30))
		std::vector<Z> fft_split_convolution(std::size_t n, GetA const &at_a, std::size_t m,
											 GetB const &at_b, bool is_square = false) {
			using U = decltype(Z::mod());
			atl_assert(n != 0 && m != 0 && Z::mod() <= (uint64(1) << 30));
			atl_assert(atl::detail::planned_ntt_size(n, m) <= atl::detail::fft_split_size_limit);
			std::size_t const need = n + m - 1;
			std::size_t const size = atl::detail::planned_ntt_size(n, m);
			std::size_t const shortest = (std::min)(n, m), longest = (std::max)(n, m);
			std::size_t const step = size - shortest + 1;
			auto const at_short = [&](std::size_t i) { return n <= m ? at_a(i) : at_b(i); };
			auto const at_long = [&](std::size_t i) { return n <= m ? at_b(i) : at_a(i); };
			auto const split = [](U v) {
				int64 const sv = v > Z::mod() / 2 ? int64(v) - int64(Z::mod()) : int64(v);
				int64 const hi = (sv + (int64(1) << 14)) >> 15;
				return cplx{double(sv - hi * (int64(1) << 15)), double(hi)};
			};
			std::vector<cplx> in1(size), in2;
			if (!is_square) {
				in2.resize(size);
				for (std::size_t i = 0; i < shortest; ++i) in2[i] = split(at_short(i));
				atl::fft(in2);
			}
			std::vector<cplx> const &rhs = is_square ? in1 : in2;
			std::vector<cplx> out1(size), out2(size);
			double const inv = 1.0 / double(size);
			uint64 const mod = Z::mod();
			auto const norm = [&](int64 x) { return uint64(((x % int64(mod)) + int64(mod)) % int64(mod)); };
			std::vector<uint64> acc(need + size, 0);
			for (std::size_t at = 0; at < longest; at += step) {
				std::size_t const len = (std::min)(step, longest - at);
				for (std::size_t i = 0; i < len; ++i) in1[i] = split(at_long(at + i));
				std::ranges::fill(in1.begin() + std::ptrdiff_t(len), in1.end(), cplx{0, 0});
				atl::fft(in1);
				for (std::size_t j = 0; j < size; ++j) {
					std::size_t const k = (size - j) & (size - 1);
					cplx const pa = (in1[j] + in1[k].conj()) * cplx{0.5, 0};
					cplx const qa = (in1[j] - in1[k].conj()) * cplx{0, -0.5};
					out1[j] = (pa * rhs[j]).conj();
					out2[j] = (qa * rhs[j]).conj();
				}
				atl::fft(out1);
				atl::fft(out2);
				for (std::size_t i = 0, valid = (std::min)(size, len + shortest - 1); i < valid; ++i) {
					int64 const ll = std::llround(out1[i].re * inv);
					int64 const lh_hl = std::llround(-out1[i].im * inv) + std::llround(out2[i].re * inv);
					int64 const hh = std::llround(-out2[i].im * inv);
					uint64 const sum = norm(ll) + (norm(lh_hl) << 15) % mod + (norm(hh) << 30) % mod;
					acc[at + i] = (acc[at + i] + sum) % mod;
				}
			}
			std::vector<Z> c(need);
			for (std::size_t i = 0; i < need; ++i) c[i] = Z(acc[i]);
			return c;
		}

		/**
		 * @brief Balanced three-digit 10-bit FFT split, with overlap-add.
		 * @pre Nonzero lengths, modulus <= 2^30, and planned size no greater than
		 *      fft_split3_size_limit (asserted). Round-to-nearest without fast-math.
		 * Centering bounds all digits by 2^9. Three forward and three inverse FFTs
		 * recover C0..C4; a square uses two forward FFTs. Overlap-add caches two
		 * short-operand spectra and uses two forward/three inverse FFTs per chunk.
		 * Conjugate pairs let the input buffers also hold the five packed sums.
		 * Each sum is rounded separately and combined by exact int64 Horner
		 * reduction. The size limit is a speed crossover; the measured rounding
		 * error stays within a 2x margin to the half-integer threshold beyond it.
		 */
		template<static_mod_int Z, residue_accessor<Z> GetA, residue_accessor<Z> GetB>
			requires(Z::mod() <= (uint64(1) << 30))
		std::vector<Z> fft_split3_convolution(std::size_t n, GetA const &at_a, std::size_t m,
											  GetB const &at_b, bool is_square = false) {
			atl_assert(n != 0 && m != 0);
			atl_assert(atl::detail::planned_ntt_size(n, m) <= atl::detail::fft_split3_size_limit);
			using U = decltype(Z::mod());
			std::size_t const size = atl::detail::planned_ntt_size(n, m);
			std::size_t const shortest = (std::min)(n, m), longest = (std::max)(n, m);
			std::size_t const step = size - shortest + 1, need = n + m - 1;
			bool const overlap = longest > step;
			auto const at_short = [&](std::size_t i) {
				return n <= m ? at_a(i) : at_b(i);
			};
			auto const at_long = [&](std::size_t i) {
				return n <= m ? at_b(i) : at_a(i);
			};
			auto const split = [](U v) {
				int64 const value =
					v > Z::mod() / 2 ? int64(v) - int64(Z::mod()) : int64(v);
				// Each remainder lies in [-512, 511]; |value| <= 2^29 also
				// bounds the final digit by 512, including both extreme residues.
				int64 const rest = (value + 512) >> 10;
				int64 const high = (rest + 512) >> 10;
				return std::array<double, 3>{double(value - rest * 1024),
											 double(rest - high * 1024), double(high)};
			};
			std::vector<cplx> fa(size), fb(size), top(size), short01, short2;
			if (overlap) {
				short01.resize(size);
				short2.resize(size);
				for (std::size_t i = 0; i < shortest; ++i) {
					auto const d = split(at_short(i));
					short01[i] = {d[0], d[1]};
					short2[i] = {d[2], 0};
				}
				atl::fft(short01);
				atl::fft(short2);
			} else if (!is_square) {
				for (std::size_t i = 0; i < shortest; ++i) {
					auto const d = split(at_short(i));
					fb[i] = {d[0], d[1]};
					top[i].im = d[2];
				}
				atl::fft(fb);
			}
			std::vector<Z> result(need);
			double const inv = 1.0 / double(size);
			constexpr int64 mod = int64(Z::mod());
			for (std::size_t at = 0; at < longest; at += step) {
				std::size_t const len = (std::min)(step, longest - at);
				for (std::size_t i = 0; i < len; ++i) {
					auto const d = split(at_long(at + i));
					fa[i] = {d[0], d[1]};
					top[i].re = d[2];
					if (is_square || overlap)
						top[i].im = 0;
				}
				for (std::size_t i = len; i < size; ++i) {
					fa[i] = {0, 0};
					top[i].re = 0;
					if (is_square || overlap)
						top[i].im = 0;
				}
				atl::fft(fa);
				atl::fft(top);
				// Consume j and -j together before overwriting their input spectra.
				// Hermitian result sums pack as (C0,C1), (C2,C3), and C4.
				for (std::size_t j = 0; j <= size / 2; ++j) {
					std::size_t const k = (size - j) & (size - 1);
					cplx const a0 = (fa[j] + fa[k].conj()) * cplx{0.5, 0};
					cplx const a1 = (fa[j] - fa[k].conj()) * cplx{0, -0.5};
					cplx const a2 = (top[j] + top[k].conj()) * cplx{0.5, 0};
					cplx b0, b1, b2;
					if (is_square) {
						b0 = a0;
						b1 = a1;
						b2 = a2;
					} else {
						auto const &rhs = overlap ? short01 : fb;
						b0 = (rhs[j] + rhs[k].conj()) * cplx{0.5, 0};
						b1 = (rhs[j] - rhs[k].conj()) * cplx{0, -0.5};
						b2 = overlap ? (short2[j] + short2[k].conj()) * cplx{0.5, 0}
									 : (top[j] - top[k].conj()) * cplx{0, -0.5};
					}
					cplx const c0 = a0 * b0;
					cplx const c1 = a0 * b1 + a1 * b0;
					cplx const c2 = a0 * b2 + a1 * b1 + a2 * b0;
					cplx const c3 = a1 * b2 + a2 * b1;
					cplx const c4 = a2 * b2;
					fa[j] = (c0 + c1 * cplx{0, 1}).conj();
					fa[k] = c0 + c1 * cplx{0, -1};
					fb[j] = (c2 + c3 * cplx{0, 1}).conj();
					fb[k] = c2 + c3 * cplx{0, -1};
					top[j] = c4.conj();
					top[k] = c4;
				}
				atl::fft(fa);
				atl::fft(fb);
				atl::fft(top);
				std::size_t const valid = (std::min)(size, len + shortest - 1);
				for (std::size_t i = 0; i < valid; ++i) {
					std::array<double, 5> const recovered{fa[i].re * inv, -fa[i].im * inv,
														  fb[i].re * inv, -fb[i].im * inv,
														  top[i].re * inv};
					std::array<int64, 5> c;
					for (unsigned d = 0; d < 5; ++d) {
						c[d] = std::llround(recovered[d]);
					}
					// |Ck| <= 3*(size/2)*2^18; even at 2^22 points the
					// signed Horner intermediate is below 2^42 in magnitude.
					int64 value = c[4] % mod;
					for (unsigned d = 4; d > 0; --d)
						value = (value * 1024 + c[d - 1]) % mod;
					if (value < 0)
						value += mod;
					result[at + i] += Z(value);
				}
			}
			return result;
		}

		/**
		 * @brief Three-prime Garner core over random-access iterators, so the
		 *        public driver does not repeat its range operations.
		 * @pre Nonzero lengths, planned size <= 2^23, coefficients below the
		 *      three-prime product (checked by the callers).
		 */
		template<ntt_engine Engine, static_mod_int Z, std::random_access_iterator ItA, std::random_access_iterator ItB>
		std::vector<Z> garner_convolution(ItA first_a, std::size_t n, ItB first_b, std::size_t m, bool is_square) {
			std::size_t const need = n + m - 1;
			std::vector<uint32> r[3];
			[&]<std::size_t... K>(std::index_sequence<K...>) {
				((r[K] = atl::detail::raw_convolution<Engine, mod_int<uint32, atl::detail::crt_primes[K]>>(
					  n, [&](std::size_t i) { return uint32(Z(first_a[i]).value() % atl::detail::crt_primes[K]); },
					  m, [&](std::size_t i) { return uint32(Z(first_b[i]).value() % atl::detail::crt_primes[K]); },
					  is_square)),
				 ...);
			}(std::make_index_sequence<3>{});
			constexpr uint64 p0 = atl::detail::crt_primes[0], p1 = atl::detail::crt_primes[1],
							 p2 = atl::detail::crt_primes[2];
			// Fixed 32-bit residues keep inverse products within uint64.
			constexpr uint64 inv_p0_p1 =
				atl::power(mod_int<uint32, atl::detail::crt_primes[1]>(uint32(p0 % p1)), p1 - 2).value();
			constexpr uint64 inv_p01_p2 =
				atl::power(mod_int<uint32, atl::detail::crt_primes[2]>(uint32(p0 * p1 % p2)), p2 - 2).value();
			Z const zp0(p0), zp01(p0 * p1 % uint64(Z::mod()));
			std::vector<Z> c(need);
			for (std::size_t i = 0; i < need; ++i) {
				uint64 const v0 = r[0][i];
				uint64 const v1 = (r[1][i] + p1 - v0 % p1) * inv_p0_p1 % p1;
				uint64 const t01 = (v0 + p0 * v1) % p2;
				uint64 const v2 = (r[2][i] + p2 - t01) * inv_p01_p2 % p2;
				c[i] = Z(v0) + zp0 * Z(v1) + zp01 * Z(v2);
			}
			return c;
		}

		/**
		 * @brief Exact three-prime Garner convolution on the requested NTT engine.
		 * @pre Nonempty lengths satisfy the convolution size bound, planned size
		 *      <= 2^23, and garner_fits(a, b) (asserted by the raw kernels and here).
		 * Mixed-radix reconstruction combines the canonical product directly in
		 * the target modular type.
		 * Identical storage uses each engine's square operation when available.
		 */
		template<ntt_engine Engine = default_ntt_engine, mod_int_range A, mod_int_range B>
			requires std::same_as<std::ranges::range_value_t<A const>, std::ranges::range_value_t<B const>>
				  && mod_int_range<A const> && mod_int_range<B const>
		auto garner_convolution(A const &a, B const &b) {
			using Z = std::ranges::range_value_t<A const>;
			std::size_t const n = std::size_t(std::ranges::size(a)), m = std::size_t(std::ranges::size(b));
			atl_assert(n != 0 && m != 0);
			atl_assert(atl::detail::garner_fits(a, b));
			return atl::detail::garner_convolution<Engine, Z>(std::ranges::begin(a), n, std::ranges::begin(b), m,
															  atl::detail::is_same_sequence(a, b));
		}

	}

	/**
	 * @brief Polynomial product over a static modulus: `c[k] = sum a[i] b[k-i]`.
	 * @tparam Engine Raw NTT engine, with scalar fallback for unsupported moduli.
	 * @param a First sized random-access range of static modular integers.
	 * @param b Second range, with the same value type as a.
	 * @return Empty if either input is empty; otherwise n+m-1 coefficients.
	 * @pre Nonempty input lengths are at most `2^(size_t digits - 2)` (asserted).
	 *      Direct NTTs require a prime below 2^30 and sufficient 2-adic order.
	 *      Balanced FFT splits use modulus <= 2^30: two 15-bit digits through
	 *      2^17 planned points, then three 10-bit digits through 2^20 (2^18 for
	 *      squares; scalar-family engines only). Both stay within measured
	 *      numerical bounds with a 2x margin to the half-integer rounding
	 *      threshold (the three-digit limits are speed crossovers with Garner);
	 *      round-to-nearest arithmetic without fast-math is required.
	 *      Garner requires the planned size <= 2^23 and
	 *      `min(n,m) max(a) max(b) < 167772161*469762049*998244353` (asserted).
	 * @complexity O((n+m) log(n+m)) time, O(n+m) storage. Constant evaluation
	 *             uses O(nm) for moduli without a suitable direct transform.
	 * @note Identical storage uses the engine's optional square operation, or a copied second buffer and ordinary
	 *       convolve if it is unavailable. On NTT paths, standard engines use one forward transform per prime for a square;
	 *       the FFT split also reuses one forward transform.
	 *       Constant evaluation uses scalar transforms or naive multiplication.
	 */
	template<ntt_engine Engine = default_ntt_engine, mod_int_range A, mod_int_range B>
		requires std::same_as<std::ranges::range_value_t<A const>, std::ranges::range_value_t<B const>>
			  && mod_int_range<A const> && mod_int_range<B const>
	constexpr auto convolution(A const &a, B const &b) {
		using Z = std::ranges::range_value_t<A const>;
		using SizeA = std::common_type_t<decltype(std::ranges::size(a)), std::size_t>;
		using SizeB = std::common_type_t<decltype(std::ranges::size(b)), std::size_t>;
		// Check the original sizes before narrowing them.
		atl_assert(SizeA(std::ranges::size(a)) <= SizeA((std::numeric_limits<std::size_t>::max)())
				   && SizeB(std::ranges::size(b)) <= SizeB((std::numeric_limits<std::size_t>::max)()));
		std::size_t const n = std::size_t(std::ranges::size(a)), m = std::size_t(std::ranges::size(b));
		auto const first_a = std::ranges::begin(a);
		auto const first_b = std::ranges::begin(b);
		if (n == 0 || m == 0) return std::vector<Z>{};
		constexpr std::size_t limit = std::size_t(1) << (std::numeric_limits<std::size_t>::digits - 2);
		atl_assert(n <= limit && m <= limit);
		std::size_t const need = n + m - 1;
		auto const naive = [&] {
			std::vector<Z> c(need);
			for (std::size_t i = 0; i < n; ++i)
				for (std::size_t j = 0; j < m; ++j) c[i + j] += Z(first_a[i]) * Z(first_b[j]);
			return c;
		};

		if ((std::min)(n, m) <= 48) return naive(); // measured crossover
		bool const is_square = atl::detail::is_same_sequence(a, b);
		using UM = decltype(Z::mod());
		if constexpr (atl::detail::ntt_modulus<Z>) {
			// Lazy butterflies require 4p <= R; primality supplies the roots and
			// inverse length. Do not instantiate this tier for other moduli.
			if ((Z::mod() - 1) % atl::detail::planned_ntt_size(n, m) == 0) {
				auto const at_a = [&](std::size_t i) { return Z(first_a[i]).value(); };
				auto const at_b = [&](std::size_t i) { return Z(first_b[i]).value(); };
				std::vector<UM> raw;
				if consteval {
					raw = atl::detail::raw_convolution<scalar_ntt, Z>(n, at_a, m, at_b, is_square);
				} else {
					raw = atl::detail::raw_convolution<Engine, Z>(n, at_a, m, at_b, is_square);
				}
				std::vector<Z> c(need);
				for (std::size_t i = 0; i < need; ++i) c[i] = Z(raw[i]);
				return c;
			}
		}
		if consteval {
			return naive();
		} else {
			if constexpr (Z::mod() <= (decltype(Z::mod())(1) << 30)) {
				if (atl::detail::planned_ntt_size(n, m) <= atl::detail::fft_split_size_limit)
					return atl::detail::fft_split_convolution<Z>(
						n, [&](std::size_t i) { return Z(first_a[i]).value(); }, m,
						[&](std::size_t i) { return Z(first_b[i]).value(); }, is_square);
				// Vector engines make Garner faster than the three-digit split.
				if constexpr (std::derived_from<Engine, scalar_ntt>) {
					std::size_t const split3_limit = is_square ? atl::detail::fft_split3_square_size_limit
															   : atl::detail::fft_split3_size_limit;
					if (atl::detail::planned_ntt_size(n, m) <= split3_limit)
						return atl::detail::fft_split3_convolution<Z>(
							n, [&](std::size_t i) { return Z(first_a[i]).value(); }, m,
							[&](std::size_t i) { return Z(first_b[i]).value(); }, is_square);
				}
			}
			atl_assert(atl::detail::garner_fits(a, b));
			return atl::detail::garner_convolution<Engine, Z>(first_a, n, first_b, m, is_square);
		}
	}

}
