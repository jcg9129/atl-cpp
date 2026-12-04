#pragma once

/**
 * @file
 * @brief Multiplicative order and primitive roots modulo any `m < 2^64`, without
 *        the discrete-logarithm machinery (baby-step tables, Pohlig–Hellman, CRT).
 *
 * The order of `a` is found by stripping primes from the factorization of
 * Carmichael's `λ(m)` while `a` still powers to one. `<atl/nt/discrete_log.hpp>`
 * includes this header and adds @ref atl::discrete_log.
 *
 * All 64-bit moduli use the same engines on every target; atl::uint128
 * supplies wide arithmetic through native integers or software limbs.
 */

#include <atl/config.hpp>
#include <atl/nt/basic.hpp>
#include <atl/nt/modular.hpp>
#include <atl/nt/montgomery.hpp>
#include <atl/nt/primality.hpp>
#include <atl/nt/sieve.hpp>
#include <atl/types/alias.hpp>
#include <atl/utils/assert.hpp>
#include <algorithm>
#include <concepts>
#include <functional>
#include <limits>
#include <numeric>
#include <type_traits>
#include <utility>
#include <vector>

namespace atl {
	namespace detail {
		/**
		 * @brief The arithmetic a discrete-log engine runs on: residues in some
		 *        internal form (a bijection of `[0, mod)`, so forms can be hashed and
		 *        compared directly), with `to_form`/`from_form`, `one()` and `mul`.
		 */
		template<typename Engine>
		concept modular_multiplier = requires(Engine const e, uint64 x) {
			{ e.mod() } -> std::same_as<uint64>;
			{ e.to_form(x) } -> std::same_as<uint64>;
			{ e.from_form(x) } -> std::same_as<uint64>;
			{ e.one() } -> std::same_as<uint64>;
			{ e.mul(x, x) } -> std::same_as<uint64>;
		};

		/** @brief A Barrett reducer: @ref atl::barrett or @ref atl::barrett64. */
		template<typename Reducer>
		concept barrett_reducer = std::constructible_from<Reducer, decltype(std::declval<Reducer const &>().mod())>
							   && requires(Reducer const r, decltype(r.mod()) x) {
									  { r.mod() } -> unsigned_integral;
									  requires(sizeof(decltype(r.mod())) <= sizeof(uint64));
									  { r.mul(x, x) } -> std::same_as<decltype(r.mod())>;
								  };

		/**
		 * @brief Plain residues multiplied through a Barrett reducer: @ref atl::barrett
		 *        (32-bit) or @ref atl::barrett64. Forms are the residues themselves.
		 */
		template<barrett_reducer Reducer>
		class barrett_multiplier {
			using value = decltype(std::declval<Reducer const &>().mod());
			Reducer reducer_;

			static constexpr value checked_modulus(uint64 m) {
				atl_assert(m >= 1 && m <= (std::numeric_limits<value>::max)());
				return value(m);
			}

		public:
			/** @pre `m` fits the reducer's width (asserted). */
			constexpr explicit barrett_multiplier(uint64 m) : reducer_(checked_modulus(m)) {}

			constexpr uint64 mod() const { return reducer_.mod(); }

			/** @brief The form of @p x: itself. */
			constexpr uint64 to_form(uint64 x) const { return x; }

			/** @brief The residue of @p x: itself. */
			constexpr uint64 from_form(uint64 x) const { return x; }

			/** @brief 1 (0 modulo 1). */
			constexpr uint64 one() const { return 1 % reducer_.mod(); }

			/**
			 * @brief `a·b mod m`.
			 * @pre `a, b < m`.
			 */
			constexpr uint64 mul(uint64 a, uint64 b) const { return reducer_.mul(value(a), value(b)); }
		};

		/** @brief `x^e` for a form `x` of @p engine. */
		template<modular_multiplier Engine>
		constexpr uint64 engine_power(Engine const &engine, uint64 x, uint64 e) {
			uint64 result = engine.one();
			// Shift before deciding to square: MSVC 14.44 x86 miscompiled the `for (; e > 0; e >>= 1)` form with a
			// trailing `if (e > 1)` square, returning one() for exponents above 2^32 (montgomery64 engine).
			while (e != 0) {
				if (e & 1) result = engine.mul(result, x);
				e >>= 1;
				if (e != 0) x = engine.mul(x, x);
			}
			return result;
		}

		/**
		 * @brief Carmichael's `λ(m)` (the exponent of the unit group mod `m`) as a
		 *        factorization: the lcm of `λ(p^e)` over `p^e ‖ m`, with
		 *        `λ(p^e) = p^(e-1)·(p-1)` for odd `p` and `λ(2) = 1`, `λ(4) = 2`,
		 *        `λ(2^e) = 2^(e-2)`.
		 */
		constexpr std::vector<prime_factor> carmichael_factorization(uint64 m) {
			std::vector<prime_factor> lambda;
			auto const raise = [&](uint64 p, uint64 e) {
				if (e == 0) return;
				for (auto &f : lambda)
					if (f.prime == p) {
						f.exponent = (std::max)(f.exponent, e);
						return;
					}
				lambda.push_back({p, e});
			};
			for (auto const &[p, e] : factorization(m)) {
				if (p == 2) {
					raise(2, e == 1 ? 0 : e == 2 ? 1
												 : e - 2);
					continue;
				}
				raise(p, e - 1);
				for (auto const &[q, f] : factorization(p - 1)) raise(q, f);
			}
			std::ranges::sort(lambda, {}, &prime_factor::prime);
			return lambda;
		}

		/**
		 * @brief The order of the form @p a (a unit) and its factorization, by
		 *        stripping primes from `λ(m)` while `a` still powers to one.
		 */
		template<modular_multiplier Engine>
		constexpr std::vector<prime_factor> order_factorization(Engine const &engine, uint64 a) {
			std::vector<prime_factor> order = carmichael_factorization(engine.mod());
			uint64 n = 1;
			for (auto const &[p, e] : order)
				for (uint64 i = 0; i < e; ++i) n *= p;
			for (auto &[p, e] : order) {
				while (e > 0 && engine_power(engine, a, n / p) == engine.one()) {
					n /= p;
					--e;
				}
			}
			std::erase_if(order, [](prime_factor const &f) { return f.exponent == 0; });
			return order;
		}

		/**
		 * @brief Dispatches @p body on the arithmetic engine for modulus @p m:
		 *        Montgomery arithmetic for odd `m >= 2^32`, @ref atl::barrett for
		 *        `m < 2^32`, @ref atl::barrett64 otherwise (Montgomery needs odd `m`).
		 *
		 */
		template<typename Body>
			requires std::invocable<Body const &, barrett_multiplier<barrett> const &>
				  && std::invocable<Body const &, barrett_multiplier<barrett64> const &>
				  && std::invocable<Body const &, montgomery64 const &>
				  && std::same_as<std::invoke_result_t<Body const &, barrett_multiplier<barrett> const &>,
								  std::invoke_result_t<Body const &, barrett_multiplier<barrett64> const &>>
				  && std::same_as<std::invoke_result_t<Body const &, barrett_multiplier<barrett> const &>,
								  std::invoke_result_t<Body const &, montgomery64 const &>>
		constexpr auto with_engine(uint64 m, Body const &body) {
			if (m < (uint64(1) << 32)) return std::invoke(body, barrett_multiplier<barrett>(m));
			if (m & 1) return std::invoke(body, montgomery64(m));
			return std::invoke(body, barrett_multiplier<barrett64>(m));
		}
	}

	/**
	 * @brief The multiplicative order of `a` modulo `m`: the least `k >= 1` with
	 *        `a^k ≡ 1 (mod m)`.
	 * @param a Unit, reduced modulo m.
	 * @param m Positive modulus.
	 * @return The order, with value 1 modulo 1.
	 * @pre `m >= 1` and `gcd(a, m) == 1` (asserted).
	 * @complexity the Pollard-rho factorizations of `m` and of `p - 1` for `p | m`,
	 *             plus O(log² m) multiplications
	 */
	[[nodiscard]] constexpr uint64 multiplicative_order(uint64 a, uint64 m) {
		atl_assert(m >= 1);
		atl_assert(std::gcd(a % m, m) == 1);
		if (m == 1) return 1;
		return detail::with_engine(m, [&]<detail::modular_multiplier Engine>(Engine const &engine) {
			uint64 order = 1;
			for (auto const &[q, e] : detail::order_factorization(engine, engine.to_form(a % m)))
				for (uint64 i = 0; i < e; ++i) order *= q;
			return order;
		});
	}

	/**
	 * @brief The least primitive root modulo the prime `p`: a generator of the
	 *        unit group, tested candidate by candidate against the prime factors of
	 *        `p - 1` (`g` generates iff `g^((p-1)/q) ≠ 1` for each of them).
	 * @param p Prime modulus.
	 * @return The least positive generator; 1 for p=2.
	 * @pre `p` prime (asserted).
	 * @complexity factoring `p - 1`, plus O(log p) multiplications per prime factor
	 *             per candidate; at most `p - 1` candidates are examined.
	 */
	[[nodiscard]] constexpr uint64 primitive_root(uint64 p) {
		atl_assert(is_prime(p));
		if (p == 2) return 1;
		std::vector<prime_factor> const factors = factorization(p - 1);
		return detail::with_engine(p, [&]<detail::modular_multiplier Engine>(Engine const &engine) {
			for (uint64 g = 2;; ++g) {
				uint64 const form = engine.to_form(g);
				bool const is_generator = std::ranges::all_of(factors, [&](prime_factor const &f) {
					return detail::engine_power(engine, form, (p - 1) / f.prime) != engine.one();
				});
				if (is_generator) return g;
			}
		});
	}
}
