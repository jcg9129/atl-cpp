#pragma once

#include <atl/config.hpp>
#include <atl/nt/sieve.hpp>
#include <atl/types/alias.hpp>
#include <atl/types/concepts.hpp>
#include <atl/types/traits/integral.hpp>
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <random>
#include <utility>
#include <vector>
#include "fuzz_support.hpp"

namespace atl_test::nt_fuzz {
	/** @brief Trial division; intended for small inputs (and cheap, known large factors). */
	inline bool trial_prime(std::uint64_t input) {
		if (input < 2) return false;
		for (std::uint64_t divisor = 2; divisor <= input / divisor; ++divisor)
			if (input % divisor == 0) return false;
		return true;
	}

	/** @brief Divide out each candidate in ascending order, recording its multiplicity. */
	inline std::vector<atl::prime_factor> trial_factors(std::uint64_t input) {
		std::vector<atl::prime_factor> result;
		if (input < 2) return result;
		for (std::uint64_t divisor = 2; divisor <= input / divisor; ++divisor) {
			std::uint64_t count = 0;
			while (input % divisor == 0) {
				input /= divisor;
				++count;
			}
			if (count != 0) result.push_back({divisor, count});
		}
		if (input != 1) result.push_back({input, 1});
		return result;
	}

	inline std::vector<atl::uint32> trial_primes(std::size_t bound) {
		std::vector<atl::uint32> result;
		for (std::size_t input = 2; input < bound; ++input)
			if (trial_prime(input)) result.push_back(atl::uint32(input));
		return result;
	}

	/** @brief Direct divisor enumeration, deliberately separate from factor expansion. */
	inline std::vector<atl::uint32> trial_divisors(std::uint32_t input) {
		std::vector<atl::uint32> result;
		for (std::uint32_t divisor = 1; divisor <= input; ++divisor)
			if (input % divisor == 0) result.push_back(divisor);
		return result;
	}

	/** @brief Publish a vector only after construction succeeds; retry after every injected failure. */
	template<typename Call, typename Element>
	void sweep_vector(Call const &call, std::vector<Element> const &expected) {
		fuzz::allocation_sweep([] { return std::vector<Element>{}; }, [&](auto &state) {
			auto next = call();
			state = std::move(next); }, [&](auto &state, bool failed) {
			if (failed) REQUIRE(state.empty());
			else REQUIRE(state == expected);
			auto const retried = call();
			REQUIRE(retried == expected); });
	}

	inline constexpr atl::uint128 wide_even = atl::uint128(1) << 100;
	inline constexpr atl::uint128 wide_odd = wide_even + 277;
	inline constexpr atl::uint128 wide_full = ~atl::uint128(0);

	// No atl arithmetic is used by these oracles. Library types are used only to
	// extract input bits and to hand expected bits back to an assertion.
	struct two_words {
		std::uint64_t low = 0, high = 0;
		bool operator==(two_words const &) const = default;
	};

	inline bool less(two_words first, two_words second) {
		return first.high < second.high || (first.high == second.high && first.low < second.low);
	}

	inline two_words sum(two_words first, two_words second) {
		auto const low = first.low + second.low;
		return {low, first.high + second.high + std::uint64_t(low < first.low)};
	}

	inline two_words difference(two_words first, two_words second) {
		return {first.low - second.low, first.high - second.high - std::uint64_t(first.low < second.low)};
	}

	/** @brief Schoolbook 64x64 product, with the three middle half-words accumulated in 64 bits. */
	inline two_words product(std::uint64_t first, std::uint64_t second) {
		auto const low_low = std::uint64_t(std::uint32_t(first)) * std::uint32_t(second);
		auto const low_high = std::uint64_t(std::uint32_t(first)) * (second >> 32);
		auto const high_low = (first >> 32) * std::uint32_t(second);
		auto const high_high = (first >> 32) * (second >> 32);
		auto const middle = (low_low >> 32) + std::uint32_t(low_high) + std::uint32_t(high_low);
		return {(middle << 32) | std::uint32_t(low_low), high_high + (low_high >> 32) + (high_low >> 32) + (middle >> 32)};
	}

	/** @brief Long division one bit at a time; the gap comparison avoids a 65-bit remainder. */
	inline std::uint64_t portable_remainder(two_words input, std::uint64_t modulus) {
		std::uint64_t result = input.high % modulus;
		for (int bit = 63; bit >= 0; --bit) {
			result = result >= modulus - result ? result - (modulus - result) : result + result;
			if (((input.low >> bit) & 1u) != 0) result = result == modulus - 1 ? 0 : result + 1;
		}
		return result;
	}

	inline std::uint64_t remainder(two_words input, std::uint64_t modulus) {
#if ATL_HAS_INT128
		return std::uint64_t(((__uint128_t(input.high) << 64) | input.low) % modulus);
#else
		if (input.high == 0) return input.low % modulus;
		return portable_remainder(input, modulus);
#endif
	}

	inline std::uint64_t add(std::uint64_t first, std::uint64_t second, std::uint64_t modulus) {
		return remainder(sum({first, 0}, {second, 0}), modulus);
	}

	inline std::uint64_t subtract(std::uint64_t first, std::uint64_t second, std::uint64_t modulus) {
		return first >= second ? first - second : modulus - (second - first);
	}

	inline std::uint64_t multiply(std::uint64_t first, std::uint64_t second, std::uint64_t modulus) {
#if ATL_HAS_INT128
		return std::uint64_t(__uint128_t(first) * second % modulus);
#else
		return remainder(product(first, second), modulus);
#endif
	}

	/** @brief Independent Cauchy sum, reducing after every product and addition. Missing inputs are zero. */
	template<typename Element>
	std::uint64_t cauchy(std::vector<Element> const &left, std::vector<Element> const &right, std::size_t degree) {
		std::uint64_t result = 0;
		for (std::size_t index = 0; index < left.size() && index <= degree; ++index)
			if (degree - index < right.size())
				result = add(result, multiply(left[index].value(), right[degree - index].value(), Element::mod()), Element::mod());
		return result;
	}

	/** @brief Schoolbook polynomial product; only the final wrapping uses the library coefficient type. */
	template<typename Element>
	std::vector<Element> schoolbook(std::vector<Element> const &left, std::vector<Element> const &right) {
		if (left.empty() || right.empty()) return {};
		std::vector<std::uint64_t> coefficients(left.size() + right.size() - 1);
		for (std::size_t first = 0; first < left.size(); ++first)
			for (std::size_t second = 0; second < right.size(); ++second)
				coefficients[first + second] = add(coefficients[first + second], multiply(left[first].value(), right[second].value(), Element::mod()), Element::mod());
		std::vector<Element> result;
		result.reserve(coefficients.size());
		for (auto coefficient : coefficients) result.emplace_back(coefficient);
		return result;
	}

	/** @brief Exact unsigned schoolbook product. Callers keep the sufficient bound below 2^64. */
	template<typename Left, typename Right>
	std::vector<std::uint64_t> schoolbook_integer(std::vector<Left> const &left, std::vector<Right> const &right) {
		if (left.empty() || right.empty()) return {};
		std::vector<std::uint64_t> result(left.size() + right.size() - 1);
		for (std::size_t first = 0; first < left.size(); ++first)
			for (std::size_t second = 0; second < right.size(); ++second)
				result[first + second] += std::uint64_t(left[first]) * std::uint64_t(right[second]);
		return result;
	}

	/** @brief Zero, maximal, sparse and uniform residues; callers may cap coefficients for Garner's bound. */
	template<typename Element>
	std::vector<Element> polynomial(std::mt19937_64 &random, std::size_t count, std::uint64_t shape, std::uint64_t ceiling = Element::mod() - 1) {
		std::vector<Element> result(count);
		for (std::size_t index = 0; index < count; ++index) {
			auto value = random() % (ceiling + 1);
			if (shape % 5 == 0) value = 0;
			if (shape % 5 == 1) value = ceiling;
			if (shape % 5 == 2 && index % 17 != 0) value = 0;
			result[index] = Element(value);
		}
		return result;
	}

	/** @brief Short randomized products, frequently crossing the schoolbook and radix boundaries. */
	inline std::pair<std::size_t, std::size_t> product_sizes(std::mt19937_64 &random, std::uint64_t step) {
		switch (step % 8) {
		case 0:
			return {0, std::size_t(random() % 70)};
		case 1:
			return {std::size_t(random() % 70), 1};
		case 2:
			return {47 + std::size_t(random() % 3), 49};
		case 3:
			return {63 + std::size_t(random() % 3), 65};
		case 4:
			return {127 + std::size_t(random() % 3), 49};
		default:
			return {std::size_t(random() % 75), std::size_t(random() % 75)};
		}
	}

	inline std::uint64_t gcd(std::uint64_t first, std::uint64_t second) {
		while (second != 0) {
			auto const rest = first % second;
			first = second;
			second = rest;
		}
		return first;
	}

	inline std::uint64_t power(std::uint64_t base, std::uint64_t exponent, std::uint64_t modulus) {
		std::uint64_t result = 1 % modulus;
		base %= modulus;
		while (exponent != 0) {
			if ((exponent & 1u) != 0) result = multiply(result, base, modulus);
			exponent >>= 1;
			if (exponent != 0) base = multiply(base, base, modulus);
		}
		return result;
	}

	/** @brief Sweep a structured/scalar result without publishing partially constructed test state. */
	template<typename Call, typename Check>
	void sweep_checked(Call const &call, Check const &check) {
		using Result = std::invoke_result_t<Call>;
		fuzz::allocation_sweep([] { return std::optional<Result>{}; }, [&](auto &state) {
			auto next = call();
			state.emplace(std::move(next)); }, [&](auto &state, bool failed) {
			if (failed) REQUIRE(!state.has_value());
			else check(*state);
			auto const retried = call();
			check(retried); });
	}

	// The polynomial oracles below use only the integer residue helpers, never
	// atl's field division, convolution, series, or polynomial algorithms.
	template<typename Element>
	Element field_add(Element first, Element second) {
		return Element(add(first.value(), second.value(), Element::mod()));
	}

	template<typename Element>
	Element field_subtract(Element first, Element second) {
		return Element(subtract(first.value(), second.value(), Element::mod()));
	}

	template<typename Element>
	Element field_multiply(Element first, Element second) {
		return Element(multiply(first.value(), second.value(), Element::mod()));
	}

	/** @brief Scalar Euclid, tracking the coefficient of input modulo p to avoid signed overflow. */
	template<typename Element>
	Element field_inverse(Element input) {
		REQUIRE(input.value() != 0);
		std::uint64_t earlier = Element::mod(), later = input.value();
		std::uint64_t earlier_cofactor = 0, later_cofactor = 1;
		while (later != 0) {
			auto const quotient = earlier / later;
			auto const rest = earlier % later;
			auto const cofactor = subtract(earlier_cofactor, multiply(quotient % Element::mod(), later_cofactor, Element::mod()), Element::mod());
			earlier = later;
			later = rest;
			earlier_cofactor = later_cofactor;
			later_cofactor = cofactor;
		}
		return Element(earlier_cofactor);
	}

	/** @brief Cauchy product with exactly count coefficients, including zeros for empty inputs. */
	template<typename Element>
	std::vector<Element> truncated_product(std::vector<Element> const &first, std::vector<Element> const &second, std::size_t count) {
		std::vector<Element> result(count);
		for (std::size_t left = 0; left < first.size() && left < count; ++left) {
			if (first[left].value() == 0) continue;
			for (std::size_t right = 0; right < second.size() && right < count - left; ++right)
				if (second[right].value() != 0)
					result[left + right] = field_add(result[left + right], field_multiply(first[left], second[right]));
		}
		return result;
	}

	template<typename Element>
	void trim_polynomial(std::vector<Element> &input) {
		while (!input.empty() && input.back().value() == 0) input.pop_back();
	}

	template<typename Element>
	std::vector<Element> polynomial_sum(std::vector<Element> first, std::vector<Element> const &second) {
		first.resize((std::max)(first.size(), second.size()));
		for (std::size_t index = 0; index < second.size(); ++index) first[index] = field_add(first[index], second[index]);
		trim_polynomial(first);
		return first;
	}

	/** @brief Descending field long division; the zero polynomial is represented by an empty vector. */
	template<typename Element>
	std::pair<std::vector<Element>, std::vector<Element>> long_division(std::vector<Element> dividend, std::vector<Element> divisor) {
		trim_polynomial(dividend);
		trim_polynomial(divisor);
		REQUIRE(!divisor.empty());
		std::vector<Element> quotient(dividend.size() < divisor.size() ? 0 : dividend.size() - divisor.size() + 1);
		auto const reciprocal = field_inverse(divisor.back());
		while (!dividend.empty() && dividend.size() >= divisor.size()) {
			auto const offset = dividend.size() - divisor.size();
			auto const scale = field_multiply(dividend.back(), reciprocal);
			quotient[offset] = scale;
			for (std::size_t index = 0; index < divisor.size(); ++index)
				dividend[offset + index] = field_subtract(dividend[offset + index], field_multiply(scale, divisor[index]));
			trim_polynomial(dividend);
		}
		trim_polynomial(quotient);
		return {std::move(quotient), std::move(dividend)};
	}

	/** @brief Plain Euclid, followed by scaling the last nonzero remainder to monic. */
	template<typename Element>
	std::vector<Element> euclidean_gcd(std::vector<Element> first, std::vector<Element> second) {
		trim_polynomial(first);
		trim_polynomial(second);
		while (!second.empty()) {
			auto next = long_division(first, second).second;
			first = std::move(second);
			second = std::move(next);
		}
		if (!first.empty()) {
			auto const scale = field_inverse(first.back());
			for (auto &value : first) value = field_multiply(value, scale);
		}
		return first;
	}

	/** @brief Forward substitution in denominator * result = numerator modulo x^count. */
	template<typename Element>
	std::vector<Element> series_quotient(std::vector<Element> const &numerator, std::vector<Element> const &denominator, std::size_t count) {
		std::vector<Element> result(count);
		if (count == 0) return result;
		REQUIRE(!denominator.empty());
		auto const reciprocal = field_inverse(denominator[0]);
		for (std::size_t degree = 0; degree < count; ++degree) {
			auto residual = degree < numerator.size() ? numerator[degree] : Element(0);
			for (std::size_t index = 1; index < denominator.size() && index <= degree; ++index)
				residual = field_subtract(residual, field_multiply(denominator[index], result[degree - index]));
			result[degree] = field_multiply(residual, reciprocal);
		}
		return result;
	}

	template<typename Element>
	std::vector<Element> derivative(std::vector<Element> const &input) {
		std::vector<Element> result(input.empty() ? 0 : input.size() - 1);
		for (std::size_t degree = 1; degree < input.size(); ++degree) result[degree - 1] = field_multiply(input[degree], Element(degree));
		return result;
	}

	template<typename Element>
	std::vector<Element> integral(std::vector<Element> const &input) {
		std::vector<Element> result(input.size() + 1);
		for (std::size_t degree = 1; degree < result.size(); ++degree) result[degree] = field_multiply(input[degree - 1], field_inverse(Element(degree)));
		return result;
	}

	/** @brief Triangular solution of g' = f' g, with g(0) = 1. Requires count <= p. */
	template<typename Element>
	std::vector<Element> exponential(std::vector<Element> const &input, std::size_t count) {
		std::vector<Element> result(count);
		if (count != 0) result[0] = Element(1);
		for (std::size_t degree = 1; degree < count; ++degree) {
			for (std::size_t index = 1; index < input.size() && index <= degree; ++index)
				result[degree] = field_add(result[degree], field_multiply(field_multiply(Element(index), input[index]), result[degree - index]));
			result[degree] = field_multiply(result[degree], field_inverse(Element(degree)));
		}
		return result;
	}

	/** @brief Horner substitution of the entire finite outer polynomial. */
	template<typename Element>
	std::vector<Element> compose(std::vector<Element> const &outer, std::vector<Element> const &inner, std::size_t count) {
		std::vector<Element> result(count);
		if (count == 0) return result;
		for (std::size_t index = outer.size(); index > 0; --index) {
			result = truncated_product(result, inner, count);
			result[0] = field_add(result[0], outer[index - 1]);
		}
		return result;
	}

	template<typename Element>
	Element horner(std::vector<Element> const &input, Element point) {
		Element result(0);
		for (std::size_t index = input.size(); index > 0; --index) result = field_add(field_multiply(result, point), input[index - 1]);
		return result;
	}

	/** @brief O(n^2) Lagrange: form the nodal product once, then synthetically divide by each linear factor. */
	template<typename Element>
	std::vector<Element> lagrange(std::vector<Element> const &points, std::vector<Element> const &values) {
		REQUIRE(points.size() == values.size());
		std::vector<Element> nodal{Element(1)}, result(points.size());
		for (auto point : points) nodal = schoolbook(nodal, std::vector<Element>{field_subtract(Element(0), point), Element(1)});
		for (std::size_t index = 0; index < points.size(); ++index) {
			std::vector<Element> basis(points.size());
			basis.back() = nodal.back();
			for (std::size_t degree = basis.size() - 1; degree > 0; --degree)
				basis[degree - 1] = field_add(nodal[degree], field_multiply(points[index], basis[degree]));
			auto const scale = field_multiply(values[index], field_inverse(horner(basis, points[index])));
			for (std::size_t degree = 0; degree < basis.size(); ++degree) result[degree] = field_add(result[degree], field_multiply(scale, basis[degree]));
		}
		return result;
	}

	/** @brief Small random shapes plus deterministic lengths at the polynomial algorithm cutoffs. */
	inline std::size_t series_size(std::mt19937_64 &random, std::uint64_t step) {
		constexpr std::array<std::size_t, 24> boundaries{0, 1, 2, 3, 6, 7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 95, 127, 128, 129};
		return step % 32 == 0 ? boundaries[std::size_t(step / 32 % boundaries.size())] : std::size_t(random() % 14);
	}

	template<atl::integral Integer>
	auto magnitude(Integer input) {
		using Unsigned = atl::traits::make_unsigned_t<Integer>;
		auto result = Unsigned(input);
		if constexpr (atl::signed_integral<Integer>)
			if (input < 0) result = Unsigned(Unsigned(0) - result);
		return result;
	}

	template<atl::unsigned_integral Integer>
	two_words words(Integer input) {
		if constexpr (sizeof(Integer) > 8)
			return {std::uint64_t(input), std::uint64_t(input >> 64)};
		else
			return {std::uint64_t(input), 0};
	}

	template<atl::integral Integer>
	std::uint64_t normalize(Integer input, std::uint64_t modulus) {
		auto const result = remainder(words(magnitude(input)), modulus);
		if constexpr (atl::signed_integral<Integer>)
			if (input < 0 && result != 0) return modulus - result;
		return result;
	}

	inline constexpr std::array<std::uint64_t, 27> moduli{
		1, 2, 3, 4, 6, 9, 17, 998244353, 1000000007, 1073741789, 1073741823,
		1073741824, 1073741827, 2147483647, 2147483648, 4294967291, 4294967295,
		std::uint64_t(1) << 32, (std::uint64_t(1) << 61) - 1,
		(std::uint64_t(1) << 62) - 1, std::uint64_t(1) << 62, (std::uint64_t(1) << 62) + 1,
		9223372036854775783ull, std::uint64_t(1) << 63, (std::uint64_t(1) << 63) + 1,
		18446744073709551557ull, (std::numeric_limits<std::uint64_t>::max)()};

	inline std::uint64_t shaped(std::mt19937_64 &random, std::uint64_t step, std::uint64_t modulus) {
		switch (step % 10) {
		case 0:
			return 0;
		case 1:
			return 1;
		case 2:
			return modulus - 1;
		case 3:
			return modulus;
		case 4:
			return modulus == (std::numeric_limits<std::uint64_t>::max)() ? modulus : modulus + 1;
		case 5:
			return (std::numeric_limits<std::uint64_t>::max)();
		case 6:
			return (std::numeric_limits<std::uint64_t>::max)() - random() % 16;
		case 7:
			return std::uint64_t(1) << (random() % 64);
		default:
			return random();
		}
	}

	inline std::uint64_t exponent(std::mt19937_64 &random, std::uint64_t step) {
		if (step % 8 == 0) return 0;
		if (step % 8 == 1) return 1;
		if (step % 8 == 2) return (std::numeric_limits<std::uint64_t>::max)();
		return random() % 32;
	}

	template<atl::integral Integer>
	Integer integer(std::mt19937_64 &random, std::uint64_t step) {
		switch (step % 8) {
		case 0:
			return Integer(0);
		case 1:
			return Integer(1);
		case 2:
			return Integer(-1);
		case 3:
			return (std::numeric_limits<Integer>::min)();
		case 4:
			return (std::numeric_limits<Integer>::max)();
		case 5:
			return Integer((std::numeric_limits<Integer>::max)() - Integer(1));
		default:
			if constexpr (sizeof(Integer) > 8) {
				auto const high = random(), low = random();
				return Integer((atl::uint128(high) << 64) | low);
			} else {
				return Integer(random());
			}
		}
	}

	/** @brief All accepted integer spellings, including size_t on both 32- and 64-bit CI. */
	template<typename Callback>
	void integer_types(Callback &&callback) {
		callback.template operator()<signed char>();
		callback.template operator()<unsigned char>();
		callback.template operator()<short>();
		callback.template operator()<unsigned short>();
		callback.template operator()<int>();
		callback.template operator()<unsigned>();
		callback.template operator()<long>();
		callback.template operator()<unsigned long>();
		callback.template operator()<long long>();
		callback.template operator()<unsigned long long>();
		callback.template operator()<std::size_t>();
		callback.template operator()<atl::int128>();
		callback.template operator()<atl::uint128>();
	}

	// The 128-bit-modulus oracle also uses only two standard 64-bit words.
	inline two_words add_wide(two_words first, two_words second, two_words modulus) {
		auto const gap = difference(modulus, second);
		return less(first, gap) ? sum(first, second) : difference(first, gap);
	}

	inline two_words subtract_wide(two_words first, two_words second, two_words modulus) {
		return less(first, second) ? difference(modulus, difference(second, first)) : difference(first, second);
	}

	inline two_words remainder_wide(two_words input, two_words modulus) {
		two_words result{};
		for (auto word : {input.high, input.low})
			for (int bit = 63; bit >= 0; --bit) {
				result = add_wide(result, result, modulus);
				if (((word >> bit) & 1u) != 0) result = add_wide(result, (modulus == two_words{1, 0} ? two_words{} : two_words{1, 0}), modulus);
			}
		return result;
	}

	inline two_words gcd_wide(two_words first, two_words second) {
		while (second != two_words{}) {
			auto const rest = remainder_wide(first, second);
			first = second;
			second = rest;
		}
		return first;
	}

	inline two_words multiply_wide(two_words first, two_words second, two_words modulus) {
		two_words result{};
		for (auto word : {second.high, second.low})
			for (int bit = 63; bit >= 0; --bit) {
				result = add_wide(result, result, modulus);
				if (((word >> bit) & 1u) != 0) result = add_wide(result, first, modulus);
			}
		return result;
	}

	inline two_words power_wide(two_words base, std::uint64_t exponent, two_words modulus) {
		auto result = remainder_wide({1, 0}, modulus);
		while (exponent != 0) {
			if ((exponent & 1u) != 0) result = multiply_wide(result, base, modulus);
			exponent >>= 1;
			if (exponent != 0) base = multiply_wide(base, base, modulus);
		}
		return result;
	}

	inline atl::uint128 library_bits(two_words input) {
		return (atl::uint128(input.high) << 64) | input.low;
	}
}
