#pragma once

#include <atl/nt/bit_matrix.hpp>
#include <atl/nt/exact_field.hpp>
#include <atl/nt/matrix.hpp>
#include <atl/types/int128.hpp>
#include <algorithm>
#include <compare>
#include <cstdint>
#include <functional>
#include <numeric>
#include <optional>
#include <span>
#include <utility>
#include <vector>
#include "fuzz_support.hpp"

namespace atl_test::linear_fuzz {
	// exact_field is a concept, not a rational implementation. Keep this test
	// element deliberately small; callers bound all intermediate values to int64.
	struct rational {
		std::int64_t numerator = 0;
		std::int64_t denominator = 1;

		rational(std::int64_t top = 0, std::int64_t bottom = 1) : numerator(top), denominator(bottom) {
			if (denominator < 0) numerator = -numerator, denominator = -denominator;
			auto const divisor = std::gcd(numerator, denominator);
			numerator /= divisor;
			denominator /= divisor;
		}

		friend rational operator+(rational const &left, rational const &right) {
			return {left.numerator * right.denominator + right.numerator * left.denominator, left.denominator * right.denominator};
		}

		friend rational operator-(rational const &left, rational const &right) {
			return {left.numerator * right.denominator - right.numerator * left.denominator, left.denominator * right.denominator};
		}

		friend rational operator*(rational const &left, rational const &right) {
			return {left.numerator * right.numerator, left.denominator * right.denominator};
		}

		friend rational operator/(rational const &left, rational const &right) {
			return {left.numerator * right.denominator, left.denominator * right.numerator};
		}

		friend bool operator==(rational const &, rational const &) = default;

		friend auto operator<=>(rational const &left, rational const &right) {
			return left.numerator * right.denominator <=> right.numerator * left.denominator;
		}
	};

	static_assert(atl::exact_field<rational>);

#if ATL_HAS_INT128
	using reference_integer = atl::int128;
#else
	// The dense determinant inputs are at most 8x8, with entries in [-2, 2].
	// Hadamard bounds every minor product by 2^16 * 8^8 < 2^41.
	using reference_integer = std::int64_t;
#endif

	// Separate i-j-k loops, never matrix multiplication. Modular callers that
	// need independence from scalar arithmetic use residue_product below.
	template<typename Element>
	std::vector<Element> product(atl::matrix<Element> const &left, atl::matrix<Element> const &right) {
		std::vector<Element> result(std::size_t(left.rows()) * right.columns(), Element(0));
		for (atl::uint32 row = 0; row < left.rows(); ++row)
			for (atl::uint32 column = 0; column < right.columns(); ++column)
				for (atl::uint32 inner = 0; inner < left.columns(); ++inner) {
					auto &entry = result[std::size_t(row) * right.columns() + column];
					entry = entry + left(row, inner) * right(inner, column);
				}
		return result;
	}

	template<typename Element>
	std::vector<Element> apply(atl::matrix<Element> const &input, std::span<Element const> vector) {
		std::vector<Element> result(input.rows(), Element(0));
		for (atl::uint32 row = 0; row < input.rows(); ++row)
			for (atl::uint32 column = 0; column < input.columns(); ++column)
				result[row] = result[row] + input(row, column) * vector[column];
		return result;
	}

	template<typename Element>
	void entries_equal(atl::matrix<Element> const &actual, std::vector<Element> const &expected) {
		REQUIRE(std::ranges::equal(actual.entries(), expected));
	}

	inline std::uint64_t residue_add(std::uint64_t left, std::uint64_t right, std::uint64_t modulus) {
		return left >= modulus - right ? left - (modulus - right) : left + right;
	}

	inline std::uint64_t residue_multiply(std::uint64_t left, std::uint64_t right, std::uint64_t modulus) {
#if ATL_HAS_INT128
		return std::uint64_t(atl::uint128(left) * right % modulus);
#else
		if (modulus <= UINT32_MAX) return left * right % modulus;
		std::uint64_t result = 0;
		while (right != 0) {
			if ((right & 1) != 0) result = residue_add(result, left, modulus);
			left = residue_add(left, left, modulus);
			right >>= 1;
		}
		return result;
#endif
	}

	template<typename Element>
	std::vector<std::uint64_t> residue_product(atl::matrix<Element> const &left, atl::matrix<Element> const &right) {
		auto const modulus = std::uint64_t(Element::mod());
		std::vector<std::uint64_t> result(std::size_t(left.rows()) * right.columns());
		for (atl::uint32 row = 0; row < left.rows(); ++row)
			for (atl::uint32 column = 0; column < right.columns(); ++column)
				for (atl::uint32 inner = 0; inner < left.columns(); ++inner) {
					auto &entry = result[std::size_t(row) * right.columns() + column];
					entry = residue_add(entry, residue_multiply(left(row, inner).value(), right(inner, column).value(), modulus), modulus);
				}
		return result;
	}

	inline reference_integer leibniz(std::vector<std::vector<std::int64_t>> const &input) {
		std::vector<std::size_t> permutation(input.size());
		std::iota(permutation.begin(), permutation.end(), std::size_t(0)); // NOLINT(modernize-use-ranges): AppleClang lacks ranges::iota.
		reference_integer result = 0;
		do {
			reference_integer term = 1;
			bool negative = false;
			for (std::size_t row = 0; row < input.size(); ++row) {
				term *= input[row][permutation[row]];
				for (std::size_t next = row + 1; next < input.size(); ++next)
					if (permutation[row] > permutation[next]) negative = !negative;
			}
			result += negative ? -term : term;
		} while (std::next_permutation(permutation.begin(), permutation.end()));
		return result;
	}

	// Fraction-free elimination: every division is exact, with no field or
	// library arithmetic. Includes row swaps and the empty determinant.
	inline reference_integer bareiss(std::vector<std::vector<std::int64_t>> const &input) {
		std::size_t const length = input.size();
		if (length == 0) return 1;
		std::vector<std::vector<reference_integer>> work(length, std::vector<reference_integer>(length));
		for (std::size_t row = 0; row < length; ++row)
			for (std::size_t column = 0; column < length; ++column) work[row][column] = input[row][column];
		reference_integer previous = 1, sign = 1;
		for (std::size_t column = 0; column + 1 < length; ++column) {
			std::size_t pivot = column;
			while (pivot < length && work[pivot][column] == 0) ++pivot;
			if (pivot == length) return 0;
			if (pivot != column) std::swap(work[pivot], work[column]), sign = -sign;
			auto const diagonal = work[column][column];
			for (std::size_t row = column + 1; row < length; ++row) {
				for (std::size_t next = column + 1; next < length; ++next) {
					auto const numerator = work[row][next] * diagonal - work[row][column] * work[column][next];
					REQUIRE(numerator % previous == 0);
					work[row][next] = numerator / previous;
				}
				work[row][column] = 0;
			}
			previous = diagonal;
		}
		return sign * work.back().back();
	}

	using bit_rows = std::vector<std::vector<bool>>;

	inline bit_rows unpack(atl::bit_matrix const &input) {
		bit_rows result(input.rows(), std::vector<bool>(input.columns()));
		for (atl::uint32 row = 0; row < input.rows(); ++row)
			for (atl::uint32 column = 0; column < input.columns(); ++column) result[row][column] = input.test(row, column);
		return result;
	}

	inline std::vector<bool> bit_apply(bit_rows const &input, std::vector<bool> const &vector) {
		std::vector<bool> result(input.size());
		for (std::size_t column = 0; column < vector.size(); ++column)
			if (vector[column])
				for (std::size_t row = 0; row < input.size(); ++row) result[row] = result[row] != input[row][column];
		return result;
	}

	// One bool per coefficient; normalize all rows, across the entire width.
	// This intentionally shares no packed-word operations with bit_matrix.
	inline std::vector<atl::uint32> bit_reduce(bit_rows &input, atl::uint32 columns) {
		std::vector<atl::uint32> pivots;
		for (atl::uint32 column = 0; column < columns && pivots.size() < input.size(); ++column) {
			auto const row = pivots.size();
			auto pivot = row;
			while (pivot < input.size() && !input[pivot][column]) ++pivot;
			if (pivot == input.size()) continue;
			std::swap(input[pivot], input[row]);
			for (std::size_t other = 0; other < input.size(); ++other)
				if (other != row && input[other][column])
					for (std::size_t next = 0; next < input[other].size(); ++next) input[other][next] = input[other][next] != input[row][next];
			pivots.push_back(column);
		}
		return pivots;
	}

	// Commit test-owned results only by move, so a failed vector copy cannot
	// invalidate the snapshot (libc++ and MSVC may release before copying).
	template<typename Input, typename Operation, typename Check>
	void allocating_result(Input const &original, Operation operation, Check check) {
		using result_type = std::invoke_result_t<Operation &, Input &>;

		struct state_type {
			Input source;
			std::optional<result_type> result;
		};

		auto const allocations = fuzz::allocation_sweep(
			[&] { return state_type{original, std::nullopt}; },
			[&](auto &state) {
				auto result = std::invoke(operation, state.source);
				state.result.emplace(std::move(result));
			},
			[&](auto &state, bool failed) {
				REQUIRE(state.source == original);
				if (!failed) {
					REQUIRE(state.result.has_value());
					std::invoke(check, *state.result);
				}
				auto const retried = std::invoke(operation, state.source);
				std::invoke(check, retried);
			});
		REQUIRE(allocations > 0);
	}
}
