#pragma once

#include <atl/nt/detail/factorial_table_base.hpp>
#include <atl/nt/detail/ntt_engine_base.hpp>
#include <atl/nt/detail/power_series_native_base.hpp>
#include <atl/nt/detail/prime_mod_int_base.hpp>
#include <atl/nt/detail/series_calculus_base.hpp>
#include <atl/nt/detail/series_composition_inverse_newton.hpp>
#include <atl/nt/detail/series_composition_native_base.hpp>
#include <atl/nt/detail/series_composition_ntt_core.hpp>
#include <atl/nt/polynomial_points_ntt.hpp>
#include <atl/nt/power_series_ntt.hpp>
#include <atl/utils/assert.hpp>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace atl::detail {
	/** @brief Direct triangular coefficient recurrence for tiny reversion; race pending.
	 * Each new coefficient cancels f(g)'s next residual; the general recurrence is cubic, not quadratic.
	 * @pre A capped precision-sized prefix satisfying the reversion contract.
	 * @complexity O(n^3) time and O(n^2) storage; no characteristic restriction.
	 */
	template<static_prime_mod_int Coefficient>
	[[nodiscard]] constexpr std::vector<Coefficient> composition_inverse_recurrence(std::span<Coefficient const> series) {
		atl::detail::composition_check_inverse<Coefficient>(series);
		auto const length = series.size();
		std::vector<Coefficient> result(length);
		if (length < 2) return result;
		auto const scale = Coefficient(1) / series[1];
		std::vector<std::vector<Coefficient>> powers(length, std::vector<Coefficient>(length));
		powers[0][0] = Coefficient(1);
		for (std::size_t degree = 1; degree < length; ++degree) {
			Coefficient residual(0);
			for (std::size_t exponent = 2; exponent <= degree; ++exponent) {
				for (std::size_t i = 1; i < degree; ++i) powers[exponent][degree] += result[i] * powers[exponent - 1][degree - i];
				residual += series[exponent] * powers[exponent][degree];
			}
			result[degree] = (Coefficient(degree == 1 ? 1 : 0) - residual) * scale;
			powers[1][degree] = result[degree];
		}
		return result;
	}
}
