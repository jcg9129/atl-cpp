#pragma once

#include <atl/nt/detail/power_series_native.hpp>
#include <atl/nt/detail/series_composition_ntt_core.hpp>
#include <atl/nt/power_series_ntt.hpp>
#include <atl/nt/series_calculus_core.hpp>
#include <cstddef>
#include <span>
#include <utility>
#include <vector>

namespace atl::detail {
	/** @brief Reversion by one composition per Newton step; valid in every characteristic; race pending.
	 * h=f(g) gives f'(g)=h'/g', avoiding a second composition. Derivatives are needed only to the correction's width.
	 * @pre A capped precision-sized prefix satisfying the reversion contract.
	 */
	template<ntt_engine Engine, static_prime_mod_int Coefficient>
	[[nodiscard]] constexpr std::vector<Coefficient> composition_inverse_newton(std::span<Coefficient const> series) {
		atl::detail::composition_check_inverse<Coefficient>(series);
		auto const length = series.size();
		if (length < 2) return std::vector<Coefficient>(length);
		std::vector<Coefficient> result{Coefficient(0), Coefficient(1) / series[1]};
		atl::detail::series_newton_lift(result, 2, length, [&](std::vector<Coefficient> &inverse, std::size_t middle, std::size_t next) {
			std::vector<Coefficient> outer(series.begin(), series.begin() + next), inner = inverse;
			inner.resize(next);
			auto composed = atl::detail::composition_dispatch<Engine, composition_algorithm::kinoshita_li, Coefficient>(std::move(outer), std::move(inner), next);
			auto const width = next - middle;
			auto const derivative = atl::series_derivative(inverse);
			auto const composed_derivative = atl::series_derivative(composed);
			auto numerator = atl::detail::series_product<Engine, Coefficient>(std::span(composed).subspan(middle), derivative, width);
			std::vector<Coefficient> denominator(composed_derivative.begin(), composed_derivative.begin() + width);
			auto const correction = atl::series_division<Engine>(numerator, denominator, width);
			inverse.resize(next);
			for (std::size_t i = 0; i < width; ++i) inverse[middle + i] = -correction[i];
		});
		return result;
	}

	template<static_prime_mod_int Coefficient>
		requires(Coefficient::mod() < maximum_series_length)
	struct composition_inverse_fallback<Coefficient> {
		template<ntt_engine Engine>
		static constexpr std::vector<Coefficient> inverse(std::span<Coefficient const> series) {
			return atl::detail::composition_inverse_newton<Engine, Coefficient>(series);
		}
	};
}
