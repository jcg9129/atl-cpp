#pragma once

/** @file
 * @brief Series composition with NTT products and beyond-characteristic reversion.
 */

#include <atl/nt/detail/ntt_engine_base.hpp>
#include <atl/nt/detail/polynomial_points_native_base.hpp>
#include <atl/nt/detail/power_series_native_base.hpp>
#include <atl/nt/detail/prime_mod_int_base.hpp>
#include <atl/nt/detail/series_composition_extensions_native_base.hpp>
#include <atl/nt/detail/series_composition_native_base.hpp>
#include <atl/nt/series_composition_ntt_core.hpp>
#include <atl/utils/assert.hpp>
#include <concepts>
#include <cstddef>
#include <utility>
#include <vector>
