#pragma once

#include <atl/ds/detail/persistent_arena.hpp>
#include <atl/ds/detail/treap_base.hpp>
#include <atl/geometry/arrangement.hpp>
#include <atl/geometry/point.hpp>
#include <atl/geometry/point_location_integral.hpp>
#include <atl/geometry/predicates_floating.hpp>
#include <atl/geometry/segment.hpp>
#include <atl/geometry/segment_intersections.hpp>
#include <atl/geometry/segment_intersections_floating.hpp>
#include <atl/types/alias.hpp>
#include <atl/types/detail/int256.hpp>
#include <atl/utils/assert.hpp>
#include <atl/utils/hash.hpp>

namespace atl::geometry::detail {
	/** @brief Install symbolic exact floating slab arithmetic for the full point-location header. */
	template<coordinate T>
		requires std::floating_point<T>
	struct point_location_kernel<T> : atl::geometry::detail::floating_point_location_kernel<T> {};
}
