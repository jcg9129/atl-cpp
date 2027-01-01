#pragma once
#include <limits>
#include <type_traits>

namespace atl::graph::detail {
	// Use the next wider floating type where one exists, to reduce rounding in
	// distances, reduced costs and composed shifts. The public value type stays W.
	template<typename W>
	using floating_key_t =
		std::conditional_t<(std::numeric_limits<W>::digits < std::numeric_limits<double>::digits), double,
						   std::conditional_t<(std::numeric_limits<W>::digits < std::numeric_limits<long double>::digits), long double, W>>;
}
