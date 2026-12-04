#pragma once

#include <charconv>
#include <concepts>
#include <type_traits>

namespace atl::io::detail {
	// Require both directions so libraries with only floating output stay unsupported.
	template<typename F>
	concept charconv_floating = std::floating_point<F> && requires(char *p, std::remove_cv_t<F> x) {
		std::to_chars(p, p, x);
		std::from_chars(p, p, x);
	};
}
