#pragma once

#include <charconv>
#include <concepts>

namespace atl::io::detail {
	// Require both directions so libraries with only floating output stay unsupported.
	template<typename F>
	concept charconv_floating = std::floating_point<F>
							 && requires(char *out, char const *in, F value, F &into) {
									std::to_chars(out, out, value);
									std::from_chars(in, in, into);
								};
}
