#pragma once
#include <cstddef>
#include <cstdlib>
#include <new>

namespace graph_copy_test {
	// Fail exactly one scalar allocation, without involving the test framework.
	inline std::size_t allocations_before_failure = static_cast<std::size_t>(-1);
}

void *operator new(std::size_t size) {
	auto &remaining = graph_copy_test::allocations_before_failure;
	if (remaining != static_cast<std::size_t>(-1)) {
		if (remaining == 0) {
			remaining = static_cast<std::size_t>(-1);
			throw std::bad_alloc{};
		}
		--remaining;
	}
	if (void *storage = std::malloc(size == 0 ? 1 : size)) return storage;
	throw std::bad_alloc{};
}

// GCC pairs the inlined free with the new-expression's allocation and warns; the
// replacement pair is matched, so the warning is a false positive here.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"
#endif
void operator delete(void *storage) noexcept { std::free(storage); }

void operator delete(void *storage, std::size_t) noexcept { std::free(storage); }
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif
