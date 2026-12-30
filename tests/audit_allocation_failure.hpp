#pragma once

#include <cstddef>
#include <cstdlib>
#include <new>
#include <utility>

// This header is used by independent test executables, each with its own allocation replacement.
namespace audit_allocations {
	inline thread_local std::ptrdiff_t remaining = -1;

	template<typename Body>
	bool fails_after(std::ptrdiff_t count, Body &&body) {
		remaining = count;
		try {
			std::forward<Body>(body)();
		} catch (std::bad_alloc const &) {
			remaining = -1;
			return true;
		} catch (...) {
			remaining = -1;
			throw;
		}
		remaining = -1;
		return false;
	}
}

// Keep the replacement out of line so GCC does not diagnose malloc/free as mismatched new/delete.
#if defined(_MSC_VER)
#define ATL_TEST_NOINLINE __declspec(noinline)
#else
#define ATL_TEST_NOINLINE __attribute__((noinline))
#endif

ATL_TEST_NOINLINE void *operator new(std::size_t bytes) {
	if (audit_allocations::remaining >= 0) {
		if (audit_allocations::remaining-- == 0) {
			audit_allocations::remaining = -1;
			throw std::bad_alloc();
		}
	}
	if (void *memory = std::malloc(bytes == 0 ? 1 : bytes)) return memory;
	throw std::bad_alloc();
}

ATL_TEST_NOINLINE void operator delete(void *memory) noexcept { std::free(memory); }

ATL_TEST_NOINLINE void operator delete(void *memory, std::size_t) noexcept { std::free(memory); }

ATL_TEST_NOINLINE void *operator new[](std::size_t bytes) { return ::operator new(bytes); }

ATL_TEST_NOINLINE void operator delete[](void *memory) noexcept { ::operator delete(memory); }

ATL_TEST_NOINLINE void operator delete[](void *memory, std::size_t) noexcept { ::operator delete(memory); }

// Standard algorithms such as std::stable_sort take their buffers from the nothrow forms; pair them with the
// replacements above so those buffers come from and return to the same allocator.
ATL_TEST_NOINLINE void *operator new(std::size_t bytes, std::nothrow_t const &) noexcept {
	try {
		return ::operator new(bytes);
	} catch (std::bad_alloc const &) {
		return nullptr;
	}
}

ATL_TEST_NOINLINE void operator delete(void *memory, std::nothrow_t const &) noexcept { ::operator delete(memory); }

ATL_TEST_NOINLINE void *operator new[](std::size_t bytes, std::nothrow_t const &) noexcept {
	return ::operator new(bytes, std::nothrow);
}

ATL_TEST_NOINLINE void operator delete[](void *memory, std::nothrow_t const &) noexcept { ::operator delete(memory); }

#undef ATL_TEST_NOINLINE
