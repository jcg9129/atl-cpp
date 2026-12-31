#pragma once

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <new>

#if defined(_MSC_VER)
#define I140_NOINLINE __declspec(noinline)
#else
#define I140_NOINLINE __attribute__((noinline))
#endif

// One translation unit per executable. No C++ allocation in the logger.
// The audit build uses the existing test replacement verbatim instead.
#if defined(I140_USE_AUDIT)
#include "../../tests/audit_allocation_failure.hpp"
#else
namespace i140_alloc {
	inline thread_local std::ptrdiff_t remaining = -1;
	inline thread_local bool tracing = false;
	inline thread_local unsigned attempts = 0;
}

I140_NOINLINE void *operator new(std::size_t bytes) {
	if (i140_alloc::tracing) {
		std::printf("  new #%u bytes=%zu\n", ++i140_alloc::attempts, bytes);
	}
	if (i140_alloc::remaining >= 0 && i140_alloc::remaining-- == 0) {
		i140_alloc::remaining = -1;
		std::puts("  throwing bad_alloc");
		throw std::bad_alloc();
	}
	if (void *memory = std::malloc(bytes == 0 ? 1 : bytes)) {
		if (i140_alloc::tracing) std::printf("  allocated %p\n", memory);
		return memory;
	}
	throw std::bad_alloc();
}

I140_NOINLINE void operator delete(void *memory) noexcept {
	if (i140_alloc::tracing) std::printf("  delete %p\n", memory);
	std::free(memory);
}

I140_NOINLINE void operator delete(void *memory, std::size_t) noexcept { ::operator delete(memory); }

I140_NOINLINE void *operator new[](std::size_t bytes) { return ::operator new(bytes); }

I140_NOINLINE void operator delete[](void *memory) noexcept { ::operator delete(memory); }

I140_NOINLINE void operator delete[](void *memory, std::size_t) noexcept { ::operator delete(memory); }

I140_NOINLINE void *operator new(std::size_t bytes, std::nothrow_t const &) noexcept {
	try {
		return ::operator new(bytes);
	} catch (std::bad_alloc const &) {
		return nullptr;
	}
}

I140_NOINLINE void operator delete(void *memory, std::nothrow_t const &) noexcept { ::operator delete(memory); }

I140_NOINLINE void *operator new[](std::size_t bytes, std::nothrow_t const &) noexcept {
	return ::operator new(bytes, std::nothrow);
}

I140_NOINLINE void operator delete[](void *memory, std::nothrow_t const &) noexcept { ::operator delete(memory); }
#endif

namespace i140 {
	inline void arm(unsigned nth) {
#if defined(I140_USE_AUDIT)
		audit_allocations::remaining = nth == 0 ? -1 : static_cast<std::ptrdiff_t>(nth - 1);
#else
		i140_alloc::attempts = 0;
		i140_alloc::tracing = true;
		i140_alloc::remaining = nth == 0 ? -1 : static_cast<std::ptrdiff_t>(nth - 1);
#endif
	}

	inline void disarm() {
#if defined(I140_USE_AUDIT)
		audit_allocations::remaining = -1;
#else
		std::printf("  disarm after %u allocation attempts\n", i140_alloc::attempts);
		i140_alloc::remaining = -1;
		i140_alloc::tracing = false;
#endif
	}
}
