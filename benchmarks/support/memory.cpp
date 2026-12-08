/** @file
 * @brief One global new/delete replacement per opted-in benchmark executable.
 * Counts allocator block sizes (requested bytes plus malloc rounding) only inside a census.
 */
#include "../memory.hpp"
#include <atomic>
#include <cstdlib>
#if defined(_WIN32)
#include <malloc.h>
#elif defined(__GLIBC__)
#include <malloc.h>
#elif defined(__APPLE__)
#include <malloc/malloc.h>
#else
#error "benchmark memory census needs malloc_usable_size, malloc_size or _msize"
#endif
#include <cstddef>
#include <cstdint>
#include <new>

namespace atl_bench::memory {
	namespace {
		// Timed passes pay one relaxed load per allocation and nothing else: no header, no
		// counters, so allocation-heavy contenders are timed as with the default operator new.
		constinit std::atomic<bool> counting{false};
		constinit std::atomic<std::ptrdiff_t> live{0}, peak{0};
		constinit std::atomic<std::size_t> allocations{0};

		constexpr std::size_t default_alignment = alignof(std::max_align_t);

		// Over-aligned blocks need the matching platform free; aligned deletes pass the alignment.
		std::size_t block_size(void *pointer, [[maybe_unused]] std::size_t alignment) noexcept {
#if defined(_WIN32)
			return alignment > default_alignment ? _aligned_msize(pointer, alignment, 0) : _msize(pointer);
#elif defined(__GLIBC__)
			return malloc_usable_size(pointer);
#else
			return malloc_size(pointer);
#endif
		}

		void *raw_allocate(std::size_t bytes, std::size_t alignment) noexcept {
#if defined(_WIN32)
			return alignment > default_alignment ? _aligned_malloc(bytes, alignment) : std::malloc(bytes);
#else
			if (alignment <= default_alignment) return std::malloc(bytes);
			void *result = nullptr;
			return posix_memalign(&result, alignment, bytes) == 0 ? result : nullptr;
#endif
		}

		void raw_free(void *pointer, [[maybe_unused]] std::size_t alignment) noexcept {
#if defined(_WIN32)
			if (alignment > default_alignment) return _aligned_free(pointer);
#endif
			std::free(pointer);
		}

		void record(std::ptrdiff_t bytes) noexcept {
			auto current = live.fetch_add(bytes, std::memory_order_relaxed) + bytes;
			auto previous = peak.load(std::memory_order_relaxed);
			while (current > previous && !peak.compare_exchange_weak(previous, current, std::memory_order_relaxed)) {
			}
		}

		void *allocate(std::size_t bytes, std::size_t alignment) {
			auto payload = bytes == 0 ? std::size_t(1) : bytes;
			// Impossible sizes fail as bad_alloc without reaching malloc (sanitizers abort on them).
			if (payload > std::size_t(PTRDIFF_MAX)) throw std::bad_alloc();
			void *result;
			while (!(result = raw_allocate(payload, alignment))) {
				auto handler = std::get_new_handler();
				if (!handler) throw std::bad_alloc();
				handler();
			}
			if (counting.load(std::memory_order_relaxed)) [[unlikely]] {
				record(std::ptrdiff_t(block_size(result, alignment)));
				allocations.fetch_add(1, std::memory_order_relaxed);
			}
			return result;
		}

		void release(void *pointer, std::size_t alignment = default_alignment) noexcept {
			if (!pointer) return;
			// Freeing a block that predates the pass lowers the net figure, as intended:
			// the column reports the peak of (live bytes - live bytes at the start).
			if (counting.load(std::memory_order_relaxed)) [[unlikely]]
				record(-std::ptrdiff_t(block_size(pointer, alignment)));
			raw_free(pointer, alignment);
		}
	}

	void begin() noexcept {
		live.store(0, std::memory_order_relaxed);
		peak.store(0, std::memory_order_relaxed);
		allocations.store(0, std::memory_order_relaxed);
		counting.store(true, std::memory_order_seq_cst);
	}

	statistics end() noexcept {
		counting.store(false, std::memory_order_seq_cst);
		return {std::size_t(peak.load(std::memory_order_relaxed)), allocations.load(std::memory_order_relaxed)};
	}

	std::ptrdiff_t net_bytes() noexcept { return live.load(std::memory_order_relaxed); }
}

void *operator new(std::size_t n) { return atl_bench::memory::allocate(n, alignof(std::max_align_t)); }

void *operator new[](std::size_t n) { return ::operator new(n); }

void *operator new(std::size_t n, std::align_val_t a) { return atl_bench::memory::allocate(n, static_cast<std::size_t>(a)); }

void *operator new[](std::size_t n, std::align_val_t a) { return ::operator new(n, a); }

void *operator new(std::size_t n, std::nothrow_t const &) noexcept {
	try {
		return ::operator new(n);
	} catch (...) {
		return nullptr;
	}
}

void *operator new[](std::size_t n, std::nothrow_t const &t) noexcept { return ::operator new(n, t); }

void *operator new(std::size_t n, std::align_val_t a, std::nothrow_t const &) noexcept {
	try {
		return ::operator new(n, a);
	} catch (...) {
		return nullptr;
	}
}

void *operator new[](std::size_t n, std::align_val_t a, std::nothrow_t const &t) noexcept { return ::operator new(n, a, t); }

void operator delete(void *p) noexcept { atl_bench::memory::release(p); }

void operator delete[](void *p) noexcept { ::operator delete(p); }

void operator delete(void *p, std::size_t) noexcept { ::operator delete(p); }

void operator delete[](void *p, std::size_t) noexcept { ::operator delete(p); }

void operator delete(void *p, std::align_val_t a) noexcept { atl_bench::memory::release(p, static_cast<std::size_t>(a)); }

void operator delete[](void *p, std::align_val_t a) noexcept { ::operator delete(p, a); }

void operator delete(void *p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }

void operator delete[](void *p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }

void operator delete(void *p, std::nothrow_t const &) noexcept { ::operator delete(p); }

void operator delete[](void *p, std::nothrow_t const &) noexcept { ::operator delete(p); }

void operator delete(void *p, std::align_val_t a, std::nothrow_t const &) noexcept { ::operator delete(p, a); }

void operator delete[](void *p, std::align_val_t a, std::nothrow_t const &) noexcept { ::operator delete(p, a); }
