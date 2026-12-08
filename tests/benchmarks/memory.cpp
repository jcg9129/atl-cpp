/** @file
 * @brief Block-size accounting, ownership, overloads and exception cleanup.
 */
#include "../../benchmarks/memory.hpp"
#include <catch2/catch.hpp>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <vector>

namespace meter = atl_bench::memory;

namespace {
	/**
	 * @brief Allocator block sizes exceed the request by at most malloc rounding per block
	 *        (macOS rounds its small region to 512-byte quanta).
	 */
	bool close_to(std::size_t measured, std::size_t requested, std::size_t blocks = 1) {
		return measured >= requested && measured <= requested + 512 * blocks;
	}
}

TEST_CASE("memory census retains returned results and excludes existing inputs") {
	std::vector<int> input(1000);
	auto run = [&] {
		std::vector<int> scratch(200);
		std::vector<int> result(300);
		Catch::Benchmark::deoptimize_value(scratch);
		result.front() = input.front();
		return result;
	};
	auto stats = meter::probe(run);
	REQUIRE(close_to(stats.peak_bytes, 500 * sizeof(int), 2));
	REQUIRE(stats.allocations == 2);
	auto retained = [] { return std::vector<int>(700); };
	stats = meter::probe(retained);
	REQUIRE(close_to(stats.peak_bytes, 700 * sizeof(int)));
	REQUIRE(stats.allocations == 1);
}

TEST_CASE("all replaceable allocation and deallocation forms share the census") {
	// Explicit calls prevent the compiler from eliding new/delete expressions.
	auto check = [](auto allocate, auto release, std::size_t alignment = alignof(std::max_align_t)) {
		meter::begin();
		auto *p = allocate();
		auto during = meter::net_bytes();
		release(p);
		auto after = meter::net_bytes();
		auto stats = meter::end();
		REQUIRE(p != nullptr);
		REQUIRE(reinterpret_cast<std::uintptr_t>(p) % alignment == 0);
		REQUIRE(close_to(stats.peak_bytes, 123));
		REQUIRE(stats.allocations == 1);
		REQUIRE(during == std::ptrdiff_t(stats.peak_bytes));
		REQUIRE(after == 0);
	};
	check([] { return ::operator new(123); }, [](void *p) { ::operator delete(p); });
	check([] { return ::operator new[](123); }, [](void *p) { ::operator delete[](p); });
	check([] { return ::operator new(123); }, [](void *p) { ::operator delete(p, std::size_t(123)); });
	check([] { return ::operator new[](123); }, [](void *p) { ::operator delete[](p, std::size_t(123)); });
	check([] { return ::operator new(123, std::nothrow); }, [](void *p) { ::operator delete(p, std::nothrow); });
	check([] { return ::operator new[](123, std::nothrow); }, [](void *p) { ::operator delete[](p, std::nothrow); });
	auto a = std::align_val_t(256);
	check([&] { return ::operator new(123, a); }, [&](void *p) { ::operator delete(p, a); }, 256);
	check([&] { return ::operator new[](123, a); }, [&](void *p) { ::operator delete[](p, a); }, 256);
	check([&] { return ::operator new(123, a); }, [&](void *p) { ::operator delete(p, std::size_t(123), a); }, 256);
	check([&] { return ::operator new[](123, a); }, [&](void *p) { ::operator delete[](p, std::size_t(123), a); }, 256);
	check([&] { return ::operator new(123, a, std::nothrow); }, [&](void *p) { ::operator delete(p, a, std::nothrow); }, 256);
	check([&] { return ::operator new[](123, a, std::nothrow); }, [&](void *p) { ::operator delete[](p, a, std::nothrow); }, 256);
}

TEST_CASE("allocation edge cases and exception paths") {
	auto *zero = ::operator new(0);
	REQUIRE(zero != nullptr);
	::operator delete(zero);
	::operator delete(nullptr);
	// A volatile size prevents compile-time allocation-size diagnostics.
	auto volatile too_large = (std::numeric_limits<std::size_t>::max)();
	REQUIRE(::operator new(too_large, std::nothrow) == nullptr);
	REQUIRE(::operator new[](too_large, std::align_val_t(64), std::nothrow) == nullptr);
	auto run = []() -> std::vector<int> {
		std::vector<int> scratch(100);
		throw std::runtime_error("probe failure");
	};
	REQUIRE_THROWS_AS(meter::probe(run), std::runtime_error);
	auto succeeds = [] { return std::vector<int>(10); };
	auto stats = meter::probe(succeeds);
	REQUIRE(close_to(stats.peak_bytes, 10 * sizeof(int)));
	REQUIRE(stats.allocations == 1);
}

TEST_CASE("probe endpoint precedes destruction and reference results stay borrowed") {
	struct owned_result {
		std::vector<int> values = std::vector<int>(10);

		~owned_result() {
			auto *scratch = ::operator new(4096);
			::operator delete(scratch);
		}
	};

	auto run = [] { return owned_result{}; };
	auto stats = meter::probe(run);
	REQUIRE(stats.allocations == 1);
	REQUIRE(close_to(stats.peak_bytes, 10 * sizeof(int)));
	std::vector<int> input(100);
	auto borrow = [&]() -> auto const & { return input; };
	stats = meter::probe(borrow);
	REQUIRE(stats.allocations == 0);
	REQUIRE(stats.peak_bytes == 0);
}
