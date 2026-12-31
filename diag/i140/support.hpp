#pragma once

#include <exception>
#include <functional>
#include <string>
#include <utility>
#include "allocation.hpp"

namespace i140 {
	inline void require(bool condition, char const *message) {
		if (!condition) {
			std::printf("FAIL: %s\n", message);
			std::exit(1);
		}
	}

	// Exactly ordered_fuzz::value<std::string>: 49+ characters, outside SSO.
	inline std::string value(unsigned number) { return std::to_string(number) + std::string(48, 'x'); }

	// Deliberately keep the forwarding wrapper and std::invoke layer used by
	// fails_after/allocation_sweep. Setup, verification and retry are unarmed.
	template<typename Body>
	bool fails_on(unsigned nth, Body &&body) {
		std::printf("arming allocation %u (0 means success control)\n", nth);
#if defined(I140_USE_AUDIT)
		bool const failed = audit_allocations::fails_after(
			nth == 0 ? -1 : static_cast<std::ptrdiff_t>(nth - 1), std::forward<Body>(body));
		std::puts(failed ? "caught bad_alloc; reached check callback" : "call returned; reached check callback");
		return failed;
#else
		arm(nth);
		try {
			std::forward<Body>(body)();
		} catch (std::bad_alloc const &) {
			disarm();
			std::puts("caught bad_alloc; reached check callback");
			return true;
		} catch (...) {
			disarm();
			throw;
		}
		disarm();
		std::puts("call returned; reached check callback");
		return false;
#endif
	}

	template<typename State, typename Operation>
	bool invoke_operation(unsigned nth, State &state, Operation &&operation) {
		return fails_on(nth, [&] { std::invoke(operation, state); });
	}

	template<typename Program>
	int main(unsigned argc, char **argv, char const *label, Program &&program) {
		std::setvbuf(stdout, nullptr, _IONBF, 0);
		// Default standalone invocation exercises the reported second-copy case.
		unsigned nth = 2;
		if (argc == 2 && argv[1][0] >= '0' && argv[1][0] <= '2' && argv[1][1] == '\0') {
			nth = static_cast<unsigned>(argv[1][0] - '0');
		} else if (argc != 1) {
			std::puts("usage: program [0|1|2] (fail allocation N; 0 disables failure)");
			return 2;
		}
		std::printf("%s; pointer bits=%zu; __cplusplus=%ld\n", label, sizeof(void *) * 8, static_cast<long>(__cplusplus));
#if defined(_MSC_VER)
		std::printf("_MSC_VER=%d; _MSC_FULL_VER=%d; _MSVC_LANG=%ld\n", _MSC_VER, _MSC_FULL_VER, static_cast<long>(_MSVC_LANG));
#endif
#if defined(I140_USE_AUDIT)
		std::puts("allocator: tests/audit_allocation_failure.hpp (no allocation tracing)");
#else
		std::puts("allocator: minimal traced malloc/free replacement");
#endif
		try {
			std::forward<Program>(program)(nth);
		} catch (std::exception const &error) {
			std::printf("FAIL: unexpected exception: %s\n", error.what());
			return 1;
		} catch (...) {
			std::puts("FAIL: unexpected non-standard exception");
			return 1;
		}
		// All containers and argument temporaries have been destroyed by here.
		std::puts("OK");
		return 0;
	}
}
