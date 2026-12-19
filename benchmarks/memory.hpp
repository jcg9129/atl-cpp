/** @file
 * @brief Opt-in allocation census and Catch2 benchmark registration.
 * Link support/memory.cpp exactly once in each binary using this header.
 */
#pragma once
#include <catch2/catch.hpp>
#include <concepts>
#include <cstddef>
#include <cstdlib>
#include <string_view>
#include <vector>
#include <functional>
#include <iostream>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>

#if defined(__unix__)
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#if defined(__GLIBC__)
#include <malloc.h>
#endif
#endif

namespace atl_bench::memory {
	struct statistics {
		std::size_t peak_bytes, allocations;
	};

	/** @brief Scopes must not overlap. All threads' operator new blocks count, at allocator block size. */
	void begin() noexcept;
	statistics end() noexcept;
	/** @brief Bytes allocated minus bytes freed since begin(); meaningful inside a census. */
	std::ptrdiff_t net_bytes() noexcept;

	/** @brief Close the census on exceptional exits as well. */
	struct census {
		bool active = true;

		census() { begin(); }

		~census() {
			if (active) end();
		}

		statistics finish() {
			active = false;
			return end();
		}
	};

	/** @brief Retain the returned object through the end of the untimed pass. */
	template<typename Run>
	statistics probe(Run &run) {
		census scope;
		if constexpr (std::is_void_v<std::invoke_result_t<Run &>>) {
			std::invoke(run);
			return scope.finish();
		} else {
			decltype(auto) result = std::invoke(run);
			// Through a pointer: MSVC's deoptimize_value cannot take a const object directly.
			Catch::Benchmark::deoptimize_value(std::addressof(result));
			return scope.finish();
		}
	}

	/** @brief Optional isolated RSS cross-check; allocator/page overhead also counts. */
	template<typename Run>
	void audit_rss(std::string const &name, Run &run) {
#if defined(__unix__)
		if (!std::getenv("ATL_BENCH_RSS")) return;
#if defined(__GLIBC__)
		// Release cached free pages before forking, reducing allocator reuse bias.
		malloc_trim(0);
#endif
		int channel[2];
		REQUIRE(pipe(channel) == 0);
		auto pid = fork();
		REQUIRE(pid >= 0);

		struct observation {
			statistics heap;
			long baseline, peak;
		};

		if (pid == 0) {
			close(channel[0]);
			rusage before{}, after{};
			getrusage(RUSAGE_SELF, &before);
			auto heap = probe(run);
			getrusage(RUSAGE_SELF, &after);
			observation data{heap, before.ru_maxrss, after.ru_maxrss};
			auto written = write(channel[1], &data, sizeof(data));
			_exit(written == sizeof(data) ? 0 : 1);
		}
		close(channel[1]);
		observation data{};
		auto received = read(channel[0], &data, sizeof(data));
		close(channel[0]);
		int status = 0;
		REQUIRE(waitpid(pid, &status, 0) == pid);
		REQUIRE(status == 0);
		REQUIRE(received == sizeof(data));
#if defined(__APPLE__)
		auto scale = 1;
#else
		auto scale = 1024;
#endif
		std::cout << "ATL_BENCH_RSS\t" << data.heap.peak_bytes << '\t'
				  << data.baseline * scale << '\t' << data.peak * scale << '\t' << name << '\n';
#else
		(void)name;
		(void)run;
#endif
	}
}

namespace atl_bench {
	// TEMPORARY (sweep branch): ';'-separated row substrings; a compiled default applies when ATL_BENCH_ROW is unset.
	inline std::vector<std::string> row_patterns() {
		auto filter = std::getenv("ATL_BENCH_ROW");
#ifdef ATL_BENCH_ROW_DEFAULT
		std::string text = filter ? filter : ATL_BENCH_ROW_DEFAULT;
#else
		if (!filter) return {};
		std::string text = filter;
#endif
		std::vector<std::string> out;
		for (std::size_t at = 0;;) {
			auto next = text.find(';', at);
			out.push_back(text.substr(at, next - at));
			if (next == std::string::npos) break;
			at = next + 1;
		}
		return out;
	}
	inline bool row_matches(std::string_view name) {
		auto patterns = row_patterns();
		if (patterns.empty()) return true;
		for (auto const &p : patterns)
			if (name.find(p) != std::string_view::npos) return true;
		return false;
	}
	inline bool family_matches(std::string_view name) {
		auto patterns = row_patterns();
		if (patterns.empty()) return true;
		for (auto const &p : patterns) {
			auto separator = p.find(" | ");
			if (separator == std::string::npos || name.find(std::string_view(p).substr(0, separator)) != std::string_view::npos) return true;
		}
		return false;
	}

	/** @brief Register a timed row and emit one additional untimed memory pass.
	 * ATL_BENCH_ROW optionally selects a row-name substring for short local runs.
	 * ATL_BENCH_PROBE_ONLY skips timing, useful for isolated RSS audits.
	 */
	template<typename Run>
		requires std::invocable<Run &>
	void measure(std::string const &name, Run run, bool external = false) {
		if (!row_matches(name)) return;
		if (external) memory::audit_rss(name, run);
		auto stats = memory::probe(run);
		std::cout << "ATL_BENCH_MEMORY\t" << stats.peak_bytes << '\t' << stats.allocations << '\t' << name << '\n';
		if (!std::getenv("ATL_BENCH_PROBE_ONLY")) {
			BENCHMARK(std::string(name)) { return std::invoke(run); };
		}
	}
}
