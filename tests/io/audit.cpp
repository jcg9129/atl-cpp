#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <atl/io/reader.hpp>
#include <atl/io/writer.hpp>
#include <catch2/catch.hpp>
#include <cerrno>
#include <cstdio>
#include <memory>
#include <ranges>
#include <string>

namespace {
	struct dual_range {
		int values[2] = {10, 20};

		struct legacy_iterator {
			int const *p;

			int operator*() const { return *p; }

			void operator++() { ++p; }

			bool operator==(legacy_iterator const &) const = default;
		};

		legacy_iterator begin() const { return {values + 1}; }

		legacy_iterator end() const { return {values + 2}; }

		friend int const *begin(dual_range const &r) { return r.values; }

		friend int const *end(dual_range const &r) { return r.values + 2; }
	};

	struct mutable_bool_range {
		int values[2] = {12, 34};

		int *begin() { return values; }

		int *end() { return values + 2; }

		operator bool() const { return true; }
	};

	template<typename T>
	concept accepted = requires(atl::io::writer &out, T const &x) { out.writeln(x); };
}

TEST_CASE("audit i1-F4: range output uses ranges customization points", "[io][audit]") {
	static_assert(std::ranges::input_range<dual_range const>);
	std::FILE *file = std::tmpfile();
	REQUIRE(file != nullptr);
	{
		atl::io::writer out(file);
		out.writeln(dual_range{});
		out.writeln(true, false);
	}
	std::rewind(file);
	std::string actual;
	for (int c; (c = std::fgetc(file)) != EOF;) actual += static_cast<char>(c);
	std::fclose(file);
	CHECK(actual == "10 20\n1 0\n");
}

TEST_CASE("audit i1-F7: boolean output accepts exactly bool", "[io][audit]") {
	static_assert(std::ranges::input_range<mutable_bool_range>);
	static_assert(!std::ranges::input_range<mutable_bool_range const>);
	STATIC_REQUIRE_FALSE(accepted<mutable_bool_range>);
	STATIC_REQUIRE_FALSE(accepted<int *>);
	STATIC_REQUIRE_FALSE(atl::io::writable<int *>);
	STATIC_REQUIRE(atl::io::writable<bool>);
}

#if defined(__GLIBC__)
namespace {
	struct cookie_state {
		int calls = 0;
		bool partial = false;
		bool error = true;
	};

	::ssize_t read_cookie(void *cookie, char *dst, std::size_t n) {
		auto &state = *static_cast<cookie_state *>(cookie);
		int const call = state.calls++;
		if (state.partial && call == 0 && n != 0) {
			dst[0] = '4';
			return 1;
		}
		if (call == (state.partial ? 1 : 0)) {
			if (!state.error) return 0;
			errno = EIO;
			return -1;
		}
		if (call == (state.partial ? 2 : 1) && n != 0) {
			dst[0] = '7';
			return 1;
		}
		return 0;
	}
}

TEST_CASE("audit i1-F2: EOF and errors prevent all subsequent stdio refills", "[io][audit]") {
	for (bool partial : {false, true}) {
		for (bool error : {false, true}) {
			cookie_state state{0, partial, error};
			cookie_io_functions_t ops{};
			ops.read = read_cookie;
			std::FILE *file = ::fopencookie(&state, "r", ops);
			REQUIRE(file != nullptr);
			{
				atl::io::reader in(file);
				CHECK(in.read<int>() == (partial ? 4 : 0));
				int const calls = state.calls;
				std::clearerr(file); // Even clearing stdio flags cannot restart this reader.
				CHECK(in.read<int>() == 0);
				CHECK(in.read<std::string>().empty());
				CHECK(in.eof());
				CHECK(state.calls == calls);
			}
			std::fclose(file);
		}
	}
}
#endif

#if defined(__linux__) && defined(__GLIBC__)
TEST_CASE("audit review F6: a pre-existing FILE error does not terminate a successful refill", "[io][audit]") {
	auto close_file = [](std::FILE *stream) { std::fclose(stream); };
	std::unique_ptr<std::FILE, decltype(close_file)> file(std::fopen("/dev/full", "r+"), close_file);
	REQUIRE(file != nullptr);
	std::fputc('x', file.get());
	CHECK(std::fflush(file.get()) == EOF);
	REQUIRE(std::fseek(file.get(), 0, SEEK_SET) == 0);
	REQUIRE(std::ferror(file.get()) != 0);
	REQUIRE(std::ungetc('\n', file.get()) != EOF);
	REQUIRE(std::ungetc('7', file.get()) != EOF);
	bool pushed = true;
	for (int i = 0; i < (1 << 18); ++i) {
		if (std::ungetc(' ', file.get()) == EOF) {
			pushed = false;
			break;
		}
	}
	REQUIRE(pushed);
	REQUIRE(std::ferror(file.get()) != 0);
	atl::io::reader reader(file.get());
	CHECK(reader.read<int>() == 7);
}
#endif
