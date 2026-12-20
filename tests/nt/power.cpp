#include <atl/nt/mod_int.hpp>
#include <atl/nt/power.hpp>
#include <atl/types/alias.hpp>
#include <catch2/catch.hpp>
#include <cstdint>
#include <string>

using atl::uint64;

template<typename Base>
concept powerable = requires(Base b, uint64 e) { atl::power(b, e); };
static_assert(powerable<int>);
static_assert(powerable<atl::mod_int32<1'000'000'007>>);
static_assert(!powerable<std::string>);

TEST_CASE("power: integers and mod_int", "[power]") {
	REQUIRE(atl::power(int64_t(3), uint64(0)) == 1);
	REQUIRE(atl::power(int64_t(3), uint64(13)) == 1594323);
	REQUIRE(atl::power(int64_t(2), uint64(62)) == int64_t(1) << 62);
	using mint = atl::mod_int32<1'000'000'007>;
	REQUIRE(atl::power(mint(2), uint64(30)) == mint(1 << 30));
	REQUIRE(atl::power(mint(5), uint64(1'000'000'006)) == mint(1));
}

namespace audit_power {
	struct element {
		unsigned value; ///< Stored monoid value.

		explicit constexpr element(unsigned x) : value(x) {}

		friend constexpr element operator*(element a, element b) { return element(a.value * b.value); }
	};

	constexpr element power(element, unsigned, element) { return element(99); }

	struct explicit_move {
		explicit_move(unsigned) {} // NOLINT(google-explicit-constructor): models an integer conversion

		explicit explicit_move(explicit_move &&) = default; // NOLINT(google-explicit-constructor): regression for explicit-only moves
		explicit_move(explicit_move const &) = delete;

		explicit_move &operator=(unsigned) { return *this; }

		friend unsigned operator*(explicit_move const &, explicit_move const &) { return 1; }
	};

	template<typename T>
	concept seeded_powerable = requires { atl::power(T(2), 2u, T(1)); };
	template<typename T>
	concept unseeded_powerable = requires { atl::power(T(2), 2u); };
	static_assert(!seeded_powerable<explicit_move>);
	static_assert(!unseeded_powerable<explicit_move>);
	static_assert(std::constructible_from<explicit_move, explicit_move &&>);
	static_assert(!std::move_constructible<explicit_move>);
	static_assert(atl::power(element(2), 3u).value == 8);
	static_assert(atl::power(std::uint16_t(65535), 2u) == 1);
	static_assert(atl::power(std::uint16_t(65535), 2u, std::uint16_t(1)) == 1);
}
