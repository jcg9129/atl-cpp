#include <atl/nt/mod_int.hpp>
#include <atl/nt/multiplicative.hpp>
#include <catch2/catch.hpp>

#include <vector>

using atl::uint64;

namespace {
	// constructible from 1 and multipliable, but not default-constructible: the
	// result table could not be sized
	struct no_default {
		uint64 v;

		constexpr explicit no_default(uint64 x) : v(x) {}

		friend constexpr no_default operator*(no_default a, no_default b) { return no_default(a.v * b.v); }
	};

	struct totient_rule {
		uint64 at(uint64 p, uint64, uint64 v, std::vector<uint64> const &) const { return v / p * (p - 1); }
	};

	using by_value = uint64 (*)(uint64, uint64, uint64, std::vector<uint64> const &);
}

static_assert((no_default(2) * no_default(3)).v == 6);
static_assert(atl::detail::multiplicative_value<uint64>);
static_assert(!atl::detail::multiplicative_value<no_default>);
static_assert(atl::partial_multiplicative_function<by_value, uint64>);
static_assert(!atl::partial_multiplicative_function<int, uint64>);
// a member pointer is invocable (with the object first) but not with this signature
static_assert(!atl::partial_multiplicative_function<decltype(&totient_rule::at), uint64>);

TEST_CASE("Test Sigma 0", "[sigma]") {
	auto sigma = atl::divisor_power_sum_range<uint64>(128, 0);
	auto num_divisors = atl::divisor_count_range(128);

	for (auto i = 0; i < 128; ++i) {
		REQUIRE(sigma[i] == num_divisors[i]);
	}
}

TEST_CASE("Test Sigma 1", "[sigma]") {
	auto sigma = atl::divisor_power_sum_range<uint64>(128, 1);
	auto num_divisors = atl::divisor_sum_range(128);

	for (auto i = 0; i < 128; ++i) {
		REQUIRE(sigma[i] == num_divisors[i]);
	}
}

TEST_CASE("Test Sigma 6", "[sigma]") {
	auto sigma = atl::divisor_power_sum_range<uint64>(31, 6);
	// Sequence from OEIS: https://oeis.org/A013954
	std::vector<uint64> target = {0, 1, 65, 730, 4161, 15626, 47450, 117650, 266305, 532171, 1015690, 1771562,
								  3037530, 4826810, 7647250, 11406980, 17043521, 24137570, 34591115, 47045882,
								  65019786, 85884500, 115151530, 148035890, 194402650, 244156251, 313742650,
								  387952660, 489541650, 594823322, 741453700};

	for (auto i = 0; i < 30; ++i) {
		REQUIRE(sigma[i] == target[i]);
	}
}

TEST_CASE("Test Sigma 24", "[sigma]") {
	using Z = atl::mod_int64<1'000'000'000'000'000'000>;
	auto sigma = atl::divisor_power_sum_range<Z>(14, 24);
	// Sequence from OEIS: https://oeis.org/A013972
	// 1, 16777217, 282429536482, 281474993487873, 59604644775390626, 4738381620767930594, 191581231380566414402,
	// 4722366764344638701569, 79766443077154939399843, 1000000059604644792167842, 9849732675807611094711842,
	// 79496851942053939878082786, 542800770374370512771595362
	std::vector<uint64> target = {0, 1,
								  16777217,
								  282429536482,
								  281474993487873,
								  59604644775390626,
								  738381620767930594,
								  581231380566414402,
								  366764344638701569,
								  443077154939399843,
								  59604644792167842,
								  675807611094711842,
								  942053939878082786,
								  374370512771595362};

	for (auto i = 0; i < 14; ++i) {
		REQUIRE(sigma[i] == Z(target[i]));
	}
}

namespace audit_multiplicative {
	struct value {
		uint64 data; ///< Stored arithmetic value.

		value(uint64 x = 0) : data(x) {} // NOLINT(google-explicit-constructor): integer conversion

		friend value operator*(value a, value b) { return a.data * b.data; }

		friend value operator+(value a, int b) { return a.data + uint64(b); }

		friend value operator-(value a, int b) { return a.data - uint64(b); }

		friend value power(value a, uint64 b) { return a.data * b; }
	};
	struct copy_required_value;

	struct noncopyable_step {
		noncopyable_step() = default;
		noncopyable_step(noncopyable_step const &) = delete;
		operator copy_required_value() const; // NOLINT(google-explicit-constructor): implicit conversion is required by the constraint regression
	};

	struct copy_required_value {
		copy_required_value(uint64 = 0) {} // NOLINT(google-explicit-constructor): integer conversion

		friend copy_required_value operator*(copy_required_value, copy_required_value) { return 0; }

		friend copy_required_value operator+(copy_required_value, int) { return 0; }

		friend noncopyable_step const &operator-(copy_required_value, int) {
			static noncopyable_step step;
			return step;
		}
	};

	inline noncopyable_step::operator copy_required_value() const { return 0; }

	static_assert(atl::detail::multiplicative_value<copy_required_value>);
	static_assert(std::convertible_to<noncopyable_step const &, copy_required_value>);
	template<typename T>
	concept divisor_sums = requires { atl::divisor_power_sum_range<T>(5, 1); };
	static_assert(!divisor_sums<copy_required_value>);
	struct elided_value;

	struct elided_step {
		elided_step() = default;
		elided_step(elided_step const &) = delete;
		operator elided_value() const; // NOLINT(google-explicit-constructor): implicit conversion is required by the constraint regression
	};

	struct elided_value {
		elided_value(uint64 = 0) {} // NOLINT(google-explicit-constructor): integer conversion

		friend elided_value operator*(elided_value, elided_value) { return 0; }

		friend elided_value operator+(elided_value, int) { return 0; }

		friend elided_step operator-(elided_value, int) { return {}; }
	};

	inline elided_step::operator elided_value() const { return 0; }

	static_assert(divisor_sums<elided_value>);

}

TEST_CASE("multiplicative callbacks receive their advertised argument types", "[multiplicative]") {
	auto const result = atl::multiplicative_fn_range<int>(8, [](auto &&p, auto &&e, auto &&v, auto &previous) {
		static_assert(std::same_as<decltype(p), uint64 &&>);
		static_assert(std::same_as<decltype(e), uint64 &&>);
		static_assert(std::same_as<decltype(v), uint64 &&>);
		static_assert(std::same_as<decltype(previous), std::vector<int> const &>);
		++v;
		return 1;
	});
	REQUIRE(result[2] == 1);
	REQUIRE(result[3] == 1);
	REQUIRE(result[6] == 1);
	REQUIRE(atl::divisor_power_sum_range<audit_multiplicative::elided_value>(5, 1).size() == 5);
	REQUIRE(atl::divisor_power_sum_range<audit_multiplicative::value>(3, 3)[2].data == 9);
}

TEST_CASE("narrow unsigned multiplicative tables wrap instead of overflowing int", "[multiplicative]") {
	// sigma_10 in uint16_t: products of 16-bit values exceed INT_MAX before the wrap
	auto const sigma = atl::divisor_power_sum_range<unsigned short>(10, 10);
	auto const expected = [](unsigned long long v) {
		unsigned long long total = 0;
		for (unsigned long long d = 1; d <= v; ++d)
			if (v % d == 0) {
				unsigned long long term = 1;
				for (int i = 0; i < 10; ++i) term = term * d % 65536;
				total = (total + term) % 65536;
			}
		return static_cast<unsigned short>(total);
	};
	for (unsigned v = 1; v < 10; ++v) REQUIRE(sigma[v] == expected(v));
	auto const constant = atl::multiplicative_fn_range<unsigned short>(7, [](atl::uint64, atl::uint64, atl::uint64, std::vector<unsigned short> const &) {
		return static_cast<unsigned short>(65535);
	});
	REQUIRE(constant[6] == 1); // 65535 * 65535 mod 2^16
}
