#include <atl/types/detail/int256.hpp>
#include <atl/types/detail/software_int128_format.hpp>
#include <atl/types/forward_like.hpp>
#include <atl/types/int128_format.hpp>
#include <atl/types/traits/widen_mul.hpp>
#include <atl/types/utils.hpp>
#include <atl/utils/floor_midpoint.hpp>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <format>
#include <limits>
#include <string>
#include "../fuzz_support.hpp"

namespace {
	namespace fuzz = atl_test::fuzz;
	using SoftUnsigned = atl::detail::software_uint128;
	using SoftSigned = atl::detail::software_int128;
	template<std::size_t LimbCount>
	using TestLimbs = std::array<std::uint32_t, LimbCount>;
	using Bits128 = TestLimbs<4>;

	// All model arithmetic uses base 2^32, never atl or native wide arithmetic.
	template<std::size_t LimbCount>
	TestLimbs<LimbCount> limb_add(TestLimbs<LimbCount> left, TestLimbs<LimbCount> const &right) {
		std::uint64_t carry = 0;
		for (std::size_t index = 0; index < LimbCount; ++index) {
			auto const total = std::uint64_t(left[index]) + right[index] + carry;
			left[index] = std::uint32_t(total);
			carry = total >> 32;
		}
		return left;
	}

	template<std::size_t LimbCount>
	TestLimbs<LimbCount> limb_negate(TestLimbs<LimbCount> value) {
		for (auto &limb : value) limb = ~limb;
		TestLimbs<LimbCount> one{};
		one[0] = 1;
		return limb_add(value, one);
	}

	template<std::size_t LimbCount>
	bool limb_less(TestLimbs<LimbCount> const &left, TestLimbs<LimbCount> const &right) {
		return std::lexicographical_compare(left.rbegin(), left.rend(), right.rbegin(), right.rend());
	}

	template<std::size_t LimbCount>
	TestLimbs<LimbCount> limb_product(TestLimbs<LimbCount> const &left, TestLimbs<LimbCount> const &right) {
		TestLimbs<LimbCount> result{};
		for (std::size_t row = 0; row < LimbCount; ++row) {
			std::uint64_t carry = 0;
			for (std::size_t column = 0; column + row < LimbCount; ++column) {
				// (2^32-1)^2 + two (2^32-1) terms fits uint64 exactly.
				auto const total = std::uint64_t(left[row]) * right[column] + result[row + column] + carry;
				result[row + column] = std::uint32_t(total);
				carry = total >> 32;
			}
		}
		return result;
	}

	Bits128 limb_shift(Bits128 const &value, unsigned count, bool right, bool arithmetic = false) {
		Bits128 result{};
		for (unsigned bit = 0; bit < 128; ++bit) {
			int const source = right ? int(bit + count) : int(bit) - int(count);
			bool const set = source < 0 ? false : source >= 128 ? arithmetic && (value[3] >> 31) != 0
																: ((value[std::size_t(source) / 32] >> (unsigned(source) % 32)) & 1u) != 0;
			if (set) result[bit / 32] |= std::uint32_t(1) << (bit % 32);
		}
		return result;
	}

	std::pair<Bits128, Bits128> limb_divide(Bits128 const &dividend, Bits128 const &divisor) {
		// A fifth limb holds the carry while shifting the remainder.
		TestLimbs<5> remainder{}, wide_divisor{};
		std::copy(divisor.begin(), divisor.end(), wide_divisor.begin());
		Bits128 quotient{};
		for (unsigned bit = 128; bit-- > 0;) {
			std::uint32_t carry = (dividend[bit / 32] >> (bit % 32)) & 1u;
			for (auto &limb : remainder) {
				auto const next = limb >> 31;
				limb = (limb << 1) | carry;
				carry = next;
			}
			if (!limb_less(remainder, wide_divisor)) {
				remainder = limb_add(remainder, limb_negate(wide_divisor));
				quotient[bit / 32] |= std::uint32_t(1) << (bit % 32);
			}
		}
		return {quotient, {remainder[0], remainder[1], remainder[2], remainder[3]}};
	}

	std::string limb_digits(Bits128 value, unsigned base) {
		std::string result;
		do {
			std::uint64_t remainder = 0;
			for (std::size_t index = 4; index-- > 0;) {
				auto const current = (remainder << 32) | value[index];
				value[index] = std::uint32_t(current / base);
				remainder = current % base;
			}
			result += "0123456789abcdef"[remainder];
		} while (value != Bits128{});
		std::ranges::reverse(result);
		return result;
	}

	SoftUnsigned software_bits(Bits128 const &value) {
		return {std::uint64_t(value[0]) | (std::uint64_t(value[1]) << 32), std::uint64_t(value[2]) | (std::uint64_t(value[3]) << 32)};
	}

	template<typename Integer>
	Bits128 observed_bits(Integer value) {
		auto const bits = SoftUnsigned(value);
		return {std::uint32_t(bits.low), std::uint32_t(bits.low >> 32), std::uint32_t(bits.high), std::uint32_t(bits.high >> 32)};
	}

	Bits128 shaped_bits(std::mt19937_64 &random, std::uint64_t step) {
		Bits128 result{};
		for (auto &limb : result) limb = std::uint32_t(random());
		switch (step % 8) {
		case 0:
			return {};
		case 1:
			return {1, 0, 0, 0};
		case 2:
			return {UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX};
		case 3:
			return {std::uint32_t(random() % 101), 0, 0, 0};
		case 4:
			return limb_shift({1, 0, 0, 0}, unsigned(random() % 128), false);
		case 5:
			return limb_add(limb_shift({1, 0, 0, 0}, unsigned(random() % 128), false), limb_negate(Bits128{1, 0, 0, 0}));
		case 6:
			return limb_add(limb_shift({1, 0, 0, 0}, unsigned(random() % 128), false), Bits128{1, 0, 0, 0});
		default:
			return result;
		}
	}

	template<std::floating_point Floating>
	Floating limb_floating(Bits128 const &bits) {
		// Build only the retained significand, which is exactly representable,
		// then round from the discarded bits (nearest, ties to even).
		int width = 128;
		auto bit_at = [&](int position) { return (bits[std::size_t(position) / 32] >> (unsigned(position) % 32)) & 1u; };
		while (width != 0 && bit_at(width - 1) == 0) --width;
		int const discarded = (std::max)(0, width - std::numeric_limits<Floating>::digits);
		Floating significand = 0;
		for (int position = width; position-- > discarded;) significand = significand * Floating(2) + Floating(bit_at(position));
		if (discarded > 0) {
			bool sticky = false;
			for (int position = 0; position < discarded - 1; ++position) sticky = sticky || bit_at(position) != 0;
			if (bit_at(discarded - 1) && (sticky || bit_at(discarded))) significand += Floating(1);
		}
		return std::ldexp(significand, discarded);
	}

	template<std::floating_point Floating>
	void check_floating(Bits128 const &bits) {
		auto const value = software_bits(bits);
		REQUIRE(static_cast<Floating>(value) == limb_floating<Floating>(bits));
		bool const negative = (bits[3] >> 31) != 0;
		auto const magnitude = negative ? limb_negate(bits) : bits;
		auto const converted = limb_floating<Floating>(magnitude);
		REQUIRE(static_cast<Floating>(SoftSigned(value)) == (negative ? -converted : converted));
	}

	void check_unsigned(Bits128 const &left, Bits128 const &right, unsigned shift) {
		auto const first = software_bits(left), second = software_bits(right);
		REQUIRE(observed_bits(first + second) == limb_add(left, right));
		REQUIRE(observed_bits(first - second) == limb_add(left, limb_negate(right)));
		REQUIRE(observed_bits(first * second) == limb_product(left, right));
		REQUIRE(observed_bits(-first) == limb_negate(left));
		REQUIRE(+first == first);
		REQUIRE(bool(first) == (left != Bits128{}));
		REQUIRE(!first == (left == Bits128{}));
		REQUIRE((first < second) == limb_less(left, right));
		REQUIRE((first == second) == (left == right));
		REQUIRE((first != second) == (left != right));
		REQUIRE((first > second) == limb_less(right, left));
		REQUIRE((first <= second) == !limb_less(right, left));
		REQUIRE((first >= second) == !limb_less(left, right));
		REQUIRE((first <=> second) == (limb_less(left, right) ? std::strong_ordering::less : limb_less(right, left) ? std::strong_ordering::greater
																													: std::strong_ordering::equal));
		Bits128 conjunction{}, disjunction{}, exclusive{}, complement{};
		for (std::size_t index = 0; index < 4; ++index) {
			conjunction[index] = left[index] & right[index];
			disjunction[index] = left[index] | right[index];
			exclusive[index] = left[index] ^ right[index];
			complement[index] = ~left[index];
		}
		REQUIRE(observed_bits(first & second) == conjunction);
		REQUIRE(observed_bits(first | second) == disjunction);
		REQUIRE(observed_bits(first ^ second) == exclusive);
		REQUIRE(observed_bits(~first) == complement);
		REQUIRE(observed_bits(first << shift) == limb_shift(left, shift, false));
		REQUIRE(observed_bits(first >> shift) == limb_shift(left, shift, true));
		auto const &low = limb_less(left, right) ? left : right;
		auto const &high = limb_less(left, right) ? right : left;
		auto const midpoint = limb_add(low, limb_shift(limb_add(high, limb_negate(low)), 1, true));
		REQUIRE(observed_bits(atl::detail::floor_midpoint(first, second)) == midpoint);
		if (right != Bits128{}) {
			auto const [quotient, remainder] = limb_divide(left, right);
			REQUIRE(observed_bits(first / second) == quotient);
			REQUIRE(observed_bits(first % second) == remainder);
		}
#if defined(__SIZEOF_INT128__)
		auto const native_first = (__uint128_t(first.high) << 64) | first.low;
		auto const native_second = (__uint128_t(second.high) << 64) | second.low;
		REQUIRE(first + second == SoftUnsigned(native_first + native_second));
		REQUIRE(first - second == SoftUnsigned(native_first - native_second));
		REQUIRE(first * second == SoftUnsigned(native_first * native_second));
		if (native_second != 0) {
			REQUIRE(first / second == SoftUnsigned(native_first / native_second));
			REQUIRE(first % second == SoftUnsigned(native_first % native_second));
		}
#endif
	}

	void check_signed(Bits128 const &left, Bits128 const &right, unsigned shift) {
		auto const first = SoftSigned(software_bits(left)), second = SoftSigned(software_bits(right));
		bool const first_negative = (left[3] >> 31) != 0, second_negative = (right[3] >> 31) != 0;
		bool const smaller = first_negative != second_negative ? first_negative : limb_less(left, right);
		REQUIRE((first < second) == smaller);
		REQUIRE((first <= second) == (smaller || left == right));
		REQUIRE((first > second) == (!smaller && left != right));
		REQUIRE((first >= second) == !smaller);
		REQUIRE((first == second) == (left == right));
		REQUIRE((first != second) == (left != right));
		REQUIRE((first <=> second) == (smaller ? std::strong_ordering::less : left == right ? std::strong_ordering::equal
																							: std::strong_ordering::greater));
		REQUIRE(observed_bits(first + second) == limb_add(left, right));
		REQUIRE(observed_bits(first - second) == limb_add(left, limb_negate(right)));
		REQUIRE(observed_bits(first * second) == limb_product(left, right));
		REQUIRE(observed_bits(-first) == limb_negate(left));
		REQUIRE(observed_bits(first << shift) == limb_shift(left, shift, false));
		REQUIRE(observed_bits(first >> shift) == limb_shift(left, shift, true, true));
		REQUIRE(observed_bits(first & second) == observed_bits(software_bits(left) & software_bits(right)));
		REQUIRE(observed_bits(first | second) == observed_bits(software_bits(left) | software_bits(right)));
		REQUIRE(observed_bits(first ^ second) == observed_bits(software_bits(left) ^ software_bits(right)));
		REQUIRE(observed_bits(~first) == observed_bits(~software_bits(left)));
		REQUIRE(+first == first);
		REQUIRE(bool(first) == (left != Bits128{}));
		// min / -1 and min % -1 are explicitly outside the software contract too.
		bool const invalid = left == Bits128{0, 0, 0, 0x80000000u} && right == Bits128{UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX};
		if (right != Bits128{} && !invalid) {
			auto [quotient, remainder] = limb_divide(first_negative ? limb_negate(left) : left, second_negative ? limb_negate(right) : right);
			if (first_negative != second_negative) quotient = limb_negate(quotient);
			if (first_negative) remainder = limb_negate(remainder);
			REQUIRE(observed_bits(first / second) == quotient);
			REQUIRE(observed_bits(first % second) == remainder);
		}
		// Bias signed order into unsigned order. No overflowing sum is used.
		auto biased_left = left, biased_right = right;
		biased_left[3] ^= 0x80000000u;
		biased_right[3] ^= 0x80000000u;
		auto const &low = limb_less(biased_left, biased_right) ? biased_left : biased_right;
		auto const &high = limb_less(biased_left, biased_right) ? biased_right : biased_left;
		auto midpoint = limb_add(low, limb_shift(limb_add(high, limb_negate(low)), 1, true));
		midpoint[3] ^= 0x80000000u;
		REQUIRE(observed_bits(atl::detail::floor_midpoint(first, second)) == midpoint);
	}

	template<typename Integer>
	void check_compounds(Integer first, Integer second, unsigned shift) {
#define ATL_FUZZ_COMPOUND(symbol)                         \
	{                                                     \
		auto changed = first;                             \
		auto *address = &(changed symbol## = second);     \
		REQUIRE(address == &changed);                     \
		REQUIRE(changed == Integer(first symbol second)); \
	}
		ATL_FUZZ_COMPOUND(+);
		ATL_FUZZ_COMPOUND(-);
		ATL_FUZZ_COMPOUND(*);
		ATL_FUZZ_COMPOUND(&);
		ATL_FUZZ_COMPOUND(|);
		ATL_FUZZ_COMPOUND(^);
		if (second != 0 && !(first == (std::numeric_limits<Integer>::min)() && second == -1)) {
			ATL_FUZZ_COMPOUND(/);
			ATL_FUZZ_COMPOUND(%);
		}
#undef ATL_FUZZ_COMPOUND
		auto changed = first;
		auto const old = changed++;
		REQUIRE(old == first);
		REQUIRE(changed == first + 1);
		auto *address = &--changed;
		REQUIRE(address == &changed);
		REQUIRE(changed == first);
		auto const previous = changed--;
		REQUIRE(previous == first);
		REQUIRE(changed == first - 1);
		address = &++changed;
		REQUIRE(address == &changed);
		REQUIRE(changed == first);
		changed <<= shift;
		REQUIRE(changed == (first << shift));
		changed = first;
		changed >>= shift;
		REQUIRE(changed == (first >> shift));
	}

	template<typename Builtin>
	void check_conversion(SoftUnsigned value) {
		auto const narrow = static_cast<Builtin>(value.low);
		Bits128 extended{std::uint32_t(narrow), 0, 0, 0};
		if constexpr (sizeof(Builtin) > 4) extended[1] = std::uint32_t(std::uint64_t(narrow) >> 32);
		if constexpr (std::is_signed_v<Builtin>) {
			if (narrow < 0) {
				if constexpr (sizeof(Builtin) <= 4) extended[1] = UINT32_MAX;
				extended[2] = extended[3] = UINT32_MAX;
			}
		}
		REQUIRE(observed_bits(SoftUnsigned(narrow)) == extended);
		REQUIRE(observed_bits(SoftSigned(narrow)) == extended);
		if constexpr (std::same_as<Builtin, bool>) {
			REQUIRE(static_cast<Builtin>(value) == (value.low != 0 || value.high != 0));
		} else {
			REQUIRE(static_cast<Builtin>(value) == static_cast<Builtin>(value.low));
			REQUIRE(static_cast<Builtin>(SoftSigned(value)) == static_cast<Builtin>(value.low));
		}
	}

	TestLimbs<8> signed_product(Bits128 left, Bits128 right) {
		bool const negative = ((left[3] ^ right[3]) >> 31) != 0;
		if (left[3] >> 31) left = limb_negate(left);
		if (right[3] >> 31) right = limb_negate(right);
		TestLimbs<8> wide_left{}, wide_right{};
		std::copy(left.begin(), left.end(), wide_left.begin());
		std::copy(right.begin(), right.end(), wide_right.begin());
		auto const result = limb_product(wide_left, wide_right);
		return negative ? limb_negate(result) : result;
	}

	void check256(atl::detail::int256 const &actual, TestLimbs<8> const &expected) {
		for (std::size_t index = 0; index < 4; ++index) {
			REQUIRE(std::uint32_t(actual.limb[index]) == expected[2 * index]);
			REQUIRE(std::uint32_t(actual.limb[index] >> 32) == expected[2 * index + 1]);
		}
		REQUIRE(actual.sign() == (expected == TestLimbs<8>{} ? 0 : (expected[7] >> 31) ? -1
																					   : 1));
	}
}

TEST_CASE("int128 fuzz: independent limbs and native unsigned oracle", "[types][int128][fuzz]") {
	fuzz::sequence([](auto &random, auto step) {
		auto const left = shaped_bits(random, step), right = shaped_bits(random, step / 8);
		auto const shift = unsigned(random() % 128);
		check_unsigned(left, right, shift);
		check_signed(left, right, shift);
		check_compounds(software_bits(left), software_bits(right), shift);
		check_compounds(SoftSigned(software_bits(left)), SoftSigned(software_bits(right)), shift);
	});
	for (unsigned bit = 0; bit < 128; ++bit) {
		auto const power = limb_shift({1, 0, 0, 0}, bit, false);
		for (auto const &value : {limb_add(power, limb_negate(Bits128{1, 0, 0, 0})), power, limb_add(power, Bits128{1, 0, 0, 0})}) {
			for (auto const &divisor : {Bits128{1, 0, 0, 0}, Bits128{UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX}}) {
				check_unsigned(value, divisor, bit);
				check_signed(value, divisor, bit);
			}
		}
	}
}

TEST_CASE("int128 fuzz: stateful operations and conversions", "[types][int128][fuzz]") {
	SoftUnsigned value{};
	Bits128 model{};
	fuzz::sequence([&](auto &random, auto step) {
		auto const operand = shaped_bits(random, step);
		switch (random() % 4) {
		case 0:
			value += software_bits(operand);
			model = limb_add(model, operand);
			break;
		case 1:
			value -= software_bits(operand);
			model = limb_add(model, limb_negate(operand));
			break;
		case 2:
			value *= software_bits(operand);
			model = limb_product(model, operand);
			break;
		default: {
			auto const shift = unsigned(random() % 128);
			value >>= shift;
			model = limb_shift(model, shift, true);
			break;
		}
		}
		REQUIRE(observed_bits(value) == model);
		check_conversion<bool>(value);
		check_conversion<signed char>(value);
		check_conversion<unsigned char>(value);
		check_conversion<short>(value);
		check_conversion<unsigned short>(value);
		check_conversion<int>(value);
		check_conversion<unsigned>(value);
		check_conversion<long>(value);
		check_conversion<unsigned long>(value);
		check_conversion<long long>(value);
		check_conversion<unsigned long long>(value);
		check_conversion<char>(value);
		check_conversion<wchar_t>(value);
		check_conversion<char8_t>(value);
		check_conversion<char16_t>(value);
		check_conversion<char32_t>(value);
		REQUIRE(observed_bits(atl::uint128(value)) == model);
		REQUIRE(observed_bits(atl::int128(SoftSigned(value))) == model);
		auto const small = std::int64_t(random() % 1000001) - 500000;
		REQUIRE(SoftSigned(static_cast<double>(small) + (small < 0 ? -0.75 : 0.75)) == small);
		REQUIRE(static_cast<double>(SoftSigned(small)) == static_cast<double>(small));
		auto const power_shift = unsigned(random() % 100);
		auto const floating_power = std::ldexp(double(1), int(power_shift));
		auto const power_bits = limb_shift({1, 0, 0, 0}, power_shift, false);
		REQUIRE(observed_bits(SoftUnsigned(floating_power)) == power_bits);
		REQUIRE(observed_bits(SoftSigned(-floating_power)) == limb_negate(power_bits));
		REQUIRE(static_cast<long double>(SoftUnsigned(std::uint64_t(std::abs(small)))) == static_cast<long double>(std::abs(small)));
		check_floating<float>(operand);
		check_floating<double>(operand);
		// A double-double long double rounds its two components separately.
		// The single-significand oracle applies to binary32/64/80/128 layouts.
		if constexpr (std::numeric_limits<long double>::digits != 106) check_floating<long double>(operand);
#if defined(__SIZEOF_INT128__)
		auto const native = (__uint128_t(value.high) << 64) | value.low;
		REQUIRE(static_cast<float>(value) == static_cast<float>(native));
		REQUIRE(static_cast<double>(value) == static_cast<double>(native));
		REQUIRE(static_cast<long double>(value) == static_cast<long double>(native));
		REQUIRE(static_cast<double>(SoftSigned(value)) == static_cast<double>(__int128_t(native)));
#endif
		// Runtime forwarding preserves the referred-to object, including fallback builds.
		auto &&forwarded = atl::forward_like<SoftUnsigned &&>(value);
		REQUIRE(&forwarded == &value);
		REQUIRE(atl::num_bits<SoftUnsigned> == 128u);
		atl::traits::widen_mul_type_t<std::int64_t> const widened = atl::int128(small) * small;
		REQUIRE(widened == small * small);
	});
}

TEST_CASE("int128 fuzz: formatting bases, signs, padding and wide characters", "[types][int128][fuzz]") {
	fuzz::sequence([](auto &random, auto step) {
		auto const bits = shaped_bits(random, step);
		auto const value = software_bits(bits);
		auto const signed_value = SoftSigned(value);
		bool const negative = (bits[3] >> 31) != 0;
		auto const magnitude = negative ? limb_negate(bits) : bits;
		auto const decimal = limb_digits(bits, 10);
		auto const signed_decimal = (negative ? "-" : "") + limb_digits(magnitude, 10);
		REQUIRE(std::format("{}", value) == decimal);
		REQUIRE(std::format("{}", signed_value) == signed_decimal);
		REQUIRE(std::format("{}", atl::uint128(value)) == decimal);
		REQUIRE(std::format("{}", atl::int128(signed_value)) == signed_decimal);
		REQUIRE(std::format("{:b}", value) == limb_digits(bits, 2));
		REQUIRE(std::format("{:#b}", value) == "0b" + limb_digits(bits, 2));
		REQUIRE(std::format("{:o}", value) == limb_digits(bits, 8));
		REQUIRE(std::format("{:#o}", value) == (value == 0 ? "" : "0") + limb_digits(bits, 8));
		auto hex = limb_digits(magnitude, 16);
		REQUIRE(std::format("{:#x}", signed_value) == (negative ? "-0x" : "0x") + hex);
		for (auto &letter : hex)
			if (letter >= 'a' && letter <= 'f') letter = char(letter - 'a' + 'A');
		REQUIRE(std::format("{:#X}", signed_value) == (negative ? "-0X" : "0X") + hex);
		auto const width = 45 + int(random() % 8);
		auto const padding = std::size_t(width) - signed_decimal.size();
		REQUIRE(std::format("{:*^{}}", signed_value, width) == std::string(padding / 2, '*') + signed_decimal + std::string(padding - padding / 2, '*'));
		REQUIRE(std::format("{:<{}}", signed_value, width) == signed_decimal + std::string(padding, ' '));
		auto const prefix = negative ? "-" : "+";
		auto const digits = limb_digits(magnitude, 10);
		REQUIRE(std::format("{:+0{}}", signed_value, width) == prefix + std::string(std::size_t(width) - digits.size() - 1, '0') + digits);
		REQUIRE(std::format(L"{}", signed_value) == std::wstring(signed_decimal.begin(), signed_decimal.end()));
	});
}

TEST_CASE("int128 fuzz: formatting allocation failures", "[types][int128][fuzz][allocation]") {
	fuzz::allocation_sweep([] { return std::string("unchanged"); }, [](auto &result) {
		auto local = std::format("{:01024}", SoftSigned(-1));
		result = std::move(local); }, [](auto const &result, bool failed) { REQUIRE(result == (failed ? "unchanged" : "-" + std::string(1022, '0') + "1")); });
}

TEST_CASE("int128 fuzz: presentation parser agrees with standard integer formatting", "[types][int128][fuzz]") {
	fuzz::sequence([](auto &random, auto step) {
		auto const narrow = std::int64_t(random() % 2000001) - 1000000;
		auto const value = SoftSigned(narrow);
		std::string specification = "{:";
		std::array<std::string_view, 7> const alignments{"", "*<", "0>", "_^", "<", ">", "\xc3\xa9^"};
		specification += alignments[std::size_t(random() % alignments.size())];
		specification += std::string_view("-+ ")[std::size_t(random() % 3)];
		if (random() % 2 != 0) specification += '#';
		if (random() % 2 != 0) specification += '0';
		specification += std::to_string(1 + random() % 40);
		specification += std::string_view("bBoxXd")[std::size_t(random() % 6)];
		specification += '}';
		INFO("specification=" << specification);
		auto const expected = std::vformat(specification, std::make_format_args(narrow));
		auto const actual = std::vformat(specification, std::make_format_args(value));
		REQUIRE(actual == expected);
		std::array<std::string_view, 7> const invalid{"{:f}", "{:.2d}", "{:c}", "{:L}", "{:00d}", "{:!}", "{:1.1x}"};
		REQUIRE_THROWS_AS(std::vformat(invalid[std::size_t(step % invalid.size())], std::make_format_args(value)), std::format_error);
	});
}

TEST_CASE("int256 fuzz: exact products and accumulator operations", "[types][int256][fuzz]") {
	fuzz::sequence([](auto &random, auto step) {
		auto const first = shaped_bits(random, step), second = shaped_bits(random, step / 8);
		auto const third = shaped_bits(random, step / 64), fourth = shaped_bits(random, step / 512);
		auto const a = atl::int128(SoftSigned(software_bits(first))), b = atl::int128(SoftSigned(software_bits(second)));
		auto const c = atl::int128(SoftSigned(software_bits(third))), d = atl::int128(SoftSigned(software_bits(fourth)));
		auto const expected = signed_product(first, second), other = signed_product(third, fourth);
		auto const product = atl::detail::int256::product(a, b), other_product = atl::detail::int256::product(c, d);
		check256(product, expected);
		check256(-product, limb_negate(expected));
		auto const difference = limb_add(expected, limb_negate(other));
		check256(product - other_product, difference);
		auto changed = product;
		changed -= other_product;
		check256(changed, difference);
		REQUIRE((product == other_product) == (expected == other));
		REQUIRE(atl::detail::compare_products(a, b, c, d) == (difference == TestLimbs<8>{} ? 0 : difference[7] >> 31 ? -1
																													 : 1));
		auto const sum = limb_add(expected, other);
		// Guard the documented exact-sum precondition using only the model signs.
		if ((expected[7] >> 31) != (other[7] >> 31) || (sum[7] >> 31) == (expected[7] >> 31)) {
			check256(product + other_product, sum);
			changed = product;
			changed += other_product;
			check256(changed, sum);
			REQUIRE(atl::detail::sum_three_products_sign(a, b, c, d, 0, 0) == changed.sign());
			auto const total = limb_add(sum, expected);
			if ((sum[7] >> 31) != (expected[7] >> 31) || (total[7] >> 31) == (sum[7] >> 31)) {
				REQUIRE(atl::detail::sum_three_products_sign(a, b, c, d, a, b) == (total == TestLimbs<8>{} ? 0 : total[7] >> 31 ? -1
																																: 1));
			}
		}
	});
	atl::detail::int256 minimum;
	minimum.limb[3] = std::uint64_t(1) << 63;
	REQUIRE(-minimum == minimum);
}
