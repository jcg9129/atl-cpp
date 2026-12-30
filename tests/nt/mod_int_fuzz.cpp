#include <atl/nt/dynamic_mod_int.hpp>
#include <atl/nt/mod_int.hpp>
#include <atl/nt/mod_int_core.hpp>
#include <atl/nt/mod_int_io.hpp>
#include <atl/nt/mod_int_static.hpp>
#include <atl/nt/prime_mod_int.hpp>
#include <atl/nt/prime_mod_int_core.hpp>
#include <array>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include "../nt_fuzz_support.hpp"

namespace {
	namespace nf = atl_test::nt_fuzz;
	namespace ff = atl_test::fuzz;

	template<typename Residue>
	void streams(Residue input, std::uint64_t raw) {
		auto const modulus = std::uint64_t(Residue::mod());
		for (auto base : {std::ios_base::dec, std::ios_base::oct, std::ios_base::hex}) {
			std::stringstream stream;
			stream.setf(base, std::ios_base::basefield);
			stream << std::showbase << std::uppercase << input;
			Residue restored(1);
			stream >> restored;
			REQUIRE_FALSE(stream.fail());
			REQUIRE(restored == input);
			std::ostringstream expected;
			expected.setf(base, std::ios_base::basefield);
			expected << std::showbase << std::uppercase << std::uint64_t(input.value());
			REQUIRE(stream.str() == expected.str());

			std::ostringstream text;
			text.setf(base, std::ios_base::basefield);
			text << '-' << std::showbase << std::uppercase << raw;
			std::istringstream negative(text.str());
			negative.setf(base, std::ios_base::basefield);
			negative >> restored;
			REQUIRE_FALSE(negative.fail());
			REQUIRE(restored.value() == nf::subtract(0, raw % modulus, modulus));
		}
		for (auto const *text : {"+", "- 1", "xyz", "18446744073709551616"}) {
			std::istringstream malformed(text);
			auto restored = input;
			malformed >> restored;
			REQUIRE(malformed.fail());
			REQUIRE(restored == input);
		}
	}

	template<typename Residue>
	void compare(std::mt19937_64 &random, std::uint64_t step) {
		auto const modulus = std::uint64_t(Residue::mod());
		auto const raw_first = nf::shaped(random, step, modulus);
		auto const raw_second = nf::shaped(random, step + 3, modulus);
		auto const first = raw_first % modulus, second = raw_second % modulus;
		CAPTURE(modulus, raw_first, raw_second);
		nf::integer_types([&]<typename Source>() {
			auto const source = nf::integer<Source>(random, step);
			REQUIRE(Residue(source).value() == nf::normalize(source, modulus));
		});
		Residue const left(raw_first), right(raw_second);
		REQUIRE(Residue{}.value() == 0u);
		REQUIRE(left.value() == first);
		REQUIRE(Residue::unchecked(first) == left);
		REQUIRE((left == right) == (first == second));
		REQUIRE((left != right) == (first != second));
		REQUIRE((+left).value() == first);
		REQUIRE((-left).value() == nf::subtract(0, first, modulus));
		REQUIRE((left + right).value() == nf::add(first, second, modulus));
		REQUIRE((left - right).value() == nf::subtract(first, second, modulus));
		REQUIRE((left * right).value() == nf::multiply(first, second, modulus));
		auto const exp = nf::exponent(random, step);
		REQUIRE(left.power(exp).value() == nf::power(first, exp, modulus));
		REQUIRE(atl::power(left, exp, Residue(1)).value() == nf::power(first, exp, modulus));
		if (nf::gcd(second, modulus) == 1) {
			auto const inverse = right.inverse().value();
			REQUIRE(inverse < modulus);
			REQUIRE(nf::multiply(second, inverse, modulus) == 1u % modulus);
			REQUIRE((left / right).value() == nf::multiply(first, inverse, modulus));
		}
		auto cursor = left;
		auto const saved_inc = cursor++;
		REQUIRE(saved_inc.value() == first);
		REQUIRE(cursor.value() == nf::add(first, 1u % modulus, modulus));
		auto const saved_dec = cursor--;
		REQUIRE(saved_dec.value() == nf::add(first, 1u % modulus, modulus));
		REQUIRE(cursor.value() == first);
		auto *incremented = &(++cursor);
		REQUIRE(incremented == &cursor);
		auto *decremented = &(--cursor);
		REQUIRE(decremented == &cursor);
		REQUIRE(cursor.value() == first);
		if (step % 32 == 0) streams(left, raw_second);
	}

	/** @brief Keep the model across 256 mixed mutations, including aliases and returned references. */
	template<typename Residue>
	void chain(std::mt19937_64 &random, std::uint64_t step, Residue &cursor, std::uint64_t &expected) {
		auto const modulus = std::uint64_t(Residue::mod());
		auto const operand = nf::shaped(random, step, modulus) % modulus;
		Residue const right(operand);
		Residue *returned = &cursor;
		switch (random() % 10) {
		case 0:
			returned = &(cursor += right);
			expected = nf::add(expected, operand, modulus);
			break;
		case 1:
			returned = &(cursor -= right);
			expected = nf::subtract(expected, operand, modulus);
			break;
		case 2:
			returned = &(cursor *= right);
			expected = nf::multiply(expected, operand, modulus);
			break;
		case 3:
			if (nf::gcd(operand, modulus) == 1) {
				auto const inverse = right.inverse().value();
				REQUIRE(inverse < modulus);
				REQUIRE(nf::multiply(operand, inverse, modulus) == 1u % modulus);
				returned = &(cursor /= right);
				expected = nf::multiply(expected, inverse, modulus);
			}
			break;
		case 4:
			returned = &(cursor *= cursor);
			expected = nf::multiply(expected, expected, modulus);
			break;
		case 5:
			returned = &(cursor -= cursor);
			expected = 0;
			break;
		case 6: {
			auto const exp = nf::exponent(random, step);
			cursor = cursor.power(exp);
			expected = nf::power(expected, exp, modulus);
			break;
		}
		case 7:
			if (nf::gcd(expected, modulus) == 1) {
				cursor = cursor.inverse();
				auto const inverted = std::uint64_t(cursor.value());
				REQUIRE(inverted < modulus);
				REQUIRE(nf::multiply(expected, inverted, modulus) == 1u % modulus);
				expected = inverted;
			}
			break;
		case 8:
			returned = &(cursor += cursor);
			expected = nf::add(expected, expected, modulus);
			break;
		default:
			if (nf::gcd(expected, modulus) == 1) {
				returned = &(cursor /= cursor);
				expected = 1 % modulus;
			}
			break;
		}
		REQUIRE(returned == &cursor);
		REQUIRE(cursor.value() == expected);
	}

	template<typename Residue>
	void run_static() {
		Residue cursor;
		std::uint64_t expected = 0;
		ff::sequence([&](auto &random, auto step) {
			compare<Residue>(random, step);
			chain(random, step, cursor, expected);
			if (step % 256 == 255) {
				auto const raw = random();
				cursor = Residue(raw);
				expected = raw % Residue::mod();
			}
		});
	}
}

TEMPLATE_TEST_CASE_SIG("mod_int fuzz: static engines and long operation sequences", "[nt][fuzz][mod_int]",
					   ((auto Modulus), Modulus),
					   std::uint8_t(1), std::uint8_t(2), std::uint8_t(251), std::uint8_t(255), std::uint16_t(65521), std::uint16_t(65535),
					   1u, 2u, 3u, 4u, 6u, 9u, 17u, 998244353u, 1000000007u,
					   1073741789u, 1073741823u, 1073741824u, 1073741827u, 2147483647u, 2147483648u, 4294967291u, 4294967295u,
					   std::uint64_t(4294967296ull), std::uint64_t(2305843009213693951ull), std::uint64_t(4611686018427387903ull),
					   std::uint64_t(4611686018427387904ull), std::uint64_t(4611686018427387905ull), 9223372036854775783ull,
					   std::uint64_t(9223372036854775808ull), std::uint64_t(9223372036854775809ull), 18446744073709551557ull, 18446744073709551615ull) {
	run_static<atl::mod_int<decltype(Modulus), Modulus>>();
}

TEMPLATE_TEST_CASE_SIG("mod_int fuzz: dynamic modulus changes between independent runs", "[nt][fuzz][dynamic_mod_int]",
					   ((std::uint64_t Modulus), Modulus),
					   1, 2, 3, 4, 6, 9, 17, 998244353, 1000000007, 1073741789, 1073741823, 1073741824, 1073741827,
					   2147483647, 2147483648, 4294967291, 4294967295, std::uint64_t(4294967296ull),
					   std::uint64_t(2305843009213693951ull), std::uint64_t(4611686018427387903ull), std::uint64_t(4611686018427387904ull),
					   std::uint64_t(4611686018427387905ull), 9223372036854775783ull, std::uint64_t(9223372036854775808ull),
					   std::uint64_t(9223372036854775809ull), 18446744073709551557ull, 18446744073709551615ull) {
	using Dynamic64 = atl::dynamic_mod_int64<710>;
	Dynamic64::set_mod(Modulus);
	run_static<Dynamic64>();
	if constexpr (Modulus <= (std::numeric_limits<std::uint32_t>::max)()) {
		using Dynamic32 = atl::dynamic_mod_int32<710>;
		Dynamic32::set_mod(std::uint32_t(Modulus));
		run_static<Dynamic32>();
	}
	ff::sequence([](auto &random, auto step) {
		// No residues survive compare(), so every modulus switch is permitted.
		auto const modulus = step % 2 == 0 ? Modulus : std::uint64_t(6);
		Dynamic64::set_mod(modulus);
		REQUIRE(Dynamic64::mod() == modulus);
		compare<Dynamic64>(random, step);
	});
}

TEST_CASE("mod_int fuzz: constructors accept every integer source and its limits", "[nt][fuzz][mod_int]") {
	nf::integer_types([]<typename Integer>() {
		ff::sequence([](auto &random, auto step) {
			auto const source = nf::integer<Integer>(random, step);
			auto const modulus = nf::moduli[std::size_t(step % nf::moduli.size())];
			using Dynamic = atl::dynamic_mod_int64<711>;
			Dynamic::set_mod(modulus);
			Dynamic const dynamic(source);
			REQUIRE(dynamic.value() == nf::normalize(source, modulus));
			REQUIRE(atl::mod_int32<2>(source).value() == nf::normalize(source, 2));
			REQUIRE(atl::mod_int32<998244353>(source).value() == nf::normalize(source, 998244353));
			REQUIRE(atl::mod_int64<18446744073709551557ull>(source).value() == nf::normalize(source, 18446744073709551557ull));
		});
	});
}

TEST_CASE("mod_int fuzz: distinct dynamic IDs preserve simultaneous moduli", "[nt][fuzz][dynamic_mod_int]") {
	using First = atl::dynamic_mod_int32<712>;
	using Second = atl::dynamic_mod_int32<713>;
	First::set_mod(998244353);
	Second::set_mod(1000000007);
	ff::sequence([](auto &random, auto) {
		auto const raw = random();
		First const first(raw);
		Second const second(raw);
		REQUIRE((first * first).value() == nf::multiply(raw % First::mod(), raw % First::mod(), First::mod()));
		REQUIRE((second * second).value() == nf::multiply(raw % Second::mod(), raw % Second::mod(), Second::mod()));
	});
}

TEMPLATE_TEST_CASE_SIG("mod_int fuzz: 128-bit moduli against a two-word oracle", "[nt][fuzz][mod_int][wide]",
					   ((atl::uint128 Modulus), Modulus), nf::wide_even, nf::wide_odd, nf::wide_full) {
	using Residue = atl::mod_int<atl::uint128, Modulus>;
	auto const modulus = nf::words(Modulus);
	Residue cursor;
	nf::two_words expected_cursor{};
	ff::sequence([&](auto &random, auto step) {
		auto raw_first = nf::words(nf::integer<atl::uint128>(random, step));
		if (step % 16 == 6) raw_first = nf::difference(modulus, {1, 0});
		if (step % 16 == 7) raw_first = modulus;
		nf::integer_types([&]<typename Source>() {
			auto const source = nf::integer<Source>(random, step);
			auto expected = nf::remainder_wide(nf::words(nf::magnitude(source)), modulus);
			if constexpr (atl::signed_integral<Source>)
				if (source < 0) expected = nf::subtract_wide({}, expected, modulus);
			REQUIRE(nf::words(Residue(source).value()) == expected);
		});
		auto const raw_second = nf::words(nf::integer<atl::uint128>(random, step + 3));
		auto const first = nf::remainder_wide(raw_first, modulus), second = nf::remainder_wide(raw_second, modulus);
		Residue const left(nf::library_bits(raw_first)), right(nf::library_bits(raw_second));
		REQUIRE(nf::words(left.value()) == first);
		REQUIRE(nf::words((left + right).value()) == nf::add_wide(first, second, modulus));
		REQUIRE(nf::words((left - right).value()) == nf::subtract_wide(first, second, modulus));
		REQUIRE(nf::words((left * right).value()) == nf::multiply_wide(first, second, modulus));
		REQUIRE(nf::words((-left).value()) == nf::subtract_wide({}, first, modulus));
		auto const exp = nf::exponent(random, step);
		REQUIRE(nf::words(left.power(exp).value()) == nf::power_wide(first, exp, modulus));
		// m-1 is always a unit, including for even and composite moduli.
		Residue const unit(Modulus - 1);
		REQUIRE(nf::words(unit.inverse().value()) == nf::difference(modulus, {1, 0}));
		REQUIRE(nf::words((left / unit).value()) == nf::subtract_wide({}, first, modulus));
		if (nf::gcd_wide(second, modulus) == nf::two_words{1, 0}) {
			auto const inverse = right.inverse();
			REQUIRE(inverse.value() < Modulus);
			REQUIRE(nf::multiply_wide(second, nf::words(inverse.value()), modulus) == nf::two_words{1, 0});
			REQUIRE(nf::words((left / right).value()) == nf::multiply_wide(first, nf::words(inverse.value()), modulus));
		}
		switch (random() % 8) {
		case 0:
			cursor += left;
			expected_cursor = nf::add_wide(expected_cursor, first, modulus);
			break;
		case 1:
			cursor -= left;
			expected_cursor = nf::subtract_wide(expected_cursor, first, modulus);
			break;
		case 2:
			cursor *= left;
			expected_cursor = nf::multiply_wide(expected_cursor, first, modulus);
			break;
		case 3:
			cursor /= unit;
			expected_cursor = nf::subtract_wide({}, expected_cursor, modulus);
			break;
		case 4:
			cursor *= cursor;
			expected_cursor = nf::multiply_wide(expected_cursor, expected_cursor, modulus);
			break;
		case 5:
			cursor -= cursor;
			expected_cursor = {};
			break;
		case 6: {
			auto const small_exp = random() % 8;
			cursor = cursor.power(small_exp);
			expected_cursor = nf::power_wide(expected_cursor, small_exp, modulus);
			break;
		}
		default:
			if (nf::gcd_wide(expected_cursor, modulus) == nf::two_words{1, 0}) {
				cursor = cursor.inverse();
				auto const inverted = nf::words(cursor.value());
				REQUIRE(nf::multiply_wide(expected_cursor, inverted, modulus) == nf::two_words{1, 0});
				expected_cursor = inverted;
			}
			break;
		}
		REQUIRE(nf::words(cursor.value()) == expected_cursor);
		// A period coprime to the value-shape period samples every shape, including random words.
		if (step % 17 == 0) {
			for (auto base : {std::ios_base::dec, std::ios_base::oct, std::ios_base::hex}) {
				std::stringstream stream;
				stream.setf(base, std::ios_base::basefield);
				stream << std::showbase << std::uppercase << left;
				Residue restored;
				stream >> restored;
				REQUIRE_FALSE(stream.fail());
				REQUIRE(nf::words(restored.value()) == first);
				std::stringstream negative;
				negative.setf(base, std::ios_base::basefield);
				negative << '-' << std::showbase << std::uppercase << left;
				negative >> restored;
				REQUIRE_FALSE(negative.fail());
				REQUIRE(nf::words(restored.value()) == nf::subtract_wide({}, first, modulus));
			}
			std::istringstream overflowing("340282366920938463463374607431768211456");
			auto restored = left;
			overflowing >> restored;
			REQUIRE(overflowing.fail());
			REQUIRE(restored == left);
		}
	});
}
