#include <atl/nt/convolution.hpp>
#include <atl/nt/convolution_ntt.hpp>
#include <array>
#include <limits>
#include <ranges>
#include <span>
#include "../nt_fuzz_support.hpp"

namespace {
	namespace nf = atl_test::nt_fuzz;
	namespace ff = atl_test::fuzz;

	template<typename Element>
	void compare_products(std::vector<Element> const &left, std::vector<Element> const &right) {
		auto const expected = nf::schoolbook(left, right);
		auto const actual = atl::convolution(left, right);
		REQUIRE(actual == expected);
		auto const viewed = atl::convolution(std::span<Element const>(left), right | std::views::reverse);
		auto reversed = right;
		std::ranges::reverse(reversed);
		auto const expected_viewed = nf::schoolbook(left, reversed);
		REQUIRE(viewed == expected_viewed);
		if constexpr (atl::detail::ntt_modulus<Element>) {
			if (left.empty() || right.empty() || (Element::mod() - 1) % atl::detail::planned_ntt_size(left.size(), right.size()) == 0) {
				auto const direct = atl::convolution_ntt(std::span<Element const>(left), right);
				REQUIRE(direct == expected);
			}
		}
	}
}

TEMPLATE_TEST_CASE("convolution fuzz: modular paths and const ranges", "[nt][fuzz][convolution]",
				   atl::mod_int32<1>, atl::mod_int32<2>, atl::mod_int32<3>, atl::mod_int32<17>, atl::mod_int32<129>,
				   atl::mod_int32<998244353>, atl::mod_int32<167772161>, atl::mod_int32<469762049>, atl::mod_int32<7340033>,
				   atl::mod_int32<1000000007>, atl::mod_int32<1073741824>, atl::mod_int32<4294967291u>,
				   (atl::mod_int<atl::uint64, 998244353>), (atl::mod_int<atl::uint64, 18446744073709551557ull>)) {
	ff::sequence([](auto &random, auto step) {
		auto [first, second] = nf::product_sizes(random, step);
		// Wide canonical maxima cannot enter Garner: its coefficient bound is < 2^87.
		auto ceiling = std::uint64_t(TestType::mod() - 1);
		bool can_square = true;
		if constexpr ((std::uint64_t(TestType::mod()) >> 32) != 0) {
			if ((std::min)(first, second) > 48)
				ceiling = std::uint64_t(1) << 20;
			else if ((std::min)(first, second) > 1) {
				// Full-width products use portable bitwise division without int128.
				// Keep those schoolbook cases short; bounded inputs still test Garner.
				first = (std::min)(first, std::size_t(8));
				second = (std::min)(second, std::size_t(8));
			}
			can_square = first <= 48 || ceiling <= (std::uint64_t(1) << 20);
		}
		auto const left = nf::polynomial<TestType>(random, first, step, ceiling);
		auto const right = nf::polynomial<TestType>(random, second, step, ceiling);
		compare_products(left, right);
		if (step % 19 == 0 && can_square) {
			auto const expected = nf::schoolbook(left, left);
			auto const square = atl::convolution(left, std::span<TestType const>(left));
			REQUIRE(square == expected);
		}
	});
}

TEMPLATE_TEST_CASE("convolution fuzz: radix and overlap-add boundaries with reused inputs", "[nt][fuzz][convolution]",
				   atl::mod_int32<998244353>, atl::mod_int32<1000000007>, atl::mod_int32<4294967291u>) {
	std::mt19937_64 random(0x637574);
	std::vector<TestType> left, right;
	for (std::size_t power = 2; power <= 4096; power *= 2)
		for (std::size_t count : {power - 1, power, power + 1}) {
			CAPTURE(count);
			for (auto shorter : {std::size_t(1), std::size_t(47), std::size_t(48), std::size_t(49), std::size_t(65)}) {
				left = nf::polynomial<TestType>(random, count, 3);
				right = nf::polynomial<TestType>(random, shorter, 3);
				compare_products(left, right);
				compare_products(right, left);
				left.resize(1);
				right.resize(1);
				compare_products(left, right);
			}
		}
}

TEMPLATE_TEST_CASE("convolution fuzz: maximum direct order at affordable primes", "[nt][fuzz][convolution]",
				   atl::mod_int32<3>, atl::mod_int32<17>, atl::mod_int32<257>, atl::mod_int32<12289>) {
	std::mt19937_64 random(0x6d6178);
	std::size_t const maximum = std::size_t(1) << std::countr_zero(TestType::mod() - 1);
	for (std::size_t count : {maximum / 2 - 1, maximum / 2, maximum / 2 + 1}) {
		auto const left = nf::polynomial<TestType>(random, count, 3);
		auto const right = nf::polynomial<TestType>(random, maximum - count, 3);
		auto const expected = nf::schoolbook(left, right);
		auto const actual = atl::convolution_ntt(left, right);
		REQUIRE(actual == expected);
	}
}

TEMPLATE_TEST_CASE("convolution fuzz: allocation failure and retry in every modular tier", "[nt][fuzz][allocation]",
				   atl::mod_int32<1>, atl::mod_int32<2>, atl::mod_int32<998244353>, atl::mod_int32<1000000007>,
				   atl::mod_int32<4294967291u>, (atl::mod_int<atl::uint64, 18446744073709551557ull>)) {
	std::mt19937_64 random(0x616c6c6f63);
	for (auto const &[first, second] : {std::pair{7u, 3u}, {49u, 65u}, {513u, 49u}}) {
		auto const left = nf::polynomial<TestType>(random, first, 3, 100000 % TestType::mod());
		auto const right = nf::polynomial<TestType>(random, second, 3, 100000 % TestType::mod());
		auto const expected = nf::schoolbook(left, right);
		nf::sweep_vector([&] { return atl::convolution(left, right); }, expected);
		auto const square = nf::schoolbook(left, left);
		nf::sweep_vector([&] { return atl::convolution(left, left); }, square);
		if constexpr (atl::detail::ntt_modulus<TestType>) {
			// convolution_ntt requires the planned length to divide mod - 1 (not true for 10^9 + 7 here).
			if ((TestType::mod() - 1) % atl::detail::planned_ntt_size(first, second) == 0)
				nf::sweep_vector([&] { return atl::convolution_ntt(left, right); }, expected);
		}
	}
}

TEMPLATE_TEST_CASE("convolution fuzz: exact uint64 products and input spellings", "[nt][fuzz][convolution_uint64]",
				   std::uint32_t, std::uint64_t, std::int64_t, std::size_t, atl::uint128, atl::int128) {
	ff::sequence([](auto &random, auto step) {
		auto const [first, second] = nf::product_sizes(random, step);
		std::vector<TestType> left(first), right(second);
		for (std::size_t index = 0; index < first; ++index)
			left[index] = TestType(step % 5 == 0 || (step % 5 == 2 && index % 17 != 0) ? 0 : step % 5 == 1 ? 100000
																										   : random() % 100000);
		for (std::size_t index = 0; index < second; ++index)
			right[index] = TestType(step % 5 == 0 || (step % 5 == 2 && index % 17 != 0) ? 0 : step % 5 == 1 ? 100000
																											: random() % 100000);
		auto const expected = nf::schoolbook_integer(left, right);
		auto const actual = atl::convolution_uint64(std::span<TestType const>(left), right | std::views::all);
		REQUIRE(actual == expected);
		if (step % 19 == 0) {
			auto const square = atl::convolution_uint64(left, left);
			auto const expected_square = nf::schoolbook_integer(left, left);
			REQUIRE(square == expected_square);
		}
	});
}

TEST_CASE("convolution fuzz: uint64 radix and overlap-add boundaries", "[nt][fuzz][convolution_uint64]") {
	std::vector<std::uint64_t> left, right;
	for (std::size_t power = 2; power <= 4096; power *= 2)
		for (auto count : {power - 1, power, power + 1}) {
			left.assign(count, 100000);
			right.assign(49, 100001);
			auto const expected = nf::schoolbook_integer(left, right);
			auto const actual = atl::convolution_uint64(left, right);
			auto const swapped = atl::convolution_uint64(right, left);
			REQUIRE(actual == expected);
			REQUIRE(swapped == expected);
			left.resize(1);
			right.resize(1);
			auto const shorter = atl::convolution_uint64(left, right);
			REQUIRE(shorter == std::vector<std::uint64_t>{10000100000ull});
		}
}

TEST_CASE("convolution fuzz: uint64 CRT bounds include near 2^64 coefficients", "[nt][fuzz][convolution_uint64]") {
	constexpr auto maximum = (std::numeric_limits<std::uint64_t>::max)();
	constexpr std::uint64_t two_prime = std::uint64_t(469762049) * 998244353;
	for (auto count : {std::size_t(1), std::size_t(47), std::size_t(48), std::size_t(49), std::size_t(65)})
		for (auto bound : {two_prime - 1, two_prime, two_prime + 1, maximum - 1, maximum}) {
			CAPTURE(count, bound);
			std::vector<std::uint64_t> left(count, bound / count), right(count, 1);
			auto const expected = nf::schoolbook_integer(left, right);
			auto const actual = atl::convolution_uint64(left, right);
			REQUIRE(actual == expected);
			nf::sweep_vector([&] { return atl::convolution_uint64(left, right); }, expected);
		}
	// The nearest attainable sufficient bounds on both sides of the CRT switch.
	for (auto value : {two_prime / 49, two_prime / 49 + 1}) {
		std::vector<std::uint64_t> const left(49, value), right(49, 1);
		auto const expected = nf::schoolbook_integer(left, right);
		auto const actual = atl::convolution_uint64(left, right);
		REQUIRE(actual == expected);
		nf::sweep_vector([&] { return atl::convolution_uint64(left, right); }, expected);
	}
	std::vector<std::uint64_t> const square_input(65, std::uint64_t(1) << 28);
	auto const square_expected = nf::schoolbook_integer(square_input, square_input);
	nf::sweep_vector([&] { return atl::convolution_uint64(square_input, square_input); }, square_expected);
}

TEMPLATE_TEST_CASE_SIG("convolution fuzz: long products at a prime's maximum NTT length", "[nt][fuzz][convolution]",
					   ((unsigned Offset), Offset), 0, 1, 2) {
	using Element = atl::mod_int32<7340033>; // 7*2^20+1: maximum direct transform length is 2^20.
	constexpr std::size_t maximum = std::size_t(1) << 20;
	std::size_t const first = maximum / 2 - 1 + Offset, second = maximum + 1 - first;
	std::vector<Element> const left(first, Element(Element::mod() - 1)), right(second, Element(Element::mod() - 1));
	auto const actual = atl::convolution_ntt(left, right);
	REQUIRE(actual.size() == maximum);
	// Each term is (-1)*(-1) = 1; count the intersecting index intervals.
	// This O(n+m) oracle keeps the maximum-length checks out of schoolbook.
	bool correct = true;
	for (std::size_t degree = 0; degree < actual.size(); ++degree) {
		auto const begin = degree >= second ? degree - second + 1 : 0;
		auto const end = (std::min)(degree + 1, first);
		correct = correct && actual[degree].value() == (end - begin) % Element::mod();
	}
	REQUIRE(correct);
}
