#include <atl/nt/montgomery.hpp>
#include <atl/nt/montgomery_static.hpp>
#include <atl/nt/static_modulus.hpp>
#include <limits>
#include "../nt_fuzz_support.hpp"

namespace {
	namespace nf = atl_test::nt_fuzz;
	namespace ff = atl_test::fuzz;

	template<auto Modulus>
	void static_engines(std::mt19937_64 &random, std::uint64_t step) {
		using Word = decltype(Modulus);
		using Plain = atl::static_modulus<Modulus>;
		using Montgomery = atl::montgomery<Modulus>;
		auto const first = Word(nf::shaped(random, step, Modulus) % Modulus);
		auto const second = Word(nf::shaped(random, step + 3, Modulus) % Modulus);
		auto const exp = nf::exponent(random, step);
		CAPTURE(Modulus, first, second, exp);
		auto const form_first = Montgomery::to_form(first), form_second = Montgomery::to_form(second);
		auto decode = [](Word stored) {
			REQUIRE(stored < Modulus);
			return Montgomery::from_form(stored);
		};
		// Validate the stored bits, as well as round trips, so matching conversion errors cannot cancel.
		std::uint64_t const radix = nf::remainder(sizeof(Word) == 8 ? nf::two_words{0, 1} : nf::two_words{std::uint64_t(1) << 32, 0}, Modulus);
		REQUIRE(form_first == nf::multiply(first, radix, Modulus));
		REQUIRE(form_first < Modulus);
		REQUIRE(form_second < Modulus);
		REQUIRE(decode(form_first) == first);
		REQUIRE(decode(Montgomery::one()) == 1u % Modulus);
		REQUIRE(decode(Montgomery::add(form_first, form_second)) == nf::add(first, second, Modulus));
		REQUIRE(decode(Montgomery::sub(form_first, form_second)) == nf::subtract(first, second, Modulus));
		REQUIRE(decode(Montgomery::neg(form_first)) == nf::subtract(0, first, Modulus));
		REQUIRE(decode(Montgomery::incr(form_first)) == nf::add(first, 1u % Modulus, Modulus));
		REQUIRE(decode(Montgomery::decr(form_first)) == nf::subtract(first, 1u % Modulus, Modulus));
		REQUIRE(decode(Montgomery::mul(form_first, form_second)) == nf::multiply(first, second, Modulus));
		REQUIRE(decode(Montgomery::power(form_first, exp)) == nf::power(first, exp, Modulus));
		REQUIRE(Plain::to_form(first) == first);
		REQUIRE(Plain::from_form(first) == first);
		REQUIRE(Plain::one() == 1u % Modulus);
		REQUIRE(Plain::add(first, second) == nf::add(first, second, Modulus));
		REQUIRE(Plain::sub(first, second) == nf::subtract(first, second, Modulus));
		REQUIRE(Plain::neg(first) == nf::subtract(0, first, Modulus));
		REQUIRE(Plain::incr(first) == nf::add(first, 1u % Modulus, Modulus));
		REQUIRE(Plain::decr(first) == nf::subtract(first, 1u % Modulus, Modulus));
		REQUIRE(Plain::mul(first, second) == nf::multiply(first, second, Modulus));
		REQUIRE(Plain::power(first, exp) == nf::power(first, exp, Modulus));
		if (nf::gcd(first, Modulus) == 1) {
			auto const inverse = decode(Montgomery::inverse(form_first));
			REQUIRE(inverse < Modulus);
			REQUIRE(nf::multiply(first, inverse, Modulus) == 1u % Modulus);
			auto const plain_inverse = Plain::inverse(first);
			REQUIRE(plain_inverse < Modulus);
			REQUIRE(nf::multiply(first, plain_inverse, Modulus) == 1u % Modulus);
		}
		if constexpr (Modulus <= (std::numeric_limits<Word>::max)() / 4) {
			using Wide = atl::traits::widen_mul_type_t<Word>;
			auto const lazy_first = Word(form_first + (step % 2 == 0 ? Modulus : Word(0)));
			auto const lazy_second = Word(form_second + (step % 3 == 0 ? Modulus : Word(0)));
			auto const lazy_product = Montgomery::mul_lazy(lazy_first, lazy_second);
			REQUIRE(lazy_product < 2 * Modulus);
			REQUIRE(decode(Word(lazy_product % Modulus)) == nf::multiply(first, second, Modulus));
			auto const lazy_reduction = Montgomery::reduce_lazy(Wide(lazy_first) * lazy_second);
			REQUIRE(lazy_reduction < 2 * Modulus);
			REQUIRE(decode(Word(lazy_reduction % Modulus)) == nf::multiply(first, second, Modulus));
			auto const fixed = Montgomery::mul_lazy_fixed(lazy_first, form_second, Montgomery::companion(form_second));
			REQUIRE(fixed < 2 * Modulus);
			REQUIRE(decode(Word(fixed % Modulus)) == nf::multiply(first, second, Modulus));
		}
	}
}

TEMPLATE_TEST_CASE_SIG("Montgomery fuzz: all static operations and lazy bounds", "[nt][fuzz][montgomery]",
					   ((auto Modulus), Modulus),
					   1u, 3u, 9u, 17u, 998244353u, 1000000007u, 1073741789u, 1073741823u,
					   1073741827u, 2147483647u, 4294967291u, 4294967295u,
					   std::uint64_t(4294967297ull), std::uint64_t(2305843009213693951ull),
					   std::uint64_t(4611686018427387903ull), std::uint64_t(4611686018427387905ull),
					   9223372036854775783ull, std::uint64_t(9223372036854775809ull), 18446744073709551557ull, 18446744073709551615ull) {
	ff::sequence([](auto &random, auto step) { static_engines<Modulus>(random, step); });
}

TEST_CASE("Montgomery fuzz: runtime reduction including x near modulus times radix", "[nt][fuzz][montgomery]") {
	ff::sequence([](auto &random, auto step) {
		auto modulus = nf::moduli[std::size_t(step % nf::moduli.size())] | 1u;
		if (modulus == 1) modulus = 3;
		if (step % 4 == 0) modulus = random() | 3u;
		atl::detail::montgomery64 const engine(modulus);
		auto const first = nf::shaped(random, step, modulus) % modulus;
		auto const second = nf::shaped(random, step + 3, modulus) % modulus;
		auto const radix = nf::remainder({0, 1}, modulus);
		auto const form_first = engine.to_form(first), form_second = engine.to_form(second);
		CAPTURE(modulus, first, second);
		REQUIRE(engine.mod() == modulus);
		REQUIRE(form_first == nf::multiply(first, radix, modulus));
		REQUIRE(engine.from_form(form_first) == first);
		REQUIRE(engine.from_form(engine.one()) == 1u);
		REQUIRE(engine.from_form(engine.add(form_first, form_second)) == nf::add(first, second, modulus));
		REQUIRE(engine.from_form(engine.mul(form_first, form_second)) == nf::multiply(first, second, modulus));
		auto const exp = nf::exponent(random, step);
		REQUIRE(engine.from_form(engine.power(form_first, exp)) == nf::power(first, exp, modulus));
		nf::two_words const raw{random(), step % 2 == 0 ? modulus - 1 : random() % modulus};
		auto const reduced = engine.reduce(nf::library_bits(raw));
		REQUIRE(reduced < modulus);
		// REDC(x) * R == x (mod m) uniquely characterizes the canonical result.
		REQUIRE(nf::multiply(reduced, radix, modulus) == nf::remainder(raw, modulus));
	});
}
