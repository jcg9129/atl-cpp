#include <atl/nt/convolution.hpp>
#include <atl/nt/convolution_ntt.hpp>
#include <atl/nt/detail/ntt_conv8.hpp>
#include <atl/nt/detail/ntt_simd.hpp>
#include <atl/nt/ntt_engine.hpp>
#include <atl/nt/ntt_engine_core.hpp>
#include <algorithm>
#include <array>
#include <span>
#include "../nt_fuzz_support.hpp"

namespace {
	namespace nf = atl_test::nt_fuzz;
	namespace ff = atl_test::fuzz;
	using engine_field = atl::mod_int32<998244353>;

	template<typename Element>
	std::vector<std::uint64_t> cyclic_product(std::vector<Element> const &left, std::vector<Element> const &right) {
		std::vector<std::uint64_t> result(left.size());
		for (std::size_t first = 0; first < left.size(); ++first)
			for (std::size_t second = 0; second < right.size(); ++second) {
				auto const index = (first + second) % result.size();
				result[index] = nf::add(result[index], nf::multiply(left[first].value(), right[second].value(), Element::mod()), Element::mod());
			}
		return result;
	}

	template<typename Engine, typename Element>
	void raw_checks(std::mt19937_64 &random, std::uint64_t step) {
		using Word = decltype(Element::mod());
		auto const height = atl::uint32(step % (1 + (std::min)(6u, unsigned(std::countr_zero(Element::mod() - 1)))));
		auto const count = std::size_t(1) << height;
		auto const left = nf::polynomial<Element>(random, count, step);
		auto const right = nf::polynomial<Element>(random, count, step + 3);
		// Retain a large caller buffer, then operate on a shorter prefix. A guard
		// also catches writes beyond the range selected by h.
		std::vector<Word> first(257, Word(123)), second(257, Word(123));
		for (std::size_t index = 0; index < count; ++index) {
			first[index] = Word(left[index].value() + (step % 2 != 0 ? Element::mod() : 0));
			second[index] = right[index].value();
		}
		Engine::template forward<Element>(first.data(), height);
		for (std::size_t index = 0; index < count; ++index) REQUIRE(first[index] < 2 * Element::mod());
		Engine::template inverse<Element>(first.data(), height);
		for (std::size_t index = 0; index < count; ++index) {
			REQUIRE(first[index] < 2 * Element::mod());
			REQUIRE(first[index] % Element::mod() == nf::multiply(left[index].value(), count, Element::mod()));
		}
		REQUIRE(first[count] == 123u);

		// Independently multiply spectra and apply the inverse's missing 1/n.
		for (std::size_t index = 0; index < count; ++index) first[index] = left[index].value();
		Engine::template forward<Element>(first.data(), height);
		Engine::template forward<Element>(second.data(), height);
		for (std::size_t index = 0; index < count; ++index)
			first[index] = Word(nf::multiply(first[index], second[index], Element::mod()));
		Engine::template inverse<Element>(first.data(), height);
		auto const inverse_size = nf::power(count, Element::mod() - 2, Element::mod());
		auto const expected = cyclic_product(left, right);
		for (std::size_t index = 0; index < count; ++index)
			REQUIRE(nf::multiply(first[index], inverse_size, Element::mod()) == expected[index]);

		if constexpr (requires { Engine::template forward<Element>(first.data(), height, 0); }) {
			auto const stop = atl::uint32(random() % (height + 1));
			for (std::size_t index = 0; index < count; ++index) first[index] = left[index].value();
			Engine::template forward<Element>(first.data(), height, stop);
			Engine::template inverse<Element>(first.data(), height, stop);
			for (std::size_t index = 0; index < count; ++index)
				REQUIRE(first[index] % Element::mod() == nf::multiply(left[index].value(), std::uint64_t(1) << (height - stop), Element::mod()));
		}
		if constexpr (std::same_as<Engine, atl::conv8_ntt>) {
			if (height < 3) return; // the fused products require at least eight entries
		}
		for (std::size_t index = 0; index < count; ++index) {
			first[index] = left[index].value();
			second[index] = right[index].value();
		}
		Engine::template convolve<Element>(first.data(), second.data(), height);
		for (std::size_t index = 0; index < count; ++index) REQUIRE(first[index] == expected[index]);
		REQUIRE(first[count] == 123u);
		REQUIRE(second[count] == 123u);
		for (std::size_t index = 0; index < count; ++index) first[index] = left[index].value();
		Engine::template square<Element>(first.data(), height);
		auto const expected_square = cyclic_product(left, left);
		for (std::size_t index = 0; index < count; ++index) REQUIRE(first[index] == expected_square[index]);
		// Reuse a formerly long buffer for a one-entry transform.
		first[0] = Word(Element::mod() - 1);
		Engine::template forward<Element>(first.data(), 0);
		Engine::template inverse<Element>(first.data(), 0);
		REQUIRE(first[0] % Element::mod() == Element::mod() - 1);
	}
}

TEMPLATE_TEST_CASE("ntt engine fuzz: raw lazy round trips, spectra, cyclic products and squares", "[nt][fuzz][ntt]",
				   atl::scalar_ntt, atl::simd_ntt, atl::conv8_ntt) {
	ff::sequence([](auto &random, auto step) {
		raw_checks<TestType, engine_field>(random, step);
		raw_checks<TestType, atl::mod_int32<1004535809>>(random, step);
	});
}

TEMPLATE_TEST_CASE("ntt engine fuzz: scalar 64-bit words and small prime order limits", "[nt][fuzz][ntt]",
				   (atl::mod_int<atl::uint64, 998244353>), atl::mod_int32<3>, atl::mod_int32<17>, atl::mod_int32<257>) {
	ff::sequence([](auto &random, auto step) { raw_checks<atl::scalar_ntt, TestType>(random, step); });
}

TEMPLATE_TEST_CASE("ntt engine fuzz: long buffers and noncontiguous typed ranges", "[nt][fuzz][ntt]",
				   atl::scalar_ntt, atl::simd_ntt, atl::conv8_ntt) {
	std::vector<atl::uint32> first(4096), second(4096);
	for (atl::uint32 height = 12; height >= 3; --height) {
		auto const count = std::size_t(1) << height;
		std::ranges::fill(first, 0u);
		std::ranges::fill(second, 0u);
		first[count - 1] = engine_field::mod() - 1;
		second[1] = engine_field::mod() - 1;
		// x^(n-1) * x = 1 modulo x^n-1, with coefficient (-1)^2.
		TestType::template convolve<engine_field>(first.data(), second.data(), height);
		REQUIRE(first[0] == 1u);
		for (std::size_t index = 1; index < count; ++index) REQUIRE(first[index] == 0u);
		for (std::size_t index = count; index < first.size(); ++index) REQUIRE(first[index] == 0u);

		std::vector<engine_field> storage(2 * count, engine_field(91));
		auto selected = std::views::iota(std::size_t(0), count) | std::views::transform([&](std::size_t index) -> engine_field & { return storage[2 * index]; });
		for (std::size_t index = 0; index < count; ++index) selected[index] = engine_field(index * index);
		atl::ntt<TestType>(selected);
		atl::inverse_ntt<TestType>(selected);
		for (std::size_t index = 0; index < count; ++index) {
			REQUIRE(selected[index] == engine_field(index * index));
			REQUIRE(storage[2 * index + 1] == engine_field(91));
		}
	}
}

TEMPLATE_TEST_CASE("ntt engine fuzz: eight-point blocks against polynomial reduction", "[nt][fuzz][ntt]",
				   atl::mod_int32<998244353>, atl::mod_int32<1004535809>) {
	auto const inverse_radix = nf::power((std::uint64_t(1) << 32) % TestType::mod(), TestType::mod() - 2, TestType::mod());
	ff::sequence([&](auto &random, auto step) {
		std::array<atl::uint32, 8> left{}, right{};
		for (auto &value : left) value = atl::uint32(random() % (2 * TestType::mod()));
		for (auto &value : right) value = atl::uint32(random() % (2 * TestType::mod()));
		bool const alias = step % 2 == 0;
		if (alias) right = left;
		auto const root_montgomery = atl::uint32(step % 5 == 0 ? 0 : random() % TestType::mod());
		auto const root = nf::multiply(root_montgomery, inverse_radix, TestType::mod());
		std::array<std::uint64_t, 8> expected{};
		for (std::size_t first = 0; first < 8; ++first)
			for (std::size_t second = 0; second < 8; ++second) {
				auto term = nf::multiply(left[first], right[second], TestType::mod());
				if (first + second >= 8) term = nf::multiply(term, root, TestType::mod());
				auto const index = (first + second) % 8;
				expected[index] = nf::add(expected[index], term, TestType::mod());
			}
		for (auto &value : expected) value = nf::multiply(value, inverse_radix, TestType::mod());
		auto vectorized = left, reference = left;
		atl::conv8_ntt::conv8_block_simd<TestType>(vectorized.data(), alias ? vectorized.data() : right.data(), root_montgomery);
		atl::conv8_ntt::conv8_block_reference<TestType>(reference.data(), alias ? reference.data() : right.data(), root_montgomery);
		for (std::size_t index = 0; index < 8; ++index) {
			REQUIRE(vectorized[index] < 2 * TestType::mod());
			REQUIRE(vectorized[index] % TestType::mod() == expected[index]);
			REQUIRE(reference[index] == expected[index]);
		}
	});
}

TEMPLATE_TEST_CASE("ntt engine fuzz: typed transforms, products and allocation retries", "[nt][fuzz][ntt]",
				   atl::scalar_ntt, atl::simd_ntt, atl::conv8_ntt) {
	ff::sequence([](auto &random, auto step) {
		auto const count = std::size_t(1) << (step % 7);
		auto const original = nf::polynomial<engine_field>(random, count, step);
		auto transformed = original;
		atl::ntt<TestType>(std::span(transformed));
		atl::inverse_ntt<TestType>(transformed);
		REQUIRE(transformed == original);
	});
	std::mt19937_64 random(0x656e67696e65);
	auto const original = nf::polynomial<engine_field>(random, 128, 3);
	auto const other = nf::polynomial<engine_field>(random, 65, 3);
	auto const expected = nf::schoolbook(original, other);
	nf::sweep_vector([&] { return atl::convolution_ntt<TestType>(original, other); }, expected);
	nf::sweep_vector([&] { return atl::convolution<TestType>(original, other); }, expected);
	auto const squared = nf::schoolbook(original, original);
	nf::sweep_vector([&] { return atl::convolution_ntt<TestType>(original, original); }, squared);
	std::vector<std::uint64_t> const integers(65, std::uint64_t(1) << 28);
	auto const integer_expected = nf::schoolbook_integer(integers, integers);
	nf::sweep_vector([&] { return atl::convolution_uint64<TestType>(integers, integers); }, integer_expected);
	std::vector<std::uint64_t> const small_integers(49, 123);
	auto const small_expected = nf::schoolbook_integer(small_integers, integers);
	nf::sweep_vector([&] { return atl::convolution_uint64<TestType>(small_integers, integers); }, small_expected);
	for (bool inverse : {false, true}) {
		auto spectrum = original;
		atl::ntt<TestType>(spectrum);
		auto const &input = inverse ? spectrum : original;
		auto const &output = inverse ? original : spectrum;
		ff::allocation_sweep([&] { return input; }, [&](auto &values) {
			if (inverse) atl::inverse_ntt<TestType>(values);
			else atl::ntt<TestType>(values); }, [&](auto &values, bool failed) {
			if (failed) {
				REQUIRE(values == input);
				if (inverse) atl::inverse_ntt<TestType>(values);
				else atl::ntt<TestType>(values);
			}
			REQUIRE(values == output); });
	}
}

TEMPLATE_TEST_CASE("ntt engine fuzz: vector engines fall back for 64-bit coefficients", "[nt][fuzz][ntt]",
				   atl::simd_ntt, atl::conv8_ntt) {
	using Element = atl::mod_int<atl::uint64, 998244353>;
	std::mt19937_64 random(19);
	auto const left = nf::polynomial<Element>(random, 65, 3), right = nf::polynomial<Element>(random, 99, 3);
	auto const expected = nf::schoolbook(left, right);
	auto const actual = atl::convolution_ntt<TestType>(left, right);
	REQUIRE(actual == expected);
	auto values = left;
	values.resize(128);
	auto const original = values;
	atl::ntt<TestType>(values);
	atl::inverse_ntt<TestType>(values);
	REQUIRE(values == original);
}

// Explicit opt-in: the CRT primes' full orders need up to 256 MiB for this one
// buffer. Ordinary fuzz runs exercise exact order limits with small primes.
TEMPLATE_TEST_CASE("ntt engine fuzz: full documented prime orders", "[.ntt-max][nt][fuzz]",
				   atl::mod_int32<998244353>, atl::mod_int32<167772161>, atl::mod_int32<469762049>) {
	auto const height = atl::uint32(std::countr_zero(TestType::mod() - 1));
	auto const count = std::size_t(1) << height;
	std::vector<atl::uint32> values(count);
	values.back() = TestType::mod() - 1;
	atl::scalar_ntt::forward<TestType>(values.data(), height);
	atl::scalar_ntt::inverse<TestType>(values.data(), height);
	bool correct = true;
	for (std::size_t index = 0; index + 1 < count; ++index)
		correct = correct && values[index] % TestType::mod() == 0;
	REQUIRE(correct);
	REQUIRE(values.back() % TestType::mod() == TestType::mod() - count);
}
