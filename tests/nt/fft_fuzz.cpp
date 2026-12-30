#include <atl/nt/fft.hpp>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <ranges>
#include <span>
#include <vector>
#include "../fuzz_support.hpp"

namespace {
	namespace ff = atl_test::fuzz;

	// Exact integer reference; the largest tested coefficient is < 2^20.
	std::vector<std::int64_t> integer_product(std::vector<std::int64_t> const &left, std::vector<std::int64_t> const &right) {
		if (left.empty() || right.empty()) return {};
		std::vector<std::int64_t> result(left.size() + right.size() - 1);
		for (std::size_t first = 0; first < left.size(); ++first)
			for (std::size_t second = 0; second < right.size(); ++second)
				result[first + second] += left[first] * right[second];
		return result;
	}

	void product_matches(std::vector<std::int64_t> const &left, std::vector<std::int64_t> const &right, std::vector<atl::cplx> &scratch) {
		auto const expected = integer_product(left, right);
		// fft itself rejects empty ranges; an empty polynomial needs no transform.
		if (expected.empty()) return;
		auto const count = std::bit_ceil(expected.size());
		scratch.assign(count, atl::cplx{});
		std::vector<atl::cplx> other(count);
		for (std::size_t index = 0; index < left.size(); ++index) scratch[index].re = double(left[index]);
		for (std::size_t index = 0; index < right.size(); ++index) other[index].re = double(right[index]);
		atl::fft(std::span(scratch));
		atl::fft(other | std::views::all);
		for (std::size_t index = 0; index < count; ++index) scratch[index] = scratch[index] * other[index];
		atl::inverse_fft(std::span(scratch));
		// This deliberately small integer envelope is a numerical regression,
		// not a general exact-rounding contract for the raw FFT. No floating
		// bit patterns or undocumented absolute/relative tolerance are asserted.
		for (std::size_t index = 0; index < count; ++index) {
			REQUIRE(std::isfinite(scratch[index].re));
			REQUIRE(std::isfinite(scratch[index].im));
			REQUIRE(std::llround(scratch[index].re) == (index < expected.size() ? expected[index] : std::int64_t(0)));
			REQUIRE(std::llround(scratch[index].im) == 0);
		}
	}
}

TEST_CASE("fft fuzz: bounded signed integer products and buffer reuse", "[nt][fuzz][fft]") {
	std::vector<atl::cplx> scratch;
	ff::sequence([&](auto &random, auto step) {
		std::size_t const first = std::size_t(random() % 65), second = std::size_t(random() % 65);
		std::vector<std::int64_t> left(first), right(second);
		for (auto &value : left) value = step % 5 == 0 ? 0 : std::int64_t(random() % 17) - 8;
		for (auto &value : right) value = step % 5 == 0 ? 0 : std::int64_t(random() % 17) - 8;
		product_matches(left, right, scratch);
	});
	for (std::size_t power = 2; power <= 4096; power *= 2)
		for (auto count : {power - 1, power, power + 1}) {
			std::vector<std::int64_t> left(count, -8), right(17, 7);
			product_matches(left, right, scratch);
			product_matches({3}, {-2}, scratch);
		}
}

TEST_CASE("fft fuzz: complex round trips and exact dyadic floating products", "[nt][fuzz][fft]") {
	ff::sequence([](auto &random, auto step) {
		auto const count = std::size_t(1) << (step % 10);
		// Constants have only a DC component. All operations below, including
		// inverse scaling, are exact binary arithmetic; no error bound is needed.
		atl::cplx const value{double(std::int64_t(random() % 65) - 32) / 8, double(std::int64_t(random() % 65) - 32) / 8};
		std::vector<atl::cplx> values(count, value);
		atl::fft(values | std::views::all);
		REQUIRE(values[0].re == value.re * double(count));
		REQUIRE(values[0].im == value.im * double(count));
		for (std::size_t index = 1; index < count; ++index) {
			REQUIRE(values[index].re == 0);
			REQUIRE(values[index].im == 0);
		}
		atl::inverse_fft(std::span(values));
		for (auto actual : values) {
			REQUIRE(actual.re == value.re);
			REQUIRE(actual.im == value.im);
		}
		// Cyclic convolution of two constant signals is count * their product.
		atl::fft(values);
		for (auto &sample : values) sample = sample * sample;
		atl::inverse_fft(values);
		auto const expected = (value * value) * atl::cplx{double(count), 0};
		for (auto actual : values) {
			REQUIRE(actual.re == expected.re);
			REQUIRE(actual.im == expected.im);
		}
	});
}

TEST_CASE("fft fuzz: allocation failure leaves transforms reusable", "[nt][fuzz][fft][allocation]") {
	// The root cache is process-wide. These sweeps include its allocations
	// when cold; a warmed cache may legitimately perform no allocations.
	for (bool inverse : {false, true}) {
		// Exceed the previous tests' 8192-point cache, then grow it again for
		// the inverse entry. Explicitly reordered tests may still warm it first.
		ff::allocation_sweep([&] { return std::vector<atl::cplx>(inverse ? 32768u : 16384u, atl::cplx{2, 0}); }, [&](auto &values) {
			if (inverse) atl::inverse_fft(values);
			else atl::fft(values); }, [&](auto &values, bool failed) {
			if (failed) {
				// No strong exception guarantee is documented for raw FFT buffers.
				std::ranges::fill(values, atl::cplx{2, 0});
				if (inverse) atl::inverse_fft(values);
				else atl::fft(values);
			}
			for (std::size_t index = 0; index < values.size(); ++index) {
				double const expected = index == 0 ? (inverse ? 2.0 : 2.0 * double(values.size())) : 0.0;
				REQUIRE(values[index].re == expected);
				REQUIRE(values[index].im == 0);
			} });
	}
}
