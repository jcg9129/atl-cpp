// The reduced and umbrella entries share the same public stream classes.
#include <atl/nt/online_convolution.hpp>
#include <atl/nt/online_convolution_native.hpp>
#include <atl/nt/online_convolution_ntt.hpp>
#include <array>
#include <forward_list>
#include <optional>
#include <ranges>
#include <span>
#include <utility>
#include "../nt_fuzz_support.hpp"
#include "input_only.hpp"

namespace {
	namespace nf = atl_test::nt_fuzz;
	namespace ff = atl_test::fuzz;

	template<typename Element>
	void random_stream(std::mt19937_64 &random, std::uint64_t step) {
		auto count = step % 16 == 0 ? 257 + std::size_t(random() % 3) : std::size_t(random() % 70);
		// Portable 128/64 remainder is bitwise long division. Keep most wide
		// prefixes short, while still crossing a transformed-block boundary.
		if constexpr (sizeof(decltype(Element::mod())) > 4)
			count = step % 128 == 0 ? 129 : std::size_t(random() % 18);
		auto left = nf::polynomial<Element>(random, count, step);
		auto right = nf::polynomial<Element>(random, count, step + 3);
		auto kernel = nf::polynomial<Element>(random, std::size_t(random() % 140), step + 1);
		kernel.resize(kernel.size() + 3); // copied kernel normalization must ignore trailing zeros
		atl::online_convolution<Element> full;
		atl::online_fixed_convolution<Element> fixed{std::span<Element const>(kernel)};
		REQUIRE(full.size() == 0);
		REQUIRE(fixed.size() == 0);
		if (step % 2 == 0) {
			full.reserve(count);
			fixed.reserve(count);
		}
		auto const saved_kernel = kernel;
		std::ranges::fill(kernel, Element(0)); // constructor owns its copy
		for (std::size_t degree = 0; degree < count; ++degree) {
			CAPTURE(degree);
			if (degree == count / 2) {
				full.reserve(count + 1);
				fixed.reserve(count + 1);
			}
			// Fresh defining prefix sums at every step, without library arithmetic.
			auto const expected = nf::cauchy(left, right, degree);
			auto const expected_fixed = nf::cauchy(left, saved_kernel, degree);
			auto const actual = full.push(left[degree], right[degree]);
			auto const actual_fixed = fixed.push(left[degree]);
			REQUIRE(actual.value() == expected);
			REQUIRE(actual_fixed.value() == expected_fixed);
			REQUIRE(full.size() == degree + 1);
			REQUIRE(fixed.size() == degree + 1);
			if (degree == 32 && degree + 1 < count) {
				// Copies retain pending outputs and caches but can evolve independently.
				auto fork = full;
				auto fixed_fork = fixed;
				auto const changed_left = nf::add(left[degree + 1].value(), 1, Element::mod());
				auto alternate = left;
				alternate[degree + 1] = Element(changed_left);
				auto const forked = fork.push(alternate[degree + 1], right[degree + 1]);
				auto const fixed_forked = fixed_fork.push(alternate[degree + 1]);
				REQUIRE(forked.value() == nf::cauchy(alternate, right, degree + 1));
				REQUIRE(fixed_forked.value() == nf::cauchy(alternate, saved_kernel, degree + 1));
			}
		}
	}

	template<typename Element, typename Kernel>
	void kernel_range(Kernel const &kernel, std::vector<Element> const &expected_kernel) {
		atl::online_fixed_convolution<Element> stream(kernel);
		std::vector<Element> prefix;
		for (std::size_t degree = 0; degree < 140; ++degree) {
			prefix.push_back(Element(degree * degree + 1));
			auto const actual = stream.push(prefix.back());
			REQUIRE(actual.value() == nf::cauchy(prefix, expected_kernel, degree));
		}
	}

	template<typename Element, bool Fixed>
	void failure_sweeps() {
		std::mt19937_64 random(0x70757368);
		auto const left = nf::polynomial<Element>(random, 260, 3);
		auto const right = nf::polynomial<Element>(random, 193, 3);
		using Stream = std::conditional_t<Fixed, atl::online_fixed_convolution<Element>, atl::online_convolution<Element>>;
		auto const push = [&](Stream &stream, std::size_t degree) {
			if constexpr (Fixed)
				return stream.push(left[degree]);
			else
				return stream.push(left[degree], degree < right.size() ? right[degree] : Element(0));
		};
		for (auto count : {std::size_t(0), std::size_t(1), std::size_t(31), std::size_t(63), std::size_t(127), std::size_t(191), std::size_t(255)}) {
			CAPTURE(count, Fixed);
			auto make = [&] {
				auto stream = [&] {
					if constexpr (Fixed)
						return Stream(right);
					else
						return Stream();
				}();
				for (std::size_t degree = 0; degree < count; ++degree) (void)push(stream, degree);
				return stream;
			};
			Element pushed;
			ff::allocation_sweep(make, [&](auto &stream) { pushed = push(stream, count); }, [&](auto &stream, bool failed) {
				REQUIRE(stream.size() == count + (failed ? 0u : 1u));
				if (!failed) REQUIRE(pushed.value() == nf::cauchy(left, right, count));
				if (failed) {
					auto const retried = push(stream, count);
					REQUIRE(retried.value() == nf::cauchy(left, right, count));
				}
				for (auto degree = count + 1; degree < count + 4; ++degree) {
					auto const actual = push(stream, degree);
					REQUIRE(actual.value() == nf::cauchy(left, right, degree));
				} });
			ff::allocation_sweep(make, [](auto &stream) { stream.reserve(513); }, [&](auto &stream, bool) {
				REQUIRE(stream.size() == count);
				stream.reserve(513);
				for (auto degree = count; degree < count + 4; ++degree) {
					auto const actual = push(stream, degree);
					REQUIRE(actual.value() == nf::cauchy(left, right, degree));
				} });
		}
		if constexpr (Fixed) {
			// Build locally before publishing so a failed std::vector assignment
			// in the test itself cannot weaken the state expectation.
			ff::allocation_sweep([] { return std::optional<Stream>{}; }, [&](auto &state) {
				Stream next(right);
				state.emplace(std::move(next)); }, [&](auto &state, bool failed) {
				if (failed) REQUIRE(!state.has_value());
				else REQUIRE(state->size() == 0);
				Stream retried(right);
				for (std::size_t degree = 0; degree < left.size(); ++degree) {
					auto const actual = push(retried, degree);
					REQUIRE(actual.value() == nf::cauchy(left, right, degree));
				} });
		}
		// Copying and assignment also allocate. Check an existing target after
		// failure and retain enough future outputs to exercise its copied caches.
		auto make_prefix = [&](std::size_t count) {
			auto stream = [&] {
				if constexpr (Fixed)
					return Stream(right);
				else
					return Stream();
			}();
			for (std::size_t degree = 0; degree < count; ++degree) (void)push(stream, degree);
			return stream;
		};
		auto const source = make_prefix(129);
		ff::allocation_sweep([] { return std::optional<Stream>{}; }, [&](auto &state) {
			Stream next(source);
			state.emplace(std::move(next)); }, [&](auto &state, bool failed) {
			if (failed) REQUIRE(!state.has_value());
			else REQUIRE(state->size() == 129);
			Stream retried(source);
			for (std::size_t degree = 129; degree < 140; ++degree) {
				auto const actual = push(retried, degree);
				REQUIRE(actual.value() == nf::cauchy(left, right, degree));
			} });
		ff::allocation_sweep([&] { return make_prefix(1); }, [&](auto &stream) { stream = source; }, [&](auto &stream, bool failed) {
			REQUIRE(stream.size() == (failed ? 1u : 129u));
			if (failed) {
				auto const actual = push(stream, 1);
				REQUIRE(actual.value() == nf::cauchy(left, right, 1));
			}
			stream = source;
			for (std::size_t degree = 129; degree < 140; ++degree) {
				auto const actual = push(stream, degree);
				REQUIRE(actual.value() == nf::cauchy(left, right, degree));
			}
			// Replace a long stream with a shorter one, then transfer it and
			// reuse the documented empty moved-from stream.
			stream = make_prefix(1);
			auto transferred = std::move(stream);
			REQUIRE(stream.size() == 0);
			auto const resumed = push(transferred, 1);
			REQUIRE(resumed.value() == nf::cauchy(left, right, 1));
			if constexpr (Fixed) {
				auto const empty_kernel = stream.push(left[0]);
				REQUIRE(empty_kernel == Element(0));
			} else {
				auto const empty_stream = push(stream, 0);
				REQUIRE(empty_stream.value() == nf::cauchy(left, right, 0));
			} });
	}
}

TEMPLATE_TEST_CASE("online convolution fuzz: every prefix and copied kernels", "[nt][fuzz][online]",
				   atl::mod_int32<2>, atl::mod_int32<17>, atl::mod_int32<998244353>, atl::mod_int32<1000000007>,
				   (atl::mod_int<atl::uint64, 2305843009213693951ull>)) {
	ff::sequence([](auto &random, auto step) { random_stream<TestType>(random, step); });
}

TEMPLATE_TEST_CASE("online convolution fuzz: causal square and fixed-kernel feedback", "[nt][fuzz][online]",
				   atl::mod_int32<2>, atl::mod_int32<998244353>, atl::mod_int32<1000000007>) {
	ff::sequence([](auto &random, auto step) {
		auto const count = step % 64 == 0 ? std::size_t(259) : std::size_t(random() % 40);
		auto const kernel = nf::polynomial<TestType>(random, std::size_t(random() % 20), step);
		atl::online_convolution<TestType> full;
		atl::online_fixed_convolution<TestType> fixed(kernel);
		std::vector<TestType> values{TestType(1)};
		for (std::size_t degree = 0; degree < count; ++degree) {
			auto const square_expected = nf::cauchy(values, values, degree);
			auto const fixed_expected = nf::cauchy(values, kernel, degree);
			auto const square = full.push(values[degree], values[degree]);
			auto const fixed_value = fixed.push(values[degree]);
			REQUIRE(square.value() == square_expected);
			REQUIRE(fixed_value.value() == fixed_expected);
			// A shifted recurrence: f[k+1] depends only on f[0..k].
			// Feed the actual returned values into the next input.
			values.push_back(TestType(nf::add(square.value(), fixed_value.value(), TestType::mod())));
		}
	});
}

TEMPLATE_TEST_CASE("online convolution fuzz: every dyadic boundary through 2049 pushes", "[nt][fuzz][online]",
				   atl::mod_int32<2>, atl::mod_int32<998244353>, atl::mod_int32<1000000007>) {
	std::mt19937_64 random(0x646961676f6e616c);
	auto const left = nf::polynomial<TestType>(random, 2049, 2);
	auto const right = nf::polynomial<TestType>(random, 2049, 3);
	auto kernel = right;
	kernel.resize(1025);
	atl::online_convolution<TestType> full;
	atl::online_fixed_convolution<TestType> fixed(kernel);
	for (std::size_t degree = 0; degree < left.size(); ++degree) {
		CAPTURE(degree);
		if (degree == 513) {
			full.reserve(0); // requests below size change neither outputs nor size
			fixed.reserve(0);
		}
		auto const actual = full.push(left[degree], right[degree]);
		auto const actual_fixed = fixed.push(left[degree]);
		REQUIRE(actual.value() == nf::cauchy(left, right, degree));
		REQUIRE(actual_fixed.value() == nf::cauchy(left, kernel, degree));
		REQUIRE(full.size() == degree + 1);
		REQUIRE(fixed.size() == degree + 1);
	}
}

TEST_CASE("online convolution fuzz: all const kernel ranges including input-only", "[nt][fuzz][online]") {
	using Element = atl::mod_int32<998244353>;
	std::vector<Element> const kernel{1, 2, 0, 3, 0, 0};
	kernel_range<Element>(kernel, kernel);
	kernel_range<Element>(std::array<Element, 6>{1, 2, 0, 3, 0, 0}, kernel);
	kernel_range<Element>(std::span<Element const>(kernel), kernel);
	kernel_range<Element>(std::forward_list<Element>{1, 2, 0, 3, 0, 0}, kernel);
	kernel_range<Element>(atl_test::input_only<Element>(kernel), kernel);
	kernel_range<Element>(kernel | std::views::transform([](Element value) { return value; }), kernel);
	kernel_range<Element>(std::vector<Element>{}, {});
	kernel_range<Element>(std::vector<Element>(129), {});
}

TEMPLATE_TEST_CASE("online convolution fuzz: rollback and retry after every allocation", "[nt][fuzz][online][allocation]",
				   atl::mod_int32<2>, atl::mod_int32<998244353>, atl::mod_int32<1000000007>) {
	failure_sweeps<TestType, false>();
	failure_sweeps<TestType, true>();
}
