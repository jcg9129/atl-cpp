#include <atl/nt/bitwise_convolution.hpp>
#include <atl/nt/mod_int.hpp>
#include <algorithm>
#include <bit>
#include <limits>
#include <ranges>
#include <span>
#include <type_traits>
#include "../nt_fuzz_support.hpp"

namespace {
	namespace nf = atl_test::nt_fuzz;
	namespace ff = atl_test::fuzz;

	template<typename Element>
	Element ref_sum(Element first, Element second, bool negative = false) {
		if constexpr (atl::modular_integer<Element>)
			return Element(negative ? nf::subtract(first.value(), second.value(), Element::mod()) : nf::add(first.value(), second.value(), Element::mod()));
		else if constexpr (std::is_unsigned_v<Element>)
			return Element(negative ? std::uint64_t(first) - std::uint64_t(second) : std::uint64_t(first) + std::uint64_t(second));
		else
			return negative ? first - second : first + second;
	}

	template<typename Element>
	Element ref_product(Element first, Element second) {
		if constexpr (atl::modular_integer<Element>)
			return Element(nf::multiply(first.value(), second.value(), Element::mod()));
		else if constexpr (std::is_unsigned_v<Element>)
			return Element(std::uint64_t(first) * std::uint64_t(second));
		else
			return first * second;
	}

	template<typename Element>
	std::vector<Element> direct_product(std::vector<Element> const &left, std::vector<Element> const &right, unsigned operation) {
		if (left.empty() && right.empty()) return {};
		std::vector<Element> result(std::bit_ceil((std::max)(left.size(), right.size())));
		for (std::size_t first = 0; first < left.size(); ++first)
			for (std::size_t second = 0; second < right.size(); ++second) {
				if (operation == 3 && (first & second) != 0) continue;
				auto const mask = operation == 0 ? first | second : operation == 1 ? first & second
															  : operation == 2	   ? first ^ second
																				   : first | second;
				result[mask] = ref_sum(result[mask], ref_product(left[first], right[second]));
			}
		return result;
	}

	template<typename Element>
	constexpr bool can_invert_walsh() {
		if constexpr (atl::modular_integer<Element>)
			return Element::mod() % 2 != 0;
		else
			return atl::halvable_ring<Element>;
	}

	template<typename Element>
	void compare_products(std::vector<Element> const &left, std::vector<Element> const &right) {
		for (unsigned operation = 0; operation < 4; ++operation) {
			CAPTURE(operation, left.size(), right.size());
			if (operation == 2 && !can_invert_walsh<Element>()) continue;
			auto const expected = direct_product(left, right, operation);
			auto const actual = [&] {
				auto const view = std::span<Element const>(right);
				if (operation == 0) return atl::or_convolution(left | std::views::all, view);
				if (operation == 1) return atl::and_convolution(left, view);
				if constexpr (can_invert_walsh<Element>())
					if (operation == 2) return atl::xor_convolution(left, view);
				return atl::subset_convolution(left, view);
			}();
			REQUIRE(actual == expected);
		}
	}

	template<typename Element>
	void compare_transforms(std::vector<Element> const &original) {
		// Enumerate every source mask for every target: independent O(4^k) definitions.
		for (unsigned operation = 0; operation < 5; ++operation) {
			std::vector<Element> expected(original.size());
			for (std::size_t target = 0; target < original.size(); ++target)
				for (std::size_t source = 0; source < original.size(); ++source) {
					bool const superset = operation == 2 || operation == 3;
					if (operation != 4 && (superset ? (source & target) != target : (source & target) != source)) continue;
					bool const negative = operation == 4 ? std::popcount(source & target) % 2 != 0
														 : operation % 2 != 0 && std::popcount(source ^ target) % 2 != 0;
					expected[target] = ref_sum(expected[target], original[source], negative);
				}
			auto actual = original;
			auto view = actual | std::views::all;
			if (operation == 0) atl::subset_zeta(view);
			if (operation == 1) atl::subset_mobius(view);
			if (operation == 2) atl::superset_zeta(view);
			if (operation == 3) atl::superset_mobius(view);
			if (operation == 4) atl::walsh_hadamard(view);
			REQUIRE(actual == expected);
			if (operation == 0) atl::subset_mobius(std::span(actual));
			if (operation == 1) atl::subset_zeta(std::span(actual));
			if (operation == 2) atl::superset_mobius(std::span(actual));
			if (operation == 3) atl::superset_zeta(std::span(actual));
			if constexpr (can_invert_walsh<Element>()) {
				if (operation == 4) atl::inverse_walsh_hadamard(std::span(actual));
			} else if (operation == 4)
				continue;
			REQUIRE(actual == original);
		}
	}
}

TEMPLATE_TEST_CASE("bitwise fuzz: products, zeta, Mobius and Walsh against mask sums", "[nt][fuzz][bitwise]",
				   atl::mod_int32<998244353>, atl::mod_int32<1>, atl::mod_int32<2>, atl::mod_int32<1000>,
				   std::uint32_t, std::uint64_t, std::int32_t, std::int64_t, double) {
	ff::sequence([](auto &random, auto step) {
		auto const count = std::size_t(1) << (step % 6);
		std::vector<TestType> left(count), right(count);
		for (auto &value : left) {
			if constexpr (atl::modular_integer<TestType>)
				value = TestType(step % 5 == 0 ? 0 : step % 5 == 1 ? TestType::mod() - 1
																   : random());
			else if constexpr (std::is_unsigned_v<TestType>)
				value = TestType(step % 5 == 0 ? 0 : step % 5 == 1 ? (std::numeric_limits<TestType>::max)()
																   : random());
			else
				value = TestType(step % 5 == 0 ? 0 : std::int64_t(random() % 9) - 4);
		}
		if (step % 5 == 2)
			for (std::size_t index = 0; index < count; ++index)
				if (index % 7 != 0) left[index] = TestType(0);
		for (auto &value : right) value = TestType(random() % 5);
		if (step % 5 == 1) right = left;
		compare_transforms(left);
		if (step % 3 == 0) left.resize(std::size_t(random() % (count + 1)));
		if (step % 3 == 1) right.clear();
		compare_products(left, right);
		left.resize(1);
		right.resize(1);
		compare_products(left, right);
	});
	compare_products<TestType>({}, {});
	compare_products<TestType>({}, {TestType(1)});
	compare_products<TestType>({TestType(1)}, {});
}

TEST_CASE("bitwise fuzz: blocked transform boundary and noncontiguous writable ranges", "[nt][fuzz][bitwise]") {
	using Element = atl::mod_int32<998244353>;
	for (auto count : {std::size_t(1024), std::size_t(2048), std::size_t(4096)}) {
		std::vector<Element> storage(2 * count, Element(91));
		// Even indices form a random-access view with independently writable positions.
		auto selected = std::views::iota(std::size_t(0), count) | std::views::transform([&](std::size_t index) -> Element & { return storage[2 * index]; });
		for (auto &value : selected) value = Element(1);
		atl::subset_zeta(selected);
		for (std::size_t index = 0; index < count; ++index) REQUIRE(selected[index] == Element(std::uint64_t(1) << std::popcount(index)));
		atl::subset_mobius(selected);
		for (auto value : selected) REQUIRE(value == Element(1));
		atl::superset_zeta(selected);
		for (std::size_t index = 0; index < count; ++index) REQUIRE(selected[index] == Element(count >> std::popcount(index)));
		atl::superset_mobius(selected);
		atl::walsh_hadamard(selected);
		REQUIRE(selected[0] == Element(count));
		for (std::size_t index = 1; index < count; ++index) REQUIRE(selected[index] == Element(0));
		atl::inverse_walsh_hadamard(selected);
		for (std::size_t index = 0; index < count; ++index) {
			REQUIRE(selected[index] == Element(1));
			REQUIRE(storage[2 * index + 1] == Element(91));
		}
	}
}

TEST_CASE("bitwise fuzz: allocation sweeps for every product", "[nt][fuzz][bitwise][allocation]") {
	using Element = atl::mod_int32<998244353>;
	std::mt19937_64 random(0x626974);
	for (auto count : {std::size_t(0), std::size_t(1), std::size_t(31), std::size_t(32)}) {
		auto const left = nf::polynomial<Element>(random, count, 3), right = nf::polynomial<Element>(random, count + 1, 3);
		nf::sweep_vector([&] { return atl::or_convolution(left, right); }, direct_product(left, right, 0));
		nf::sweep_vector([&] { return atl::and_convolution(left, right); }, direct_product(left, right, 1));
		nf::sweep_vector([&] { return atl::xor_convolution(left, right); }, direct_product(left, right, 2));
		nf::sweep_vector([&] { return atl::subset_convolution(left, right); }, direct_product(left, right, 3));
	}
}
