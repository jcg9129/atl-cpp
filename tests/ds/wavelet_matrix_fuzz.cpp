#include <atl/ds/wavelet_matrix.hpp>
#include <array>
#include <vector>
#include "../ds_fuzz_support.hpp"

namespace {
	namespace support = atl_test::ds_fuzz;
	namespace fuzz = atl_test::fuzz;

	template<typename T>
	void contents(atl::wavelet_matrix<T> const &s, std::vector<T> const &model) {
		REQUIRE(s.size() == model.size());
		REQUIRE(s.empty() == model.empty());
		for (std::size_t i = 0; i < model.size(); ++i) REQUIRE(s.at(i) == model[i]);
		REQUIRE(s.count_less(0, s.size(), T(0)) == 0);
		REQUIRE(s.count(0, s.size(), T(0), T(0)) == 0);
	}

	template<typename T>
	void query(atl::wavelet_matrix<T> const &s, std::vector<T> const &model, std::size_t l, std::size_t r, T a, T b) {
		CAPTURE(l, r);
		std::vector<T> sorted(model.begin() + static_cast<std::ptrdiff_t>(l), model.begin() + static_cast<std::ptrdiff_t>(r));
		std::sort(sorted.begin(), sorted.end());
		auto below = [&](T x) { return static_cast<std::size_t>(std::lower_bound(sorted.begin(), sorted.end(), x) - sorted.begin()); };
		if (b < a) std::swap(a, b);
		for (T x : {T(0), T(1), a, b, (std::numeric_limits<T>::max)()}) REQUIRE(s.count_less(l, r, x) == below(x));
		REQUIRE(s.count(l, r, a, b) == below(b) - below(a));
		REQUIRE(s.count(l, r, a, a) == 0);
		// Closed upper bounds, including max(), without overflowing a key.
		REQUIRE(r - l - s.count_less(l, r, a) == static_cast<std::size_t>(std::count_if(sorted.begin(), sorted.end(), [&](T x) { return x >= a; })));
		for (std::size_t k = 0; k < sorted.size(); ++k) REQUIRE(s.kth(l, r, k) == sorted[k]);
	}

	template<typename T>
	void randomized() {
		atl::wavelet_matrix<T> s;
		std::vector<T> model;
		constexpr std::array<std::size_t, 9> sizes{0, 1, 2, 63, 64, 65, 127, 128, 129};
		fuzz::sequence([&](auto &random, auto step) {
			auto const operation = random() % 12;
			if (step < sizes.size() || operation < 3) {
				model.resize(sizes[step < sizes.size() ? static_cast<std::size_t>(step) : support::index(random, sizes.size())]);
				for (auto &x : model) x = step % 5 == 0 ? T(0) : step % 5 == 1 ? T(7)
																			   : support::value<T>(random);
				if (step % 2 == 0)
					s = atl::wavelet_matrix<T>(model);
				else
					s = atl::wavelet_matrix<T>(support::wide_size_view<T>(model));
			} else if (operation == 3) {
				auto own = std::views::iota(std::size_t(0), s.size()) | std::views::transform([&](std::size_t i) { return s.at(i); });
				s = atl::wavelet_matrix<T>(own);
			} else {
				support::transfer(s, model, atl::wavelet_matrix<T>{}, contents<T>, operation - 4);
			}
			contents(s, model);
			T const a = support::value<T>(random), b = support::value<T>(random);
			auto l = support::index(random, model.size() + 1), r = support::index(random, model.size() + 1);
			if (r < l) std::swap(l, r);
			query(s, model, l, r, a, b);
			query(s, model, l, l, a, b);
			query(s, model, 0, model.size(), a, b);
		},
					   110);
	}
}

TEST_CASE("wavelet_matrix: differential byte queries and transfers", "[wavelet_matrix][fuzz]") { randomized<std::uint8_t>(); }

TEST_CASE("wavelet_matrix: differential 64-bit queries and transfers", "[wavelet_matrix][fuzz]") { randomized<std::uint64_t>(); }

TEST_CASE("wavelet_matrix: differential 128-bit queries and transfers", "[wavelet_matrix][fuzz]") { randomized<atl::uint128>(); }

TEST_CASE("wavelet_matrix: copy allocation failure keeps levels consistent", "[wavelet_matrix][allocations][regression]") {
	using matrix = atl::wavelet_matrix<std::uint8_t>;
	std::vector<std::uint8_t> const old{1, 0, 1};
	std::vector<std::uint8_t> values(129, 255);
	values[0] = 128;
	values[64] = 0;
	matrix const source(values);
	for (int operation = 0; operation < 3; ++operation) {
		fuzz::allocation_sweep(
			[&] { return matrix(old); },
			[&](matrix &s) {
				if (operation == 0) s = matrix(values);
				if (operation == 1) s = matrix(source);
				if (operation == 2) s = source;
			},
			[&](matrix &s, bool failed) {
				auto const &expected = failed ? old : values;
				contents(s, expected);
				query(s, expected, 0, s.size(), std::uint8_t(0), std::uint8_t(255));
				std::vector<std::uint8_t> actual;
				for (std::size_t i = 0; i < s.size(); ++i) actual.push_back(s.at(i));
				// Rebuild from observed state, then exercise assignment and queries again.
				s = matrix(actual);
				contents(s, actual);
				s = source;
				contents(s, values);
				contents(source, values);
			});
	}
	REQUIRE_FALSE(audit_allocations::fails_after(0, [&] { (void)source.at(64); (void)source.kth(0, 129, 128); (void)source.count_less(0, 129, 255); (void)source.count(0, 129, 0, 255); }));
}

TEST_CASE("bit_vector: failed copy assignment keeps bits and ranks together", "[wavelet_matrix][allocations][regression]") {
	atl::detail::bit_vector const source = [] {
		atl::detail::bit_vector b(128);
		b.set(0);
		b.set(100);
		b.finish();
		return b;
	}();
	fuzz::allocation_sweep([] { atl::detail::bit_vector b(64); b.finish(); return b; }, [&](atl::detail::bit_vector &b) { b = source; }, [&](atl::detail::bit_vector &b, bool failed) {
		REQUIRE(b.size() == (failed ? 64u : 128u));
		atl::uint32 ones = 0;
		for (std::size_t i = 0; i < b.size(); ++i) {
			REQUIRE(b.rank1(i) == ones);
			ones += b.at(i) ? 1 : 0;
		}
		REQUIRE(b.rank1(b.size()) == ones); });
}
