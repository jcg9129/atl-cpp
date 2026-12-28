#include "../segment_fuzz_support.hpp"

using namespace atl_test::segment_fuzz;

TEST_CASE("segment_tree: replayable public API differential fuzz", "[segment_tree][fuzz]") {
	SECTION("strings") { run<family::dense, strings>(); }
	SECTION("assigned_minimum") { run<family::dense, assigned_minimum>(); }
	SECTION("affine_statistics") { run<family::dense, affine_statistics>(); }
	SECTION("add_statistics") { run<family::dense, add_statistics>(); }
}

TEST_CASE("segment_tree: allocation failure sweeps", "[segment_tree][allocations]") {
	SECTION("strings") { allocations<family::dense, strings>(); }
	SECTION("affine_statistics") { allocations<family::dense, affine_statistics>(); }
}

TEST_CASE("segment_tree: read-only algebra callback reentrancy", "[segment_tree][callbacks]") {
	callbacks<family::dense>();
}

TEST_CASE("segment_tree: configuration follows copies moves and swaps", "[segment_tree][configuration]") {
	configurations<family::dense>();
}

namespace {
	// A scalar word monoid: the first twelve hexadecimal digits and a saturated length.
	struct scalar_word_op {
		std::uint64_t operator()(std::uint64_t a, std::uint64_t b) const {
			auto const a_length = a >> 56, b_length = b >> 56;
			auto const take = (std::min)(std::uint64_t(12) - a_length, b_length);
			auto const mask = (std::uint64_t(1) << 48) - 1;
			auto const payload = ((a & mask) << (4 * take)) | ((b & mask) >> (4 * (b_length - take)));
			return ((a_length + take) << 56) | payload;
		}
	};
}

TEST_CASE("segment_tree: scalar noncommutative folds and accumulated searches", "[segment_tree][fuzz]") {
	std::vector<std::uint64_t> model;
	for (std::uint64_t i = 0; i < 17; ++i) model.push_back((std::uint64_t(1) << 56) | (i % 15 + 1));
	atl::segment_tree values(model, std::uint64_t(0), scalar_word_op{});
	auto brute = [&](std::size_t l, std::size_t r) {
		std::uint64_t total = 0;
		for (auto i = l; i < r; ++i) total = scalar_word_op{}(total, model[i]);
		return total;
	};
	atl_test::fuzz::sequence([&](std::mt19937_64 &random, std::uint64_t) {
		auto const index = position(random, model.size() - 1);
		model[index] = (std::uint64_t(1) << 56) | (random() % 15 + 1);
		values.set(index, model[index]);
		auto const [l, r] = interval(random, model.size());
		REQUIRE(values.fold(l, r) == brute(l, r));
		auto const limit = static_cast<std::size_t>(random() % 10);
		auto prefix = [&](std::uint64_t x) {
			auto const width = static_cast<std::size_t>(x >> 56);
			if (width > limit) return false;
			REQUIRE(x == brute(l, l + width));
			return true;
		};
		auto suffix = [&](std::uint64_t x) {
			auto const width = static_cast<std::size_t>(x >> 56);
			if (width > limit) return false;
			REQUIRE(x == brute(r - width, r));
			return true;
		};
		REQUIRE(values.max_right(l, prefix) == l + (std::min)(limit, model.size() - l));
		REQUIRE(values.min_left(r, suffix) == r - (std::min)(limit, r));
	});
}

TEST_CASE("segment_tree: identity slots accept updates", "[segment_tree][regression]") {
	identity_slots<family::dense>();
}

TEST_CASE("segment_tree: accumulator sensitive sum searches", "[segment_tree][regression]") {
	sum_searches<family::dense>();
}
