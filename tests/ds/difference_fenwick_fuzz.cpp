#include <atl/ds/difference_fenwick.hpp>
#include <functional>
#include <type_traits>
#include "../range_query_fuzz_support.hpp"

using namespace atl_test;
using namespace atl_test::range_fuzz;

namespace {
	template<typename T, typename Op, typename Inverse>
	void run(Op op, Inverse inverse, Op other_op, Inverse other_inverse, bool bounded_sum = false) {
		using S = atl::difference_fenwick<T, Op, Inverse>;
		std::vector<T> model;
		S values(std::size_t(0), T(0), T(0), op, inverse);
		auto check = [&](auto const &s) { check_points(s, model); };
		auto empty = [&](auto &s) {
			fuzz::moved_from(s, [](auto const &) {});
			s.apply(0, 0, T(0));
			REQUIRE(s.empty());
		};
		fuzz::sequence([&](std::mt19937_64 &random, std::uint64_t step) {
			if (step % 19 == 0) {
				model.resize(position(random, 17));
				if (random() % 2 == 0) {
					T const fill = static_cast<T>(random() % 4);
					values = S(model.size(), fill, T(0), op, inverse);
					std::ranges::fill(model, fill);
				} else {
					for (auto &x : model) x = static_cast<T>(random() % 4);
					if constexpr (std::same_as<T, std::int8_t>) {
						// Fixed-extent input also exercises array construction for narrow storage.
						std::array<T, 8> input{};
						for (auto &x : input) x = static_cast<T>(random() % 4);
						model.assign(input.begin(), input.end());
						values = S(input, T(0), op, inverse);
					} else
						values = S(model, T(0), op, inverse);
				}
			}
			check(values);
			auto [l, r] = interval(random, model.size());
			bool const point = !model.empty() && random() % 3 == 0;
			if (point) {
				l = position(random, model.size() - 1);
				r = l + 1;
			}
			T local = bounded_sum ? static_cast<T>(static_cast<int>(random() % 7) - 3) : static_cast<T>(random() % 4);
			T const &arg = !model.empty() && random() % 2 == 0 ? fuzz::alias(model, random) : local;
			T const saved = arg;
			bool fits = true;
			if (bounded_sum)
				for (auto i = l; i < r; ++i)
					if (auto const next = static_cast<int>(model[i]) + static_cast<int>(saved); next < -20 || next > 20) fits = false;
			if (fits) {
				if (point)
					values.apply(l, arg);
				else
					values.apply(l, r, arg);
				for (auto i = l; i < r; ++i) model[i] = static_cast<T>(op(model[i], saved));
			}
			check(values);
			// at() returns a value, so there is no public reference into Fenwick storage.
			if (!model.empty() && random() % 7 == 0) {
				auto const src = position(random, model.size() - 1), dst = position(random, model.size() - 1);
				auto const tag = model[src];
				if (!bounded_sum || (static_cast<int>(model[dst]) + static_cast<int>(tag) >= -20 && static_cast<int>(model[dst]) + static_cast<int>(tag) <= 20)) {
					values.apply(dst, values.at(src));
					model[dst] = static_cast<T>(op(model[dst], tag));
				}
				check(values);
			}
			auto make_other = [&] { return S(std::size_t(3), T(2), T(0), other_op, other_inverse); };
			auto check_other = [](auto const &s) { check_points(s, std::vector<T>(3, T(2))); };
			transfers(values, check, empty, make_other, check_other, random());
			auto other = make_other();
			using std::swap;
			swap(values, other);
			values.apply(0, 3, T(3));
			check_points(values, std::vector<T>(3, static_cast<T>(other_op(T(2), T(3)))));
			swap(values, other);
			check(values);
		});
	}
}

TEST_CASE("difference_fenwick: replayable differential range and point updates", "[difference_fenwick][fuzz]") {
	SECTION("int8") { run<std::int8_t>(std::plus<>{}, std::negate<>{}, std::plus<>{}, std::negate<>{}, true); }
	SECTION("int16") { run<std::int16_t>(std::plus<>{}, std::negate<>{}, std::plus<>{}, std::negate<>{}, true); }
	SECTION("int32") { run<std::int32_t>(std::plus<>{}, std::negate<>{}, std::plus<>{}, std::negate<>{}, true); }
	SECTION("int64") { run<std::int64_t>(std::plus<>{}, std::negate<>{}, std::plus<>{}, std::negate<>{}, true); }
	SECTION("unsigned xor") { run<unsigned>(std::bit_xor<>{}, std::identity{}, std::bit_xor<>{}, std::identity{}); }
	SECTION("stateful modular group") { run<int>(modular_add{{17}}, modular_inverse{{17}}, modular_add{{5}}, modular_inverse{{5}}); }
}

TEST_CASE("difference_fenwick: allocation failure sweeps", "[difference_fenwick][allocations]") {
	using S = atl::difference_fenwick<int, modular_add, modular_inverse>;
	std::vector<int> const source{1, 2, 3, 4, 5}, target{9};
	auto make_source = [&] { return S(source, 0, modular_add{{17}}, modular_inverse{{17}}); };
	auto make_target = [&] { return S(target, 0, modular_add{{11}}, modular_inverse{{11}}); };
	allocations(make_source, make_target, [&](auto const &s) { check_points(s, source); }, [&](auto const &s) { check_points(s, target); });
	REQUIRE(fuzz::allocation_sweep([] { return std::optional<S>{}; },
								   [&](auto &state) { state.emplace(std::size_t(5), 3, 0, modular_add{{17}}, modular_inverse{{17}}); },
								   [](auto &state, bool failed) { if (failed) REQUIRE_FALSE(state); else check_points(*state, std::vector<int>(5, 3)); })
			> 0);
}

TEST_CASE("difference_fenwick: failed inverse copy keeps the previous group and values", "[difference_fenwick][regression]") {
	using S = atl::difference_fenwick<int, modular_add, modular_inverse>;
	std::vector<int> const input{1, 1}, old{2, 2};
	S const source(input, 0, modular_add{{17}}, modular_inverse{{17, 0}});
	REQUIRE(fuzz::allocation_sweep([&] { return S(old, 0, modular_add{{5}}, modular_inverse{{5}}); },
								   [&](auto &s) { s = source; }, [&](auto &s, bool failed) {
			check_points(source, input);
			check_points(s, failed ? old : input);
			s.apply(0, 1, 4); // Uses both the operation and the inverse at the right boundary.
			check_points(s, failed ? std::vector<int>{1, 2} : std::vector<int>{5, 1}); })
			> 0);
}

TEST_CASE("difference_fenwick: read-only algebra callback reentrancy", "[difference_fenwick][callbacks]") {
	std::vector<int> const model{1, 2, 3, 4};
	std::function<void()> observe;
	atl::difference_fenwick<int, observed_add> values(model, 0, observed_add{&observe});
	bool inside = false;
	observe = observer(inside, [&] { check_points(values, model); });
	check_points(values, model);
}

TEST_CASE("difference_fenwick: copy assignment follows the stored tree's move assignment", "[difference_fenwick][configuration]") {
	// A reference operation leaves the wrapped tree without move assignment; copy assignment must not
	// then commit through itself.
	STATIC_REQUIRE_FALSE(std::is_copy_assignable_v<atl::difference_fenwick<int, std::plus<int> &>>);
	STATIC_REQUIRE(std::is_copy_assignable_v<atl::difference_fenwick<int>>);
}
