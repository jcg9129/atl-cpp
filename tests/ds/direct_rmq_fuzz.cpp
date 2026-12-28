#include <atl/ds/direct_rmq.hpp>
#include "../range_query_fuzz_support.hpp"

using namespace atl_test;
using namespace atl_test::range_fuzz;

namespace {
	template<typename T, typename Compare, typename ReferenceCompare>
	void check(atl::direct_rmq<T, Compare> const &values, std::vector<T> const &model, ReferenceCompare const &compare) {
		REQUIRE(values.size() == model.size());
		REQUIRE(values.empty() == model.empty());
		for (std::size_t l = 0; l < model.size(); ++l) {
			std::size_t best = l;
			bool matches = true;
			for (auto r = l + 1; r <= model.size(); ++r) {
				if (compare(model[r - 1], model[best])) best = r - 1;
				matches = values.position(l, r) == best && matches;
				// Check both the value and the documented reference into the borrowed array.
				auto const &result = values.fold(l, r);
				matches = result == model[best] && matches;
				matches = std::addressof(result) == std::addressof(model[best]) && matches;
			}
			INFO("left endpoint=" << l);
			REQUIRE(matches);
		}
	}

	template<typename T, typename Compare>
	void run(Compare compare, Compare other_compare) {
		using S = atl::direct_rmq<T, Compare>;
		S placeholder;
		empty_static(placeholder);
		fuzz::sequence([&](std::mt19937_64 &random, std::uint64_t step) {
			constexpr std::array<std::size_t, 17> boundaries{0, 1, 2, 63, 64, 65, 127, 128, 129, 191, 192, 193, 255, 256, 257, 511, 513};
			auto const n = static_cast<std::size_t>(step % 128 == 0 ? boundaries[static_cast<std::size_t>(random() % boundaries.size())] : position(random, 12));
			std::vector<T> model(n);
			for (auto &x : model) x = static_cast<T>(random() % 9); // many equal minima
			if (step % 5 == 0) std::ranges::sort(model);
			if (step % 7 == 0) std::ranges::sort(model, std::greater<>{});
			if (step % 11 == 0) std::ranges::fill(model, T(3));
			if (!model.empty() && step % 13 == 0) {
				model.front() = (std::numeric_limits<T>::lowest)();
				model.back() = (std::numeric_limits<T>::max)();
			}
			S values = step % 2 == 0 ? S(model, compare) : S(std::span(model), compare);
			auto inspect = [&](S const &s) { check(s, model, compare); };
			inspect(values);
			if (!model.empty()) {
				auto const i = position(random, model.size() - 1);
				T const &aliased = values.fold(i, i + 1);
				S singleton(std::span<T const>(std::addressof(aliased), 1), compare);
				REQUIRE(singleton.position(0, 1) == 0);
				REQUIRE(std::addressof(singleton.fold(0, 1)) == std::addressof(model[i]));
			}
			auto const [l, r] = interval(random, model.size());
			if (l < r) {
				auto best = l;
				for (auto i = l + 1; i < r; ++i)
					if (compare(model[i], model[best])) best = i;
				REQUIRE(values.position(l, r) == best);
			}
			std::vector<T> const other_model{T(4), T(3), T(7)};
			auto make_other = [&] { return S(other_model, other_compare); };
			auto check_other = [&](S const &s) { check(s, other_model, other_compare); };
			transfers(values, inspect, empty_static<S>, make_other, check_other, random());
			auto other = make_other();
			using std::swap;
			swap(values, other);
			check(values, other_model, other_compare);
			inspect(other);
		});
	}
}

TEST_CASE("direct_rmq: replayable differential positions values and borrowed references", "[direct_rmq][fuzz]") {
	SECTION("int8 min") { run<std::int8_t>(std::less<>{}, std::less<>{}); }
	SECTION("int16 max") { run<std::int16_t>(std::greater<>{}, std::greater<>{}); }
	SECTION("int32 min") { run<std::int32_t>(std::less<>{}, std::less<>{}); }
	SECTION("int64 max") { run<std::int64_t>(std::greater<>{}, std::greater<>{}); }
	SECTION("unsigned min") { run<unsigned>(std::less<>{}, std::less<>{}); }
	SECTION("stateful ordering") { run<int>(ranked_less{{7}}, ranked_less{{3}}); }
}

TEST_CASE("direct_rmq: allocation failure sweeps", "[direct_rmq][allocations]") {
	using S = atl::direct_rmq<int, ranked_less>;
	std::vector<int> source(193);
	for (std::size_t i = 0; i < source.size(); ++i) source[i] = static_cast<int>(i % 11);
	std::vector<int> const target{4, 3};
	allocations([&] { return S(source, ranked_less{{7}}); }, [&] { return S(target, ranked_less{{3}}); },
				[&](auto const &s) { check(s, source, ranked_less{{7}}); },
				[&](auto const &s) { check(s, target, ranked_less{{3}}); });
}

TEST_CASE("direct_rmq: failed copy assignment keeps the view with its directories", "[direct_rmq][regression]") {
	std::vector<int> const input{1}, old;
	atl::direct_rmq<int> const source(input);
	atl::direct_rmq<int> target(old);
	REQUIRE(audit_allocations::fails_after(0, [&] { target = source; }));
	check(target, old, std::less<>{});
	target = source;
	check(target, input, std::less<>{});
}

TEST_CASE("direct_rmq: read-only comparison callback reentrancy", "[direct_rmq][callbacks]") {
	std::vector<int> const model(129, 3);
	std::function<void()> observe;
	atl::direct_rmq<int, observed_less> values(model, observed_less{&observe});
	bool inside = false;
	observe = observer(inside, [&] {
		REQUIRE(values.size() == model.size());
		REQUIRE(values.position(0, 129) == 0);
		REQUIRE(std::addressof(values.fold(64, 129)) == std::addressof(model[64]));
	});
	check(values, model, std::less<>{});
}
