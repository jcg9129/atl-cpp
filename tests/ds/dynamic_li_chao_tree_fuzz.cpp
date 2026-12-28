#include <optional>
#include <utility>
#include <vector>
#include "../li_chao_fuzz_support.hpp"

using namespace atl_test::li_chao_fuzz;

TEST_CASE("dynamic_li_chao_tree: replayable differential fuzz", "[dynamic_li_chao_tree][fuzz]") { domains<true>(); }

TEST_CASE("dynamic_li_chao_tree: construction and copy allocation sweeps", "[dynamic_li_chao_tree][allocations]") {
	copies<true>(direction{false}, direction{true});
	copies<true>(allocating_direction{{1}}, allocating_direction{{-1}});
	copies<true, direction, allocating_line>(direction{false}, direction{true});
}

TEST_CASE("dynamic_li_chao_tree: integer limit domains", "[dynamic_li_chao_tree][fuzz]") {
	using C = std::int64_t;
	C const low = (std::numeric_limits<C>::lowest)(), high = (std::numeric_limits<C>::max)();
	for (bool maximum : {false, true}) {
		run<true>(domain<C>{low, low + 4, {low, low + 1, low + 2, low + 3}, false}, direction{maximum}, direction{!maximum}, true);
		run<true>(domain<C>{high - 4, high, {high - 4, high - 3, high - 2, high - 1}, false}, direction{maximum}, direction{!maximum}, true);
		run<true>(domain<C>{low, high, {low, low + 1, -1, 0, 1, high - 2, high - 1}, false}, direction{maximum}, direction{!maximum}, true);
		using U = std::uint64_t;
		U const top = (std::numeric_limits<U>::max)();
		run<true>(domain<U>{0, top, {0, 1, top / 2, top - 2, top - 1}, false}, direction{maximum}, direction{!maximum}, true);
	}
}

TEST_CASE("dynamic_li_chao_tree: failed copy preserves domain and comparator", "[dynamic_li_chao_tree][regression]") {
	copy_failure_regression<true>();
}

TEST_CASE("dynamic_li_chao_tree: failed clipped leaf expansion preserves coverage", "[dynamic_li_chao_tree][regression]") {
	atl::dynamic_li_chao_tree<int> values(0, 2);
	values.insert(0, 0, 0, 1);
	REQUIRE(values.query(0) == 0);
	REQUIRE_FALSE(values.query(1));
	REQUIRE(audit_allocations::fails_after(0, [&] { values.insert(0, 1); }));
	REQUIRE(values.query(0) == 0);
	REQUIRE_FALSE(values.query(1));
	values.insert(0, 1);
	REQUIRE(values.query(0) == 0);
	REQUIRE(values.query(1) == 1);
}

TEST_CASE("dynamic_li_chao_tree: failed line descent retains displaced incumbent", "[dynamic_li_chao_tree][regression]") {
	// Lines that alternate between winning on the left and on the right displace incumbents down
	// the tree; whenever the pool is full, the failed insertion must keep every earlier answer.
	constexpr int n = 64;
	atl::dynamic_li_chao_tree<int> values(0, n);
	std::vector<std::pair<int, int>> lines;
	auto best = [&](int x) {
		std::optional<int> result;
		for (auto const &[a, b] : lines)
			if (!result || a * x + b < *result) result = a * x + b;
		return result;
	};
	int failures = 0;
	for (int i = 0; i < 40; ++i) {
		int const a = i % 2 == 0 ? i : -i, b = i % 2 == 0 ? -i * n / 2 : i * n / 2;
		if (audit_allocations::fails_after(0, [&] { values.insert(a, b); })) {
			++failures;
			for (int x = 0; x < n; ++x) REQUIRE(values.query(x) == best(x));
			values.insert(a, b);
		}
		lines.emplace_back(a, b);
		for (int x = 0; x < n; ++x) REQUIRE(values.query(x) == best(x));
	}
	REQUIRE(failures > 0);
}

TEST_CASE("dynamic_li_chao_tree: replayable node allocation sweeps", "[dynamic_li_chao_tree][allocations][fuzz]") {
	using S = atl::dynamic_li_chao_tree<int, direction>;
	using P = piece<int>;
	domain<int> d{0, 17, {}, false};
	for (int x = d.lo; x < d.hi; ++x) d.points.push_back(x);
	for (bool maximum : {false, true}) {
		direction comp{maximum};
		S values(d.lo, d.hi, comp);
		std::vector<P> model;
		atl_test::fuzz::sequence([&](std::mt19937_64 &random, std::uint64_t step) {
			if (step % 19 == 0) {
				values = S(d.lo, d.hi, comp);
				model.clear();
			}
			auto const [l, r] = atl_test::range_fuzz::interval(random, 19);
			P added{{static_cast<int>(random() % 7) - 3, static_cast<int>(random() % 19) - 9},
					static_cast<int>(l) - 1,
					static_cast<int>(r) - 1,
					random() % 3 == 0};
			auto insert = [&](S &s) {
				if (added.whole)
					s.insert(added.function);
				else
					s.insert(added.function, added.l, added.r);
			};
			P const next{{static_cast<int>(random() % 5) - 2, static_cast<int>(random() % 11)}, 2, 15, false};
			atl_test::fuzz::allocation_sweep([&] { return values; }, insert, [&](S &s, bool failed) {
				auto completed = model; completed.push_back(added);
				auto retained = model;
				if (failed) {
					// The basic guarantee permits a subset of the segment to have
					// been inserted. Old coverage must survive at EVERY domain point.
					// Keep exactly the retained pieces in the reference for continued use.
					for (int x : d.points) {
						auto const old = query(model, x, comp), full = query(completed, x, comp), actual = s.query(x);
						if (added.whole) REQUIRE(actual == old);
						else REQUIRE((actual == old || actual == full));
						if (actual == full && (added.whole || (added.l <= x && x < added.r)))
							retained.push_back({added.function, x, x + 1, false});
					}
				} else retained = std::move(completed);
				check(s, d, retained, comp);
				s.insert(next.function, next.l, next.r); retained.push_back(next);
				check(s, d, retained, comp);
				check(values, d, model, comp); });
			insert(values);
			model.push_back(added);
			check(values, d, model, comp);
		});
		REQUIRE(atl_test::fuzz::allocation_sweep([&] { return values; },
												 [](S &s) { s.reserve(1000); }, [&](S &s, bool) { check(s, d, model, comp); })
				> 0);
	}
}

TEST_CASE("dynamic_li_chao_tree: read-only function and comparator reentrancy", "[dynamic_li_chao_tree][callbacks]") { callbacks<true>(); }

TEST_CASE("dynamic_li_chao_tree: configured moves and swap allocate no storage", "[dynamic_li_chao_tree][allocations]") { move_allocations<true>(); }
