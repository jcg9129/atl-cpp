#include <atl/ds/persistent_dsu.hpp>
#include <array>
#include "../dsu_fuzz_support.hpp"

using namespace atl_test;
using namespace atl_test::dsu_fuzz;

namespace {
	template<typename S>
	void versions() {
		std::vector<S> pool;
		std::vector<model<>> expected;
		pool.emplace_back(12);
		expected.emplace_back(12);
		pool.emplace_back(0);
		expected.emplace_back(0);
		fuzz::sequence([&](std::mt19937_64 &random, std::uint64_t step) {
			if (step % 17 == 0) {
				constexpr std::array<std::size_t, 6> sizes{0, 1, 2, 5, 9, 17};
				auto const n = sizes[static_cast<std::size_t>(step / 17 % sizes.size())];
				pool.emplace_back(n);
				expected.emplace_back(n);
			}
			auto const source = static_cast<std::size_t>(random() % pool.size());
			auto next = expected[source];
			if (next.elements() != 0) {
				auto const a = index(random, next.elements());
				auto const b = step % 5 == 0 ? a : index(random, next.elements());
				next.unite(a, b, 0);
				if (random() % 2 == 0) {
					auto consumed = pool[source];
					pool.push_back(std::move(consumed).unite(a, b));
					check_empty(consumed);
					consumed = pool[source]; // reuse the consumed version
					check(consumed, expected[source]);
				} else
					pool.push_back(pool[source].unite(a, b));
				expected.push_back(std::move(next));
				check(pool.back(), expected.back());
			}
			auto const dest = static_cast<std::size_t>(1 + random() % (pool.size() - 1));
			switch (random() % 4) {
			case 0: {
				auto copy = pool[source];
				pool[dest] = copy;
				expected[dest] = expected[source];
				break;
			}
			case 1: {
				auto moved = std::move(pool[dest]);
				check_empty(pool[dest]);
				pool[dest] = std::move(moved);
				check_empty(moved);
				break;
			}
			case 2: {
				auto const &alias = pool[dest];
				pool[dest] = alias;
				break;
			}
			case 3: {
				auto copy = pool[dest];
				auto &alias = copy;
				copy = std::move(alias);
				check_empty(copy);
				copy = pool[dest];
				check(copy, expected[dest]);
				break;
			}
			}
			// Every retained version, not just the parent and newest child, is checked.
			for (std::size_t i = 0; i < pool.size(); ++i) check(pool[i], expected[i]);
			while (pool.size() > 24) {
				auto const discard = static_cast<std::size_t>(1 + random() % (pool.size() - 1));
				pool.erase(pool.begin() + static_cast<std::ptrdiff_t>(discard));
				expected.erase(expected.begin() + static_cast<std::ptrdiff_t>(discard));
			}
		});
	}

	template<typename S>
	void allocation_checks() {
		for (auto const n : {std::size_t(0), std::size_t(1), std::size_t(33)}) {
			fuzz::allocation_sweep([] { return std::optional<S>{}; },
								   [&](auto &state) { state.emplace(n); },
								   [&](auto &state, bool failed) {
									   if (failed)
										   REQUIRE_FALSE(state);
									   else
										   check(*state, model<>(n));
								   });
		}
		for (bool const consume : {false, true}) {
			struct state {
				S source{33};
				S retained = source;
				std::optional<S> result;
			};

			auto after = model<>(33);
			after.unite(0, 32, 0);
			REQUIRE(fuzz::allocation_sweep([] { return state{}; },
										   [&](auto &s) {
											   if (consume)
												   s.result.emplace(std::move(s.source).unite(0, 32));
											   else
												   s.result.emplace(s.source.unite(0, 32));
										   },
										   [&](auto &s, bool failed) {
											   check(s.retained, model<>(33));
											   if (consume)
												   check_empty(s.source);
											   else
												   check(s.source, model<>(33));
											   if (failed)
												   REQUIRE_FALSE(s.result);
											   else
												   check(*s.result, after);
											   // Families can still branch after an unsuccessful pool append.
											   auto branch = s.retained.unite(32, 0);
											   check(branch, after);
											   check(s.retained, model<>(33));
										   })
					> 0);
		}
		S source(9), target(1);
		std::optional<S> copy;
		REQUIRE_FALSE(audit_allocations::fails_after(0, [&] { copy.emplace(source); target = source; }));
		check(*copy, model<>(9));
		check(target, model<>(9));
		check(source, model<>(9));
	}
}

TEST_CASE("persistent_dsu: replayable differential version pool and transfers", "[persistent_dsu][fuzz]") {
	SECTION("default backing") { versions<atl::persistent_dsu<>>(); }
	SECTION("binary backing") { versions<atl::persistent_dsu<atl::persistent_array<atl::int64, 2>>>(); }
}

TEST_CASE("persistent_dsu: allocation failures preserve retained versions", "[persistent_dsu][allocations]") {
	SECTION("default backing") { allocation_checks<atl::persistent_dsu<>>(); }
	SECTION("binary backing") { allocation_checks<atl::persistent_dsu<atl::persistent_array<atl::int64, 2>>>(); }
}
