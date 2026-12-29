#include <atl/ds/persistent_array.hpp>
#include <array>
#include <memory>
#include "../persistent_fuzz_support.hpp"

namespace {
	using namespace atl_test;
	using namespace atl_test::persistent_fuzz;

	template<typename T>
	inline constexpr bool accepts_element = requires { typename atl::persistent_array<T>; };
	static_assert(!accepts_element<std::unique_ptr<int>>);

	template<typename S, typename T, bool Linear = false>
	void run(std::size_t radix) {
		history<S, T, Linear>(radix, [](S const &left, S &right, std::vector<T> &expected, std::mt19937_64 &random) {
			if (expected.empty()) return std::pair(S(left), S(std::move(right)));
			auto const i = pick(random, expected.size()), j = pick(random, expected.size());
			bool const aliases = random() % 2 == 0;
			auto payload = value<T>(random());
			expected[i] = aliases ? expected[j] : payload;
			auto copied = aliases ? left.set(i, left[j]) : left.set(i, payload);
			auto consumed = aliases ? std::move(right).set(i, right[j]) : std::move(right).set(i, std::move(payload));
			if (random() % 5 == 0) {
				copied.reserve(1 + pick(random, 7));
				consumed.reserve(1 + pick(random, 7));
			}
			return std::pair(std::move(copied), std::move(consumed));
		});
	}

	template<typename S, typename T>
	void allocations(std::size_t radix) {
		construction_allocations<S, T>(radix);

		struct state {
			S values, backup;
			std::vector<S> history;
			std::vector<std::vector<T>> references;
			std::optional<S> output;
		};

		std::array<std::ptrdiff_t, 4> failures_seen{};
		for (bool retry : {false, true}) {
			for (bool consumes : {false, true}) {
				for (unsigned preparation : {0u, 1u, 3u, 7u, 15u}) {
					for (unsigned operation = 0; operation < 4; ++operation) {
						INFO("set/reserve operation=" << operation << " preparation=" << preparation << " consuming=" << consumes);
						auto const target = operation == 1 ? radix : 0;
						auto expected = model<T>(radix * radix + 1);
						for (unsigned i = 0; i < preparation; ++i) expected[target] = value<T>(100 + i);
						auto edit = [&](auto &&active) {
							if (operation == 0) return std::forward<decltype(active)>(active).set(0, active[radix]);
							return std::forward<decltype(active)>(active).set(radix, value<T>(777));
						};
						auto const failures = fuzz::allocation_sweep([&] {
						S values(model<T>(expected.size()));
						std::vector<S> versions{values};
						std::vector<std::vector<T>> references{model<T>(expected.size())};
						for (unsigned i = 0; i < preparation; ++i) {
							values = std::move(values).set(target, value<T>(100 + i));
							versions.push_back(values);
							auto next = references.back();
							next[target] = value<T>(100 + i);
							references.push_back(std::move(next));
						}
						return std::make_unique<state>(state{values, values, std::move(versions), std::move(references), std::nullopt}); }, [&](auto &s) {
						if (operation >= 2) s->values.reserve(operation == 2 ? 4096 : 0);
						else {
							if (consumes) s->output.emplace(edit(std::move(s->values)));
							else s->output.emplace(edit(std::as_const(s->values)));
						} }, [&](auto &s, bool failed) {
						check(s->backup, expected);
						for (std::size_t i = 0; i < s->history.size(); ++i) check(s->history[i], s->references[i]);
						if (consumes && operation < 2) {
							if (!failed) empty_source(s->values);
							else check(s->values, s->values.empty() ? std::vector<T>{} : expected);
						} else check(s->values, expected);
						if (!failed && operation < 2) {
							auto edited = expected;
							edited[operation == 0 ? 0 : radix] = operation == 0 ? expected[radix] : value<T>(777);
							check(*s->output, edited);
						} else REQUIRE_FALSE(s->output.has_value());
						if constexpr (std::is_nothrow_copy_constructible_v<T> && std::is_nothrow_copy_assignable_v<T>) {
							if (failed) {
								auto active = consumes ? s->backup : s->values;
								if (retry && operation >= 2) active.reserve(operation == 2 ? 4096 : 0);
								auto next = retry && operation < 2 ? (consumes ? edit(std::move(active)) : edit(std::as_const(active))) : active.set(expected.size() - 1, value<T>(999));
								auto continued = expected;
								if (retry && operation < 2) continued[operation == 0 ? 0 : radix] = operation == 0 ? expected[radix] : value<T>(777);
								else continued.back() = value<T>(999);
								check(next, continued);
								next = std::move(next).set(1, value<T>(1000));
								continued[1] = value<T>(1000);
								check(next, continued);
								for (std::size_t i = 0; i < s->history.size(); ++i) check(s->history[i], s->references[i]);
							}
						}
						s->values = S(expected);
						s->values = std::move(s->values).set(0, value<T>(888));
						auto reused = expected;
						reused[0] = value<T>(888);
						check(s->values, reused);
						check(s->backup, expected); });
						failures_seen[operation] += failures;
					}
				}
			}
		}
		for (unsigned operation = 0; operation < 3; ++operation) {
			INFO("allocating operation=" << operation);
			REQUIRE(failures_seen[operation] > 0);
		}
	}
}

TEST_CASE("persistent_array: branching and linear histories differential fuzz", "[persistent_array][fuzz]") {
	SECTION("binary radix") { run<atl::persistent_array<int, 2>, int>(2); }
	SECTION("radix four") { run<atl::persistent_array<int, 4>, int>(4); }
	SECTION("default radix") { run<atl::persistent_array<int>, int>(16); }
	SECTION("allocating strings") { run<atl::persistent_array<std::string, 4>, std::string>(4); }
	SECTION("partial integers") { run<atl::semi_persistent_array<int, 4>, int, true>(4); }
	SECTION("partial strings") { run<atl::semi_persistent_array<std::string, 4>, std::string, true>(4); }
}

TEST_CASE("persistent_array: construction ranges and special members", "[persistent_array][fuzz]") {
	SECTION("integers") { construction<atl::persistent_array<int>, int>(16); }
	SECTION("strings") { construction<atl::persistent_array<std::string, 4>, std::string>(4); }
	SECTION("partial integers") { construction<atl::semi_persistent_array<int, 4>, int>(4); }
	SECTION("partial strings") { construction<atl::semi_persistent_array<std::string, 4>, std::string>(4); }
}

TEST_CASE("persistent_array: allocation failure sweeps", "[persistent_array][allocations]") {
	SECTION("integers") { allocations<atl::persistent_array<int, 4>, int>(4); }
	SECTION("strings") { allocations<atl::persistent_array<std::string, 4>, std::string>(4); }
	SECTION("partial integers") { allocations<atl::semi_persistent_array<int, 4>, int>(4); }
	SECTION("partial strings") { allocations<atl::semi_persistent_array<std::string, 4>, std::string>(4); }
}

TEST_CASE("persistent_arena: move-only nodes retain their ids through growth and allocation failure", "[persistent_array][persistent_arena][fuzz]") {
	// The containers require semiregular elements; their shared arena accepts move-only nodes.
	using arena_type = atl::detail::persistent_arena<std::unique_ptr<int>>;
	arena_type arena;
	std::vector<int> expected;
	atl_test::fuzz::sequence([&](std::mt19937_64 &random, std::uint64_t) {
		if (random() % 3 == 0)
			arena.reserve_extra(pick(random, 20));
		else {
			auto const payload = value<int>(random());
			auto const id = arena.make(std::make_unique<int>(payload));
			REQUIRE(static_cast<std::size_t>(id) == expected.size());
			expected.push_back(payload);
		}
		REQUIRE(arena.size() == expected.size());
		for (std::size_t i = 0; i < expected.size(); ++i) {
			auto const id = static_cast<atl::uint32>(i);
			REQUIRE(arena[id] != nullptr);
			REQUIRE(*arena[id] == expected[i]);
			REQUIRE(*std::as_const(arena)[id] == expected[i]);
		}
	},
							 240);

	for (bool reserves : {false, true}) {
		struct state {
			arena_type nodes;
			std::optional<atl::uint32> appended;
		};

		auto const failures = atl_test::fuzz::allocation_sweep([] {
			auto s = std::make_unique<state>();
			for (int i = 0; i < 4; ++i) s->nodes.make(std::make_unique<int>(i));
			return s; }, [&](auto &s) {
			if (reserves) s->nodes.reserve_extra(4096);
			else s->appended = s->nodes.make(std::make_unique<int>(99)); }, [&](auto &s, bool failed) {
			REQUIRE(s->nodes.size() == std::size_t(!failed && !reserves ? 5 : 4));
			for (atl::uint32 i = 0; i < 4; ++i) {
				REQUIRE(s->nodes[i] != nullptr);
				REQUIRE(*s->nodes[i] == static_cast<int>(i));
			}
			if (!failed && !reserves) {
				REQUIRE(s->appended.has_value());
				REQUIRE(*s->nodes[*s->appended] == 99);
			} else REQUIRE_FALSE(s->appended.has_value());
			auto const next = s->nodes.make(std::make_unique<int>(100));
			REQUIRE(*s->nodes[next] == 100); });
		REQUIRE(failures > 0);
	}
}

TEST_CASE("semi_persistent_array: failed set leaves its latest handle usable", "[persistent_array][allocations][regression]") {
	using S = atl::semi_persistent_array<int, 2>;

	struct state {
		S original, latest, saved;
		std::optional<S> output;
	};

	for (bool consumes : {false, true}) {
		for (bool retry : {false, true}) {
			auto failures = fuzz::allocation_sweep([] {
				S original(5, 0);
				auto latest = original.set(0, 1);
				latest = latest.set(2, 0); // Fill the target leaf's box so the next set copies it.
				return state{original, latest, latest, std::nullopt}; }, [&](auto &s) {
				if (consumes) s.output.emplace(std::move(s.latest).set(2, 7));
				else s.output.emplace(s.latest.set(2, 7)); }, [&](auto &s, bool failed) {
				check(s.original, std::vector<int>(5, 0));
				check(s.saved, std::vector<int>{1, 0, 0, 0, 0});
				if (failed) {
					auto active = consumes ? s.saved : s.latest;
					auto next = retry ? (consumes ? std::move(active).set(2, 7) : active.set(2, 7)) : active.set(4, 4);
					check(next, retry ? std::vector<int>{1, 0, 7, 0, 0} : std::vector<int>{1, 0, 0, 0, 4});
				} else check(*s.output, std::vector<int>{1, 0, 7, 0, 0});
				check(s.saved, std::vector<int>{1, 0, 0, 0, 0});
				check(s.original, std::vector<int>(5, 0)); });
			REQUIRE(failures > 0);
		}
	}
}

TEST_CASE("persistent_array: explicit default constructors", "[persistent_array][regression]") {
	explicit_default_elements<atl::persistent_array<explicit_default, 2>>();
	explicit_default_elements<atl::semi_persistent_array<explicit_default, 2>>();
}
