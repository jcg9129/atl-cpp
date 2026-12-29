#include <atl/ds/persistent_list.hpp>
#include <array>
#include <memory>
#include "../persistent_fuzz_support.hpp"

namespace {
	using namespace atl_test;
	using namespace atl_test::persistent_fuzz;

	template<typename T>
	inline constexpr bool accepts_element = requires { typename atl::persistent_list<T>; };
	static_assert(!accepts_element<std::unique_ptr<int>>);

	template<typename T>
	void run() {
		using S = atl::persistent_list<T>;
		history<S, T>(8, [](S const &left, S &right, std::vector<T> &expected, std::mt19937_64 &random) {
			auto operation = static_cast<unsigned>(random() % 7);
			if (expected.empty()) operation = 0;
			auto const i = expected.empty() ? 0 : pick(random, expected.size());
			auto const j = expected.empty() ? 0 : pick(random, expected.size());
			auto payload = value<T>(random());
			auto edit = [&](auto &&active) -> S {
				switch (operation) {
				case 0:
					return std::forward<decltype(active)>(active).push_front(payload);
				case 1:
					return std::forward<decltype(active)>(active).push_front(active.front());
				case 2:
					return std::forward<decltype(active)>(active).emplace_front(payload);
				case 3:
					return std::forward<decltype(active)>(active).emplace_front(active[j]);
				case 4:
					return std::forward<decltype(active)>(active).pop_front();
				case 5:
					return std::forward<decltype(active)>(active).set(i, active[j]);
				default:
					return std::forward<decltype(active)>(active).set(i, payload);
				}
			};
			if (operation <= 3)
				expected.insert(expected.begin(), operation == 1 ? expected.front() : operation == 3 ? expected[j]
																									 : payload);
			else if (operation == 4)
				expected.erase(expected.begin());
			else
				expected[i] = operation == 5 ? expected[j] : payload;
			auto copied = edit(left);
			auto consumed = edit(std::move(right));
			if (random() % 5 == 0) copied.reserve(pick(random, 9));
			return std::pair(std::move(copied), std::move(consumed));
		});
	}

	template<typename T>
	void allocations() {
		using S = atl::persistent_list<T>;
		construction_allocations<S, T>(4);

		struct state {
			S values, backup;
			std::optional<S> output;
		};

		std::array<std::ptrdiff_t, 10> failures_seen{};
		for (auto count : {std::size_t(0), std::size_t(2), std::size_t(3), std::size_t(7), std::size_t(8), std::size_t(31)}) {
			for (bool consumes : {false, true}) {
				for (unsigned operation = 0; operation < 10; ++operation) {
					if (count == 0 && operation >= 2 && operation <= 7) continue;
					INFO("list allocation operation=" << operation << " count=" << count << " consuming=" << consumes);
					auto const expected = model<T>(count);
					auto const failures = fuzz::allocation_sweep([&] {
						S values(expected);
						return std::make_unique<state>(state{values, values, std::nullopt}); }, [&](auto &s) {
						if (operation >= 8) s->values.reserve(operation == 8 ? 4096 : 0);
						else {
							auto edit = [&](auto &&active) -> S {
								switch (operation) {
								case 0: return std::forward<decltype(active)>(active).push_front(value<T>(777));
								case 1: return std::forward<decltype(active)>(active).emplace_front(value<T>(777));
								case 2: return std::forward<decltype(active)>(active).push_front(active.front());
								case 3: return std::forward<decltype(active)>(active).emplace_front(active[count - 1]);
								case 4: return std::forward<decltype(active)>(active).pop_front();
								case 5: return std::forward<decltype(active)>(active).set(count / 2, active.front());
								case 6: return std::forward<decltype(active)>(active).set(count - 1, value<T>(777));
								default: return std::forward<decltype(active)>(active).set(0, active[count - 1]);
								}
							};
							if (consumes) s->output.emplace(edit(std::move(s->values)));
							else s->output.emplace(edit(std::as_const(s->values)));
						} }, [&](auto &s, bool failed) {
						check(s->backup, expected);
						if (!consumes || operation >= 8) check(s->values, expected);
						else if (!failed) empty_source(s->values);
						else {
							// By-value argument construction may fail before the receiver is consumed.
							check(s->values, s->values.empty() ? std::vector<T>{} : expected);
						}
						if (!failed && operation < 8) {
							auto edited = expected;
							if (operation < 4) edited.insert(edited.begin(), operation < 2 ? value<T>(777) : operation == 2 ? expected.front() : expected.back());
							else if (operation == 4) edited.erase(edited.begin());
							else edited[operation == 5 ? count / 2 : operation == 6 ? count - 1 : 0] = operation == 5 ? expected.front() : operation == 6 ? value<T>(777) : expected.back();
							check(*s->output, edited);
						} else REQUIRE_FALSE(s->output.has_value());
						s->values = S{};
						s->values = std::move(s->values).push_front(value<T>(888));
						check(s->values, std::vector<T>{value<T>(888)});
						check(s->backup, expected); });
					failures_seen[operation] += failures;
				}
			}
		}
		for (unsigned operation = 0; operation < 9; ++operation) {
			INFO("allocating operation=" << operation);
			REQUIRE(failures_seen[operation] > 0);
		}
	}
}

TEST_CASE("persistent_list: branching versions differential fuzz", "[persistent_list][fuzz]") {
	SECTION("integers") { run<int>(); }
	SECTION("allocating strings") { run<std::string>(); }
}

TEST_CASE("persistent_list: construction ranges and special members", "[persistent_list][fuzz]") {
	SECTION("integers") { construction<atl::persistent_list<int>, int>(8); }
	SECTION("strings") { construction<atl::persistent_list<std::string>, std::string>(4); }
}

TEST_CASE("persistent_list: allocation failure sweeps", "[persistent_list][allocations]") {
	SECTION("integers") { allocations<int>(); }
	SECTION("strings") { allocations<std::string>(); }
}

TEST_CASE("persistent_list: explicit default constructors", "[persistent_list][regression]") {
	explicit_default_elements<atl::persistent_list<explicit_default>>();
	atl::persistent_list<explicit_default> original(5);
	auto next = original.emplace_front(4);
	next = std::move(next).pop_front().set(0, explicit_default(1));
	REQUIRE(next.front().value == 1);
	REQUIRE(original.front().value == 0);
}
