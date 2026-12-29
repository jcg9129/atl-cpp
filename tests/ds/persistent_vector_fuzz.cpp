#include <atl/ds/persistent_vector.hpp>
#include <array>
#include <memory>
#include "../persistent_fuzz_support.hpp"

namespace {
	using namespace atl_test;
	using namespace atl_test::persistent_fuzz;

	template<typename T>
	inline constexpr bool accepts_element = requires { typename atl::persistent_vector<T>; };
	static_assert(!accepts_element<std::unique_ptr<int>>);

	template<typename S, typename T, bool Linear = false>
	void run(std::size_t radix) {
		history<S, T, Linear>(radix, [radix](S const &left, S &right, std::vector<T> &expected, std::mt19937_64 &random) {
			auto operation = static_cast<unsigned>(random() % (Linear ? 7 : 15));
			if (expected.empty()) operation = 0;
			if constexpr (!Linear) {
				if (expected.size() > 350) operation = 11;
			}
			auto const i = pick(random, expected.size() + 1);
			auto const j = expected.empty() ? 0 : pick(random, expected.size());
			auto const from = pick(random, expected.size() + 1), to = from + pick(random, expected.size() - from + 1);
			auto const payload = value<T>(random());
			auto const other_model = model<T>(pick(random, radix + 2));
			S other(other_model);
			auto edit = [&](auto &&active) -> S {
				switch (operation) {
				case 0:
					return std::forward<decltype(active)>(active).push_back(payload);
				case 1:
					return std::forward<decltype(active)>(active).push_back(active.back());
				case 2:
					return std::forward<decltype(active)>(active).emplace_back(payload);
				case 3:
					return std::forward<decltype(active)>(active).emplace_back(active[j]);
				case 4:
					return std::forward<decltype(active)>(active).pop_back();
				case 5:
					return std::forward<decltype(active)>(active).set(j, payload);
				case 6:
					return std::forward<decltype(active)>(active).set(j, active[expected.size() / 2]);
				default:
					if constexpr (!Linear) {
						switch (operation) {
						case 7:
							return std::forward<decltype(active)>(active).insert(i, payload);
						case 8:
							return std::forward<decltype(active)>(active).insert(i, active[j]);
						case 9:
							return std::forward<decltype(active)>(active).emplace(i, payload);
						case 10:
							return std::forward<decltype(active)>(active).emplace(i, active[j]);
						case 11:
							return std::forward<decltype(active)>(active).slice(from, to);
						case 12:
							return std::forward<decltype(active)>(active).concat(active);
						case 13:
							return std::forward<decltype(active)>(active).concat(other);
						default: {
							auto sibling = active.slice(from, to);
							return std::forward<decltype(active)>(active).concat(sibling);
						}
						}
					} else
						return S(std::forward<decltype(active)>(active));
				}
			};
			// Run before changing the oracle: alias indices and slice boundaries refer to the parent.
			auto copied = edit(left);
			auto consumed = edit(std::move(right));
			auto old = expected;
			if (operation <= 3)
				expected.push_back(operation == 1 ? old.back() : operation == 3 ? old[j]
																				: payload);
			else if (operation == 4)
				expected.pop_back();
			else if (operation <= 6)
				expected[j] = operation == 5 ? payload : old[old.size() / 2];
			else if (operation <= 10)
				expected.insert(expected.begin() + static_cast<std::ptrdiff_t>(i), operation == 8 || operation == 10 ? old[j] : payload);
			else if (operation == 11)
				expected.assign(old.begin() + static_cast<std::ptrdiff_t>(from), old.begin() + static_cast<std::ptrdiff_t>(to));
			else if (operation == 12)
				expected.insert(expected.end(), old.begin(), old.end());
			else if (operation == 13)
				expected.insert(expected.end(), other_model.begin(), other_model.end());
			else
				expected.insert(expected.end(), old.begin() + static_cast<std::ptrdiff_t>(from), old.begin() + static_cast<std::ptrdiff_t>(to));
			if constexpr (has_reserve<S>) {
				if (random() % 5 == 0) copied.reserve(pick(random, 12));
			}
			check(other, other_model);
			return std::pair(std::move(copied), std::move(consumed));
		});
	}

	template<typename T>
	void allocations() {
		using S = atl::persistent_vector<T, 4>;
		construction_allocations<S, T>(4);

		struct state {
			S values, backup, other;
			std::optional<S> output;
		};

		std::array<std::ptrdiff_t, 18> failures_seen{};
		for (unsigned preparation = 0; preparation < 3; ++preparation) {
			for (bool consumes : {false, true}) {
				for (unsigned operation = 0; operation < 18; ++operation) {
					INFO("vector allocation operation=" << operation << " preparation=" << preparation << " consuming=" << consumes);
					auto expected = model<T>(preparation == 0 ? 20 : 21);
					if (preparation == 2) expected.erase(expected.begin());
					auto const failures = fuzz::allocation_sweep([&] {
						S values(model<T>(preparation == 0 ? 20 : 21));
						if (preparation == 2) values = values.slice(1, values.size());
						auto other = operation == 12 ? values.slice(1, 5) : S(model<T>(4));
						return std::make_unique<state>(state{values, values, std::move(other), std::nullopt}); }, [&](auto &s) {
						if (operation >= 16) s->values.reserve(operation == 16 ? 4096 : 0);
						else {
							auto edit = [&](auto &&active) -> S {
								switch (operation) {
								case 0: return std::forward<decltype(active)>(active).push_back(value<T>(777));
								case 1: return std::forward<decltype(active)>(active).push_back(active.back());
								case 2: return std::forward<decltype(active)>(active).emplace_back(active.front());
								case 3: return std::forward<decltype(active)>(active).pop_back();
								case 4: return std::forward<decltype(active)>(active).set(1, active.back());
								case 5: return std::forward<decltype(active)>(active).set(active.size() - 1, active.front());
								case 6: return std::forward<decltype(active)>(active).insert(1, active.back());
								case 7: return std::forward<decltype(active)>(active).emplace(0, active.back());
								case 8: return std::forward<decltype(active)>(active).insert(active.size() - 1, active.front());
								case 9: return std::forward<decltype(active)>(active).emplace(active.size(), active.front());
								case 10: return std::forward<decltype(active)>(active).slice(1, active.size() - 1);
								case 11: return std::forward<decltype(active)>(active).concat(active);
								case 12: return std::forward<decltype(active)>(active).concat(s->other);
								case 13: return std::forward<decltype(active)>(active).concat(s->other);
								case 14: return std::forward<decltype(active)>(active).slice(0, 0);
								default: return std::forward<decltype(active)>(active).slice(0, active.size());
								}
							};
							if (consumes) s->output.emplace(edit(std::move(s->values)));
							else s->output.emplace(edit(std::as_const(s->values)));
						} }, [&](auto &s, bool failed) {
						check(s->backup, expected);
						auto other_model = operation == 12 ? std::vector<T>(expected.begin() + 1, expected.begin() + 5) : model<T>(4);
						check(s->other, other_model);
						if (!consumes || operation >= 16) check(s->values, expected);
						else if (!failed) empty_source(s->values);
						else check(s->values, s->values.empty() ? std::vector<T>{} : expected);
						if (!failed && operation < 16) {
							auto edited = expected;
							switch (operation) {
							case 0: edited.push_back(value<T>(777)); break;
							case 1: edited.push_back(expected.back()); break;
							case 2: edited.push_back(expected.front()); break;
							case 3: edited.pop_back(); break;
							case 4: edited[1] = expected.back(); break;
							case 5: edited.back() = expected.front(); break;
							case 6: edited.insert(edited.begin() + 1, expected.back()); break;
							case 7: edited.insert(edited.begin(), expected.back()); break;
							case 8: edited.insert(edited.end() - 1, expected.front()); break;
							case 9: edited.push_back(expected.front()); break;
							case 10: edited = std::vector<T>(expected.begin() + 1, expected.end() - 1); break;
							case 11: edited.insert(edited.end(), expected.begin(), expected.end()); break;
							case 12:
							case 13: edited.insert(edited.end(), other_model.begin(), other_model.end()); break;
							case 14: edited.clear(); break;
							default: break;
							}
							check(*s->output, edited);
						} else REQUIRE_FALSE(s->output.has_value());
						s->values = S{};
						s->values = std::move(s->values).push_back(value<T>(888));
						check(s->values, std::vector<T>{value<T>(888)});
						check(s->backup, expected); });
					failures_seen[operation] += failures;
				}
			}
		}
		for (unsigned operation = 0; operation < 18; ++operation) {
			if (operation == 14 || operation == 15 || operation == 17) continue;
			INFO("allocating operation=" << operation);
			REQUIRE(failures_seen[operation] > 0);
		}
	}

	template<typename T>
	void partial_allocations() {
		using S = atl::semi_persistent_vector<T, 4>;
		construction_allocations<S, T>(4);

		struct state {
			S values, backup;
			std::vector<S> history;
			std::vector<std::vector<T>> references;
			std::optional<S> output;
		};

		std::array<std::ptrdiff_t, 8> failures_seen{};
		for (bool retry : {false, true}) {
			for (auto count : {std::size_t(0), std::size_t(1), std::size_t(4), std::size_t(5), std::size_t(17), std::size_t(20), std::size_t(21), std::size_t(65)}) {
				for (bool consumes : {false, true}) {
					for (unsigned operation = 0; operation < 8; ++operation) {
						if (count == 0 && operation >= 2) continue;
						INFO("partial vector operation=" << operation << " count=" << count << " consuming=" << consumes);
						auto const expected = model<T>(count);
						auto edit = [&](auto &&active) -> S {
							switch (operation) {
							case 0:
								return std::forward<decltype(active)>(active).push_back(value<T>(777));
							case 1:
								return std::forward<decltype(active)>(active).emplace_back(value<T>(777));
							case 2:
								return std::forward<decltype(active)>(active).push_back(active.back());
							case 3:
								return std::forward<decltype(active)>(active).emplace_back(active.front());
							case 4:
								return std::forward<decltype(active)>(active).pop_back();
							case 5:
								return std::forward<decltype(active)>(active).set(0, active.back());
							case 6:
								return std::forward<decltype(active)>(active).set(count - 1, active.front());
							default:
								return std::forward<decltype(active)>(active).set(count / 2, value<T>(777));
							}
						};
						auto const failures = fuzz::allocation_sweep([&] {
						S values(expected);
						std::vector<S> versions{values};
						std::vector<std::vector<T>> references{expected};
						// Fill modification boxes, then revisit the last slot after a pop.
						if (count != 0) {
							values = values.set(0, value<T>(777));
							versions.push_back(values);
							references.push_back(expected);
							references.back()[0] = value<T>(777);
							values = values.set(0, expected[0]);
							values = values.push_back(value<T>(888));
							versions.push_back(values);
							references.push_back(expected);
							references.back().push_back(value<T>(888));
							values = values.pop_back();
							// Exercise filled leaf/branch boxes and arena growth in the following operation.
							for (unsigned repeat = 0; repeat < 3; ++repeat) values = values.set(0, expected[0]);
						}
						return std::make_unique<state>(state{values, values, std::move(versions), std::move(references), std::nullopt}); }, [&](auto &s) {
						if (consumes) s->output.emplace(edit(std::move(s->values)));
						else s->output.emplace(edit(std::as_const(s->values))); }, [&](auto &s, bool failed) {
						check(s->backup, expected);
						for (std::size_t i = 0; i < s->history.size(); ++i) check(s->history[i], s->references[i]);
						if (!consumes) check(s->values, expected);
						else if (!failed) empty_source(s->values);
						else check(s->values, s->values.empty() ? std::vector<T>{} : expected);
						auto edited = expected;
						if (operation < 4) edited.push_back(operation < 2 ? value<T>(777) : operation == 2 ? expected.back() : expected.front());
						else if (operation == 4) edited.pop_back();
						else edited[operation == 5 ? 0 : operation == 6 ? count - 1 : count / 2] = operation == 5 ? expected.back() : operation == 6 ? expected.front() : value<T>(777);
						if (!failed) check(*s->output, edited);
						else {
							REQUIRE_FALSE(s->output.has_value());
							// The allocation guarantee covers non-throwing element operations.
							if constexpr (std::is_nothrow_copy_constructible_v<T> && std::is_nothrow_copy_assignable_v<T>) {
								auto active = consumes ? s->backup : s->values;
								auto next = [&] {
									if (retry) return consumes ? edit(std::move(active)) : edit(std::as_const(active));
									if (operation < 4 && count != 0) return active.set(count / 2, value<T>(999));
									return active.push_back(value<T>(999));
								}();
								if (!retry) {
									edited = expected;
									if (operation < 4 && count != 0) edited[count / 2] = value<T>(999);
									else edited.push_back(value<T>(999));
								}
								check(next, edited);
								next = std::move(next).push_back(value<T>(1000));
								edited.push_back(value<T>(1000));
								check(next, edited);
								for (std::size_t i = 0; i < s->history.size(); ++i) check(s->history[i], s->references[i]);
							}
						}
						s->values = S{};
						s->values = std::move(s->values).push_back(value<T>(999));
						check(s->values, std::vector<T>{value<T>(999)});
						check(s->backup, expected); });
						failures_seen[operation] += failures;
					}
				}
			}
		}
		for (unsigned operation = 0; operation < failures_seen.size(); ++operation) {
			INFO("allocating partial operation=" << operation);
			REQUIRE(failures_seen[operation] > 0);
		}
	}
}

TEST_CASE("persistent_vector: branching and linear histories differential fuzz", "[persistent_vector][fuzz]") {
	SECTION("binary radix") { run<atl::persistent_vector<int, 2>, int>(2); }
	SECTION("radix four") { run<atl::persistent_vector<int, 4>, int>(4); }
	SECTION("default radix") { run<atl::persistent_vector<int>, int>(16); }
	SECTION("allocating strings") { run<atl::persistent_vector<std::string, 4>, std::string>(4); }
	SECTION("partial integers") { run<atl::semi_persistent_vector<int, 4>, int, true>(4); }
	SECTION("partial strings") { run<atl::semi_persistent_vector<std::string, 4>, std::string, true>(4); }
}

TEST_CASE("persistent_vector: construction ranges and special members", "[persistent_vector][fuzz]") {
	SECTION("integers") { construction<atl::persistent_vector<int>, int>(16); }
	SECTION("strings") { construction<atl::persistent_vector<std::string, 4>, std::string>(4); }
	SECTION("partial integers") { construction<atl::semi_persistent_vector<int, 4>, int>(4); }
	SECTION("partial strings") { construction<atl::semi_persistent_vector<std::string, 4>, std::string>(4); }
}

TEST_CASE("persistent_vector: allocation failure sweeps", "[persistent_vector][allocations]") {
	SECTION("integers") { allocations<int>(); }
	SECTION("strings") { allocations<std::string>(); }
}

TEST_CASE("semi_persistent_vector: allocation failure sweeps", "[persistent_vector][allocations]") {
	SECTION("integers") { partial_allocations<int>(); }
	SECTION("strings") { partial_allocations<std::string>(); }
}

TEST_CASE("semi_persistent_vector: failed set never publishes an abandoned box", "[persistent_vector][allocations][regression]") {
	using S = atl::semi_persistent_vector<int, 2>;
	for (bool consumes : {false, true}) {
		for (bool retry : {false, true}) {
			S original(5, 0);
			auto latest = original.set(0, 1);
			auto saved = latest;
			bool const failed = audit_allocations::fails_after(0, [&] {
				if (consumes)
					(void)std::move(latest).set(2, 7);
				else
					(void)latest.set(2, 7);
			});
			REQUIRE(failed);
			check(original, std::vector<int>(5, 0));
			check(saved, std::vector<int>{1, 0, 0, 0, 0});
			if (retry) {
				auto next = consumes ? std::move(saved).set(2, 7) : latest.set(2, 7);
				check(next, std::vector<int>{1, 0, 7, 0, 0});
			} else {
				auto next = consumes ? std::move(saved).push_back(4) : latest.push_back(4);
				check(next, std::vector<int>{1, 0, 0, 0, 0, 4});
			}
			check(original, std::vector<int>(5, 0));
		}
	}
}

TEST_CASE("persistent_vector: shared nodes cover the full iterator distance domain", "[persistent_vector][regression][cheap]") {
	using S = atl::persistent_vector<int>;
	using difference_type = std::iter_difference_t<S::iterator>;
	static_assert(std::forward_iterator<S::iterator>);
	static_assert(std::ranges::sized_range<S>);
	static_assert((std::numeric_limits<difference_type>::max)() >= (std::numeric_limits<atl::uint32>::max)());
	S values(16, 42);
	for (int i = 0; i < 27; ++i) values = values.concat(values);
	REQUIRE(values.size() == (std::uint64_t(1) << 31));
	REQUIRE(values.front() == 42);
	REQUIRE(values.back() == 42);
	REQUIRE(std::ranges::distance(values) == (std::int64_t(1) << 31));
}

TEST_CASE("persistent_vector: explicit default constructors", "[persistent_vector][regression]") {
	explicit_default_elements<atl::persistent_vector<explicit_default, 2>>();
	explicit_default_elements<atl::semi_persistent_vector<explicit_default, 2>>();
	atl::persistent_vector<explicit_default, 2> original(5);
	auto next = original.emplace_back(4);
	next = std::move(next).pop_back().set(0, explicit_default(1));
	next = next.concat(original).slice(1, 8).insert(2, explicit_default(3));
	REQUIRE(next.size() == 8);
	REQUIRE(next[2].value == 3);
	atl::semi_persistent_vector<explicit_default, 2> linear(5);
	linear = linear.emplace_back(4);
	linear = std::move(linear).pop_back().set(0, explicit_default(1));
	REQUIRE(linear.front().value == 1);
	REQUIRE(linear.back().value == 0);
}
