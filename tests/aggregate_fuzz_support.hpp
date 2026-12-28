#pragma once

#include <atl/ds/aggregate_deque.hpp>
#include <atl/ds/aggregate_queue.hpp>
#include <deque>
#include "range_query_fuzz_support.hpp"

namespace atl_test::aggregate_fuzz {
	using range_fuzz::position;

	template<typename S, typename T, typename Op>
	void check(S const &values, std::deque<T> const &model, T const &identity, Op const &op) {
		T expected = identity;
		for (auto const &x : model) expected = static_cast<T>(op(expected, x));
		REQUIRE(values.size() == model.size());
		REQUIRE(values.empty() == model.empty());
		REQUIRE(values.max_size() >= values.size());
		REQUIRE(values.fold() == expected);
		if (!model.empty()) {
			REQUIRE(values.front() == model.front());
			REQUIRE(values.back() == model.back());
		}
	}

	// Endpoints and fold cannot observe every value independently. Drain a copy
	// as well, so two wrong interior values cannot hide behind an equal fold.
	template<typename S, typename T>
	void contents(S const &values, std::deque<T> model) {
		auto copy = values;
		while (!model.empty()) {
			REQUIRE(copy.front() == model.front());
			copy.pop_front();
			model.pop_front();
		}
		REQUIRE(copy.empty());
	}

	template<template<typename, typename> typename Container, typename T, typename Op, typename Generate>
	void run(T identity, Op op, Op other_op, Generate generate) {
		using S = Container<T, Op>;
		// A type-level test: MSVC does not discard a requires-expression on a captured object
		// inside a generic lambda.
		static constexpr bool double_ended = requires(S &s, T const &a) { s.push_front(a); };
		S values(identity, op);
		std::deque<T> model;
		check(values, model, identity, op);
		fuzz::sequence([&](std::mt19937_64 &random, std::uint64_t step) {
			auto action = random() % 14;
			if (model.size() >= 24) action = 4 + random() % 2;
			INFO("action=" << action << " size=" << model.size());
			bool const at_front = random() % 2 != 0;
			switch (action) {
			case 0:
			case 1:
			case 2:
			case 3: {
				T x = generate(random());
				// By-value pushes, forwarding emplaces, endpoints in the structure,
				// and independently selected reference-model arguments.
				if (!model.empty() && action == 1) x = at_front ? model.front() : model.back();
				T const *borrowed = nullptr;
				if (!model.empty() && action == 2) {
					borrowed = std::addressof(fuzz::alias(model, random));
					x = *borrowed;
				}
				auto push = [&](auto const &argument) {
					if constexpr (double_ended) {
						if (at_front) {
							if (action % 2 == 0)
								values.push_front(argument);
							else
								values.emplace_front(argument);
							return;
						}
					}
					if (action % 2 == 0)
						values.push_back(argument);
					else
						values.emplace_back(argument);
				};
				if (!model.empty() && action == 1)
					push(at_front ? values.front() : values.back());
				else if (borrowed != nullptr)
					push(*borrowed);
				else
					push(x);
				if constexpr (requires { values.push_front(x); }) {
					if (at_front)
						model.push_front(x);
					else
						model.push_back(x);
				} else
					model.push_back(x);
				break;
			}
			case 4:
			case 5:
				if (!model.empty()) {
					if constexpr (requires { values.pop_back(); }) {
						if (action == 5) {
							values.pop_back();
							model.pop_back();
							break;
						}
					}
					values.pop_front();
					model.pop_front();
				}
				break;
			case 6:
				values.reserve(position(random, 40));
				break;
			case 7:
				values.clear();
				model.clear();
				break;
			case 8:
			case 9:
			case 10:
			case 11:
			case 12: {
				std::deque<T> const other_model{generate(3), generate(19), generate(7)};
				auto verify = [&](auto const &s) { check(s, model, identity, op); contents(s, model); };
				auto make_other = [&] {
					S result(identity, other_op);
					for (auto const &x : other_model) result.push_back(x);
					return result;
				};
				auto empty = [&](auto &s) {
					fuzz::moved_from(s, [](auto const &) {});
					// Scalar policies keep configuration; allocating policies may
					// be moved out and require assignment before reuse (conventions).
					if constexpr (std::is_nothrow_copy_constructible_v<Op> && std::is_nothrow_copy_assignable_v<Op>
								  && std::is_nothrow_copy_constructible_v<T> && std::is_nothrow_copy_assignable_v<T>) {
						check(s, std::deque<T>{}, identity, op);
						s.push_back(generate(5));
						s.pop_front();
						check(s, std::deque<T>{}, identity, op);
					}
				};
				range_fuzz::transfers(values, verify, empty, make_other, [&](auto const &s) { check(s, other_model, identity, other_op); }, action - 8);
				break;
			}
			default:
				break;
			}
			check(values, model, identity, op);
			contents(values, model);
			// An actual swap followed by mutation checks that the algebra follows
			// the data, including when both sides currently fold to the same value.
			if (step % 29 == 0) {
				S other(identity, other_op);
				using std::swap;
				swap(values, other);
				check(values, std::deque<T>{}, identity, other_op);
				check(other, model, identity, op);
				T const x = generate(random()), y = generate(random());
				values.push_back(x);
				check(values, std::deque<T>{x}, identity, other_op);
				values.push_back(y);
				check(values, std::deque<T>{x, y}, identity, other_op);
				swap(values, other);
				check(values, model, identity, op);
			}
		});
	}

	// Mutation injection uses scalar values: throwing value copies or algebra
	// calls during a mutation are explicitly outside the aggregate contract.
	template<template<typename, typename> typename Container>
	void allocations() {
		using S = Container<int, std::plus<>>;
		for (unsigned shape = 0; shape < 3; ++shape) {
			std::deque<int> model;
			for (int i = 1; i <= 9; ++i) model.push_back(i);
			if (shape == 2) {
				model.pop_front();
				model.push_back(1);
			}
			// Capture the original construction input independently of model edits.
			auto initial = [&] {
				S values(0);
				if (shape == 1) {
					if constexpr (requires { values.push_front(1); }) {
						for (int i = 9; i >= 1; --i) values.push_front(i);
						return values;
					}
				}
				for (int i = 1; i <= 9; ++i) values.push_back(i);
				if (shape == 2) {
					values.pop_front();
					values.push_back(1);
				}
				return values;
			};
			for (unsigned action = 0; action < 7; ++action) {
				INFO("shape=" << shape << " action=" << action);
				fuzz::allocation_sweep(initial, [&](S &s) {
					switch (action) {
					case 0: s.push_back(s.front()); break;
					case 1: s.emplace_back(s.back()); break;
					case 2: s.pop_front(); break;
					case 3: s.reserve(80); break;
					case 4: if constexpr (requires { s.push_front(1); }) s.push_front(s.back()); break;
					case 5: if constexpr (requires { s.emplace_front(1); }) s.emplace_front(s.front()); break;
					case 6: if constexpr (requires { s.pop_back(); }) s.pop_back(); break;
					} }, [&](S &s, bool failed) {
					auto expected = model;
					if (!failed) {
						if (action == 0) expected.push_back(model.front());
						if (action == 1) expected.push_back(model.back());
						if (action == 2) expected.pop_front();
						if constexpr (requires { s.pop_back(); }) {
							if (action == 4) expected.push_front(model.back());
							if (action == 5) expected.push_front(model.front());
							if (action == 6) expected.pop_back();
						}
					}
					check(s, expected, 0, std::plus<>{}); contents(s, expected);
					s.push_back(11); expected.push_back(11);
					check(s, expected, 0, std::plus<>{}); contents(s, expected); });
			}
		}
	}

	template<template<typename, typename> typename Container, typename T, typename Op>
	void copy_allocations(T identity, Op op, std::deque<T> const &model) {
		using S = Container<T, Op>;
		auto make = [&] {
			S values(identity, op);
			for (auto const &x : model) values.push_back(x);
			return values;
		};
		auto verify = [&](auto const &s) { check(s, model, identity, op); contents(s, model); };
		REQUIRE(fuzz::allocation_sweep([] { return std::optional<S>{}; },
									   [&](auto &s) { s.emplace(identity, op); }, [&](auto &s, bool failed) {
				if (failed) REQUIRE_FALSE(s); else check(*s, std::deque<T>{}, identity, op); })
				>= 0);
		REQUIRE(fuzz::allocation_sweep([&] { return std::pair(make(), std::optional<S>{}); },
									   [](auto &s) { s.second.emplace(s.first); }, [&](auto &s, bool failed) {
				verify(s.first);
				if (failed) REQUIRE_FALSE(s.second); else verify(*s.second); })
				> 0);
		for (bool target_empty : {false, true}) {
			std::deque<T> const target_model = target_empty ? std::deque<T>{} : std::deque<T>{model.back()};
			REQUIRE(fuzz::allocation_sweep([&] {
				S target(identity, op);
				for (auto const &x : target_model) target.push_back(x);
				return std::pair(make(), std::move(target)); }, [](auto &s) { s.second = s.first; }, [&](auto &s, bool failed) {
				verify(s.first);
				auto expected = failed ? target_model : model;
				check(s.second, expected, identity, op); contents(s.second, expected);
				s.second.push_back(model.front()); expected.push_back(model.front());
				check(s.second, expected, identity, op); contents(s.second, expected); }) > 0);
		}
		REQUIRE(fuzz::allocation_sweep(make, [](S &s) { s.reserve(80); }, [&](S &s, bool) { verify(s); }) > 0);
		auto const fold_allocations = fuzz::allocation_sweep(make, [](S &s) { static_cast<void>(s.fold()); }, [&](S &s, bool) { verify(s); });
		if constexpr (std::same_as<T, std::string>) REQUIRE(fold_allocations > 0);
	}
}

namespace atl_test::aggregate_fuzz {
	template<template<typename, typename> typename Container>
	void growth_allocations() {
		using S = Container<int, std::plus<>>;
		for (unsigned action = 0; action < 4; ++action) {
			if constexpr (!requires(S &s) { s.push_front(1); }) {
				if (action >= 2) continue;
			}
			REQUIRE(fuzz::allocation_sweep([] {
				S s(0); s.push_back(1); s.push_back(2);
				return std::pair(std::move(s), 0); }, [&](auto &state) {
				// A batch reaches growth boundaries on each standard library.
				// Advance the oracle count only AFTER each successful push.
				for (int i = 0; i < 64; ++i) {
					if (action == 0) state.first.push_back(i + 3);
					if (action == 1) state.first.emplace_back(i + 3);
					if constexpr (requires { state.first.push_front(1); }) {
						if (action == 2) state.first.push_front(i + 3);
						if (action == 3) state.first.emplace_front(i + 3);
					}
					++state.second;
				} }, [&](auto &state, bool) {
				std::deque<int> expected{1, 2};
				for (int i = 0; i < state.second; ++i) {
					if (action >= 2) expected.push_front(i + 3); else expected.push_back(i + 3);
				}
				check(state.first, expected, 0, std::plus<>{}); contents(state.first, expected);
				state.first.push_back(77); expected.push_back(77);
				check(state.first, expected, 0, std::plus<>{}); contents(state.first, expected); }) > 0);
		}
		S reserved(0);
		reserved.reserve(32);
		REQUIRE_FALSE(audit_allocations::fails_after(0, [&] {
			for (int i = 0; i < 32; ++i) reserved.push_back(i);
			for (int i = 0; i < 7; ++i) reserved.pop_front();
			for (int i = 0; i < 7; ++i) {
				if constexpr (requires { reserved.push_front(i); })
					reserved.push_front(i);
				else
					reserved.push_back(i);
			}
			while (!reserved.empty()) {
				if constexpr (requires { reserved.pop_back(); }) {
					if (reserved.size() % 2 == 0) {
						reserved.pop_back();
						continue;
					}
				}
				reserved.pop_front();
			}
		}));
		check(reserved, std::deque<int>{}, 0, std::plus<>{});
	}
}
