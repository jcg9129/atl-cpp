#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <vector>
#include "fuzz_support.hpp"

namespace atl_test::range_fuzz {
	inline std::size_t position(std::mt19937_64 &random, std::size_t last) {
		switch (random() % 6) {
		case 0:
			return 0;
		case 1:
			return last;
		case 2:
			return last / 2;
		case 3:
			return last == 0 ? 0 : last - 1;
		default:
			return static_cast<std::size_t>(random() % (static_cast<std::uint64_t>(last) + 1));
		}
	}

	inline auto interval(std::mt19937_64 &random, std::size_t size) {
		auto l = position(random, size), r = position(random, size);
		if (l > r) std::swap(l, r);
		return std::pair(l, r);
	}

	template<typename T>
	struct minimum {
		T operator()(T a, T b) const { return (std::min)(a, b); }
	};

	template<typename T>
	struct maximum {
		T operator()(T a, T b) const { return (std::max)(a, b); }
	};

	template<typename T>
	struct gcd {
		T operator()(T a, T b) const { return std::gcd(a, b); }
	};

	// Allocating configuration makes policy copies part of the allocation sweeps.
	struct modular_add {
		std::vector<int> modulus{17};

		int operator()(int a, int b) const { return (a + b) % modulus[0]; }
	};

	struct modular_inverse {
		std::vector<int> modulus{17};

		int operator()(int a) const { return (modulus[0] - a) % modulus[0]; }
	};

	struct ranked_minimum {
		int modulus = 7;

		int operator()(int a, int b) const {
			return std::pair(a % modulus, a) <= std::pair(b % modulus, b) ? a : b;
		}
	};

	struct ranked_less {
		std::vector<int> modulus{7};

		bool operator()(int a, int b) const {
			return std::pair(a % modulus[0], a) < std::pair(b % modulus[0], b);
		}
	};

	template<typename T, typename Op>
	T fold(std::vector<T> const &model, std::size_t l, std::size_t r, Op const &op) {
		T result = model[l];
		for (auto i = l + 1; i < r; ++i) result = static_cast<T>(op(result, model[i]));
		return result;
	}

	// Check every interval with an independent, incremental left-to-right fold.
	// One assertion per left endpoint keeps exhaustive checks inexpensive in Catch2.
	template<typename S, typename T, typename Op>
	void check_static(S const &values, std::vector<T> const &model, Op const &op) {
		REQUIRE(values.size() == model.size());
		REQUIRE(values.empty() == model.empty());
		for (std::size_t l = 0; l < model.size(); ++l) {
			T expected = model[l];
			bool matches = values.fold(l, l + 1) == expected;
			for (auto r = l + 2; r <= model.size(); ++r) {
				expected = static_cast<T>(op(expected, model[r - 1]));
				matches = (values.fold(l, r) == expected) && matches;
			}
			INFO("left endpoint=" << l);
			REQUIRE(matches);
		}
	}

	template<typename S, typename T, typename Op>
	void check_prefix(S const &values, std::vector<T> const &model, T identity, Op const &op) {
		REQUIRE(values.size() == model.size());
		T expected = identity;
		REQUIRE(values.prefix_fold(0) == expected);
		for (std::size_t i = 0; i < model.size(); ++i) {
			expected = static_cast<T>(op(expected, model[i]));
			REQUIRE(values.prefix_fold(i + 1) == expected);
		}
	}

	template<typename S, typename T>
	void check_points(S const &values, std::vector<T> const &model) {
		REQUIRE(values.size() == model.size());
		REQUIRE(values.empty() == model.empty());
		for (std::size_t i = 0; i < model.size(); ++i) REQUIRE(values.at(i) == model[i]);
	}

	// Exercise both move operations, immediate source observations, reuse, self-copy,
	// self-move, and swap with a differently configured and differently sized object.
	template<typename S, typename Check, typename Empty, typename MakeOther, typename CheckOther>
	void transfers(S &values, Check check, Empty empty, MakeOther make_other, CheckOther check_other, std::uint64_t choice) {
		switch (choice % 6) {
		case 0: {
			S copy(values);
			check(copy);
			auto other = make_other();
			other = copy;
			check(other);
			break;
		}
		case 1: {
			S moved(std::move(values));
			empty(values);
			check(moved);
			auto other = make_other();
			other = std::move(moved);
			empty(moved);
			check(other);
			values = std::move(other);
			empty(other);
			check(values);
			moved = make_other();
			check_other(moved);
			break;
		}
		case 2: {
			auto *self = &values;
			values = *self;
			check(values);
			S saved(values);
			values = std::move(*self);
			empty(values);
			values = std::move(saved);
			empty(saved);
			break;
		}
		case 3: {
			auto other = make_other();
			using std::swap;
			swap(values, other);
			check(other);
			check_other(values);
			swap(values, other);
			check_other(other);
			break;
		}
		case 4: {
			using std::swap;
			swap(values, values);
			break;
		}
		default:
			break;
		}
		check(values);
	}

	template<typename S>
	void empty_static(S const &source) {
		fuzz::moved_from(source, [](auto const &) {});
	}

	// Constructors fail before optional::emplace engages the destination. Assignment
	// checks the surviving destination BEFORE rebuilding it, as well as the source.
	template<typename MakeSource, typename MakeTarget, typename CheckSource, typename CheckTarget>
	void allocations(MakeSource make_source, MakeTarget make_target, CheckSource check_source, CheckTarget check_target) {
		using S = decltype(make_source());
		if constexpr (std::default_initializable<S>) {
			fuzz::allocation_sweep([] { return std::optional<S>{}; },
								   [](auto &state) { state.emplace(); }, [](auto &state, bool failed) {
					if (failed) REQUIRE_FALSE(state.has_value());
					else empty_static(*state); });
		}
		REQUIRE(fuzz::allocation_sweep([] { return std::optional<S>{}; },
									   [&](auto &state) { state.emplace(make_source()); },
									   [&](auto &state, bool failed) {
										   if (failed)
											   REQUIRE_FALSE(state.has_value());
										   else
											   check_source(*state);
									   })
				> 0);
		REQUIRE(fuzz::allocation_sweep([&] { return std::pair(make_source(), std::optional<S>{}); },
									   [](auto &state) { state.second.emplace(state.first); },
									   [&](auto &state, bool failed) {
										   check_source(state.first);
										   if (failed)
											   REQUIRE_FALSE(state.second.has_value());
										   else
											   check_source(*state.second);
									   })
				> 0);
		REQUIRE(fuzz::allocation_sweep([&] { return std::pair(make_source(), make_target()); },
									   [](auto &state) { state.second = state.first; },
									   [&](auto &state, bool failed) {
										   check_source(state.first);
										   if (failed)
											   check_target(state.second);
										   else
											   check_source(state.second);
										   state.second = make_target();
										   check_target(state.second);
									   })
				> 0);
		// Rebuilding by assigning a freshly constructed temporary is the only rebuild API.
		REQUIRE(fuzz::allocation_sweep(make_target, [&](auto &state) { state = make_source(); }, [&](auto &state, bool failed) {
				if (failed) check_target(state); else check_source(state); }) > 0);
	}

	template<template<typename, typename> typename Table, typename T, typename Op, typename Generate>
	void static_sequence(Op op, Op other_op, Generate generate) {
		using S = Table<T, Op>;
		S placeholder;
		empty_static(placeholder);
		fuzz::sequence([&](std::mt19937_64 &random, std::uint64_t step) {
			// Exhaustive comparisons are quadratic; sample the larger row boundaries
			// less often to keep the default executable below about 0.2 seconds.
			auto const last = step % 16 == 0 ? std::size_t(17) : std::size_t(12);
			std::vector<T> model(position(random, last));
			for (auto &x : model) x = generate(random());
			auto input = model;
			S values = [&] {
				switch (step % 3) {
				case 0:
					return S(input, op);
				case 1:
					return S(std::move(input), op);
				default:
					return S(std::span(input), op);
				}
			}();
			if (step % 3 != 1) REQUIRE(input == model);
			auto check = [&](auto const &s) { check_static(s, model, op); };
			check(values);
			auto const [l, r] = interval(random, model.size());
			if (l < r) REQUIRE(values.fold(l, r) == fold(model, l, r, op));
			std::vector<T> const other_model{generate(9), generate(3)};
			auto make_other = [&] { return S(other_model, other_op); };
			auto check_other = [&](auto const &s) { check_static(s, other_model, other_op); };
			transfers(values, check, empty_static<S>, make_other, check_other, random());
			auto other = make_other();
			using std::swap;
			swap(values, other);
			check_static(values, other_model, other_op);
			check(other);
		});
	}
}

namespace atl_test::range_fuzz {
	struct observed_add {
		std::function<void()> const *observe = nullptr;

		int operator()(int a, int b) const {
			if (observe != nullptr && *observe) (*observe)();
			return a + b;
		}
	};

	struct observed_minimum {
		std::function<void()> const *observe = nullptr;

		int operator()(int a, int b) const {
			if (observe != nullptr && *observe) (*observe)();
			return (std::min)(a, b);
		}
	};

	struct observed_less {
		std::function<void()> const *observe = nullptr;

		bool operator()(int a, int b) const {
			if (observe != nullptr && *observe) (*observe)();
			return a < b;
		}
	};

	// Guard recursive observation, so a query's algebra may itself issue const queries.
	template<typename Observe>
	std::function<void()> observer(bool &inside, Observe observe) {
		return [&inside, observe] {
			if (inside) return;
			inside = true;
			observe();
			inside = false;
		};
	}
}
