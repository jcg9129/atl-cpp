#pragma once

#include <atl/ds/weighted_dsu.hpp>
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <numeric>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>
#include "fuzz_support.hpp"

namespace atl_test::dsu_fuzz {
	// Type-level feature checks: MSVC does not discard object-level requires-expressions in generic lambdas.
	template<typename S>
	inline constexpr bool has_history = requires(S &s) { s.undo(); };

	template<typename S>
	inline constexpr bool is_weighted = requires(S &s, std::size_t i) { s.difference(i, i); };

	struct additive_group {
		using value_type = std::int64_t;
		using operation = std::plus<>;
		using inversion = std::negate<>;

		constexpr value_type identity() const { return 0; }

		constexpr value_type combine(value_type a, value_type b) const { return a + b; }

		constexpr value_type inverse(value_type a) const { return -a; }

		value_type sample(std::mt19937_64 &random) const { return static_cast<value_type>(random() % 21) - 10; }

		operation op() const { return {}; }

		inversion inv() const { return {}; }
	};

	// Policies own storage, while the oracle uses just a scalar modulus.
	struct modular_add {
		std::vector<int> modulus{17};

		int operator()(int a, int b) const { return (a + b) % modulus[0]; }
	};

	struct modular_inverse {
		std::vector<int> modulus{17};

		int operator()(int a) const { return (modulus[0] - a) % modulus[0]; }
	};

	struct modular_group {
		using value_type = int;
		using operation = modular_add;
		using inversion = modular_inverse;
		int modulus = 17;
		std::size_t policy_size = 1;

		constexpr int identity() const { return 0; }

		constexpr int combine(int a, int b) const { return (a + b) % modulus; }

		constexpr int inverse(int a) const { return (modulus - a) % modulus; }

		int sample(std::mt19937_64 &random) const { return static_cast<int>(random() % static_cast<unsigned>(modulus)); }

		operation op() const { return {std::vector<int>(policy_size, modulus)}; }

		inversion inv() const { return {std::vector<int>(policy_size, modulus)}; }
	};

	// S3 fits the interleaved layout; S5 exercises split storage. Products stay bounded.
	template<std::size_t N>
	struct permutation_group {
		using value_type = std::array<std::uint8_t, N>;

		struct operation {
			constexpr value_type operator()(value_type const &a, value_type const &b) const {
				value_type result{};
				for (std::size_t i = 0; i < N; ++i) result[i] = a[b[i]];
				return result;
			}
		};

		struct inversion {
			constexpr value_type operator()(value_type const &a) const {
				value_type result{};
				for (std::size_t i = 0; i < N; ++i) result[a[i]] = static_cast<std::uint8_t>(i);
				return result;
			}
		};

		constexpr value_type identity() const {
			value_type result{};
			for (std::size_t i = 0; i < N; ++i) result[i] = static_cast<std::uint8_t>(i);
			return result;
		}

		constexpr value_type combine(value_type const &a, value_type const &b) const { return operation{}(a, b); }

		constexpr value_type inverse(value_type const &a) const { return inversion{}(a); }

		value_type sample(std::mt19937_64 &random) const {
			auto result = identity();
			std::shuffle(result.begin(), result.end(), random);
			return result;
		}

		operation op() const { return {}; }

		inversion inv() const { return {}; }
	};

	template<typename Group = additive_group>
	struct model {
		using potential = typename Group::value_type;

		struct snapshot {
			std::vector<std::size_t> labels;
			std::vector<potential> potentials;
		};

		Group group;
		snapshot state;
		std::vector<snapshot> history;

		explicit model(std::size_t n = 0, Group g = {}) : group(g), state{std::vector<std::size_t>(n), std::vector<potential>(n, g.identity())} {
			std::iota(state.labels.begin(), state.labels.end(), std::size_t(0));
		}

		std::size_t elements() const { return state.labels.size(); }

		bool same(std::size_t a, std::size_t b) const { return state.labels[a] == state.labels[b]; }

		std::size_t size(std::size_t a) const { return static_cast<std::size_t>(std::count(state.labels.begin(), state.labels.end(), state.labels[a])); }

		std::size_t count() const {
			std::size_t result = 0;
			for (std::size_t i = 0; i < elements(); ++i)
				if (std::find(state.labels.begin(), state.labels.begin() + static_cast<std::ptrdiff_t>(i), state.labels[i]) == state.labels.begin() + static_cast<std::ptrdiff_t>(i)) ++result;
			return result;
		}

		std::optional<potential> difference(std::size_t a, std::size_t b) const {
			if (!same(a, b)) return std::nullopt;
			return group.combine(group.inverse(state.potentials[a]), state.potentials[b]);
		}

		atl::unite_outcome unite(std::size_t a, std::size_t b, potential w) {
			if (same(a, b)) return difference(a, b) == w ? atl::unite_outcome::consistent : atl::unite_outcome::contradicts;
			history.push_back(state);
			auto const from = state.labels[b], to = state.labels[a];
			auto const shift = group.combine(group.combine(state.potentials[a], w), group.inverse(state.potentials[b]));
			for (std::size_t i = 0; i < elements(); ++i) {
				if (state.labels[i] != from) continue;
				state.labels[i] = to;
				state.potentials[i] = group.combine(shift, state.potentials[i]);
			}
			return atl::unite_outcome::merged;
		}

		void undo() {
			state = std::move(history.back());
			history.pop_back();
		}

		void rollback(std::size_t t) {
			while (history.size() > t) undo();
		}
	};

	template<typename S, typename Group>
	S make(std::size_t n, Group const &g) {
		if constexpr (requires(S &s) { s.difference(0, 0); })
			return S(n, g.identity(), g.op(), g.inv());
		else
			return S(n);
	}

	// Compare partitions, not the implementation's choice of representative. Every
	// pair is queried twice, so compressed paths are also checked on subsequent reads.
	template<typename S, typename Group>
	bool matches(S &values, model<Group> const &expected) {
		if (values.elements() != expected.elements() || values.count() != expected.count()) return false;
		if constexpr (has_history<std::remove_cvref_t<decltype(values)>>)
			if (values.time() != expected.history.size()) return false;
		for (std::size_t a = 0; a < expected.elements(); ++a) {
			auto const root = values.find(a);
			if (root >= expected.elements() || !expected.same(a, root) || values.find(root) != root || values.size(a) != expected.size(a)) return false;
			for (std::size_t b = 0; b < expected.elements(); ++b) {
				if (values.same(a, b) != expected.same(a, b) || (values.find(a) == values.find(b)) != expected.same(a, b)) return false;
				if constexpr (is_weighted<std::remove_cvref_t<decltype(values)>>)
					if (values.difference(a, b) != expected.difference(a, b) || values.difference(a, b) != expected.difference(a, b)) return false;
			}
		}
		return true;
	}

	template<typename S, typename Group>
	void check(S &values, model<Group> const &expected) { REQUIRE(matches(values, expected)); }

	template<typename S, typename Group>
	void check_history(S const &values, model<Group> expected) {
		auto copy = values;
		check(copy, expected);
		if constexpr (has_history<std::remove_cvref_t<decltype(copy)>>) {
			while (!expected.history.empty()) {
				copy.undo();
				expected.undo();
				check(copy, expected);
			}
		}
	}

	template<typename S>
	void check_empty(S const &values) {
		REQUIRE(values.elements() == 0);
		REQUIRE(values.count() == 0);
		if constexpr (has_history<std::remove_cvref_t<decltype(values)>>) REQUIRE(values.time() == 0);
	}

	inline std::size_t index(std::mt19937_64 &random, std::size_t n) {
		switch (random() % 4) {
		case 0:
			return 0;
		case 1:
			return n - 1;
		default:
			return static_cast<std::size_t>(random() % n);
		}
	}

	template<typename S, typename Group>
	void merge(S &values, model<Group> &expected, std::size_t a, std::size_t b, typename Group::value_type w) {
		auto const outcome = expected.unite(a, b, w);
		if constexpr (is_weighted<std::remove_cvref_t<decltype(values)>>)
			REQUIRE(values.unite(a, b, w) == outcome);
		else
			REQUIRE(values.unite(a, b) == (outcome == atl::unite_outcome::merged));
	}

	// Separate stored states let transfers overwrite different sizes, histories and
	// group configurations. Subsequent operations use the copied oracle's group.
	template<typename S, typename Group = additive_group>
	void run(Group group = {}, Group other_group = {}) {
		std::array<S, 3> values{make<S>(0, group), make<S>(1, other_group), make<S>(7, group)};
		std::array<model<Group>, 3> expected{model<Group>(0, group), model<Group>(1, other_group), model<Group>(7, group)};
		fuzz::sequence([&](std::mt19937_64 &random, std::uint64_t step) {
			auto const slot = static_cast<std::size_t>(random() % values.size());
			auto &s = values[slot];
			auto &m = expected[slot];
			if (step % 29 == 0) {
				constexpr std::array<std::size_t, 6> sizes{0, 1, 2, 5, 9, 12};
				auto const n = sizes[static_cast<std::size_t>(step / 29 % sizes.size())];
				s = make<S>(n, m.group);
				m = model<Group>(n, m.group);
			}
			auto const action = random() % 12;
			if (action < 6 && m.elements() != 0) {
				auto const a = index(random, m.elements());
				auto const b = action == 0 ? a : index(random, m.elements());
				auto w = m.group.identity();
				if constexpr (is_weighted<std::remove_cvref_t<decltype(s)>>) {
					w = m.group.sample(random);
					if (m.same(a, b) && action % 2 == 0) w = *m.difference(a, b);
					if (m.same(a, b) && action == 3) {
						do {
							w = m.group.sample(random);
						} while (w == *m.difference(a, b));
					}
				}
				merge(s, m, a, b, w);
			} else if (action < 8) {
				if constexpr (has_history<std::remove_cvref_t<decltype(s)>>) {
					if (action == 6 && !m.history.empty()) {
						s.undo();
						m.undo();
					} else {
						auto const t = index(random, m.history.size() + 1);
						s.rollback(t);
						m.rollback(t);
					}
				}
			} else if (action == 8) {
				auto const dest = static_cast<std::size_t>(random() % values.size());
				auto copy = s;
				check_history(copy, m);
				values[dest] = copy;
				expected[dest] = m;
			} else if (action == 9) {
				auto moved = std::move(s);
				check_empty(s);
				check_history(moved, m);
				s = make<S>(1, other_group); // reuse immediately before move assignment
				s = std::move(moved);
				check_empty(moved);
			} else if (action == 10) {
				auto const &alias = s;
				s = alias;
			} else if (action == 11) {
				auto copy = s;
				auto &alias = copy;
				copy = std::move(alias);
				check_empty(copy);
				copy = s;
				check_history(copy, m);
			}
			for (std::size_t i = 0; i < values.size(); ++i) check(values[i], expected[i]);
		});
	}

	// Delay compressing the leaves until a depth-three tree has been built. The
	// final merge attaches a smaller component with non-root endpoints in both sets.
	template<typename S, typename Group>
	void deep_paths(Group group) {
		auto values = make<S>(12, group);
		model<Group> expected(12, group);
		std::mt19937_64 random(71);
		for (auto [a, b] : std::array<std::pair<std::size_t, std::size_t>, 10>{{{0, 1}, {2, 3}, {4, 5}, {6, 7}, {0, 2}, {4, 6}, {0, 4}, {9, 10}, {10, 11}, {11, 7}}}) {
			merge(values, expected, a, b, group.sample(random));
			REQUIRE(values.count() == expected.count());
		}
		check(values, expected);
		check(values, expected);
		if constexpr (has_history<std::remove_cvref_t<decltype(values)>>) {
			auto const t = values.time();
			values.rollback(t);
			check(values, expected);
			merge(values, expected, 7, 7, group.identity());
			auto wrong = group.sample(random);
			while (wrong == group.identity()) wrong = group.sample(random);
			merge(values, expected, 7, 7, wrong);
			REQUIRE(values.time() == t);
			values.undo();
			expected.undo();
			merge(values, expected, 11, 0, group.sample(random));
			check_history(values, expected);
			values.rollback(0);
			expected.rollback(0);
			merge(values, expected, 11, 0, group.sample(random));
			check_history(values, expected);
		}
	}

	// Constructors and copies must leave sources intact. Copy assignment stages a
	// complete state: on allocation failure we require the old snapshot, otherwise
	// the new one. Check undo as well, since live history is part of the state.
	template<typename S, typename Group = additive_group>
	void allocations(Group group = {}, Group other_group = {}) {
		auto source = make<S>(9, group);
		model<Group> source_model(9, group);
		std::mt19937_64 random(42);
		auto weight = [&] {
			if constexpr (is_weighted<std::remove_cvref_t<decltype(source)>>)
				return group.sample(random);
			else
				return group.identity();
		};
		merge(source, source_model, 0, 8, weight());
		merge(source, source_model, 1, 2, weight());
		merge(source, source_model, 2, 8, weight());
		auto target = make<S>(4, other_group);
		model<Group> target_model(4, other_group);
		merge(target, target_model, 3, 0, other_group.identity());
		for (auto const n : {std::size_t(0), std::size_t(1), std::size_t(9)}) {
			fuzz::allocation_sweep([] { return std::optional<S>{}; },
								   [&](auto &state) { state.emplace(make<S>(n, group)); },
								   [&](auto &state, bool failed) {
									   if (failed)
										   REQUIRE_FALSE(state);
									   else
										   check(*state, model<Group>(n, group));
								   });
		}
		REQUIRE(fuzz::allocation_sweep([] { return std::optional<S>{}; },
									   [&](auto &state) { state.emplace(source); },
									   [&](auto &state, bool failed) {
										   check_history(source, source_model);
										   if (failed)
											   REQUIRE_FALSE(state);
										   else
											   check_history(*state, source_model);
									   })
				> 0);
		REQUIRE(fuzz::allocation_sweep([&] { return target; },
									   [&](auto &state) { state = source; },
									   [&](auto &state, bool failed) {
										   check_history(source, source_model);
										   auto next = failed ? target_model : source_model;
										   check_history(state, next);
										   auto w = next.group.identity();
										   if constexpr (is_weighted<std::remove_cvref_t<decltype(state)>>) w = next.group.sample(random);
										   merge(state, next, next.elements() - 1, next.elements() - 2, w);
										   check_history(state, next);
									   })
				> 0);
		if constexpr (has_history<std::remove_cvref_t<decltype(source)>>) {
			auto after = source_model;
			auto const w = weight();
			after.unite(3, 8, w);
			REQUIRE(fuzz::allocation_sweep([&] { return S(source); },
										   [&](auto &state) {
											   if constexpr (is_weighted<std::remove_cvref_t<decltype(state)>>)
												   state.unite(3, 8, w);
											   else
												   state.unite(3, 8);
										   },
										   [&](auto &state, bool failed) {
											   check_history(state, failed ? source_model : after);
											   // Prove the failed object remains updateable, including its log.
											   state.rollback(0);
											   model<Group> fresh(9, group);
											   merge(state, fresh, 8, 0, w);
											   check_history(state, fresh);
										   })
					> 0);
		}
		// No-op operations and self-assignment cannot need storage.
		auto self = source;
		bool accepted = false;
		REQUIRE_FALSE(audit_allocations::fails_after(0, [&] {
			auto const &alias = self;
			self = alias;
			if constexpr (is_weighted<std::remove_cvref_t<decltype(self)>>)
				accepted = self.unite(0, 0, group.identity()) == atl::unite_outcome::consistent;
			else
				accepted = !self.unite(0, 0);
		}));
		REQUIRE(accepted);
		check_history(self, source_model);
		if constexpr (is_weighted<std::remove_cvref_t<decltype(self)>>) {
			auto const correct = *source_model.difference(0, 8);
			auto wrong = group.sample(random);
			while (wrong == correct) wrong = group.sample(random);
			bool consistent = false, contradicts = false;
			REQUIRE_FALSE(audit_allocations::fails_after(0, [&] {
				consistent = self.unite(0, 8, correct) == atl::unite_outcome::consistent;
				contradicts = self.unite(0, 8, wrong) == atl::unite_outcome::contradicts;
			}));
			REQUIRE(consistent);
			REQUIRE(contradicts);
		} else {
			bool redundant = false;
			REQUIRE_FALSE(audit_allocations::fails_after(0, [&] { redundant = !self.unite(0, 8); }));
			REQUIRE(redundant);
		}
		check_history(self, source_model);
	}
}
