#include <atl/graph/two_sat.hpp>
#include <algorithm>
#include <array>
#include <bit>
#include <catch2/catch.hpp>
#include <cstddef>
#include <functional>
#include <random>
#include <utility>
#include <vector>
#include "../expect_abort.hpp"
#include "copy_failure_test_support.hpp"
namespace g = atl::graph;
using lit = g::two_sat::literal;

namespace {
	bool value(lit a, unsigned mask) { return bool((mask >> a.variable) & 1U) == a.is_positive; }

	unsigned mask_of(g::two_sat::assignment const &a) {
		unsigned mask = 0;
		for (std::size_t i = 0; i < a.size(); ++i) {
			REQUIRE(a[i] <= 1);
			mask |= unsigned(a[i]) << i;
		}
		return mask;
	}

	void compare(g::two_sat const &solver, std::size_t n, std::function<bool(unsigned)> const &accepts) {
		bool can_satisfy = false;
		for (unsigned mask = 0; mask < (1U << n); ++mask) can_satisfy |= accepts(mask);
		auto const answer = solver.solve();
		REQUIRE(bool(answer) == can_satisfy);
		if (answer) {
			REQUIRE(answer->size() == n);
			REQUIRE(accepts(mask_of(*answer)));
		}
	}
}

TEST_CASE("two_sat: random binary clauses against exhaustive assignments, repeated solves", "[graph]") {
	std::mt19937 rng(918);
	for (unsigned trial = 0; trial < 400; ++trial) {
		std::size_t const n = 1 + rng() % 8;
		g::two_sat solver(n);
		std::vector<std::pair<lit, lit>> clauses;
		auto accepts = [&](unsigned mask) {
			return std::ranges::all_of(clauses, [&](auto c) { return value(c.first, mask) || value(c.second, mask); });
		};
		for (std::size_t i = 0; i < 3 * n; ++i) {
			lit a{rng() % n, bool(rng() % 2)}, b{rng() % n, bool(rng() % 2)};
			solver.add_clause(a, b);
			clauses.push_back({a, b});
			compare(solver, n, accepts);
		}
	}
}

TEST_CASE("two_sat: every constraint helper against truth tables", "[graph]") {
	for (unsigned av = 0; av < 2; ++av)
		for (unsigned bv = 0; bv < 2; ++bv) {
			lit a{0, bool(av)}, b{1, bool(bv)};
			for (unsigned helper = 0; helper < 4; ++helper) {
				g::two_sat solver(2);
				if (helper == 0) solver.add_implication(a, b);
				if (helper == 1) solver.force(a);
				if (helper == 2) solver.add_equal(a, b);
				if (helper == 3) solver.add_different(a, b);
				for (unsigned mask = 0; mask < 4; ++mask) {
					auto fixed = solver;
					fixed.force({0, bool(mask & 1)});
					fixed.force({1, bool(mask & 2)});
					bool x = value(a, mask), y = value(b, mask);
					bool expected = helper == 0 ? (!x || y) : helper == 1 ? x
														: helper == 2	  ? (x == y)
																		  : (x != y);
					REQUIRE(bool(fixed.solve()) == expected);
				}
			}
		}
}

TEST_CASE("two_sat: sequential at_most_one for empty, singleton, pair and many literals", "[graph]") {
	for (std::size_t k : {0U, 1U, 2U, 7U}) {
		std::vector<lit> literals;
		for (std::size_t i = 0; i < k; ++i) literals.push_back({i, bool(i % 2)});
		g::two_sat solver(k);
		solver.at_most_one(literals);
		for (unsigned mask = 0; mask < (1U << k); ++mask) {
			auto fixed = solver;
			unsigned count = 0;
			for (std::size_t i = 0; i < k; ++i) {
				fixed.force({i, bool((mask >> i) & 1)});
				count += unsigned(value(literals[i], mask));
			}
			compare(fixed, k, [&](unsigned m) { return m == mask && count <= 1; });
		}
	}
	g::two_sat duplicate(1);
	duplicate.at_most_one(std::array{lit{0, true}, lit{0, true}, lit{0, true}});
	REQUIRE(duplicate.solve()->at(0) == 0);
	duplicate.force({0, true});
	REQUIRE(!duplicate.solve());
	g::two_sat opposite(1);
	opposite.at_most_one(std::array{lit{0, false}, lit{0, true}});
	REQUIRE(opposite.solve().has_value());
}

TEST_CASE("two_sat: assignment direction, contradictions and user variable bounds", "[graph]") {
	g::two_sat empty(0);
	REQUIRE(empty.solve()->empty());
	g::two_sat solver(2);
	solver.force({0, true});
	solver.force({1, false});
	REQUIRE(*solver.solve() == g::two_sat::assignment{1, 0});
	solver.force({0, false});
	REQUIRE(!solver.solve());
	REQUIRE(!solver.solve());
	REQUIRE(atl_test::aborts([] { g::two_sat(1).force({1, true}); }));
	REQUIRE(atl_test::aborts([] { (void)g::two_sat(g::none); }));
}

TEST_CASE("two_sat: mixed helpers and repeated auxiliary encodings against enumeration", "[graph]") {
	std::mt19937 rng(7521);
	for (unsigned trial = 0; trial < 200; ++trial) {
		constexpr std::size_t n = 6;
		g::two_sat solver(n);
		std::vector<std::function<bool(unsigned)>> constraints;
		for (unsigned step = 0; step < 12; ++step) {
			lit a{rng() % n, bool(rng() % 2)}, b{rng() % n, bool(rng() % 2)};
			switch (rng() % 4) {
			case 0:
				solver.add_equal(a, b);
				constraints.emplace_back([=](unsigned m) { return value(a, m) == value(b, m); });
				break;
			case 1:
				solver.add_implication(a, b);
				constraints.emplace_back([=](unsigned m) { return !value(a, m) || value(b, m); });
				break;
			case 2:
				solver.add_different(a, b);
				constraints.emplace_back([=](unsigned m) { return value(a, m) != value(b, m); });
				break;
			default: {
				std::vector<lit> literals;
				for (std::size_t i = 0, k = rng() % 10; i < k; ++i) literals.push_back({rng() % n, bool(rng() % 2)});
				solver.at_most_one(literals);
				constraints.emplace_back([=](unsigned m) {
					return std::ranges::count_if(literals, [&](lit l) { return value(l, m); }) <= 1;
				});
			}
			}
			compare(solver, n, [&](unsigned m) {
				return std::ranges::all_of(constraints, [&](auto const &constraint) { return constraint(m); });
			});
		}
	}
}

TEST_CASE("two_sat: failed copy assignment clears counts and permits reuse", "[graph]") {
	g::two_sat destination(2);
	destination.force({1, true});
	g::two_sat source(1);
	for (int i = 0; i < 1024; ++i) source.force({0, true});
	graph_copy_test::allocations_before_failure = 0;
	bool threw = false;
	try {
		destination = source;
	} catch (std::bad_alloc const &) {
		threw = true;
	}
	graph_copy_test::allocations_before_failure = static_cast<std::size_t>(-1);
	REQUIRE(threw);
	auto answer = destination.solve();
	REQUIRE(answer);
	REQUIRE(answer->empty());
	destination = source;
	REQUIRE(destination.solve()->size() == 1);
	REQUIRE((*destination.solve())[0] == 1);
	auto moved = std::move(destination);
	REQUIRE(destination.solve()->empty());
	destination = std::move(moved);
	REQUIRE(moved.solve()->empty());
	REQUIRE(destination.solve()->size() == 1);
}

TEST_CASE("two_sat: allocation failure leaves a valid empty formula", "[graph]") {
	g::two_sat destination(1), source(2);
	destination.force({0, true});
	destination.force({0, false});
	for (unsigned i = 0; i < 1024; ++i) source.force({1, true});
	graph_copy_test::allocations_before_failure = 0;
	bool threw = false;
	try {
		destination = source;
	} catch (std::bad_alloc const &) {
		threw = true;
	}
	graph_copy_test::allocations_before_failure = static_cast<std::size_t>(-1);
	REQUIRE(threw);
	REQUIRE(destination.solve()->empty());
	destination = source;
	REQUIRE(destination.solve()->size() == 2);
}

TEST_CASE("two_sat: at_most_one preserves constraints as clause storage grows", "[graph]") {
	for (unsigned clauses : {8U, 64U, 512U, 4096U}) {
		g::two_sat formula(2);
		for (unsigned i = 0; i < clauses; ++i) formula.force({0, true});
		formula.at_most_one(std::array{lit{0, true}, lit{1, true}});
		auto answer = formula.solve();
		REQUIRE(answer);
		REQUIRE(*answer == g::two_sat::assignment{1, 0});
		formula.force({1, true});
		REQUIRE_FALSE(formula.solve());
	}
}

TEST_CASE("two_sat: copy assignment reuses clause storage and copies auxiliary counts", "[graph]") {
	g::two_sat destination(3), source(3);
	for (unsigned i = 0; i < 8; ++i) destination.force({0, false});
	source.at_most_one(std::array{lit{0, true}, lit{1, true}, lit{2, true}});
	graph_copy_test::allocations_before_failure = 0;
	bool threw = false;
	try {
		destination = source;
	} catch (std::bad_alloc const &) {
		threw = true;
	}
	graph_copy_test::allocations_before_failure = static_cast<std::size_t>(-1);
	REQUIRE_FALSE(threw);
	REQUIRE(destination.solve()->size() == 3);
	destination.force({0, true});
	destination.force({1, true});
	REQUIRE_FALSE(destination.solve());
	REQUIRE(source.solve());
}
