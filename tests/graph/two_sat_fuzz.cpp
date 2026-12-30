#include <atl/graph/two_sat.hpp>
#include <array>
#include <limits>
#include <span>
#include "../graph_fuzz_support.hpp"

namespace {
	namespace g = atl::graph;
	namespace f = atl_test::fuzz;
	namespace gf = atl_test::graph_fuzz;
	using SatLiteral = g::two_sat::literal;

	/** @brief Keep the user-level predicates, without reproducing implication or auxiliary encodings. */
	struct formula_constraint {
		unsigned kind;
		std::vector<SatLiteral> terms;

		bool accepts(unsigned mask) const {
			auto truth = [mask](SatLiteral a) { return bool((mask >> a.variable) & 1u) == a.is_positive; };
			if (kind == 5) {
				unsigned selected = 0;
				for (auto term : terms) selected += unsigned(truth(term));
				return selected <= 1;
			}
			bool const a = truth(terms[0]);
			if (kind == 2) return a;
			bool const b = truth(terms[1]);
			if (kind == 0) return a || b;
			if (kind == 1) return !a || b;
			if (kind == 3) return a == b;
			return a != b;
		}

		void append(g::two_sat &solver, unsigned range_kind = 0) const {
			switch (kind) {
			case 0:
				solver.add_clause(terms[0], terms[1]);
				break;
			case 1:
				solver.add_implication(terms[0], terms[1]);
				break;
			case 2:
				solver.force(terms[0]);
				break;
			case 3:
				solver.add_equal(terms[0], terms[1]);
				break;
			case 4:
				solver.add_different(terms[0], terms[1]);
				break;
			default:
				switch (range_kind % 4) {
				case 0:
					solver.at_most_one(terms);
					break;
				case 1:
					solver.at_most_one(std::span<SatLiteral const>(terms));
					break;
				case 2:
					solver.at_most_one(terms | std::views::transform([](SatLiteral a) { return a; }));
					break;
				default:
					solver.at_most_one(gf::InputOnly<SatLiteral>{terms});
				}
			}
		}
	};

	using constraint_list = std::vector<formula_constraint>;

	bool formula_accepts(constraint_list const &constraints, unsigned mask) {
		return std::ranges::all_of(constraints, [mask](auto const &c) { return c.accepts(mask); });
	}

	void check_answer(std::optional<g::two_sat::assignment> const &answer, std::size_t n, constraint_list const &constraints, bool satisfiable) {
		REQUIRE(answer.has_value() == satisfiable);
		if (!answer) return;
		REQUIRE(answer->size() == n);
		unsigned mask = 0;
		for (std::size_t v = 0; v < n; ++v) {
			REQUIRE((*answer)[v] <= 1);
			mask |= unsigned((*answer)[v]) << v;
		}
		REQUIRE(formula_accepts(constraints, mask));
	}

	void check_formula(g::two_sat const &solver, std::size_t n, constraint_list const &constraints) {
		REQUIRE(n <= 12);
		bool satisfiable = false;
		for (unsigned mask = 0; mask < (1u << n); ++mask)
			if (formula_accepts(constraints, mask)) {
				satisfiable = true;
				break;
			}
		check_answer(solver.solve(), n, constraints, satisfiable);
		check_answer(solver.solve(), n, constraints, satisfiable);
	}

	constraint_list pin_assignment(g::two_sat &solver, std::size_t n, unsigned mask, constraint_list constraints) {
		for (std::size_t v = 0; v < n; ++v) {
			formula_constraint const force{2, {{v, bool((mask >> v) & 1u)}}};
			force.append(solver);
			constraints.push_back(force);
		}
		return constraints;
	}
}

TEST_CASE("two-sat fuzz: all helpers, repeated solves and assignments against enumeration", "[graph][fuzz][two-sat]") {
	f::sequence([](auto &random, auto step) {
		std::size_t const n = step % 17 == 0 ? 12 : std::size_t(random() % 7);
		g::two_sat solver(n);
		constraint_list constraints;
		unsigned const planted = unsigned(random() % (std::uint64_t(1) << n));
		std::size_t const operations = std::size_t(random() % 15);
		for (std::size_t i = 0; i < operations; ++i) {
			formula_constraint c{n == 0 ? 5u : unsigned((i + step) % 6), {}};
			std::size_t const k = c.kind == 5 ? (n == 0 ? 0u : std::size_t(random() % 9)) : c.kind == 2 ? 1u
																										: 2u;
			for (std::size_t j = 0; j < k; ++j) c.terms.push_back({std::size_t(random() % n), bool(random() % 2)});
			// Half the formulas retain a known satisfying assignment. Others can
			// become contradictory, exercising complete exhaustive rejection.
			if (step % 2 == 0 && !c.accepts(planted)) continue;
			c.append(solver, unsigned(step % 4));
			constraints.push_back(c);
			if (i == operations / 2) check_formula(solver, n, constraints);
		}
		check_formula(solver, n, constraints);
		// Pin a random complete assignment on a copy: this checks the accepted
		// truth table as well as existence and leaves the original reusable.
		unsigned const fixed = unsigned(random() % (std::uint64_t(1) << n));
		auto branch = solver;
		auto const pinned = pin_assignment(branch, n, fixed, constraints);
		check_answer(branch.solve(), n, pinned, formula_accepts(constraints, fixed));
		check_formula(solver, n, constraints);
		if (n != 0) {
			formula_constraint const extra{2, {{std::size_t(random() % n), bool(random() % 2)}}};
			extra.append(solver);
			constraints.push_back(extra);
			check_formula(solver, n, constraints);
		}
	},
				1000);
}

TEST_CASE("two-sat fuzz: complete small helper truth tables include aliases and occurrences", "[graph][fuzz][two-sat]") {
	std::array const literals{SatLiteral{0, false}, SatLiteral{0, true}, SatLiteral{1, false}, SatLiteral{1, true}};
	for (auto a : literals) {
		REQUIRE((~a).variable == a.variable);
		REQUIRE((~a).is_positive == !a.is_positive);
		REQUIRE((~~a).is_positive == a.is_positive);
		for (auto b : literals)
			for (unsigned kind = 0; kind < 6; ++kind) {
				formula_constraint c{kind, {a, b}};
				if (kind == 5) c.terms = {a, b, a, ~b};
				for (unsigned mask = 0; mask < 4; ++mask) {
					g::two_sat solver(2);
					c.append(solver, mask);
					auto const pinned = pin_assignment(solver, 2, mask, {c});
					check_answer(solver.solve(), 2, pinned, c.accepts(mask));
				}
			}
	}
	for (std::size_t k : {0u, 1u, 2u, 7u}) {
		formula_constraint c{5, {}};
		for (std::size_t i = 0; i < k; ++i) c.terms.push_back({i % 2, bool(i % 3)});
		for (unsigned range_kind = 0; range_kind < 4; ++range_kind)
			for (unsigned mask = 0; mask < 4; ++mask) {
				g::two_sat solver(2);
				c.append(solver, range_kind);
				auto const pinned = pin_assignment(solver, 2, mask, {c});
				check_answer(solver.solve(), 2, pinned, c.accepts(mask));
			}
	}
}

TEST_CASE("two-sat fuzz: allocation retries for solve and every allocating builder helper", "[graph][fuzz][two-sat][allocation]") {
	constraint_list const base{{2, {{3, false}}}};
	for (unsigned kind = 0; kind < 6; ++kind) {
		formula_constraint c{kind, {{0, true}, {1, false}}};
		if (kind == 5) c.terms = {{0, true}, {1, false}, {2, true}, {0, true}, {2, false}};
		auto complete = base;
		complete.push_back(c);
		REQUIRE(f::allocation_sweep(
					[&] { g::two_sat solver(4); base[0].append(solver); return solver; },
					[&](auto &solver) { c.append(solver); },
					[&](auto &solver, bool failed) {
						if (!failed) check_formula(solver, 4, complete);
						// Helpers can have appended a prefix before throwing. Reapplying
						// the same logical constraint is idempotent, including with AMO's
						// fresh auxiliaries; no rollback guarantee is assumed.
						auto const partial = solver.solve();
						if (partial) REQUIRE(partial->size() == 4);
						c.append(solver);
						check_formula(solver, 4, complete);
					})
				> 0);
	}
	constraint_list constraints = base;
	constraints.push_back({5, {{0, true}, {1, true}, {2, false}}});
	constraints.push_back({1, {{3, false}, {1, true}}});
	g::two_sat source(4);
	for (auto const &c : constraints) c.append(source);
	for (bool contradiction : {false, true}) {
		auto formula = source;
		auto expected = constraints;
		if (contradiction) {
			expected.push_back({2, {{3, true}}});
			expected.back().append(formula);
		}
		REQUIRE(f::allocation_sweep(
					[&] { return std::pair(formula, std::optional<g::two_sat::assignment>{}); },
					[](auto &state) { state.second = state.first.solve(); },
					[&](auto &state, bool failed) {
						if (!failed) check_answer(state.second, 4, expected, !contradiction);
						check_formula(state.first, 4, expected);
						check_formula(formula, 4, expected);
					})
				> 0);
	}
	// Copy construction allocates, and copy assignment promises to preserve the
	// destination's old formula on failure, even across different variable counts.
	gf::allocation_retry([&] { return source; }, [&](auto const &out) { check_formula(out, 4, constraints); });
	REQUIRE(f::allocation_sweep(
				[] { g::two_sat solver(1); solver.force({0, false}); return solver; },
				[&](auto &solver) { solver = source; },
				[&](auto &solver, bool failed) {
					if (failed)
						check_formula(solver, 1, {{2, {{0, false}}}});
					else
						check_formula(solver, 4, constraints);
					solver = source;
					check_formula(solver, 4, constraints);
				})
			> 0);
}

TEST_CASE("two-sat fuzz: constant-space variable limits and replacing larger formulas", "[graph][fuzz][two-sat][limits]") {
	// Construction is O(1); solving at the limit would allocate billions of
	// entries. The encoded upper literal still fits a 32-bit size_t.
	std::size_t const maximum = std::size_t(g::none / 2);
	for (auto n : {std::size_t(0), std::size_t(1), maximum - 1, maximum}) {
		g::two_sat formula(n);
		if (n != 0) {
			SatLiteral const last{n - 1, true};
			REQUIRE((~last).variable == n - 1);
			REQUIRE_FALSE((~last).is_positive);
			REQUIRE(2 * last.variable + 1 < std::size_t(g::none));
			formula.force(last);				   // Exercise encoding at the upper user index without solving.
			formula.at_most_one(std::array{last}); // Singleton input must not allocate an auxiliary.
		}
		formula = g::two_sat(2);
		formula.force({0, true});
		formula.force({1, false});
		check_formula(formula, 2, {{2, {{0, true}}}, {2, {{1, false}}}});
		formula = g::two_sat(0);
		check_formula(formula, 0, {});
	}
	g::two_sat repeated(1);
	repeated.at_most_one(std::views::iota(0u, 257u) | std::views::transform([](unsigned) { return SatLiteral{0, true}; }));
	check_formula(repeated, 1, {{2, {{0, false}}}});
	repeated.force({0, true});
	check_formula(repeated, 1, {{2, {{0, false}}}, {2, {{0, true}}}});
	g::two_sat formula(12);
	for (std::size_t v = 0; v < 12; ++v) formula.force({v, true});
	formula = g::two_sat(1);
	check_formula(formula, 1, {});
	auto moved = std::move(formula);
	check_formula(formula, 0, {});
	check_formula(moved, 1, {});
	formula = std::move(moved);
	check_formula(moved, 0, {});
	check_formula(formula, 1, {});
}
