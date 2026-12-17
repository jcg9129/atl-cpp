# `atl::graph::two_sat`

Build a formula of binary clauses and solve it through an implication graph.
Use this when choices and implications reduce to 2-CNF. General clauses of three
or more literals require a more general SAT solver.

```cpp
#include <atl/graph/two_sat.hpp>
```

\include two-sat/choices.cpp

Expected stdout:

\include two-sat/choices.out

## API

```cpp
class two_sat {
public:
    struct literal {
        std::size_t variable;
        bool is_positive;
        constexpr literal operator~() const noexcept;
    };
    using assignment = std::vector<uint8>;
    constexpr explicit two_sat(std::size_t variables);
    constexpr void add_clause(literal a, literal b);
    constexpr void add_implication(literal a, literal b);
    constexpr void force(literal a);
    constexpr void add_equal(literal a, literal b);
    constexpr void add_different(literal a, literal b);
    template<std::ranges::input_range R>
        requires std::convertible_to<std::ranges::range_reference_t<R>, literal>
    constexpr void at_most_one(R &&literals);
    constexpr std::optional<assignment> solve() const;
};
```

`literal{v, true}` means variable v is true, `literal{v, false}` means it is false,
and `~a` negates a literal. Variables are zero-based user indices.

| Constraint | Meaning |
|---|---|
| `add_clause(a, b)` | a or b |
| `add_implication(a, b)` | if a then b, including the contrapositive |
| `force(a)` | a must hold |
| `add_equal(a, b)` | a and b have equal truth values |
| `add_different(a, b)` | a and b have different truth values |
| `at_most_one(literals)` | at most one literal occurrence holds |

`solve()` returns `nullopt` on contradiction, otherwise an assignment of exactly
`variables` bytes, each 0 or 1. Auxiliary variables never appear in results.
Repeated solves are allowed, including after adding constraints. No particular
satisfying assignment is promised. Zero variables give an empty assignment.

## Complexity and preconditions

The constructor takes O(1). Fixed-size helpers take amortized O(1).
`at_most_one` takes amortized O(k) time, O(1) temporary storage excluding
vector reallocation, and uses k−1 internal prefix
variables and at most 3k−4 clauses for k≥2; k=0 or 1 adds no constraints.
Solving takes O(n + m) time and storage for all
n variables, including auxiliaries, and m binary clauses. Each solve builds one
CSR implication graph and calls library SCC once. Allocations may throw.

Asserted under `ATL_ASSERT`: every literal index is below the original user
variable count, twice the total variable count is below `none`, twice the clause
count fits `uint32`. No additional
semantic preconditions. Auxiliary indices cannot be supplied by callers.

## Measured performance

No solver timings recorded. [benchmarks/graph/two_sat.cpp](../benchmarks/graph/two_sat.cpp)
compares whole solves with a separate `vector<vector<int>>` implication graph and
iterative Tarjan, near the random satisfiability threshold and on large planted
satisfiable formulas. Builders and assignment validation are outside timing.

The assignment representation is a byte vector, selected after a local GCC 15
`-O2` probe of construction and scanning on a million entries. The benchmark
source includes both byte and packed output variants for repeating that
comparison; no timing table is recorded here. Bytes provide direct references
and avoid proxy bit writes; packed bits use about one eighth of the output
storage. Solver working arrays dominate memory.

## Pitfalls and notes

There is no `exactly_one` over a group. "At least one of k" is a k-literal clause, and for k>2
exactly-one is not expressible in 2-SAT even with auxiliary variables: 2-CNF relations are closed
under coordinatewise majority, whereas the majority of three different one-hot assignments selects
nothing. For k=1 use `force(a)`; for k=2 use `add_different(a, b)`.

`at_most_one` supports arbitrary length. Duplicate literal occurrences count
separately, so repeating a literal twice forbids it. Complementary literals and
mixed signs work as usual. Constraints are append-only; copy the builder to
branch from an existing formula. Copy assignment reuses storage and provides the basic exception guarantee:
if allocation fails, the destination has zero variables and clauses. Moving leaves a valid formula with zero variables and clauses.

## How it works

Encode false and true literals as `2*v` and `2*v+1`; xor with 1 negates.
Each clause `(a or b)` contributes `~a → b` and `~b → a`. A variable and its
negation in the same SCC prove contradiction. SCC ids increase along edges,
so a variable is true iff `component[true] > component[false]`. Forced-true and
forced-false tests verify this direction.

Sinz's sequential encoding tracks whether a prefix already contains a selected
literal. Every next literal implies the next prefix, each prefix implies its
successor, and the next selected literal conflicts with the previous prefix.
Each input literal adds only a constant number of binary clauses, giving linear
time and space without enumerating pairs. The implementation is original; the
encoding is described in Carsten Sinz, “Towards an Optimal CNF Encoding of Boolean
Cardinality Constraints” (2005).

## See also

[Strongly connected components](graph-components.md), [CSR storage](graph.md).
