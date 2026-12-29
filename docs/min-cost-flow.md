# `atl::graph::min_cost_max_flow` and `atl::graph::min_cost_feasible_flow`

Min-cost flow optimizes capacitated networks with edge costs, including negative
costs and negative cycles. Use the source-to-sink entry to maximize value then
minimize cost, or the supply entry for prescribed divergence and lower bounds.
For costless bounded flow, use the dedicated maximum-flow reductions.

```cpp
#include <atl/graph/min_cost_flow.hpp>
```

\include min-cost-flow/quick.cpp

Expected stdout:
\include min-cost-flow/quick.out

## Choosing an algorithm

`atl::graph::min_cost_max_flow` remains the general default. Its network simplex
supports integer or exactly representable floating costs; the same header also
provides prescribed b-flows and lower bounds through `min_cost_feasible_flow`.

For integer costs, choose an explicit alternative when the network shape suits it:

| Function | Useful network shapes | Contract |
|---|---|---|
| `min_cost_max_flow` | General networks | Signed flow and cost arithmetic, including exact floating arithmetic; the simplex header also supports b-flows and lower bounds |
| `min_cost_max_flow_by_cost_scaling` | Dense random and GOTO-like networks | Integer costs; ordinary source-to-sink flow without lower bounds |
| `min_cost_max_flow_by_capacity_scaling` | Long thin networks | Integer-valued capacities and integer costs; ordinary source-to-sink flow without lower bounds |

Include the chosen implementation explicitly:

```cpp
#include <atl/graph/min_cost_flow_cost_scaling.hpp>
#include <atl/graph/min_cost_flow_capacity_scaling.hpp>
```

Both alternatives use the same arguments, optional limit, Flow/Cost deduction
and `min_cost_flow_result<F,C>` as `min_cost_max_flow`. They return exact value,
cost and per-input-edge flows, including self-loops and parallel arcs, and
support negative costs, negative cycles and disconnected components. The
certificate remains a separate `min_cost_flow_potentials` call from
`<atl/graph/min_cost_flow.hpp>`. There is no automatic selection or policy
parameter; including the simplex header does not include either alternative.
Each algorithm has its own checked arithmetic bounds, described below.

The accepted inputs differ from `min_cost_max_flow` in these ways:

- Both scaling functions require integer costs. Capacity scaling also requires
  integer-valued capacities and flow limit, and every negative-cost arc's capacity strictly
  below `max(Flow)`, including self-loops and unused arcs.
- Per-vertex saturation sums and excess arithmetic must fit Flow. Capacity
  scaling additionally checks each vertex's incoming and outgoing negative-cost
  capacity sums separately. A conservative sufficient input bound for excesses
  is that each vertex's total incident capacity plus the requested limit fits
  Flow; larger inputs can work when their actual saturation sums and excesses
  fit. The cost-scaling max-flow pass injects only the limit, so a larger total
  source capacity alone does not reject a small-limit call.
- Capacity scaling requires `16*(n+1)*(max|cost|+1)` to fit Cost. For nonzero
  costs, cost scaling requires `128*(n+1)^2*(max|cost|+1)` to fit Cost.
  All-zero costs skip scaling and its size bound.
- For both functions, every `capacity(e)*|cost(e)|` and the sum of these
  nonnegative products must fit Cost. An optimal witness can retain zero-cost
  cycles with large individual products even when the simplex returns a witness
  with small products. This sufficient bound covers every input-order partial
  objective sum, independently of which optimal witness is returned.

\include min-cost-flow/scaling.cpp

Expected stdout:
\include min-cost-flow/scaling.out

## API

Every entry has template parameters
`template<typename Flow = void, typename Cost = void, cost_capacitated_edge_list EdgeList>`.
`Flow=void` selects `capacity_t<EdgeList>`; `Cost=void` selects `cost_t<EdgeList>`.
The selected F and C satisfy `signed_flow_value` and the checked arithmetic and
construction requirements. Floating types are admitted under exact-arithmetic
preconditions below. `EdgeList` is a stable const forward range; both its values
and scanned references expose endpoints, capacity and cost, using named members
or `graph_traits`. Boolean flow storage is rejected. Plain maximum flow also
rejects lower bounds on either edge values or scanned references.

| declaration | result and meaning |
|---|---|
| `auto min_cost_max_flow(std::size_t n, EdgeList const &edges, vertex_id source, vertex_id sink, detail::flow_t<Flow, EdgeList> limit = std::numeric_limits<detail::flow_t<Flow, EdgeList>>::max())` | `min_cost_flow_result<F,C>`; maximum value up to limit, minimum cost among those flows |
| `auto min_cost_feasible_flow(std::size_t n, EdgeList const &edges, std::vector<detail::flow_t<Flow, EdgeList>> b) -> std::optional<min_cost_flow_result<detail::flow_t<Flow, EdgeList>, detail::cost_type<Cost, EdgeList>>>` | prescribed outgoing minus incoming flow b[v]; nullopt if infeasible or supplies do not balance |
| `std::vector<detail::cost_type<Cost, EdgeList>> min_cost_flow_potentials(std::size_t n, EdgeList const &edges, std::vector<detail::flow_t<Flow, EdgeList>> const &edge_flow)` | opt-in dual certificate for a cost-optimal flow |

The detail aliases in the declarations mean the selected F and C above.
All entries are runtime APIs: residual construction and the simplex engine are
not constexpr. Assignment has a constexpr specialized solver.

```cpp
template<signed_flow_value Flow, signed_flow_value Cost>
struct min_cost_flow_result {
    Flow value{};
    Cost cost{};
    std::vector<Flow> edge_flow;
};
```

`value` is source-to-sink value for maximum flow, and the sum of positive
original supplies for feasible flow. `cost` is the input-order sum of
`edge_flow[i]*cost(edges[i])`. The owned witness follows input iteration order,
including loops and parallel arcs; no input storage is changed or retained.
Optimal witnesses need not be unique, and no tie order is promised.

The edge vocabulary comes from `atl/graph/concepts.hpp` and
`atl/graph/max_flow.hpp`: `flow_arc<Capacity,Cost>{from,to,capacity,cost}` and
`bounded_flow_arc<Capacity,Cost>{from,to,lower,capacity,cost}`.
Plain edges have lower bound zero. The supply vector is taken by value and reused;
pass `std::move(b)` to avoid a copy. Positive b is supply, negative b is demand.

\include min-cost-flow/supplies.cpp

Expected stdout:
\include min-cost-flow/supplies.out

The dual satisfies `cost(a)+p[tail(a)]-p[head(a)] >= 0` for every residual arc.
Forward residual capacity is `capacity-flow`; backward capacity is `flow-lower`.
Bounds, conservation and this inequality prove minimum cost for the given
supplies. Maximum value additionally needs a maximum-flow or cut check, unless
the requested limit binds. The certificate excludes the solver's closure arc;
it certifies the returned value, rather than optimizing value again.

## Complexity

The primal network simplex uses O(n+m) heap memory. Each pivot walks a tree
cycle and a side of a tree cut in O(n); block pricing can scan O(m) arcs to
find an improving entry. This pivot rule has no polynomial bound on the number
of pivots. The certificate uses an O(nm+n+m) worst-case queue Bellman-Ford pass
and O(n+m) storage. All graph walks use heap queues or explicit paths, with
O(1) call stack even on million-vertex paths. Allocation failures propagate.

## Preconditions

Asserted with `ATL_ASSERT`:

- n < `none-1`, endpoints in [0,n), distinct valid source and sink for maximum
  flow, and a nonnegative limit. `none` never names a vertex.
- Capacities are nonnegative; bounded inputs require `0 <= lower <= capacity`.
  Supply vectors have length n. The feasible-flow solver rejects negative lower bounds. The certificate also
  accepts negative lower bounds when capacities are nonnegative and both
  residual differences fit F.
- The simplex has at most `UINT32_MAX-n` real arcs, including the maximum-flow
  closure arc. The certificate has at most `UINT32_MAX/2` input edges.
- For a simplex whose real arcs have largest absolute cost D, the checked
  sufficient cost bound is `D < max(C)/5/(n+1)` using integer division.
  Demand artificial arcs cost `(n+1)*(D+1)`; supply and zero-supply
  artificial arcs cost zero. Potentials and reduced costs fit
  under this bound. A cost cannot be the lowest representable C.
- Maximum flow adds a closure arc of reward `n*max|input cost|+1`, also checked
  without overflowing. Apply the simplex bound to this enlarged D: internal
  cost headroom is of order n² times the largest input cost. Feasible flow
  needs order n times its largest cost.
- Partial supply sums, total positive supply, each lower-bound supply adjustment,
  negated adjusted demand, every objective product and every partial objective
  sum must fit their selected types; checks precede those operations.

Documented-only: conversions to F and C are exact, including every returned edge flow
converted to C for the objective; values and every intermediate
are finite and exactly representable. All vector lengths fit their `max_size`.
Widen C for objective sums as well as potentials: a sufficient objective bound
is `sum capacity(e)*abs(cost(e)) <= max(C)`. F must cover every individual
capacity and adjusted supply magnitude. The source capacity sum is saturated
at the requested limit, so multiple large source capacities need not sum in F.
The artificial capacity is `max(F)`, rather than a smaller pseudo-infinity.

For the certificate, `(n+1)*max|cost|` must fit C, including relaxation
candidates; evaluating the dual inequality externally needs up to
`(2n+1)*max|cost|`. The residual must have no negative-cost cycle; a widened
pop-count bound asserts on violations. Calling the certificate on arbitrary
suboptimal flows is outside its contract. No floating tolerance is used;
scaled integers give exact certificates most directly.

## Measured performance

`benchmarks/graph/min_cost_flow.cpp` races threaded network simplex against
SPFA SSP, Johnson-Dijkstra SSP, zkw admissible-subgraph DFS, capacity scaling,
and cost scaling with and without global price updates. Separate loops compare
solver cores and measure the residual certificate. The experimental struct/flat
pricing and adjacency-tree cores retain the earlier pivot rule, so comparisons
with the current library also include pricing and initialization differences.
Samples measure complete operations with their local working-storage allocation.
The archived tables below describe the implementation at their recorded dates.

Separate measurements isolate the solver core and certificate. The isolated rows report those costs directly, without
subtracting independently measured minima.

### External comparison

The standard families also compare LEMON `NetworkSimplex`, `CostScaling`
and `CapacityScaling`, OR-Tools `SimpleMinCostFlow`, and Boost Graph
`successive_shortest_path_nonnegative_weights` / `cycle_canceling` where
serial GCC 15 Release pilots keep one solve within
`max(2 x the slowest atl library row, 1 second)` on that family. Every vendor
uses this cutoff; permanent exclusions print the family, method and generic
reason in an `ATL_BENCH_SKIP` line. Cycle-canceling remains available in the
adapter correctness checks. The comparison uses LEMON 1.3.1, Boost 1.83.0 and OR-Tools
9.15; each adapter reports its linked version. Each timed external row builds
its native graph from the same arcs and terminals inside timing, as the library
rows build their residual network (after the common supply reduction).
Fixed-supply APIs receive the original total positive supply. The row
`library given the flow value` solves that same fixed s-t supply problem with
`min_cost_feasible_flow`, so it is the like-for-like library row for them;
`library` solves min-cost max-flow without knowing the value. Each
external result must match the library's flow value and minimum cost. Every timed row also
prints an untimed peak extra live allocation census and allocation count,
including the native or residual graph built by the row. Server comparison numbers will come from
the CI record. ACL is not wired into the benchmark build or image.

### Standard families

`benchmarks/graph/inputs.hpp` independently implements these distributions.
The standard cases time complete solvers only: library (also given the flow value), SPFA, Dijkstra, zkw,
capacity scaling, cost scaling, cost scaling with price updates and partial-augment
cost scaling, subject to
the family-specific pilot exclusions below. They check every retained solver's
flow value and cost; the older shapes retain their core and certificate rows.
Supply problems are reduced to a common source/sink network outside timing, using zero-cost
arcs of capacity equal to each supply or demand. The original prescribed-supply
problem is also checked with `min_cost_feasible_flow`. Reported sizes below
precede this reduction, which adds two vertices and one arc per nonzero supply.
Use `--benchmark-samples 10`, as in the benchmark's header comment.

| family | parameters | vertices | arcs |
|---|---|---:|---:|
| NETGEN-8 | n=131072, s=t=362, total supply=362000 | 131072 | 1048576 |
| GOTO-8 | n=65536, m=8n, cap=1000, cost=10000 | 65536 | 524288 |
| GRID-LONG | height=16, width=8192, cap=1000, cost=10000 | 131074 | 253968 |
| GRID-WIDE | height=8192, width=16, cap=1000, cost=10000 | 131074 | 270320 |

These sizes follow the LEMON studies' power-of-two progressions, using seed
13502460 (seed a), one instance per family. NETGEN and GOTO keep m=8n;
GRID-LONG keeps height=16 and grows width=N/16, while GRID-WIDE transposes it.
The 20-minute budget covers the entire binary, including the older cases,
generation, supply reduction and correctness checks.

Serial Release pilots retain the partial-augment contender on a family only
when one solve stays within `max(2 x the slowest atl library row, 1 second)`.
Generation and the common supply reduction are outside the solve timer.
Every excluded row prints `ATL_BENCH_SKIP` with a generic reason; local
measurements belong in the work report rather than this reference.

| family | omitted experimental contenders |
|---|---|
| NETGEN-8 | SPFA, Dijkstra, zkw, capacity scaling, basic cost scaling |
| GOTO-8 | SPFA, Dijkstra, zkw, capacity scaling, basic cost scaling, price update |
| GRID-LONG | basic cost scaling |
| GRID-WIDE | all experimental contenders, including partial augment |

NETGEN and both grids reach the top of the requested vertex range. GOTO uses
n=65536 to keep the complete benchmark practical. No family falls below 2^14
vertices, and sample counts are global, with no per-case overrides. The
partial-augment contender is retained on NETGEN, GOTO and GRID-LONG.

AMD EPYC-Milan (4 dedicated vCPU), x86-64 Linux,
GCC 15.2.0, RelWithDebInfo, assertions off, 2026-12-08, commit 5ce13b1.
Flags: `-O2 -g -DNDEBUG -std=c++23` (plain), `-march=native -O2 -g -DNDEBUG -std=c++23`
(native column). Minimum of the per-run means, milliseconds; 3 runs of 25 samples per row.
The fastest value in each row is bold; n/a marks a contender omitted on that family.

| family | library | by spfa | by dijkstra | by zkw | by capacity scaling | by cost scaling price update | native library ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| NETGEN-8 | 13726 | n/a | n/a | n/a | n/a | **8786** | 12966 |
| GOTO-8 | **37396** | n/a | n/a | n/a | n/a | n/a | 37004 |
| GRID-LONG | 7810 | **327** | 426 | 458 | 485 | 3346 | 8373 |
| GRID-WIDE | **468** | n/a | n/a | n/a | n/a | n/a | 460 |

Observations. On GRID-LONG the default network simplex (7810 ms) is about 24 times
slower than successive shortest paths with SPFA (327 ms); Dijkstra, zkw and capacity
scaling take 426 to 485 ms, and cost scaling with price update 3346 ms. The same
simplex solves the transposed GRID-WIDE in 468 ms. On NETGEN-8 cost scaling with
price update (8786 ms) is faster than the default (13726 ms), about 1.6 times.
The slowdown on GRID-LONG is a known limitation of the default solver. Native
`library` times are within 6% of the plain times on the other three families and
7.2% slower on GRID-LONG (8373 against 7810 ms).

NETGEN credits Klingman, Napier and Stutz (1974). The Kiraly–Kovacs NETGEN-8
settings use pure sources/sinks, 100% capacitated arcs and 100% high-cost
skeleton arcs. Shuffled transshipment nodes form source chains (60% assigned
round-robin, 40% to random sources); random chain-to-sink branches distribute
supplies. Skeleton costs are 10000 and capacities equal the originating
source's supply, which can exceed 1000. This follows the source-code rule;
extra arcs use capacities uniform in [1,1000] and costs in [1,10000]. Distinct
heads exclude pure sources and self-arcs; pure sinks have no outgoing arcs.
The generator also accepts other arc budgets and total supplies for SR, DEG
and LO settings, although those are not additional timed cases.

GOTO acknowledges Andrew V. Goldberg, copyright 1991, whose generator permits
use subject to proper acknowledgment. The torus has long x-direction arcs
with geometrically decreasing capacities and costs in [0,10000), short cheap
y-direction arcs and chords with costs in [0,8), split x-wrap arcs at the
terminals, and a high-capacity feasibility snake. It retains the original
10⁸-modulus RNG and upper-exclusive random bounds. Non-cube sizes can
include an extra-vertex path; this path is covered by the generator tests.

The report leaves the exact shape/degree loops and extra-node chord selection
unclear. The chosen interpretation grows x then y from a cube base, increases
squared x/y degrees then individual degrees, and includes split wraps and the
snake in the requested arc budget; with extra vertices, chords touch an extra
vertex and choose a random direction. These details are documented assumptions,
not a claim of archived-output identity. The cap/cost argument-order discrepancy
between LEMON's scripts and the archived generator remains unverified: this
race follows the papers' cap=1000, cost=10000. NETGEN and GRIDGRAPH use
`std::mt19937_64` rather than their original random streams.

GRIDGRAPH credits Mauricio Resende and Geraldo Veiga. Right/down grid arcs
have capacities in [1,1000] (the positive-capacity `ggraph1.f` variant) and costs
in [0,10000]; zero-cost terminal arcs have a finite bound of height*1000,
which covers a cut between columns. Supply is the computed maximum flow. The report
read the Fortran header, leaving execution details unverified; we implement
that stated topology and distribution. Width must be at least two so the
horizontal-cut bound applies.

Sources: [DIMACS network generators](https://archive.dimacs.rutgers.edu/pub/netflow/generators/network/),
[LEMON minimum-cost-flow data and parameter scripts](https://lemon.cs.elte.hu/trac/lemon/wiki/MinCostFlowData),
Kiraly and Kovacs, *Efficient implementations of minimum-cost flow algorithms*
([2012](https://arxiv.org/abs/1207.6381)), and Kovacs, *Minimum-cost flow
algorithms: an experimental evaluation* ([2015 technical report](https://egres.elte.hu/tr/egres-13-04.pdf)).
No original generator code is copied. Existing recorded tables follow.

### Plain -O2

AMD EPYC-Milan (4 dedicated vCPU), x86-64 Linux,
GCC 15.2.0, RelWithDebInfo, assertions off, 2026-11-25.
Flags: `-O2 -g -DNDEBUG -std=c++23` (plain),
`-march=native -O2 -g -DNDEBUG -std=c++23` (native).
Minimum of the per-run means, milliseconds; 5 runs of 25 samples per row.

| contender | random 2e4/1.2e5 | assignment 300² | grid 80² | parallel paths 4e3 | negative DAG 60×40 |
|---|---|---|---|---|---|
| library | 36.7 | 6.2 | 49.5 | 2.1 | 45.5 |
| by cost scaling price update | 57.3 | 19.5 | 132 | 4 | 51.1 |
| by cost scaling | 407 | 24.6 | 494 | 1.3 | 97.6 |
| by capacity scaling | 3180 | 59.3 | 194 | 557 | 363 |
| by dijkstra | 187 | 76 | 604 | 544 | 216 |
| by zkw | 278 | 72.8 | 709 | 707 | 283 |
| by spfa | 181 | 80.2 | 1690 | 70.3 | 248 |

### -O2 -march=native

AMD EPYC-Milan (4 dedicated vCPU), x86-64 Linux,
GCC 15.2.0, RelWithDebInfo, assertions off, 2026-11-25.
Flags: `-O2 -g -DNDEBUG -std=c++23` (plain),
`-march=native -O2 -g -DNDEBUG -std=c++23` (native).
Minimum of the per-run means, milliseconds; 5 runs of 25 samples per row.

| contender | random 2e4/1.2e5 | assignment 300² | grid 80² | parallel paths 4e3 | negative DAG 60×40 |
|---|---|---|---|---|---|
| library | 36.4 | 6.3 | 51.3 | 2 | 46.6 |
| by cost scaling price update | 65.4 | 18.2 | 145 | 3.8 | 57.7 |
| by cost scaling | 465 | 25.2 | 507 | 1.1 | 110 |
| by capacity scaling | 3640 | 60.4 | 225 | 640 | 437 |
| by dijkstra | 207 | 81.7 | 702 | 517 | 257 |
| by zkw | 294 | 65.5 | 787 | 650 | 318 |
| by spfa | 211 | 67.4 | 1890 | 61.7 | 294 |

### Isolated operations, plain -O2

AMD EPYC-Milan (4 dedicated vCPU), x86-64 Linux,
GCC 15.2.0, RelWithDebInfo, assertions off, 2026-11-25.
Flags: `-O2 -g -DNDEBUG -std=c++23` (plain),
`-march=native -O2 -g -DNDEBUG -std=c++23` (native).
Minimum of the per-run means, milliseconds; 5 runs of 25 samples per row.

| operation | random 2e4/1.2e5 | assignment 300² | grid 80² | paths 4e3 | negative DAG | random 5e4/3e5 |
|---|---|---|---|---|---|---|
| simplex core library | 36.4 | 6.1 | 49.4 | 2 | 45.5 | 160 |
| simplex core by adjacency | 51.6 | 8.6 | 91 | 3.1 | 89.6 | 237 |
| certificate | 14.8 | 1.8 | 23.1 | 0.106 | 1.7 | — |
| library complete workload | — | — | — | — | — | 164 |

### Isolated operations, -O2 -march=native

AMD EPYC-Milan (4 dedicated vCPU), x86-64 Linux,
GCC 15.2.0, RelWithDebInfo, assertions off, 2026-11-25.
Flags: `-O2 -g -DNDEBUG -std=c++23` (plain),
`-march=native -O2 -g -DNDEBUG -std=c++23` (native).
Minimum of the per-run means, milliseconds; 5 runs of 25 samples per row.

| operation | random 2e4/1.2e5 | assignment 300² | grid 80² | paths 4e3 | negative DAG | random 5e4/3e5 |
|---|---|---|---|---|---|---|
| simplex core library | 35.8 | 6.2 | 51.2 | 2 | 46.8 | 144 |
| simplex core by struct arcs | 36.6 | 6.2 | 50.9 | 2.1 | 46.5 | 144 |
| simplex core by flat arcs | 35.5 | 6.2 | 52.2 | 2 | 47.3 | 144 |
| simplex core by adjacency | 49.9 | 8.7 | 88.9 | 3.1 | 88.2 | 218 |
| certificate | 15.6 | 1.5 | 25.6 | 0.093 | 1.9 | — |
| library complete workload | — | — | — | — | — | 143 |

The library wins four of the five complete-workload shapes in both modes.
It loses parallel paths to cost scaling without price updates (2.1/2
versus 1.3/1.1 ms).
Global price updates improve cost scaling on random, assignment, grid and DAG
inputs, while adding work on parallel paths. Early Dijkstra termination avoids
labels beyond the sink; capacity scaling pushes the full bottleneck, using its
threshold only for eligibility. Parallel paths expose the augmentation count
of the SSP family. Threaded subtree walks beat adjacency traversal on every isolated shape.
Arc layout has no uniform winner: native the library loses the grid to
struct arcs (51.2 versus 50.9 ms) and random input to flat arcs
(35.8 versus 35.5 ms), while beating those contenders on other shapes.

The isolated plain library core row varies between runs on several shapes
(spread up to 1.70x); those minima alone do not establish stable core-layout
rankings.

## Pitfalls and notes

The experimental header `atl/experimental/graph/min_cost_flow_variants.hpp`
provides `min_cost_max_flow_by_spfa`, `min_cost_max_flow_by_dijkstra`,
`min_cost_max_flow_by_zkw`, `min_cost_max_flow_by_cost_scaling` and
`min_cost_max_flow_by_cost_scaling_price_update`. They share the maximum-flow
entry's template defaults, arguments and witness. SPFA is the readable oracle;
all contenders are cross-checked for value and cost. The oracle and both public
scaling implementations also receive primal and dual checks in tests.

SSP and zkw require no negative-cost input cycles. Basic and price-update
experimental cost scaling retain their no-negative-cycle precondition. Both
public scaling functions support arbitrary signed costs and negative cycles.
All experimental intermediate arithmetic must fit its types: F covers
incident-capacity excesses and injected supply; C covers path sums, reduced
costs, potentials, each objective product and sum. Experimental cost scaling
forms `abs((n+1)*cost)`, epsilon-scaled labels and price shifts. Exact epsilon
scaling needs integer-valued costs. It also inherits `max_flow_value`'s
n < 2³¹ and source-capacity sum bounds. All experimental residuals have at most
UINT32_MAX/2 edges. These bounds can exceed those of the library solver.
No contender recurses per vertex.

Parallel arcs model convex piecewise costs; fixed divergence models flow repair.
Bounded maximum flow can be expressed by a closure arc of cost -1, but the
costless lower-bound reductions avoid simplex overhead on large instances.
A subtree walk can dominate at tens of thousands of vertices.

## How it works

The primal network simplex keeps a strongly feasible spanning tree rooted at
an artificial vertex. Cyclic pricing selects the most-violating real arc in a
block of `max(10, floor(sqrt(m)))` arcs. Source groups are interleaved across the
scan to spread pricing candidates. Flat arrays store endpoints, capacities,
flows and costs; a permutation restores the input-order witness.

The induced cycle is pushed until the last blocking arc from the apex leaves.
Asymmetric blocking ties preserve strong feasibility and prevent degenerate
cycling. Zero-flow pivots skip flow updates. Each subtree is a contiguous
preorder thread segment with a stored size and final vertex. Reattachment
splices segments using heap-backed stem arrays. Potentials shift by a constant
on the smaller side of the cut when the shift is within the artificial-cost
bound; larger shifts update the detached subtree. A bounded common offset,
occasionally removed by rebasing all potentials, keeps the original arithmetic
guarantees while allowing either side to be updated.

Supply and zero-supply artificial arcs cost zero. Demand artificial arcs cost
more than every real simple path, so feasible supplies eliminate all artificial
flow. Artificial arcs can leave the tree but are excluded from pricing.
Lower bounds shift supplies, then get added to the returned witness. Maximum flow adds a sink-to-source reward arc that makes
every augmenting path profitable; finite input capacities bound the optimum,
including profitable cycles. The separate Bellman-Ford pass builds bounded
potentials from a virtual source adjacent to every vertex. Feasibility and
nonnegative residual reduced costs give the LP duality certificate.

Reference: Ahuja, Magnanti and Orlin, 1993, *Network Flows*, chapter 11;
Goldberg, 1997, *An Efficient Implementation of a Scaling Minimum-Cost Flow Algorithm*.

## Cost scaling

`atl::graph::min_cost_max_flow_by_cost_scaling` has the
same arguments and owned result as `min_cost_max_flow`. It fixes the value
with a max-flow pass and then optimizes the residual cost. A broad zero-cost
region around the source uses a feasible max-flow witness; otherwise a
value-only preflow pass supplies the first refinement.

The residual graph groups original outgoing arcs before incoming reverse
arcs. Internal vertex numbering makes the FIFO scans traverse arrays forwards;
input indices preserve the output witness order. Costs are scaled by
`16*(n+1)`. Epsilon starts at the largest scaled cost divided by thirty-two
(clamped to one) and decreases by a factor of sixteen. The size of the
zero-cost source region controls the interval between global price updates.
No policy parameters are exposed.

Each ordinary refinement saturates negative reduced-cost residual arcs and
repairs the resulting excesses. FIFO active vertices search admissible paths
of at most four arcs before moving flow; local relabels backtrack along the
unfinished path. Global price updates search backwards from deficits with
intrusive distance buckets and stop once every active vertex is settled.
A bounded topological price refinement ranks the negative residual DAG and
propagates price changes in descending buckets. It can lower epsilon without
changing the feasible flow; unsuccessful attempts restore prices and fall
back to ordinary refinement.

Global updates maintain reduced scaled costs strictly above `-2*epsilon`.
Once epsilon is at most eight, any simple residual cycle has cost greater
than `-16*n`; a negative cycle would cost at most `-16*(n+1)`. Thus the
feasible flow is exactly optimal, including disconnected negative cycles.
Parallel arcs, zero capacities, self-loops and zero limits are supported.
Source and sink must be distinct. Certify the witness separately with
`min_cost_flow_potentials`.

Prices have a fixed drift budget. A refinement attempt that would exceed it
falls back to flow repair. Global updates conditionally normalize only vertices without a residual
path to a deficit, preserving every price in the deficit-reachable region.
Phase endings can normalize all prices before the next refinement. Both use a
multi-source Dijkstra on residual costs plus `2*epsilon-1`. This preserves the strict integer reduced-cost invariant and
bounds even vertices without a residual path to a deficit. Normalization uses
`O(n)` temporary storage and `O((n+m) log n)` time when the guard fires.

These are independently implemented cost-scaling ideas studied in LEMON
1.3.1's `CostScaling` (Boost Software License), whose default is four-edge
`PARTIAL_AUGMENT` with alpha sixteen. The older push-relabel contenders and
their row names remain available.

Costs require an integer computation type (a constraint and static assertion).
Conversions must be exact. The extra source must meet `max_flow`'s vertex
bound; per-vertex saturation sums, injected supply and excess arithmetic must
fit Flow. Both max-flow paths use an extra source arc of capacity limit, so
their initial preflow does not sum the original source's capacities.
For nonzero costs the sufficient bound `128*(n+1)^2*(max|cost|+1)` must fit
Cost; its assertion uses division before multiplication. When every cost is
zero, the feasible max-flow witness is already optimal and is returned before
the cost-scaling size checks. For every input edge, `capacity(e)*|cost(e)|`
and the sum of these nonnegative products must fit Cost, covering all possible
optimal witnesses and input-order objective sums. Arithmetic is checked before
evaluation with `ATL_ASSERT`. The bucket allocation count must
fit `size_t`. Storage is `O(n+m)` on the heap, with a constant call stack.
Standard-family rows check exact value and cost against the library and retain
contenders only under the documented one-solve pilot cutoff.

## Capacity scaling

`atl::graph::min_cost_max_flow_by_capacity_scaling` uses a capacity
threshold to route excesses to deficits in a residual circulation. A
sink-to-source closure arc has capacity bounded by the requested limit and
the source's outgoing capacity. Its reward `n*max|input cost|+1` exceeds the
cost of any simple source-to-sink path, so minimizing circulation cost first
maximizes flow value. The returned objective excludes the closure, and the
owned per-edge witness follows input order, including parallel arcs and loops.

Before the terminal phase, every negative-cost input arc is saturated.
Its reverse residual has positive cost, leaving nonnegative residual costs.
Checked incoming and outgoing saturation sums define vertex excesses and
deficits. The same scaling phases route them to restore a feasible circulation;
at the unit threshold all residual reduced costs are nonnegative, proving that
this circulation is optimal. Negative cycles, including disconnected ones and
self-loops, are therefore optimized even with a zero limit. The terminal phase
reuses these potentials on a residual with no negative cycles. Nonnegative
inputs skip this initialization, with negative-cost detection folded into the
ordinary input scan.

The terminal phase's initial delta is the largest power of two no greater than both the
largest original capacity and the closure capacity. The closure starts fully
used, creating source excess and sink deficit. Its return residual is hidden
until the unit phase: a failed coarse search retains supply for the next
threshold rather than cancelling it and forcing later phases to repair that
cancellation. At each phase the solver
saturates eligible negative-reduced-cost arcs, creating excesses and deficits.
Dijkstra searches arcs of residual capacity at least delta and stops when the
nearest eligible deficit reaches the heap top. It pushes the full path
bottleneck, then divides delta by four, ending with delta one. An explicit
deficit list prevents searches after all eligible deficits have disappeared.

The indexed binary heap stores one entry per queued vertex and supports
decrease-key. Only settled vertices receive potential updates, by their
shortest distance minus the target distance. This differs from the usual
clamped all-vertex update by a common offset and preserves the same reduced
costs. A fixed drift guard conditionally rebuilds feasible potentials with a
multi-source Dijkstra before a search. With closure reward `R=n*max|cost|+1`
and `B=2R`, searches start with potentials in `[-2B,0]`, use distances at most
`3B`, and leave potentials in `[-5B,0]`. Normalization returns potentials to
`[-B,0]`; all distance and reduced-cost intermediates fit within `6B`.
Heap and search storage are reused. Residual arrays group arcs by tail
and store reverse indices, giving O(n+m) heap storage and O(1) call stack.
The worst-case bound is O(n+m + m log(U+1) (m+n) log(n+1)), where U bounds
capacities. Each improving relaxation, including one from a parallel arc, can
cost O(log(n+1)) in the binary heap; O(n+m) initialization remains for empty
or zero-capacity inputs.
These ideas were studied in LEMON 1.3.1 CapacityScaling (Boost Software
License 1.0); the implementation is independent.

This function requires integer-valued capacities and flow limit, and an integer cost computation type. Every negative-cost
arc must have capacity strictly below `max(F)` (including self-loops and unused
arcs), and each vertex's incoming and outgoing saturated capacity sums must
separately fit F. These preconditions are asserted before overflowing arithmetic.
The sufficient bound `16*(n+1)*(max|cost|+1)` must fit C, checked by division
before multiplication. It covers the closure reward, distances, potentials,
and all reduced-cost arithmetic, including the initial negative-cost solve.
Per-vertex saturation sums, every excess and its negation must fit F.
For every input edge, `capacity(e)*|cost(e)|` and the sum of these nonnegative
products must fit C. Zero-cost cycles can remain saturated in the returned
optimal witness, so a small optimal objective alone is insufficient. Additions,
subtractions and products are checked before evaluation with `ATL_ASSERT`,
using the library's arithmetic helpers. Conversions must be exact, vector sizes
must fit, n is below `none-1`, and at most `UINT32_MAX/2` residual edge pairs
are admitted, including the closure. No template policy parameters are added.

## See also

- [Graph vocabulary](graph.md)
- [Maximum flow and lower bounds](max-flow.md)
- [Dense assignment](assignment.md)
- [128-bit integers](int128.md)
