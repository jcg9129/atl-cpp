# `atl::graph::max_flow`

Maximum flow routes capacity from a source to a sink and returns a feasible
per-edge witness with a minimum-cut certificate. Use `max_flow_value` when
only the value matters. `max_flow_compact` and `max_flow_compact_value`
opt into lower auxiliary memory with extra input accesses. Lower-bound wrappers solve circulations, supply/demand
feasibility and signed source-to-sink extremal flows without cost machinery.

```cpp
#include <atl/graph/max_flow.hpp>
```

\include max-flow/quick.cpp

Expected stdout:
\include max-flow/quick.out

## API

All entries are constexpr. `EdgeList` satisfies `capacitated_edge_list`: a
const forward range whose values and scanned references have endpoints and
capacities. `flow_arc<Capacity>{from, to, capacity}` is the canonical edge;
`bounded_flow_arc<Capacity>{from, to, lower, capacity}` adds bounds.
Accessors use named members or `graph_traits`; `capacity`, `lower` and `cost`
are distinct from path `weight`. Output positions follow input iteration
order, including parallel edges and loops. Input storage is neither modified
nor retained; returned vectors own their storage.

The network algorithms have template parameters
`template<typename Flow = void, capacitated_edge_list EdgeList>`.
`Flow = void` selects `capacity_t<EdgeList>`; an explicit type widens arithmetic.
The selected type F must satisfy `flow_value`, be semiregular, accept implicit
integer zero and be constructible from scanned capacities. Boolean F is
rejected because packed vector storage cannot provide ordinary F references. Plain entries reject lower bounds on
both value and reference types. Bounded entries also require
`signed_flow_value<F>` and construction from scanned lower bounds when present.
Signedness comes from `numeric_limits`, including software `atl::int128`.

| constexpr declaration | result and meaning |
|---|---|
| `auto max_flow(std::size_t n, EdgeList const &edges, vertex_id source, vertex_id sink)` | `max_flow_result<F>`; full witness and cut |
| `auto max_flow_compact(std::size_t n, EdgeList const &edges, vertex_id source, vertex_id sink)` | `max_flow_result<F>`; compact full witness and cut |
| `auto max_flow_compact_value(std::size_t n, EdgeList const &edges, vertex_id source, vertex_id sink)` | F; compact value without a witness |
| `auto max_flow_value(std::size_t n, EdgeList const &edges, vertex_id source, vertex_id sink)` | F; value without a witness |
| `auto feasible_flow(std::size_t n, EdgeList const &edges, std::vector<detail::flow_t<Flow, EdgeList>> b) -> std::optional<std::vector<detail::flow_t<Flow, EdgeList>>>` | flows with outgoing minus incoming flow equal to b[v]; nullopt if infeasible |
| `auto bounded_max_flow(std::size_t n, EdgeList const &edges, vertex_id source, vertex_id sink)` | `optional<max_flow_result<F>>`; maximum signed value |
| `auto bounded_min_flow(std::size_t n, EdgeList const &edges, vertex_id source, vertex_id sink)` | `optional<max_flow_result<F>>`; minimum signed value |

`detail::flow_t` in the supply parameter denotes the selected F described above.
The common result is:

```cpp
template<flow_value Flow>
struct max_flow_result {
    Flow value{};
    std::vector<Flow> edge_flow;
    std::vector<uint8> source_side;
};
```

For plain flow, `source_side[v]` is 0 or 1 according to membership in the
source side of a minimum cut (no particular one). Callers needing a specific
cut can search the residual graph themselves, see `residual_capacity` below.
In particular, the returned set need not equal residual reachability from
the source. Feasibility plus saturated forward and empty backward edges
crossing this cut certify optimality. Minimum-cut edges are input edges leaving
this set. In the standard bipartite matching reduction, with unit capacities
on source-to-left, left-to-right and right-to-sink arcs, the left-to-right
edges carrying positive integral flow recover a matching. Positive flow can
also be decomposed into paths and cycles.

For bounded maximum flow the source set S certifies
`value = sum upper(S->T) - sum lower(T->S)`; for bounded minimum flow it certifies
`value = sum lower(S->T) - sum upper(T->S)`. Values can be negative: bounds can
force backward flow. A caller requiring nonnegative value checks it separately.

`feasible_flow` accepts ordinary edges with implicit lower bound zero. Positive
b[v] means supply, negative means demand; b=0 asks for a circulation. Unequal
total supply and demand returns nullopt. The vector b is taken by value and
reused; `std::move(b)` avoids its copy.

\include max-flow/bounds.cpp

Expected stdout:
\include max-flow/bounds.out

## Compact storage

`max_flow_compact` and `max_flow_compact_value` have the same numeric and graph
requirements as `max_flow` and `max_flow_value`, and additionally require a
random-access, sized **const** input range. Contiguous storage is unnecessary;
ranges returning edges by value are supported. The edge list and its underlying
data must remain valid and unchanged throughout the call. A temporary owning
range is safe for this synchronous call. The returned result owns all its
storage and retains no references to the input.

Compact mode keeps oriented edge ids and one flow per input edge. It reads
endpoints and capacities through those ids, without residual copies of heads,
capacities or mates, and moves the flow array into the result. This saves
auxiliary memory at the cost of extra input accesses, which can increase run
time depending on the edge representation and network. Both full-result forms
return feasible maximum flows and use a label-gap minimum-cut certificate;
value-only forms stop after the sink-directed preflow phase.

## Searching the residual graph

`residual_capacity(e, f, tail)` returns the residual capacity of edge e carrying
flow f in the direction whose tail is `tail`. Like the flow algorithms, its
optional `Flow` template parameter defaults to the edge capacity type. Specify
`residual_capacity<Flow>` when the flow witness uses a wider computation type.
Capacities and lower bounds are converted to that type before subtraction.
The helper takes constant time and storage.

- At `source(e)`, the result is `capacity(e) - f`.
- At `target(e)`, it is `f - lower(e)`, with zero for an absent lower bound.
- A self-loop selects the forward direction. Reachability searches can ignore
  loops, since they cannot discover another vertex.

The tail must be an endpoint (asserted), f must lie within the edge bounds, and
conversions and arithmetic must be exact and representable as for `max_flow`.
Member-based and `graph_traits` lower bounds are both supported.

This hand-written BFS constructs an incidence CSR containing both directions
of each input edge, with the input edge id as the stored weight. Searching
from the source after a feasible maximum flow produces the inclusion-smallest
source side among minimum cuts. The search costs O(n+m) time and heap storage.
The same residual traversal applies to bounded maximum flows; their cut value
subtracts incoming lower bounds as described above.

\include max-flow/residual.cpp

Expected stdout:
\include max-flow/residual.out

## Complexity

For n vertices and m input edges, plain entries take
O(n² sqrt(m) + nm + n) time and O(n+m) heap storage. The nm term dominates
only with more than n² edges, which takes parallel edges or self-loops: each
failed discharge pass rescans them. The lower-bound reductions
add two vertices and at most n supply arcs; their bound is
O((n+2)² sqrt(m+n) + (n+2)(m+n)). Feasibility uses one maximum-flow call;
bounded extremals use two. All traversals use heap queues or explicit paths,
with O(1) call stack even on million-vertex paths. Allocation failures propagate.

## Preconditions

Asserted under `ATL_ASSERT`:

- Plain flow has distinct source and sink below n, n < 2³¹, endpoints in [0,n),
  nonnegative capacities and m <= UINT32_MAX/2. `none` is never a valid vertex.
- The sum of non-loop source-outgoing capacities fits F. Preflow can collect
  this entire amount at one vertex, even when the maximum flow is tiny.
- Lower-bound entries have n < 2³¹-2, 0 <= lower <= capacity and valid endpoints.
  Feasibility requires b.size()==n. Partial supply sums, lower-bound supply
  adjustments, negated demands and the total positive adjusted supply fit F.
- Bounded extremals require `1 + sum capacity` to fit F. This bounds closure
  shortcuts, supply adjustments, residual capacities and final signed values.
- Each actual augmented network has at most UINT32_MAX/2 edges. Feasibility
  has at most m+n edges; bounded closure at most m+2+n, and augmentation 2m.
  Reservation arithmetic must also fit the receiving vector's max_size.

Documented-only: conversions to F are exact, arithmetic and `numeric_limits`
model bounded real values, and edge iteration remains stable through a call.
Floating capacities and intermediate values must be finite. No tolerance is
applied: exact certificates require exactly representable intermediate
additions and subtractions. A sufficient condition for binary floating plain
flow is a common power-of-two quantum q, with every capacity and the source
sum at most 2^digits quanta, and all values within the exponent range. The
double test exercises the 2^53 boundary in eighths. Dyadic inputs exceeding
that significand bound can round; use scaled integers and widen F when needed.

## Measured performance

`benchmarks/graph/max_flow.cpp` compares two-phase highest-label push-relabel
(HLPP), its value-only phase, their compact counterparts, Dinic, capacity-scaling
Dinic and ISAP. It also isolates direct versus reverse-arc debit, height-first versus capacity-first
BFS tests, and residual bucket grouping versus scatter. Each sample includes
construction and one complete operation on the named shape. Edmonds-Karp and
capacity-scaling Edmonds-Karp remain readable certifying test oracles; their
O(nm²+n+m) and O((n+m)m log(U+1)+n+m) bounds exclude them from timing at these sizes.

### External comparison

The standard families also compare LEMON `Preflow`, Boost Graph
`push_relabel_max_flow` and `boykov_kolmogorov_max_flow`, and OR-Tools
`GenericMaxFlow` on a static graph. Every vendor uses the same serial GCC 15
Release pilot cutoff: one solve must take at most
`max(2 x the slowest retained atl row, 1 second)` on that family. Permanent
exclusions print the family, method and measured reason in an `ATL_BENCH_SKIP`
line. The comparison uses LEMON 1.3.1, Boost 1.83.0 and OR-Tools
9.15; each adapter reports its linked version. Each timed external row builds
its native graph from the same arcs and terminals inside timing, as the library
rows build their residual graph, including the optional DTU input. Each
external result must match the library's flow value. Every timed row also
prints an untimed peak extra live allocation census and allocation count,
including the native or residual graph built by the row. The standard-family
tables below include these external rows. ACL is not wired into the benchmark build or image.

### Standard families

The shared independent generators in `benchmarks/graph/inputs.hpp` extend the
race without replacing the older shapes or rows. The library computes a reference
flow value before measurement; every retained contender is checked against it
before its timing. Each family uses one deterministic
seed, 13502460 (the deterministic killers and AK need none), and 0-based ids.
Use `--benchmark-samples 25` for a complete run. Standard families time only
`library`, `library value`, Dinic, capacity-scaling Dinic and ISAP, subject to
the family-specific pilot exclusions below. The older shapes retain all their
microbenchmark rows. The optional DTU case retains its existing rows and size.
Sizes follow the study progressions, with a 20-minute
budget for the entire binary, including construction and correctness checks.

| family | parameters | vertices | arcs |
|---|---|---:|---:|
| GENRMF-Long | a=32, b=1024, c1=1, c2=10000 | 1048576 | 5110784 |
| GENRMF-Wide | a=147, b=12, c1=1, c2=10000 | 259308 | 1267875 |
| Washington RLG-Long | mode 2, rows=64, levels=16384, cap=10000 | 1048578 | 3145664 |
| Washington RLG-Wide | mode 2, rows=8192, levels=64, cap=10000 | 524290 | 1564672 |
| Washington Line-Moderate | mode 6, rows=32768, cols=4, degree=91 | 131074 | 11910996 |
| Washington Dinic killer | mode 9, n=8388608 | 8388608 | 16777213 |
| Washington Goldberg killer | mode 10, k=4194304 | 12582915 | 16777217 |
| AK | k=32768 | 131078 | 196615 |
| AC complete acyclic | n=2048, increasing arc order | 2048 | 2096128 |
| DTU super-resolution | external `dtu-superres_graph.max` | 43522 | 742732 |

Local ARM64 pilots use GCC 15.2, `-O2 -g -DNDEBUG -std=c++23`, assertions off.
A contender is omitted only on a family where a solve exceeds 10 seconds or
20 times the fastest row. The library always stays; all retained rows are
checked against its flow value. Generator time is outside the pilot solve timer.

| family | omitted contenders | pilot evidence |
|---|---|---|
| GENRMF-Long | Dinic, scaling Dinic, ISAP | each exceeded 15 s; library 0.584 s |
| GENRMF-Wide | Dinic, scaling Dinic, ISAP | each exceeded 12 s; library 1.52 s |
| RLG-Long | Dinic, scaling Dinic, ISAP | each exceeded 12 s; library 0.285 s |
| RLG-Wide | Dinic, scaling Dinic, ISAP | each exceeded 12 s; library 1.34 s |
| Line-Moderate | scaling Dinic | exceeded 12 s; value-only HLPP 0.249 s |
| Dinic killer | Dinic, ISAP | each exceeded 12 s already at n=4194304 |
| Goldberg killer | Dinic, scaling Dinic, ISAP | each exceeded 12 s already at k=2097152 |
| AK | Dinic, scaling Dinic, ISAP | each exceeded 12 s; library 7.01 s |
| AC | scaling Dinic | 2.18 s versus Dinic's 0.079 s, over 20 times slower |

The full-run budget balances the families: GENRMF-Wide uses nominal N=2^18
instead of 2^19 (library/value pilots rise from 1.52/1.40 s to 4.12/4.08 s),
and RLG-Wide uses N=2^19 instead of 2^20 (1.34/1.26 s versus 4.86/4.16 s).
Line-Moderate uses N=2^17; the next N=2^18 setting has 33521660 arcs and
Dinic takes 8.87 s rather than 2.88 s. AK keeps k=32768, about 2^17 vertices.
The two Washington killers grow beyond the general target range until their
slowest retained solver exceeds 0.5 s: pilot library/value times are
0.664/0.502 s for the Dinic killer and 1.35/0.640 s for the Goldberg killer.
AC is the intentional dense exception to the vertex target. No generated sparse
standard family falls below 2^17 vertices, and no per-case sample overrides are used.

Intel Xeon Platinum 8358 (4 vCPU), x86-64 Linux, GCC 15.2.0, RelWithDebInfo,
assertions off, 2026-12-20, commit d2ad911. Flags: `-O2 -g -DNDEBUG -std=c++23`.
Minimum of the per-run means, milliseconds; 3 runs of 5 samples per row.
The fastest value in each row is bold; n/a marks a contender omitted on that family
(by the pilot cutoff, or not run for that family).

| family | library | library value | library compact | library compact value | by dinic | by capacity scaling dinic | by isap | LEMON Preflow | Boost push-relabel | Boost Boykov-Kolmogorov | OR-Tools |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GENRMF-Long | 905 | **765** | 873 | 772 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| GENRMF-Wide | 1671 | **1568** | 2192 | 2027 | n/a | n/a | n/a | n/a | n/a | n/a | 2919 |
| RLG-Long | 422 | 332 | 432 | **329** | n/a | n/a | n/a | n/a | 1766 | n/a | 864 |
| RLG-Wide | 1711 | **1624** | 2177 | 2105 | n/a | n/a | n/a | n/a | n/a | n/a | 2567 |
| Line-Moderate | 485 | 419 | **348** | 353 | 3292 | n/a | 1396 | 510 | 1274 | n/a | 667 |
| Dinic killer | 1140 | 1069 | 956 | 968 | n/a | **757** | n/a | 1213 | n/a | n/a | 1339 |
| Goldberg killer | 1449 | 1368 | **1316** | 1324 | n/a | n/a | n/a | n/a | n/a | n/a | 1662 |
| AK | 56.0 | **55.3** | 58.8 | 58.6 | n/a | n/a | n/a | 1315 | n/a | n/a | n/a |
| AC | 104 | 89.8 | 119 | 97.8 | **83.6** | n/a | 316 | 1228 | 223 | 283 | 171 |
| DTU super-resolution | 27.8 | 19.5 | 27.2 | **16.8** | 111 | 476 | 50.8 | 149 | 51.7 | 46.7 | 44.9 |

Peak extra live memory of the same rows, MB (untimed census, including the
graph each row builds):

| family | library | library value | library compact | library compact value | by dinic | by capacity scaling dinic | by isap | LEMON Preflow | Boost push-relabel | Boost Boykov-Kolmogorov | OR-Tools |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| GENRMF-Long | 238.5 | 234.3 | 133.2 | 132.1 | n/a | n/a | n/a | n/a | n/a | n/a | n/a |
| GENRMF-Wide | 59.2 | 58.1 | 33.0 | 32.7 | n/a | n/a | n/a | n/a | n/a | n/a | 40.9 |
| RLG-Long | 164.6 | 163.6 | 101.7 | 100.7 | n/a | n/a | n/a | n/a | 353.4 | n/a | 116.1 |
| RLG-Wide | 82.0 | 81.5 | 50.7 | 50.2 | n/a | n/a | n/a | n/a | n/a | n/a | 57.9 |
| Line-Moderate | 525.8 | 435.1 | 197.0 | 196.9 | 526.3 | n/a | 526.3 | 430.4 | 874.5 | n/a | 290.9 |
| Dinic killer | 1015.1 | 1006.7 | 679.5 | 671.1 | n/a | 914.4 | n/a | 991.0 | n/a | n/a | 791.7 |
| Goldberg killer | 1220.6 | 1208.0 | 885.0 | 872.5 | n/a | n/a | n/a | n/a | n/a | n/a | 1045.0 |
| AK | 13.5 | 13.4 | 9.6 | 9.4 | n/a | n/a | n/a | 12.6 | n/a | n/a | n/a |
| AC | 92.3 | 75.6 | 33.6 | 33.6 | 92.3 | n/a | 92.3 | 75.5 | 151.2 | 151.0 | 50.4 |
| DTU super-resolution | 33.2 | 28.8 | 14.0 | 14.0 | 33.4 | 33.4 | 33.4 | 27.3 | 58.7 | 55.1 | 19.6 |

Observations. The default `library` (full witness and cut) is faster than every
external solver on every family where one runs; its closest margins are LEMON on
Line-Moderate (485 against 510 ms) and on the Dinic killer (1140 against 1213 ms).
Its minimum cut is read from the push-relabel labels, so the complete result costs
little more than the value-only phase. Among the in-house solvers, capacity-scaling
Dinic wins the Dinic killer (757 ms) and Dinic wins AC (83.6 against 104 ms full,
89.8 value-only). `library compact` uses less peak memory than every other solver on
every family, including OR-Tools wherever it runs (for example Line-Moderate 197
against 291 MB, AC 33.6 against 50.4 MB), and is also the fastest complete solver on
Line-Moderate and the Goldberg killer; it is slower than `library` on GENRMF-Wide,
RLG-Wide and AC (and slightly on RLG-Long and AK), where reading capacities through
edge ids costs more than the memory it saves.

GENRMF follows Goldfarb and Grigoriadis (1988), with Tamas Badics's 1991
construction: square frames with bidirectional grid arcs of fixed capacity
10000a² and forward random-permutation arcs with capacities uniform in
[1,10000]. This follows the archived code; the CATS page reverses the two
capacity roles. For nominal N=2^x, Long uses a=round(N^(1/4)), b=round(sqrt(N));
Wide uses a=round(N^(2/5)), b=round(N^(1/5)). Rounding can change the vertex count.

Washington credits Richard Anderson's seminar students. RLG chooses three
distinct uniform targets in the next level, capacities in [1,10000], with
fixed terminal capacities 30000, following code rather than CATS's description.
Long keeps 64 vertices per level and grows the number of levels as N/64; Wide
transposes that shape. DIMACS Line-Moderate uses rows=N/4, cols=4 and
degree=round(sqrt(N)/4), chooses that many distinct forward offsets in
[1,4*degree], clips them at the sink, and uses capacities in [1,1000000] with
corrected CATS terminal capacities degree*1000000. Modes 9 and 10 respectively
stress Dinic and Goldberg's original push-relabel algorithm. AK credits Boris
Cherkassky and Andrew Goldberg (1994); its 4k+6 vertices, 6k+7 arcs and flow
value 2k+3 are checked against an independent oracle at small k. AC credits
G. Waissi and J. Setubal (1991), with capacities uniform in [1,1000000].

Sources: [DIMACS network generators](https://archive.dimacs.rutgers.edu/pub/netflow/generators/network/),
[DIMACS core experiments](https://archive.dimacs.rutgers.edu/pub/netflow/general-info/newcore.tex),
[CATS synthetic families (archived)](https://web.archive.org/web/20080828003922/http://www.avglab.com/andrew/CATS/maxflow_synthetic.htm),
and Chandran and Hochbaum, *A computational study of the pseudoflow and
push-relabel algorithms for the maximum flow problem* (2009). These are
independent distribution implementations; no original generator code is copied.
The random families use `std::mt19937_64`, without reproducing original streams.

The vision input is from Jensen, Jeppesen, Dahl and Dahl's
[DTU Min-Cut/Max-Flow Problem Instances for Benchmarking](https://doi.org/10.11583/DTU.17091101.v1)
(2021/22), licensed CC BY 4.0. It has 87040 terminal arcs and 655692 neighbour
arcs. Place the DIMACS file at `$ATL_BENCH_DATA/dtu-superres_graph.max`; the case
skips cleanly when the variable is unset or the file is missing/unreadable.
The reader preserves zero capacities and parallel arcs, translates 1-based
ids, accepts the DTU files' `a u v cap reverse_cap` lines (a nonzero reverse
capacity becomes its own arc; the header counts arc lines), and rejects malformed input. Data is not redistributed in the repository.
The tables below cover the older microbenchmark shapes.

### Plain -O2

Intel Xeon Platinum 8358 (4 vCPU), x86-64 Linux, GCC 15.2.0, RelWithDebInfo,
assertions off, 2026-12-20, commit d2ad911. Flags: `-O2 -g -DNDEBUG -std=c++23`.
Minimum of the per-run means, milliseconds; 3 runs of 5 samples per row.

| contender | random 1e5 / 5e5 | bipartite 2e4+2e4 | grid 300×300 | dense 2e3 / 4e5 | layered 200×50 |
|---|---|---|---|---|---|
| by dinic | 155 | 36.6 | 3126 | 28.7 | 1.7 |
| by capacity scaling dinic | 396 | 38.5 | 7624 | 269 | 1.8 |
| by isap | 49.7 | 30.1 | 1053 | 21.4 | 1.6 |
| library | 72.5 | 23.2 | 153 | 14.5 | 1.8 |
| library value | 58.3 | 21.0 | 150 | 13.1 | 1.7 |
| library compact | 84.0 | 26.5 | 177 | 12.5 | 1.5 |
| library compact value | 59.9 | 24.2 | 175 | 8.6 | 1.5 |
| by discharge order capacity first | 62.9 | 20.8 | 138 | 18.5 | 1.8 |
| by discharge order direct debit | 61.2 | 21.0 | 138 | 19.2 | 1.7 |
| by discharge order height first | 53.2 | 20.8 | 143 | 12.9 | 1.7 |
| by discharge order direct debit height first | 56.3 | 20.6 | 143 | 12.7 | 1.7 |
| residual library | 16.6 | 2.4 | 1.8 | 10.1 | 0.737 |
| residual by bucket grouping | 19.7 | 2.4 | 3.4 | 11.5 | 0.932 |

HLPP takes 153 ms on the grid versus ISAP's 1053 and Dinic's 3126 ms. The
library loses sparse random input to ISAP (72.5 versus 49.7 ms; the value-only
phase takes 58.3 ms) and layered input to ISAP (1.8 versus 1.6 ms, where
`library compact` also takes 1.5 ms). It wins bipartite (23.2 versus ISAP's 30.1 ms)
and dense input (14.5 versus 21.4 ms). Value-only HLPP saves the second phase and
witness construction. Capacity scaling wins none of these shapes; Dinic's phase
bound is already independent of capacity values.

The discharge-order variants sit within a few percent of each other on the grid
(138 to 143 ms); height-first BFS tests are faster than capacity-first on random
and dense input (53.2 versus 62.9 ms, 12.9 versus 18.5 ms). Bucket grouping loses
to library scatter on the grid (3.4 versus 1.8 ms) and on random input (19.7 versus
16.6 ms), and ties it on bipartite input. Sorting adjacency by target adds
construction work without an established end-to-end win here.

The native table below is an earlier record on a different machine (AMD EPYC-Milan,
4 dedicated vCPU, 2026-11-22, 5 runs of 25 samples); compare its rows with each other,
not with the plain table above.

### -O2 -march=native

AMD EPYC-Milan (4 dedicated vCPU), x86-64 Linux,
GCC 15.2.0, RelWithDebInfo, assertions off, 2026-11-22.
Flags: `-O2 -g -DNDEBUG -std=c++23` (plain),
`-march=native -O2 -g -DNDEBUG -std=c++23` (native).
Minimum of the per-run means, milliseconds; 5 runs of 25 samples per row.

| contender | random 1e5 / 5e5 | bipartite 2e4+2e4 | grid 300×300 | dense 2e3 / 4e5 | layered 200×50 |
|---|---|---|---|---|---|
| by dinic | 178 | 29.4 | 4250 | 23.1 | 0.999 |
| by capacity scaling dinic | 453 | 30.9 | 9440 | 218 | 1.1 |
| by isap | 51.7 | 26.2 | 1640 | 20.2 | 1 |
| library | 152 | 25.9 | 148 | 38.1 | 1.9 |
| library value | 96.4 | 21.9 | 137 | 20.7 | 1.2 |
| by discharge order capacity first | 95.7 | 23.1 | 134 | 19.8 | 1.2 |
| by discharge order direct debit | 88.7 | 21.5 | 135 | 19.3 | 1.2 |
| by discharge order height first | 86.3 | 23.1 | 130 | 9.3 | 1.1 |
| by discharge order direct debit height first | 82 | 21.4 | 130 | 9.2 | 1.1 |
| residual library | 12.3 | 0.866 | 1.3 | 6.6 | 0.338 |
| residual by bucket grouping | 14.3 | 1.3 | 2.2 | 11 | 0.639 |

## Pitfalls and notes

Give conceptual infinite capacities finite, representable bounds. Plain max
flow rejects lower-bounded edge types at compile time; use the wrappers rather
than discarding lower bounds. Cut membership is a certificate, not a promise
of a unique cut or a particular flow decomposition.

The experimental header `atl/experimental/graph/max_flow_variants.hpp` provides
`max_flow_by_edmonds_karp`, `max_flow_by_dinic`, `max_flow_by_isap`,
`max_flow_by_capacity_scaling_edmonds_karp` and
`max_flow_by_capacity_scaling_dinic`. They use the same function parameters and template defaults as `max_flow`,
return `max_flow_result<F>`, and support heap-backed paths. Scaling accepts integer flow types, including
portable 128-bit integers; a halving ladder has no floating-point meaning.
Non-scaling variants accept floating capacities under the arithmetic conditions
above. Their value accumulation must fit F; they do not saturate all source
arcs simultaneously.

## How it works

The residual stores each vertex's arcs contiguously in CSR order and uses an
explicit mate index for reverse capacities. HLPP saturates outgoing source
arcs, discharges the highest active vertex, and periodically rebuilds exact
sink distances with reverse-residual BFS. A circular discharge scan pushes
along admissible arcs while collecting a relabel target. Intrusive active
buckets and per-height gap lists avoid allocation in the hot loop; an empty
height band retires exactly the stranded vertices above it. A global relabel
runs per n local relabels. Highest-first order alone can send excess down a
chain one unit at a time when the chain sits above the vertices still feeding
it, which is quadratic on AK networks. So after every 16n highest-first
discharge attempts, a budget of n pops and height-cursor steps sweeps the
heights downward instead. A vertex relabeled during a sweep waits for the
next round, letting excess merge at the head of
such a chain. Runs that finish within the initial 16n attempts never sweep.

After the first phase, an empty height level k below n defines the cut:
vertices with height greater than k form its source side. Valid labels satisfy
h(v) <= h(w)+1 on every residual arc v->w, so no residual arc leaves this
side. The source has height n, the sink zero, and all nonterminal excess is
on the high side. Recovery stays inside that side and preserves cut-edge
flows; conservation then proves cut capacity equals the maximum value.
This uses the existing labels and gap lists without a separate source BFS.

If nonterminal excess remains, the second phase roots the same engine at
the source to drain it,
leaving a feasible witness. It first collects the vertices reachable in the
residual from the source or from any non-sink vertex still holding excess.
That region is
closed under residual reachability, so every path back to the source stays
inside it. The region is copied into a compact network, drained there and
copied back. Initializing the vertex map and scanning excess takes O(n) time
and storage; subsequent collection, copying and draining use the region and
its arc lists. When collecting it would scan more than an eighth of the arcs, the second phase runs over the whole network instead. Heights cap at n in both phases. `max_flow_value` ends with the first phase.

Lower bounds shift supplies by their forced divergence. A super-source and
super-sink reduce feasibility to saturating all positive adjusted supply.
Bounded extremals close the network with shortcuts in both directions, so
negative feasible values remain discoverable. They remove the shortcuts and
augment forward for a maximum or backward for a minimum; the augmentation
call's minimum-cut certificate provides the respective Gale-Hoffman cut equality.
Tests verify conservation,
bounds and cut equality and cross-check extremals with an independent cost
engine.

## See also

- [Min-cost flow](min-cost-flow.md) for costed capacities and prescribed supplies.

- [Graph vocabulary and representations](graph.md)
- [Matrices and matrix-tree counts](matrix.md)
- [128-bit integers](int128.md)
