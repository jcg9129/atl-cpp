# `atl::graph::bipartite_matching`

Maximum bipartite matching pairs vertices from two separate ranges. The same
header constructs minimum vertex covers, maximum independent sets, edge roles
across all maximum matchings, and path and chain partitions of DAGs with
maximum-antichain certificates. Use [assignment](assignment.md) for a dense
weighted matching and [maximum flow](max-flow.md) for capacity constraints.

```cpp
#include <atl/graph/bipartite_matching.hpp>
```

\include bipartite-matching/quick.cpp

Expected stdout:
\include bipartite-matching/quick.out

## API

Every entry is constexpr and returns owning storage. `EdgeList` satisfies
`edge_list`: a const forward range whose values and scanned references expose
`source(e)` and `target(e)` convertible to `vertex_id`. This accepts arrays,
spans, nonsized forward lists, generated edge values and endpoint proxies.
`arc<>{l, r}` uses **separate** left and right ranges, each starting at zero.
The input is neither modified nor retained. Parallel edges are permitted.

```cpp
struct bipartite_matching_result {
    std::size_t size = 0;
    std::vector<uint32> left_pair;
    std::vector<uint32> right_pair;
};
struct bipartite_vertex_set {
    std::size_t size = 0;
    std::vector<uint8> left;
    std::vector<uint8> right;
};
enum class matching_edge : uint8 { forbidden, allowed, mandatory };
```

`left_pair[l]` is the paired right vertex, `right_pair[r]` the paired left
vertex; `none` denotes unmatched. No particular maximum matching is promised
when several exist. A vertex set holds one 0/1 mask per side and its size.

All the following declarations have `template<edge_list EdgeList>`:

| constexpr declaration | result |
|---|---|
| `bipartite_matching_result bipartite_matching(std::size_t left, std::size_t right, EdgeList const &edges)` | maximum matching |
| `bipartite_vertex_set minimum_vertex_cover(std::size_t left, std::size_t right, EdgeList const &edges, bipartite_matching_result const &matching)` | a minimum cover, touching every edge |
| `bipartite_vertex_set maximum_independent_set(std::size_t left, std::size_t right, EdgeList const &edges, bipartite_matching_result const &matching)` | the cover's complement, with no edge inside |
| `std::vector<matching_edge> matching_edge_roles(std::size_t left, std::size_t right, EdgeList const &edges, bipartite_matching_result const &matching)` | one role per input edge in iteration order |
| `path_cover minimum_path_cover(std::size_t n, EdgeList const &edges)` | fewest vertex-disjoint paths along DAG edges |
| `chain_cover minimum_chain_cover(std::size_t n, EdgeList const &edges)` | fewest chains in DAG reachability, plus a maximum antichain |

Cover, independent-set and edge-role functions take the graph again plus a
**valid maximum** matching. Cover size equals matching size, and the independent
set has `left + right - matching.size` vertices. These are pay-per-use operations.
A role is `forbidden` in no maximum matching, `allowed` in some but not all,
or `mandatory` in every one. Parallel copies have separate roles: a matched
pair with interchangeable copies makes each copy allowed.

```cpp
struct path_cover {
    std::size_t count = 0;
    std::vector<uint32> next, prev;
    constexpr std::vector<std::vector<vertex_id>> paths() const;
};
struct chain_cover {
    std::size_t count = 0;
    std::vector<uint32> next, prev;
    std::vector<uint8> antichain;
    constexpr std::vector<std::vector<vertex_id>> chains() const;
};
```

`next` and `prev` are successor and predecessor links, with `none` at the ends.
`paths()` and `chains()` reconstruct owning lists in increasing start-vertex
order, each start to end. Path links use input edges; chain links may skip
vertices through reachability. Chain cover chooses between cancellation on the
original DAG and matching on its transitive closure. Its antichain mask contains
exactly `count` vertices and certifies optimality by Dilworth equality. Choices
among optimal partitions and antichains are unspecified on both branches.

\include bipartite-matching/dag.cpp

Expected stdout:
\include bipartite-matching/dag.out

## Complexity

Write L and R for the side counts, m for input edges, and q for closure edges.
With V=L+R, matching takes O(V + m sqrt(V)) worst-case time and O(V+m)
storage. Two independent resumable engines share the immutable CSR:

- A uses main's uncapped right-first auction, with FIFO bidder order,
  first-minimum tie selection and vertex-period global relabels. Half-distance
  storage preserves every decision of the uncapped auction.
- B uses left-first greedy initialization followed by textbook forward
  Hopcroft-Karp with a globally shortest free-right cutoff.

A runs alone for a fixed initial allowance S. If it remains unfinished, B
allocates its own matching, and the scheduler alternates B and A at a fixed
A:B work ratio r:1. Geometric slices grow by a fixed factor. These constants
are independent of adjacency, density, degree distribution and intermediate
matching progress. The first engine to finish supplies the result; no matching
or scratch is transferred between engines. B allocates its search scratch only
if greedy initialization fails to reach the cardinality limit or match every
nonisolated left. Its id list uses 32-bit vertex ids. Left ids are implicit
only when every left is nonisolated. If exactly one left is isolated, a
stored missing id maps active positions directly to vertex ids without visiting
that isolated row in a phase. For multiple isolated lefts, B stores their ids
instead of active ids when their count is at most a quarter of the active
count; sequential active positions skip these gaps.
The public CSR builder returns a single edge directly when its nonisolated
counts prove a cardinality bound of one.

A unit charges an edge inspection or a vertex, queue or stack operation,
including relabel initialization. Long rows reserve chunks outside the edge
loop. The first consecutive right bidders reserve an affordable CSR prefix
using offset differences, with resumable state only for its boundary row.
The reservation interval is bounded by the remaining units, so one-unit slices
require constant reservation work.
Every traversal and path flip has explicit persistent state and can
pause within a row or an augmenting path. Completion checks that need no work
are recognized before suspension. Allocation and initial array setup cost O(V),
separately from charged search work. The optional internal observer identifies
whether B started, the winning engine and charged work per slice. Greedy work
has its own hook; the legacy auction/relabel hook reports whole-row estimates,
while `engine_work` reports actual charged work. The public API has no
scheduler or algorithm policy parameters. All internal observer hooks must
return normally; throwing hooks do not have a recovery guarantee.

Let A and B also denote the charged work each engine needs alone. Apart from
initial array setup and final-slice rounding, total work is bounded by

```
min((1 + 1/r) A + S, (r + 1) B + S).
```

B runs first within each pair of slices. If B finishes, A has received at most
r times B's work plus its initial allowance. If A finishes, B is at most one
slice ahead of its proportional share. The explicit rounding term is at most
one final B slice; geometric growth bounds it by a constant fraction of prior
work plus the first slice and integer rounding. Thus the race preserves a
comparison to its standalone uncapped auction on every graph, including
families where both former capped racers needed many HK phases. This is a
charged-work statement; instruction comparisons with main also depend on
each engine's cost per unit.

A starts with exact zero labels, omitting the redundant relabel before any
bid, and relabels after each vertex-count period of queue pops. There is no
edge-work trigger, auction cap or HK handoff. Outside an in-progress global
relabel, labels are nondecreasing lower bounds on half the alternating
distance from free lefts; a finite stale label does not guarantee current
reachability. A shortest alternating path to a reachable left is simple and
traverses at most L-1 matched edges. Thus a half-distance lower bound at least
L proves unreachability. Labels are unsaturated: bidding selects the first
minimum finite label and raises it by one; a free left keeps label zero.
Finite labels at or above L remain eligible to preserve FIFO pops and relabel
timing. A completed relabel sets finite labels to at most L-1, and each of the
next L+R pops increases the largest finite label by at most one. Finite labels
therefore remain at most 2L+R-1. When 2L+R <= UINT32_MAX, labels use uint32
with UINT32_MAX as infinity; otherwise they use uint64 with UINT64_MAX as
infinity. Width selection happens outside search loops. During a suspended
global relabel, labels are partially initialized BFS workspace and the
lower-bound invariant need not hold. An unmatched right discarded because all
its neighbors have infinite labels cannot reach a free left. When the
free-right queue empties, no augmenting path remains. Reaching the minimum of
the two side counts and the edge count also proves maximum cardinality. The
public CSR construction counts nonisolated vertices during its existing prefix
sums and tightens that limit further. Closure matching obtains the same counts
while building its transpose. An engine with a zero cardinality limit
constructs only its result arrays. The terminal HK verification in main
therefore needs no augmentations and is unnecessary here. A reserves its left
queue at the first relabel, before changing relabel state. Allocation failure
preserves its completed bidding progress so that the engine can resume. Later
relabels reuse the queue, level and ring buffers. A alone has main's
conservative O(V²(V+m)) bound; the scheduler's worst-case bound comes from B.

B counts nonisolated lefts during greedy. With multiple isolated lefts, it
collects active ids or, for a dense active set, the smaller list of isolated
ids. With one isolated left, active positions skip its stored id; with none,
ids are implicit. Each phase visits only nonisolated lefts. It then runs
forward BFS and current-edge DFS. BFS stops at the globally shortest
free-right layer, and DFS augments exclusively at that terminal layer. There
is no permanent retirement or reverse reachability pass. Each phase finds a
maximal collection of vertex-disjoint shortest augmenting paths, so the
shortest length strictly increases. After O(sqrt(V)) phases, each augmenting
path uses Omega(sqrt(V)) vertices. The symmetric difference with a maximum
matching then contains only O(sqrt(V)) disjoint augmenting paths, so at most
that many more productive phases remain. Each phase scans edges a constant
number of times over at most m nonisolated lefts. The initial scans cost O(V).
Phase initialization and root selection visit only active lefts; skipping a
stored gap list also costs O(active), because the gap count is at most a
quarter of the active count. B consequently takes O(V + m sqrt(V)) time,
including greedy initialization. Since B receives a fixed positive work share
after a fixed prefix, the race has the same worst-case bound. Both engines use
O(V) scratch beyond the shared CSR. A owns two pair arrays, width-selected
half-distance labels, a deferred left queue and a right ring. B adds two
independent pair arrays and, only when HK is necessary, arrays for the
queue/stack, distances and current edges. Both engines use 16-bit queue
entries when all left ids fit below the 16-bit sentinel. B uses 16-bit
distances when L-1 or R is below that sentinel: a simple path to a reached
left uses at most min(L-1, R) matched edges. Other buffers retain 32-bit
entries. Current-edge offsets remain 32-bit. A 32-bit active-id or gap-id list
is added only when more than one left is isolated. Search loops use typed
views with no per-access representation selection. B's queue is sized for
nonisolated lefts; its id list uses the selected count. After the first
relabel and HK setup, subsequent phases require no allocations. Searches and
path flips use explicit heap stacks.

The three matching companions take O(L + R + m) time and storage. Path cover
takes O(n + m sqrt(n)) time. Reconstruction takes O(n) time and storage.

Chain cover dispatches using only the vertex and input edge counts. Closure
is selected when the input has at least n²/9 edges (about two ninths of all
vertex pairs, where the measured running times cross) and every possible
closure edge id fits 32 bits. Otherwise it uses cancellation. At those
densities the closure's storage stays within a constant factor of the input,
while cancellation's flow network needs more memory than the closure. Checking the counts takes O(1) time for sized
ranges and O(m) otherwise; it does not build the closure to select a branch.

The cancellation branch takes O(n² sqrt(m+n) + n(m+n)) conservative time and
O(n+m) heap storage. This includes O(m+n²) time for flow decomposition. It
avoids storing reachability, so a long chain still uses linear storage.

The closure branch takes conservative
O(n + m + (n+m) ceil(n/64) + q sqrt(n)) time and
O(n ceil(n/64) + m + q) heap storage. Materializing q closure edges is part of
the cost, even when the bitset computation is cheap. Matching stores both CSR
directions, with two uint32 targets per closure edge; the closure bitset is
released before constructing the transpose. The dispatch keeps long chains,
whose closure is quadratic in a sparse input, on the cancellation branch. All graph searches
use heap queues or explicit stacks, with O(1) call stack on million-vertex
paths. Allocation failures propagate.

The experimental header `atl/experimental/graph/chain_cover_variants.hpp`
retains `minimum_chain_cover_by_bounded_flow` for comparison in
`benchmarks/graph/dag_cover.cpp`. It uses `bounded_min_flow` on the original
DAG, returning the same partition and antichain contract with O(n+m) storage
and the cancellation branch's conservative time bound. Its stricter network
size bounds are documented in that header.

## Preconditions

Asserted under `ATL_ASSERT`:

- L and R are below `none` (UINT32_MAX), m is at most UINT32_MAX, and every
  source/target is in its respective range. Matching offsets are uint32.
- Matching companions check pair-array sizes. Cover construction checks that
  its cardinality equals the supplied matching's cardinality.
- Independent-set construction requires L+R to fit size_t.
- Edge roles require L+R+2 < UINT32_MAX and m+L+R < UINT32_MAX for their
  alternating residual CSR, including its source and sink.
- DAG covers require n < UINT32_MAX, m <= UINT32_MAX and valid endpoints.
  Kahn's algorithm checks acyclicity. The cancellation branch of chain cover
  additionally requires n < 2^30-1 and m+3n <= UINT32_MAX/2 for its split flow
  network. The closure branch runs only when n(n-1)/2, the most closure edges
  a DAG can have, fits its uint32 edge ids.

Documented only: iteration remains stable through a call, and a supplied
matching is valid, mutually consistent and maximum for that graph. Its size
field must agree with its pairs. The cover-size assertion detects a nonmaximum
**valid** matching; it does not validate arbitrary malformed arrays. Reconstruct
only unmodified links describing a partition. Auction relabel periods use
uint64; labels use unsaturated uint32 or uint64 half-distances, with the
width selected from the finite-label bound above. Bidding ignores only
infinite labels.
No arithmetic assumes 64-bit size_t. Graphs and results otherwise use their own owning vectors.

## Measured performance

The performance table is refreshed from server runs and recorded in the
round report; measured counts are not embedded in this guide.

`benchmarks/graph/bipartite_matching.cpp` measures complete matching,
including adjacency construction, against the standalone matching contenders
and a max-flow reduction. `benchmarks/graph/dag_cover.cpp` also isolates
matching on the closure's prebuilt CSR. Input order and which engine finishes
can affect performance even when cardinality is identical. Compare the same
operation and input across implementations; include allocation counts and
separate setup from matching when interpreting profiles.

## Pitfalls and notes

A raw-edge path cover and a reachability chain cover answer different questions;
a chain's consecutive vertices need not have a direct edge. Enumerating all
maximum antichains can require exponential output: n/2 disjoint two-vertex
chains already have 2^(n/2) maximum antichains. Per-vertex membership can be
checked by deleting that vertex and everything comparable to it, recomputing,
and comparing sizes.

`atl/experimental/graph/bipartite_matching_variants.hpp` contains
`bipartite_matching_by_hopcroft_karp`, `bipartite_matching_by_kuhn` and
`bipartite_matching_by_kuhn_passes`. Their parameters and result match the
library entry, with the same endpoint/count bounds and unspecified ties.
They are runtime contenders, use explicit DFS stacks, and take O(L+R+m)
storage. The Kuhn forms have O(L+R+Lm) worst-case time; the layered contender
takes O(L+R+m sqrt(L+R)) time. Tests use an independent unit-capacity
max_flow reduction and a simple augmenting-path oracle for cardinality,
certify pairs and covers, and classify edges by force/delete recomputation.

## How it works

Engine A queues free right vertices. Each bids for a minimum-level left
neighbor, steals its partner and raises that left half-distance by one. Exact levels
are periodically rebuilt from free left vertices. A finishes when its queue
empties or reaches its cardinality limit. Engine B starts with a left-first
greedy matching and runs forward HK from that independent seed, stopping BFS at the
shortest free-right layer and restricting explicit-stack augmentations to that
layer. A fixed work scheduler resumes the two engines until one finishes.
Adjacencies are stable CSR arrays in both directions.

An alternating BFS from free left vertices finds Z. The cover is L minus Z together
with R intersect Z; its complement is independent. Equality of the cover and
matching cardinalities certifies both. Edge roles use one SCC computation in
the alternating residual graph with source/sink arcs for free vertices. An
edge can change status exactly when its endpoints share an SCC; otherwise
its status is fixed by the supplied maximum matching.

Path cover splits each vertex into a left and right copy. A matching becomes
successor/predecessor links with n-matching.size paths. The closure branch of
chain cover applies that construction to transitive closure: bitset rows fill
in reverse topological order, skipping edges to targets already reached, then
emit a CSR shared by matching and cover. Vertices with both split copies
outside the cover form the maximum antichain.

The cancellation branch splits every vertex into an input and output copy,
with lower bound one on the split edge. Singleton paths give a feasible
covering flow. One `max_flow` call cancels flow from sink to source to minimize
the cover size. Decomposing the resulting integral flow into paths and keeping
each vertex on its first path gives a chain partition; skipped occurrences
preserve reachability. The minimum-flow cut's forward split edges give the
maximum antichain. No graph traversal recurses per vertex.

References: König (1931), “Graphen und Matrizen”; Dilworth (1950), “A
Decomposition Theorem for Partially Ordered Sets”; Hopcroft and Karp (1973),
“An n^(5/2) Algorithm for Maximum Matchings in Bipartite Graphs”; Cherkassky,
Goldberg, Martin, Setubal and Stolfi (1998), “Augment or push: a computational
study of bipartite matching and unit-capacity flow algorithms”.

## See also

- [Graphs](graph.md): edge vocabulary and traversal.
- [Maximum flow](max-flow.md): capacity constraints and matching reductions.
- [Assignment](assignment.md): dense weighted matching.
- [Graph components](graph-components.md): SCC decomposition.
