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

- A uses a capped auction followed by forward Hopcroft-Karp with dead-region
  retirement.
- B uses left-first greedy initialization followed by textbook forward
  Hopcroft-Karp with a globally shortest free-right cutoff.

A runs alone for a fixed initial allowance of 6,000,000 work units. If it remains
unfinished, B allocates its own matching, and the scheduler alternates B and A
at a fixed A:B work ratio of 19:1. Slices start at 256 B units and grow by a
factor of approximately 9/8. These constants are independent of adjacency,
density, degree distribution, and intermediate matching progress. The first
engine to finish supplies the result; no matching or scratch is transferred
between engines. B allocates search scratch only if greedy initialization
fails to saturate a side.

A unit charges an edge inspection or a vertex, queue, or stack operation,
including relabel initialization. Long rows reserve chunks outside the edge
loop. Every traversal and path flip has explicit persistent state and can
pause within a row or an augmenting path. Allocation and initial array setup
cost O(V), separately from charged search work. The test-only observer can
identify whether B started, the winning engine, and charged work per slice.
The public API has no scheduler or algorithm policy parameters.

Let A and B also denote the work each engine would need in isolation and r
the fixed A:B ratio. Up to final-slice rounding, the scheduler spends at most
min((1+1/r)A + start, (r+1)B + start). B runs first within each pair of
slices: if B finishes, A has received at most r times B's completed work in
addition to its initial allowance. If A finishes, B is at most one slice
ahead of its proportional share. Geometric growth bounds this last slice by
a constant fraction of preceding work, plus the initial slice and integer
rounding. Including O(V) initial array setup, either engine has the claimed
worst-case bound, and interleaving preserves O(V + m sqrt(V)) time and
O(V+m) storage. This constant-factor bound does not promise a specific instruction ratio to the
faster standalone engine on every graph.

The auction has a row/relabel budget B=32(V+m): a bid costs its
right row's edge count, and each global relabel reserves V+m units for its
edge and vertex scans. A row or relabel that would exceed the remaining
budget is skipped and the current matching passes to Hopcroft-Karp.

Relabeling happens after either V queue pops or at least 2(V+m) bid-edge
inspections since the preceding relabel, whichever comes first. The work
threshold is checked between complete rows, so it can overshoot by at most
m. This guarantees that the first relabel and subsequent bidding fit within
the linear budget, even when a few expensive bidders dominate the queue.
A period without matching growth or bidder retirement does not cause a
handoff: bids can still advance along alternating paths, and the next
relabel can identify bidders that have become unreachable. The hard budget
bounds the total work even if such recovery repeatedly fails. Initial zero
labels are already exact for an empty matching, so the initial relabel is
skipped.

The auction costs O(V+m), including queue operations: every successful bid
inspects an edge, each right with an empty row is popped at most once, and
there are at most 32 global relabels.

The handoff keeps the current matching and discards vertices already certified
unreachable by infinite auction labels. Such labels remain valid even if the
last relabel preceded the final bid: subsequent bids select only finite-labeled
left vertices. This retirement applies to A only. B keeps its own greedy seed and
phase-local DFS failures; it performs no permanent dead-region retirement.

Each A HK phase runs forward BFS from every remaining free left and records the
**globally shortest** distance to a free right. BFS continues through the entire
reachable region so that pruning can also remove components that have finished.
A Boolean backward traversal of the existing transpose marks vertices in that
region that can reach a free right. This is a separate linear reachability pass;
it computes no reverse distances. Forward BFS alone does not distinguish an
individual dead root when other roots reach a free right. Only the forward
BFS distances guide the current-edge DFS, which augments exclusively at the
globally shortest terminal layer.

The intersection of the two reachable sets becomes the next active set.
A dead region contains only matched rights whose owners remain inside it.
An augmenting path cannot enter it and then escape to a free right, so a dead
free left remains dead. A vertex unreachable from all free lefts also remains
unreachable: augmentation changes owners only inside the reached region.
Both marks are recomputed before each phase's augmentations, so a region that
loses its last exit during one phase is retired before the next phase's DFS.
Retired vertices never seed a later search, even if a live root has an edge
into their region. Free-right seeds are compacted as they become matched or
lose all reached neighbors.

The HK finish costs O(V + m sqrt(V)). Every phase finds a maximal collection
of vertex-disjoint **shortest** augmenting paths, so the shortest length
strictly increases. After O(sqrt(V)) phases, each augmenting path uses
Omega(sqrt(V)) vertices. The symmetric difference with a maximum matching
then has only O(sqrt(V)) disjoint augmenting paths, so at most O(sqrt(V))
more augmentations (and phases) remain. Forward BFS, Boolean pruning, and
current-edge DFS each scan an edge at most a constant number of times per
phase. Active lefts and free-right seeds have nonempty rows and hence number
at most m; isolated vertices cost only O(V) at setup. Thus each phase costs
O(m), giving O(V + m sqrt(V)) time including the capped auction. Starting
from any valid partial matching preserves this bound and yields maximum
cardinality. A reuses its auction level, queue and ring buffers. B owns
separate arrays, with no phase-dependent allocations in either engine. These worst-case bounds
do not imply linear work on every mixture of independent augmenting paths.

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
only unmodified links describing a partition. Auction levels and relabel
periods use uint64; between relabels finite levels are below 4L+2R+2. No arithmetic
assumes 64-bit size_t. Graphs and results otherwise use their own owning vectors.

## Performance evaluation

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

Engine A's auction phase queues free right vertices. Each bids for a minimum-level
left neighbor, steals its partner and raises that left level by two. Exact
levels are periodically rebuilt from free left vertices. Hopcroft-Karp then
finishes from that partial matching, stopping BFS at the shortest free-right
layer and using explicit-stack augmentations restricted to that layer.
Engine B starts with a left-first greedy matching and runs shortest-layer HK
from that independent seed. A fixed work scheduler resumes the two engines
until one finishes. Adjacencies are stable CSR arrays in both directions.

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
