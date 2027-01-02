# K shortest paths

`atl::graph::k_shortest_walks` enumerates directed walks in nondecreasing
length using Eppstein's persistent sidetrack heaps. Vertices and edges may
repeat. Parallel edges count as distinct choices, zero-weight cycles are
allowed, and the empty source-to-itself walk has length zero. Walks can leave
and revisit the target. Ties have unspecified order.

`atl::graph::k_shortest_paths` uses Yen's algorithm to enumerate simple directed
paths: no vertex repeats, so cycles never create extra answers. Parallel edges
still distinguish paths. When source equals target there is exactly one simple
path, the empty path (or none when k is zero).

```cpp
#include <atl/graph/k_shortest_walks.hpp>
#include <atl/graph/k_shortest_paths.hpp>
```

## API and output

Let `W` be the input edge weight type and `Length` be `W` when `Sum` is
`void`, otherwise `Sum`. Every entry has `template<typename Sum = void, typename R>` and accepts a const `weighted_edge_list<R>`: a forward range
of directed weighted edges, including unsized and ADL-only ranges.
`n`, `source`, and `target` have type `vertex_id`; `k` is `std::size_t`.
IDs are zero-based input iteration indices. The input is neither modified
nor retained.

| Call | Result |
|---|---|
| `k_shortest_paths<Sum>(n, edges, source, target, k)` | `k_shortest_result<Length>` with reconstructed simple paths |
| `k_shortest_paths<Sum>(n, edges, source, target, k, out)` | `void`, refill `k_shortest_result<Length>&` |
| `k_shortest_walks<Sum>(n, edges, source, target, k)` | `k_shortest_walks_result<Length>` with reconstructed walks |
| `k_shortest_walks<Sum>(n, edges, source, target, k, out)` | `void`, refill `k_shortest_walks_result<Length>&` |
| `k_shortest_walks<Sum>(n, edges, source, target, k, lengths_only)` | `std::vector<Length>` |
| `k_shortest_walks<Sum>(n, edges, source, target, k, lengths)` | `void`, refill `std::vector<Length>&` |

`lengths_only_t` is the argument-tag type; `inline constexpr lengths_only_t
lengths_only{}` is its value. Use `k_shortest_walks<atl::int64>(...)`, for
example, to accumulate `int` weights in 64 bits. Length types are arithmetic
or atl integral types (including the native/software 128-bit aliases).
`Sum` must represent every weight exactly and selects the reported length type.
Integral lengths use that type throughout the search. Floating lengths use
wider internal keys as described below.

Both algorithms share the existing `k_shortest_walks_result<Length>` struct,
now declared in `<atl/graph/k_shortest_result.hpp>`. The neutral
`k_shortest_result<Length>` spelling aliases that same struct. Both spellings
work as caller output for either algorithm. There is no paths lengths-only overload:
Yen already needs reconstructed candidate paths and accepted roots for deviations.
Discarding the flat output would not improve the worst-case time or storage bounds.

The result is three owning vectors:

- `std::vector<Length> lengths`: up to `k` nondecreasing lengths, fewer if exhausted.
- `std::vector<std::size_t> offsets`: `lengths.size()+1` boundaries, initially `{0}`.
- `std::vector<vertex_id> edge_ids`: walk `i` is
  `edge_ids[offsets[i]..offsets[i+1])`, in walking order.

The last offset equals `edge_ids.size()`. Empty output has offsets `{0}`;
an empty walk has two equal consecutive offsets. Flat storage avoids one
allocation per walk and lets all three caller-owned vectors retain capacity
across calls. The walks lengths-only overload stores no sidetrack history or output
edges. Output must not alias input. Both caller-output forms clear and refill
their vectors; after an exception their contents are unspecified but they
remain valid and can be reused. Allocation failures propagate.

## Example

\include k-shortest-paths/walks.cpp

Expected output:

\include k-shortest-paths/walks.out

The same graph with simple paths exhausts after two answers; walks can also
traverse the cycle through vertices 1 and 2.

\include k-shortest-paths/paths.cpp

Expected output:

\include k-shortest-paths/paths.out

## Preconditions and numeric behavior

`source,target < n < UINT32_MAX`, fewer than `UINT32_MAX` edges, endpoints
in `[0,n)`, nonnegative weights and finite floating weights are asserted.
`W` may be any built-in arithmetic type. Input conversions must preserve each
weight exactly in `Length`. All evaluated sums must fit the internal key type,
including non-improving Dijkstra relaxations and queue candidates beyond the
returned prefix; returned lengths must fit `Length`. For integral lengths the
key type is `Length`. Integral sums and finite floating results are checked
where cheap. There is no saturation and no bound on the lengths of all
possible walks. Pool node counts must
remain below `UINT32_MAX`. A separate reachability bit allows the maximum
representable length to be a valid distance.

Floating distances, sidetrack extras and queue keys use the next wider type:
`float` lengths use `double`; `double` lengths use `long double` when it has
more significand digits; otherwise the type is unchanged. This is the same
widening policy as minimum arborescence. Results are converted back to `Length`
and checked for finiteness: a widened key slightly above
`std::numeric_limits<Length>::max()` can still round to that finite maximum.
Widening reduces cancellation but does not make the search exact. If a weight
is below the widened rounding unit of a distance it is added to, a positive
cycle can get zero computed cost. Arbitrarily many walks can then be reported
at a too-small length while genuinely shorter alternatives are suppressed.
For example, under IEEE round-to-nearest, let `C = 32768`, `B = 0x1p53f`,
and use a direct edge `{0, C, B}` plus the unit-weight cycle
`0 -> 1 -> ... -> C-1 -> 0`. Requesting 32769 lengths from 0 to C reports
`B` for every walk, although the true last length is `B + 2^30`.
Rounding can also misorder or misreport mathematically near-equal walks.
Reduced costs, reassociation and accumulated roundoff can also make a reported
length differ from summing the reconstructed edges in walking order.
Use an appropriate tolerance for these sums; binary fractions are useful for
exact differential tests. Use integral weights (or scale to integers) when
exact enumeration matters.

## Simple paths: Yen, Lawler and contenders

Yen accepts a shortest path, then constructs candidate deviations by splitting
it into a root and a spur. A spur Dijkstra bans every root vertex before the
spur and the next edge of every accepted path sharing that exact edge root.
The minimum candidate becomes the next accepted path. Lawler's improvement
starts each parent's spur loop at its own deviation index; earlier partitions
already have their candidates in the heap. Root comparisons use edge IDs,
so parallel edges remain separate choices. A candidate-prefix trie both
records accepted roots and deduplicates complete sequences, including ties.

The graph is staged once as outgoing CSR. Reusable vertex-indexed Fibonacci
queue nodes give amortized O(1) decrease and O(log n) extraction, including
multigraphs with many parallel relaxations. Search-generation stamps reset
distances and settlements without scanning n vertices per spur; separate ban
stamps preserve the accumulated root bans. The search exits when the target
is settled. Epoch wrap performs a full reset. Reconstruction, root traversal
and queue operations are iterative, including on long paths.

For k > 0 the implementation has **O(n + m + k n (m + n log(n+2)))**
amortized worst-case time and **O(n + m + k n²)** storage. These bounds
include up to O(kn) candidates with O(n) edge sequences and trie nodes per
candidate; the returned edge count is at most k(n-1). With k = 0, validation
costs O(m) and no staging storage is allocated (owning output still constructs
its mandatory `{0}` offsets). Source equals target also skips graph staging.
Caller-output vectors retain capacity. Candidate heap work does not exceed
the stated bound: the number of distinct simple edge sequences is at most
(m+1)^n, and more tightly the product of (1+outdegree(v)); hence its logarithm
is O(m+n). A trie lookup over one simple path costs at most
O(n + sum log(1+outdegree(v))) = O(n+m). Across all roots of one parent,
scanning trie children costs at most O(m), since their tail vertices differ.
There is no comparison against every accepted path at every spur. Equal-cost
DAGs, long paths, dense fans and parallel chains obey the same bound.

All paths APIs are runtime-only in C++23: the prefix trie uses `std::map`.
The flat result can still be used in constant evaluation where `std::vector`
is supported; enumeration has no constexpr claim. Numeric contracts above
apply to paths as well. Forward prefix sums use widened keys and keep their
walking order, but rounding can still misorder near-equal paths. Unlike walks,
simple paths cannot produce arbitrarily many answers by repeating a rounded
zero-cost cycle. Use integral weights for exact ranking.

The full-call contenders in
`experimental/atl/experimental/graph/k_shortest_paths_variants.hpp` share
validation, CSR, workspace, candidate trie, output and numeric conventions:

| Function in `atl::experimental` | Difference |
|---|---|
| `k_shortest_paths_by_plain_yen<Sum>(n, edges, source, target, k)` | Spurs from every parent index, without Lawler |
| `k_shortest_paths_by_lawler<Sum>(n, edges, source, target, k)` | Spurs from the parent's deviation index |
| `k_shortest_paths_by_target_potential<Sum>(n, edges, source, target, k)` | Lawler plus reversed Dijkstra distances as an A* potential |

For integral keys, reverse distances are exact in the full graph. After
banning edges or vertices they remain admissible, consistent lower bounds,
which is all A* needs; they need not equal the remaining distances. For example,
with parallel edges 0->1 of weights 1 and 5, banning the first leaves h(0)=1
but a remaining distance of 5. A* skips vertices unable to reach the target in
the full graph. Full-graph reachability does not imply reachability after bans;
the spur search still has to find a remaining route. The queue orders forward
distance plus potential, and all these evaluated sums must fit too. Floating
keys use forward Dijkstra in this contender because
rounded reverse sums need not be consistent with forward accumulation.
Hershberger–Maxel–Suri and Feng node classification are deferred: they would
require a separate substantially more complex implementation and proof.

`benchmarks/graph/k_shortest_paths.cpp` registers full calls and memory probes
via `memory.cpp`. The original recorder-sized full-race workloads are unchanged:

| Shape | Vertices | Edges | k | Contenders |
|---|---:|---:|---:|---|
| Seeded random sparse digraph | 512 | 5120 | 10 | All |
| Same random digraph | 512 | 5120 | 100, 1000 | Library and target potential |
| Weighted bidirectional 16×16 grid | 256 | 960 | 100 | All |
| Equal-length DAG | 48 | 93 | 1000 | All |
| Long path with shortcut fans | 256 | 2005 | 10 | All |
| Parallel-edge chain | 48 | 94 | 1000 | All |

The second group prefixes each shape label with `large` and runs only the
library and target-potential contender:

| Shape | Vertices | Edges | k | Contenders |
|---|---:|---:|---:|---|
| Large seeded random sparse digraph | 10000 | 100000 | 10, 100, 1000 | Library and target potential |
| Large weighted bidirectional 100×100 grid | 10000 | 39600 | 10, 100 | Library and target potential |
| Large equal-length DAG | 2750 | 5497 | 1000 | Library and target potential |
| Large long path with shortcut fans | 1400 | 11157 | 10 | Library and target potential |
| Large parallel-edge chain | 1300 | 2598 | 1000 | Library and target potential |

Plain Yen and forward Lawler are skipped on the original random k=100 and
k=1000 rows and on every large row. The library and target-potential contender
run on every workload. The original sizes target about 300 ms per call;
the large sizes target at most about 2 s per call on a 4-vCPU x86 server.
The combined race targets below about 40 minutes per flag configuration with
3 runs of 25 samples plus warmup. Local single-sample sizing retains random
k=1000; the DAG, shortcut fans and parallel chain use smaller vertex counts to
fit the call budget. The dedicated-server record below covers only the original
group.

Every enabled contender is certified before timing (all offsets first, then
chain, simplicity, checked exact integral sum, distinct sequences, ordering
and agreed lengths); tiny cases additionally use exhaustive DFS, including
exact strict-prefix edge-sequence comparison. Tiny cases run all contenders.
The hidden `[ksp_sanity]` case runs every shape at tiny sizes;
`[ksp_sparse_sanity]` runs just the recorder-sized random graph at k=10;
`[ksp_large_sanity]` runs only the large group, with certificates and agreed
lengths but no exhaustive oracle.
For local sizing runs use `--benchmark-samples 1 --benchmark-no-analysis
--benchmark-warmup-time 0`; these cases do not replace the full server record.

Intel Xeon Platinum 8280 (4 dedicated vCPU), x86-64 Linux, GCC 15.2.0,
RelWithDebInfo, assertions off, 2027-01-02, commit 14fbc31. Plain flags are
`-O2 -g -DNDEBUG -std=c++23`; native adds `-march=native`. Minimum of the
per-run means from 3 runs of 25 samples, milliseconds plain / native; peak
live heap during one call.

| shape | library | by target potential | by Lawler (forward) | by plain Yen | peak MB |
|---|---:|---:|---:|---:|---:|
| random n=512 m=5120 k=10 | 1.2 / 1.2 | 1.1 / 1.2 | 14.0 / 14.2 | 16.5 / 16.7 | 0.43 |
| random n=512 m=5120 k=100 | 9.2 / 9.4 | 9.2 / 9.5 | skipped | skipped | 2.13 |
| random n=512 m=5120 k=1000 | 101 / 104 | 101 / 104 | skipped | skipped | 31.51 |
| grid side=16 k=100 | 4.6 / 4.8 | 4.6 / 4.8 | 23.2 / 23.7 | 84.7 / 86.3 | 2.03 |
| equal DAG n=48 k=1000 | 1.7 / 1.7 | 1.7 / 1.7 | 1.6 / 1.7 | 33.8 / 38.8 | 1.18 |
| shortcut fans n=256 k=10 | 39.2 / 40.1 | 39.4 / 40.3 | 39.9 / 41.3 | 50.6 / 52.5 | 30.57 |
| parallel chain n=48 k=1000 | 2.2 / 2.2 | 2.2 / 2.2 | 2.1 / 2.2 | 67.6 / 70.8 | 1.19 |

The library is **Lawler Yen with the target potential** for integral keys,
with forward Dijkstra for floating keys. The potential makes it about 12x
faster than forward Lawler on the random graph and 5x on the grid; on the
equal-length DAG, the shortcut fans and the parallel chain, where spur
searches are short or every vertex reaches the target cheaply, they tie
within 6%. Plain Yen, which spurs from every root instead of from the
deviation index, is 1.3-31x slower. Peak memory is the same for every
contender: all of them keep the same deduplicated candidates in the same
trie, and the potential adds O(n).

## Walks: algorithm and complexity

For k shortest walks, reversed-edge Dijkstra builds a tree toward the target.
Each non-tree edge has extra cost `weight + distance[head] - distance[tail]`.
In settlement order, H[v] extends its parent's persistent heap with v's own
sidetracks. Zero-weight ties still place a parent earlier: only strict distance
improvements assign a tree edge from a settled vertex. A best-first search
walks heap children to replace its last sidetrack, or appends a sidetrack from
the heap at that edge's head. Both transitions have nonnegative incremental
cost. Heap-node walks allocate no nodes during enumeration; version pops do.
Eppstein (1998), “Finding the k Shortest Paths”, describes sidetrack enumeration;
this implementation uses a binary queue and returns walks with multiplicity.

When returning walks, each emitted state records a link to its preceding
sidetrack. History uses 32-bit indices when `k` fits in 32 bits, otherwise
`std::size_t`; this halves link storage on 64-bit targets for usual counts.
Child-heap transitions replace the final sidetrack and preserve that prefix; append
transitions retain the emitted chain. Reconstruction reverses the chain,
then follows shortest-tree edges between its sidetracks and to the target,
in O(walk edge count + 1) time.

Lengths only take expected amortized O(n + m log(m+2) + k log(k+2)) time
and expected O(n + m log(m+2) + k) storage (the randomized heap copies random paths). Returning walks adds O(L) time and
storage, where L is the total output edge count. L may be much larger than
k on long paths or zero cycles. Graph traversals and heap melds are iterative.
These bounds count range operations (begin/end/increment/dereference) as O(1).
Storage excludes capacity already held by a caller-output argument.
Allocation bounds amortize pool growth; see [storage conventions](conventions.md#storage-and-allocation-costs).

The API is runtime-only: C++23 `std::priority_queue` blocks constant
evaluation of the target Dijkstra and candidate queue. The persistent heap
forest itself is constexpr. The target search retains the experimental
binary-queue algorithm because `dijkstra_view` excludes bool and extended
integral distances and reserves a maximum-distance sentinel. Reverse arcs
store weights beside their tails and original IDs; stale queue keys need no
separate settlement array. Dijkstra scratch is released before sidetrack and
heap construction. Sidetracks are staged by rescanning the caller's forward
range, without copying the weighted edge list. Only returning walks retains
an edge-indexed endpoint array for reconstruction. Integral 64-bit input keeps
64-bit distances, extras and queue keys.

## Default heap and evidence

The library uses the randomized `persistent_heap_forest` with in-arena
heapify and child-node traversal. On the dedicated-server record below it is
5-22% faster than the fastest contender on every shape except k = 10 on the
large random graph, where it is 3-4% slower, and it ties the lowest peak
memory; rank-leftist and weight-biased heaps are 9-43% slower and use about 28% more memory on the large random graph. Pop
searches allocate O(log m) nodes per state; child traversal allocates no heap
nodes during enumeration.

## Measured performance

Intel Xeon Platinum 8168 (4 dedicated vCPU), x86-64 Linux, GCC 15.2.0,
RelWithDebInfo, assertions off, 2027-01-01, commit 4bd47c5. Plain flags are
`-O2 -g -DNDEBUG -std=c++23`; native adds `-march=native`. Minimum of the
per-run means from 3 runs of 25 samples, milliseconds plain / native. Every
row includes reverse Dijkstra and sidetrack staging. Contender columns are
the experimental forest-walk searches with int64 weights.

| shape | library lengths | library walks | in-arena heapify forest walk | randomized meld forest walk | rank leftist forest walk | weight biased forest walk |
|---|---:|---:|---:|---:|---:|---:|
| random n=100000 m=1000000 k=10 | 210 / 211 | 217 / 216 | 236 / 238 | 206 / 203 | 232 / 231 | 232 / 231 |
| random n=100000 m=1000000 k=1000 | 173 / 174 | 213 / 213 | 195 / 195 | 202 / 203 | 234 / 231 | 232 / 233 |
| random n=100000 m=1000000 k=100000 | 202 / 203 | 317 / 320 | 267 / 231 | 240 / 238 | 269 / 268 | 268 / 267 |
| grid side=100 k=1000 | 1.9 / 1.9 | 2.6 / 2.6 | 2.0 / 2.1 | 2.3 / 2.4 | 2.5 / 2.6 | 2.8 / 2.9 |
| equal DAG n=10000 k=1000 | 1.4 / 1.4 | 31.7 / 31.7 | 1.8 / 1.8 | 2.1 / 2.1 | 1.9 / 2.0 | 2.5 / 2.5 |
| zero cycles n=1000 k=1000 | 0.157 / 0.155 | 3.5 / 3.5 | 0.171 / 0.179 | 0.214 / 0.216 | 0.212 / 0.218 | 0.224 / 0.228 |
| parallel path n=10000 k=100 | 1.4 / 1.5 | 4.0 / 4.0 | 1.8 / 1.9 | 2.1 / 2.1 | 1.9 / 2.0 | 2.7 / 2.7 |

Peak live heap during the call, MB (plain build):

| shape | library lengths | library walks | in-arena forest walk | randomized meld forest walk | rank leftist forest walk |
|---|---:|---:|---:|---:|---:|
| random n=100000 m=1000000 k=10 | 92.0 | 100.0 | 92.8 | 92.8 | 118.0 |
| random n=100000 m=1000000 k=1000 | 92.0 | 100.0 | 92.8 | 92.8 | 118.0 |
| random n=100000 m=1000000 k=100000 | 92.0 | 117.2 | 92.8 | 92.8 | 118.0 |
| grid side=100 k=1000 | 4.2 | 4.6 | 4.3 | 4.3 | 5.5 |
| equal DAG n=10000 k=1000 | 5.1 | 53.8 | 5.2 | 5.2 | 6.8 |
| zero cycles n=1000 k=1000 | 0.5 | 13.0 | 0.5 | 0.5 | 0.7 |
| parallel path n=10000 k=100 | 5.1 | 9.7 | 5.2 | 5.2 | 6.8 |

Returning walks costs O(L) beyond the lengths: the equal-length DAG returns
1000 walks of about 10000 edges each, and k = 100000 on the random graph adds
about 115 ms and 25 MB for reconstruction.

### Earlier heap-policy tuning

Historical results below retain their original measurement setup and input
sizes; they do not measure the new reconstruction API.

AMD EPYC-Milan (4 dedicated vCPU), x86-64 Linux,
GCC 15.2.0, RelWithDebInfo, assertions off, 2026-11-22.
Flags: `-O2 -g -DNDEBUG -std=c++23` (plain),
`-march=native -O2 -g -DNDEBUG -std=c++23` (native).
Minimum of the per-run means, milliseconds; 5 runs of 25 samples per row.

| random n=1e5 m=3e5 K=3e5, vector-heapify forest walk | plain -O2 ms | -O2 -march=native ms |
|---|---:|---:|
| by rank leftist / branch, reuse fresh | 97.8 | 98.1 |
| by rank leftist / select, reuse fresh | 92.5 | 98.9 |
| by rank leftist / branch, copy fresh | 92.1 | 103 |
| by weight biased / branch, reuse fresh | 90.9 | 99.4 |
| by weight biased / select, reuse fresh | 91.7 | 95 |
| by weight biased / branch, copy fresh | 101 | 97.1 |
| by randomized meld / branch, reuse fresh | 88.8 | 94.5 |
| by randomized meld / select, reuse fresh | 90.6 | 98.4 |
| by randomized meld / branch, copy fresh | 103 | 99.1 |

### Sidetrack-heap construction

`benchmarks/ds/persistent_heap.cpp` isolates H-construction: Dijkstra and
sidetrack lists are prepared outside these timed regions. Same measurement setup as the heapify table. Milliseconds,
plain / native. The library uses in-arena heapify; the contender uses a
temporary value vector. Both class and forest forms keep all target-tree heaps.

AMD EPYC-Milan (4 dedicated vCPU), x86-64 Linux,
GCC 15.2.0, RelWithDebInfo, assertions off, 2026-11-22.
Flags: `-O2 -g -DNDEBUG -std=c++23` (plain),
`-march=native -O2 -g -DNDEBUG -std=c++23` (native).
Minimum of the per-run means, milliseconds; 5 runs of 25 samples per row.

| shape | class by vector heapify | library class | forest by vector heapify | library forest |
|---|---:|---:|---:|---:|
| random n=1e5 m=3e5 | 10 / 19.8 | 8.1 / 14.6 | 8.9 / 16.2 | 6.7 / 9.9 |
| unit grid 387×387 | 66.6 / 77.2 | 62.1 / 72.3 | 36.8 / 41.6 | 33.8 / 38.7 |

The tuning table measures the
experimental vector-heapify forest walk, with each meld/copy policy. It does
not isolate the benefit of walking versus popping.

## Reproducing graph benchmarks

`benchmarks/graph/k_shortest_walks.cpp` registers the graph benchmark and
memory probes. It measures library lengths only, library reconstructed
walks, and all class/forest walk/pop contenders with in-arena randomized,
vector-heapify randomized, rank-leftist and weight-biased heaps. Every row
includes Dijkstra and sidetrack staging. Results are validated outside timing:
nondecreasing lengths, agreement across contenders, and source-to-target
edge chaining and sums for reconstructed walks. Small cases use an independent
bounded-arrival uniform-cost walk oracle.

Full shapes are a seeded random digraph n=100000 m=1000000 with k=10,
1000 and 100000; a bidirectional 100x100 grid; a 10000-vertex equal-length
DAG; 1000 vertices with many zero-weight cycles; and a 10000-vertex path
with parallel edges. `[pr]` selects production rows on the same workloads.
`[ksw_sanity]` runs tiny versions of all shapes for local validation; use
`--benchmark-samples 1 --benchmark-no-analysis --benchmark-warmup-time 0`
for a sanity run. Tiny runs are noisy and cannot establish a heap winner.

## Experimental staging and contenders

```cpp
#include <atl/experimental/graph/k_shortest_walks.hpp>
#include <atl/experimental/graph/k_shortest_walks_variants.hpp>
```

These experimental headers require the `experimental` include root. They
compute walks, allowing repeated vertices, edges, zero-weight cycles and
parallel-edge multiplicity. The empty source-to-itself walk has length zero.
All returned vectors own their storage. The graph is not modified or retained.

The main entries use `template<detail::sidetrack_edge_list EdgeList>`, a const
forward weighted edge range whose scanned weights can be converted to int64
and compared with zero. Conversions must be exact.

| declaration | result |
|---|---|
| `shortest_path_tree shortest_paths_to(std::size_t n, EdgeList const &edges, vertex_id target)` | reversed-edge binary-heap Dijkstra |
| `sidetrack_lists sidetracks_of(std::size_t n, EdgeList const &edges, shortest_path_tree const &tree)` | stable sidetracks grouped by tail |
| `std::vector<int64> k_shortest_walks(std::size_t n, EdgeList const &edges, vertex_id source, vertex_id target, std::size_t k)` | up to k nondecreasing walk lengths with repeats |

`unreachable` is INT64_MAX; `no_edge` is UINT32_MAX. A `shortest_path_tree`
has `distance`, `tree_edge` (input iteration indices), `next` and settlement
`order` vectors. Unreachable vertices have sentinel distances/edges; `next`
is meaningful only when a tree edge exists. The target settles first.
`sidetrack{int64 extra; vertex_id head;}` stores nonnegative excess and edge
head. `cheaper_sidetrack::operator()(sidetrack const &, sidetrack const &)`
compares extras for a min-heap. `sidetrack_lists` has uint32 `offset` and
`items` holding sidetracks; `std::span<sidetrack const> of(vertex_id v) const`
borrows a row. The span is invalidated by items reallocation or destruction.
The comparator and row query are constexpr; Dijkstra and enumeration use
C++23 `std::priority_queue` and are runtime-only.

`eppstein_stages<Tree, Lists>` checks indexed distances/parents, a vertex order,
and ranges of sidetrack-like references. `eppstein_class_heap<Heap>` and
`eppstein_forest_heap<Forest>` check heap values, version pops and child walks.
Each search additionally constrains `push_range(lists.of(v))` to return the
matching version type. With `template<eppstein_class_heap Heap, typename Tree,
typename Lists>` or `template<eppstein_forest_heap Forest, typename Tree,
typename Lists>`, the four entries are:

- `std::vector<int64> k_shortest_walks_by_class_walk(std::size_t n, Tree const &tree, Lists const &lists, uint32 source, uint32 target, std::size_t k)`
- `std::vector<int64> k_shortest_walks_by_class_pop(std::size_t n, Tree const &tree, Lists const &lists, uint32 source, uint32 target, std::size_t k)`
- `std::vector<int64> k_shortest_walks_by_forest_walk(std::size_t n, Tree const &tree, Lists const &lists, uint32 source, uint32 target, std::size_t k)`
- `std::vector<int64> k_shortest_walks_by_forest_pop(std::size_t n, Tree const &tree, Lists const &lists, uint32 source, uint32 target, std::size_t k)`

They consume a valid tree and lists for one graph and return the same lengths.
A pop allocates a new version for each search state; walking uses child nodes
or ids. The independent test oracle is a bounded-pop best-first graph search.

These staging APIs remain available for existing experimental clients and
contender benchmarks. They retain their original int64-only contracts:

For k shortest walks, asserted bounds are `source, target < n < UINT32_MAX`,
fewer than UINT32_MAX edges, valid endpoints, and weights in `[0, INT64_MAX)`.
Every evaluated Dijkstra sum, sidetrack extra and enqueued candidate length
must be below INT64_MAX; the sentinel is reserved. This includes candidates
beyond the returned prefix, and relaxations that do not improve a distance.
No bound on all walks is required: cycles can generate infinitely many.
Heap-pool node counts must fit the chosen persistent heap. Borrowed row
indices are asserted; tree distance and edge-index arrays must have n entries.

Documented only: weights convert exactly to int64; sidetrack construction uses
the identical stable edge sequence that produced the tree. Generic stages
must be valid for the same graph/target with parent heaps earlier than children.
Every sidetrack extra is nonnegative. Arithmetic bounds are enforced in debug
builds; no saturating behavior is promised. Allocation failures propagate.

## See also

- [Shortest paths](shortest-paths.md): one resumable Dijkstra search.
- [Persistent heaps](persistent-heap.md): the shared sidetrack heap pool.
- [Graphs](graph.md): edge-list concepts and IDs.
