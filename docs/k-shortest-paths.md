# K shortest paths

`atl::graph::k_shortest_walks` enumerates directed walks in nondecreasing
length using Eppstein's persistent sidetrack heaps. Vertices and edges may
repeat. Parallel edges count as distinct choices, zero-weight cycles are
allowed, and the empty source-to-itself walk has length zero. Walks can leave
and revisit the target. Ties have unspecified order. A later addition will
provide Yen's `k_shortest_paths` for simple paths on this page.

```cpp
#include <atl/graph/k_shortest_walks.hpp>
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

The result is three owning vectors:

- `std::vector<Length> lengths`: up to `k` nondecreasing lengths, fewer if exhausted.
- `std::vector<std::size_t> offsets`: `lengths.size()+1` boundaries, initially `{0}`.
- `std::vector<vertex_id> edge_ids`: walk `i` is
  `edge_ids[offsets[i]..offsets[i+1])`, in walking order.

The last offset equals `edge_ids.size()`. Empty output has offsets `{0}`;
an empty walk has two equal consecutive offsets. Flat storage avoids one
allocation per walk and lets all three caller-owned vectors retain capacity
across calls. The lengths-only path stores no sidetrack history or output
edges. Output must not alias input. Both caller-output forms clear and refill
their vectors; after an exception their contents are unspecified but they
remain valid and can be reused. Allocation failures propagate.

## Example

\include k-shortest-paths/walks.cpp

Expected output:

\include k-shortest-paths/walks.out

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

## Algorithm and complexity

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

The default remains the library randomized `persistent_heap_forest`, using
in-arena heapify and child-node traversal. The historical record below does
not settle class/forest versus walk/pop complete searches. It favors the
randomized forest on the recorded random graph tuning (88.8 ms plain,
94.5 ms native), with weight-biased at 90.9/99.4 ms and rank-leftist at
97.8/98.1 ms for their branch/reuse policies. This supports retaining the
current default, without claiming a universal winner among the four search
contenders. Pop searches allocate O(log m) nodes per state; child traversal
allocates no heap nodes during enumeration.

## Measured performance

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
