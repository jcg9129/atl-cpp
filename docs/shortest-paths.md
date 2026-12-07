# `atl::graph::dijkstra`

Dijkstra is a lazy search for nonnegative weighted graphs. Stop at a target
with `break`, query exact settled distances and paths, then resume or finish
the search. For unweighted distances use [BFS](graph.md); negative weights
require another algorithm.

```cpp
#include <atl/graph/dijkstra.hpp>
```

\include shortest-paths/target.cpp

## API

The graph uses the [common edge vocabulary](graph.md): weights come from
`.weight` or `graph_traits<Edge>::weight`, targets from `target(e)`.
`Graph` is a weighted adjacency graph supporting traversal's resumable scans:
reference rows are const forward ranges, value rows const sized random-access
ranges that the scanner can own. Weights and distances are standard integral
(except `bool`) or floating types. An unweighted graph is rejected by constraints.
A copied adjacency element must be movable and constructible from its scanned
reference; borrowed elements need neither copying nor default construction.

```cpp
template<detail::dijkstra_distance Dist>
struct settled {
    vertex_id vertex;
    vertex_id parent;
    Dist distance;
};

template<detail::dijkstra_graph Graph,
         detail::dijkstra_distance Dist = weight_t<Graph>>
class dijkstra_view;

template<typename Dist = void, detail::dijkstra_graph Graph>
    requires detail::dijkstra_distance<detail::dijkstra_distance_t<Dist, Graph>>
constexpr auto dijkstra(Graph const &g, vertex_id source);

template<typename Dist = void, detail::dijkstra_graph Graph, typename Sources>
    requires vertex_range<Sources const>
          && detail::dijkstra_distance<detail::dijkstra_distance_t<Dist, Graph>>
constexpr auto dijkstra(Graph const &g, Sources const &sources);
```

`Dist = void` selects `weight_t<Graph>`. Request wider sums with
`dijkstra<std::int64_t>(g, source)`; conversion happens before addition.
There are no heap or policy template arguments. Each source is a root with
`parent == vertex` and distance zero, including sources joined by zero-weight
arcs. Duplicate sources are ignored. Equal-distance settlement order and
choices among equally short paths are unspecified.

For `dijkstra_view<Graph, Dist>`, let `Edge = edge_t<Graph>`:

| Signature | Result |
|---|---|
| `constexpr dijkstra_view(Graph const &g, vertex_id source)` | same search as the single-source factory |
| `constexpr dijkstra_view(Graph const &g, Sources const &sources)` | same multi-source search, requires `vertex_range<Sources const>` |
| `constexpr iterator begin()` | advance to the next settlement; resume past the last yield |
| `constexpr std::default_sentinel_t end() const` | exhaustion sentinel |
| `constexpr dijkstra_view &finish()` | settle and expand everything left, return `*this`; repeated calls are harmless |
| `constexpr bool reachable(vertex_id v) const` | whether `v` has settled |
| `constexpr Dist distance(vertex_id v) const` | exact settled distance, otherwise `std::numeric_limits<Dist>::max()` |
| `constexpr vertex_id parent(vertex_id v) const` | settled predecessor, self for roots, `none` for unsettled vertices |
| `constexpr Edge const &edge_to(vertex_id v) const` | the particular arc `parent(v) -> v` used by the search |
| `constexpr std::vector<vertex_id> path_to(vertex_id t) const` | vertices from a nearest source through `t`; empty if unsettled |
| `constexpr auto edges_to(vertex_id t) const` | owning range of reference wrappers transformed to `Edge const &`, in path order; empty for roots or unsettled vertices |

The input iterator has `value_type = settled<Dist>`,
`difference_type = std::ptrdiff_t`, `iterator_concept = std::input_iterator_tag`,
read-only `operator*() const`, prefix increment returning `iterator &`, void
postfix increment and equality with `std::default_sentinel_t`. The default
iterator compares equal to the sentinel. Iterator copies share one cursor.

### Early stop and lifetimes

Construction initializes sources and result storage without scanning edges or
settling roots. `begin()` settles a vertex; increment expands its entire row
and settles the next vertex. An immediate `break` scans nothing further.
Only settled results are visible: even an enqueued vertex reports unreachable
until yielded. Settled results are exact and survive resumption.

A new `begin()` continues after the last yielded vertex; it invalidates prior
cursors. This state belongs to the search, whereas BFS stores state in its
cursor and starts a fresh traversal on `begin()`. The search must outlive its
iterators. Increment, `begin()` and `finish()` invalidate retained settlement
references; moving or assigning the search invalidates iterators as well.
Copying a copyable search snapshots its state; cursors still belong to the
original search. Range adapters may copy views: adapt
`std::ranges::ref_view(search)` when queries must observe the original search.
Fully consuming `std::ranges::ref_view(search) | std::views::take(k)` performs
an increment after the k-th yield, so it may settle one additional vertex; `take(0)` can still settle a root.

Keep the graph alive and unchanged while using the search. C++23 range-for
extends a temporary graph's lifetime through that loop; storing a search made
from a temporary graph leaves a dangling graph reference.

Incoming edges are pointers internally when the scan yields an actual `Edge`
lvalue and the row is a graph reference or a borrowed range (CSR spans,
for example). `edge_to` returns only a const reference, valid while that graph
storage lives unchanged. Owning generated rows, including inline arrays whose
iterators yield lvalues, and generated prvalue edges instead store copies.
Those references last while the search lives without moving or assignment.
Settled copies never change during continuation. `edges_to` owns its sequence
of references; its underlying edges follow the same lifetime rules.

## Complexity

Let n be the vertex count, K the supplied source count including duplicates,
r the settled vertices and e the scanned arcs. Construction takes O(n + K)
time and O(n + K) storage without scanning. Queries are O(1); `path_to` and
`edges_to` take O(path length + 1) time and storage. No operation recurses.
Each increment expands one row and may discard many stale heap entries;
constant-time increments are not promised.

Floating distances use a binary heap with lazy deletion: total time
O(n + K + (e + K) log(e + K + 1)). Integral distances use monotone radix
buckets: O(n + K + (e + K) b), with b the unsigned distance bit width.
Binary-heap storage is O(n + K + e), including stale entries. Retained radix
bucket capacities have the conservative bound O(n + (e + K) b): a bucket keeps
its allocation after redistribution, so historical peaks in different buckets
can coexist. For a fixed built-in distance type b is constant. Copied-edge
storage adds O(n) elements. Graph generation,
edge copies and accessors add their own costs.

## Preconditions

Asserted under `ATL_ASSERT`: n is at most `none`, sources and query vertices
are in range, every scanned target is in range, indexed rows have at most
`none` edges, and each scanned weight is nonnegative. Negative weights are
checked even on self-loops or arcs back to an already settled vertex.
`edge_to(v)` requires a settled non-root vertex and asserts that condition.
Forward-only row lengths have the same documented limit as traversal scans.

Documented only: source-range values already fit the graph's domain before
conversion, stable adjacency order/storage, and graph/edge lifetimes described
above. Weights and sums must convert to and fit `Dist`, floating weights and
sums must be finite, and finite distances must be strictly less than
`std::numeric_limits<Dist>::max()`, reserved for unreachable. Overflow is the
caller's responsibility; choose a wider distance type when necessary.
Floating distances follow the arithmetic and rounding of `Dist`.
Allocation failures propagate standard container exceptions.

## Measured performance

The reproducible [benchmark](../benchmarks/graph/dijkstra.cpp) excludes graph
construction and includes per-search result and heap storage. It races lazy
binary deletion, indexed binary and 4-ary decrease-key, integral radix buckets,
and pool-backed pairing decrease-key. Pairing was uncompetitive on sparse
inputs and remains only a reference benchmark. A plain `std::priority_queue`
search uses `vector<vector<pair<vertex_id, Dist>>>` and retains distances only;
it is a conventional baseline with a different result-storage cost.

Inputs are sparse random n=1e6/m=4e6, dense random n=1e4/m=1e7, a bidirectional
1000x1000 grid, and a directed n=1e6 path. Each has integer 1..10 weights,
64-bit integer 1..1e9 weights, and double weights in 0.01..1000. The early
stop target is the vertex at the median position of a reference settled order,
chosen outside timing. Tied distances can change how many vertices each heap
settles before that same target. Candidate heaps are cross-checked before measurement.
The eager callback loop uses the exact selected library heap and the same
result arrays, without suspension between vertices. Finish and loop rows retain
the whole search, so result storage cannot be discarded.

Apple aarch64 VM (six vCPUs; CPU model not reported), Linux, GCC 15.2.0,
2026-12-07. Flags: `-O2 -DNDEBUG -std=c++23`, plain / with
`-march=native`; assertions off. Each cell is milliseconds, **plain / native**,
from a single run with three Catch2 samples per row, no analysis or warmup.
These are indicative local numbers, not stable rankings; dedicated x86-64
server measurements remain pending. Every run used a hard `timeout 300`.
No raw results files were recorded.

### Full search: heap race

| Shape / weights | Lazy binary | Indexed binary | Indexed 4-ary | Radix | Pairing | std priority_queue |
|---|---|---|---|---|---|---|
| sparse / small | 253.44 / 293.31 | 281.06 / 325.72 | 267.89 / 271.06 | 110.03 / 124.23 | 777.12 / 920.56 | 316.65 / 300.15 |
| sparse / large | 416.90 / 431.05 | 464.14 / 461.91 | 440.05 / 436.14 | 259.93 / 263.07 | 1059.63 / 1036.19 | 427.03 / 417.44 |
| sparse / double | 408.79 / 441.31 | 536.05 / 544.16 | 476.77 / 496.01 | — | 1067.02 / 1171.55 | 437.73 / 460.76 |
| dense / small | 8.71 / 8.81 | 7.36 / 7.19 | 7.19 / 7.22 | 9.69 / 9.67 | 8.34 / 8.23 | 10.33 / 11.31 |
| dense / large | 21.09 / 19.85 | 14.97 / 14.17 | 16.36 / 13.99 | 16.18 / 16.09 | 16.57 / 18.72 | 40.46 / 21.08 |
| dense / double | 20.55 / 20.28 | 15.24 / 15.64 | 15.44 / 15.52 | — | 17.33 / 18.00 | 21.77 / 20.80 |
| grid / small | 113.15 / 103.72 | 82.19 / 82.75 | 99.76 / 92.48 | 40.51 / 41.77 | 167.12 / 167.24 | 102.75 / 103.65 |
| grid / large | 119.92 / 126.21 | 74.20 / 77.26 | 73.45 / 73.42 | 93.20 / 96.86 | 151.52 / 157.59 | 128.50 / 123.94 |
| grid / double | 142.03 / 139.10 | 86.85 / 92.85 | 89.44 / 90.39 | — | 199.83 / 206.43 | 134.09 / 141.19 |
| path / small | 6.47 / 6.63 | 6.67 / 6.73 | 6.67 / 6.88 | 11.71 / 12.24 | 7.96 / 8.48 | 6.59 / 6.86 |
| path / large | 6.68 / 6.37 | 6.39 / 6.29 | 6.42 / 6.22 | 12.28 / 12.16 | 8.56 / 8.40 | 5.88 / 6.05 |
| path / double | 6.24 / 6.16 | 6.18 / 6.28 | 6.15 / 6.35 | — | 7.97 / 8.39 | 5.81 / 6.32 |

### Median-target stop: heap race

| Shape / weights | Lazy binary | Indexed binary | Indexed 4-ary | Radix | Pairing | std priority_queue |
|---|---|---|---|---|---|---|
| sparse / small | 150.27 / 151.29 | 196.26 / 205.41 | 167.06 / 183.55 | 69.81 / 81.54 | 537.73 / 518.51 | 165.06 / 141.53 |
| sparse / large | 213.13 / 207.61 | 279.76 / 282.06 | 246.39 / 249.80 | 134.75 / 138.44 | 601.94 / 592.90 | 200.59 / 231.53 |
| sparse / double | 221.25 / 228.29 | 296.98 / 315.16 | 269.76 / 288.76 | — | 671.92 / 622.92 | 216.79 / 226.58 |
| dense / small | 3.93 / 4.21 | 3.65 / 3.92 | 3.67 / 3.71 | 4.98 / 6.44 | 4.27 / 4.55 | 4.62 / 5.57 |
| dense / large | 9.22 / 8.45 | 8.64 / 8.34 | 7.60 / 8.13 | 8.26 / 7.80 | 10.62 / 9.87 | 8.47 / 8.52 |
| dense / double | 8.62 / 8.29 | 8.75 / 8.31 | 8.01 / 7.97 | — | 9.69 / 9.09 | 8.25 / 8.56 |
| grid / small | 51.29 / 53.04 | 42.51 / 40.13 | 44.32 / 45.29 | 20.29 / 19.28 | 79.56 / 77.88 | 51.18 / 51.14 |
| grid / large | 58.49 / 59.39 | 36.42 / 35.53 | 35.30 / 35.26 | 46.58 / 50.22 | 72.19 / 76.52 | 56.45 / 60.32 |
| grid / double | 74.33 / 67.58 | 43.47 / 42.99 | 43.89 / 43.35 | — | 99.63 / 102.50 | 70.28 / 67.45 |
| path / small | 3.66 / 3.64 | 3.84 / 3.75 | 3.81 / 3.72 | 6.55 / 6.20 | 5.30 / 5.03 | 3.66 / 3.52 |
| path / large | 3.53 / 3.50 | 3.68 / 3.44 | 3.56 / 3.44 | 6.50 / 6.37 | 4.94 / 4.99 | 3.15 / 3.04 |
| path / double | 3.65 / 3.26 | 3.71 / 3.38 | 3.58 / 3.60 | — | 5.12 / 4.92 | 3.27 / 3.23 |

### View overhead

Each ratio is library loop / eager selected heap; the eager loop uses the
same heap implementation and result arrays. Finish drains the same search
without publishing each intermediate settlement.

| Shape / weights | Stop | finish ms | loop ms | eager ms | loop / eager |
|---|---|---|---|---|---|
| sparse / small | full | 115.42 / 128.03 | 136.19 / 154.83 | 113.13 / 125.75 | 1.20 / 1.23 |
| sparse / small | early | — | 92.25 / 83.17 | 80.48 / 85.34 | 1.15 / 0.97 |
| sparse / large | full | 284.05 / 278.18 | 320.18 / 306.12 | 279.66 / 280.65 | 1.14 / 1.09 |
| sparse / large | early | — | 175.01 / 158.20 | 140.30 / 132.45 | 1.25 / 1.19 |
| sparse / double | full | 448.41 / 444.22 | 541.91 / 527.54 | 454.11 / 429.51 | 1.19 / 1.23 |
| sparse / double | early | — | 268.68 / 257.59 | 225.04 / 226.61 | 1.19 / 1.14 |
| dense / small | full | 9.17 / 10.17 | 9.41 / 10.15 | 8.56 / 9.63 | 1.10 / 1.05 |
| dense / small | early | — | 5.86 / 6.60 | 5.94 / 6.83 | 0.99 / 0.97 |
| dense / large | full | 14.37 / 16.77 | 14.32 / 17.26 | 16.55 / 16.13 | 0.87 / 1.07 |
| dense / large | early | — | 8.28 / 7.90 | 7.78 / 7.77 | 1.07 / 1.02 |
| dense / double | full | 21.28 / 21.11 | 21.41 / 21.76 | 20.77 / 21.27 | 1.03 / 1.02 |
| dense / double | early | — | 9.93 / 8.64 | 9.11 / 8.57 | 1.09 / 1.01 |
| grid / small | full | 41.01 / 43.39 | 47.59 / 46.45 | 45.62 / 41.37 | 1.04 / 1.12 |
| grid / small | early | — | 23.34 / 22.76 | 21.16 / 21.43 | 1.10 / 1.06 |
| grid / large | full | 96.22 / 101.40 | 103.66 / 121.06 | 95.09 / 97.96 | 1.09 / 1.24 |
| grid / large | early | — | 54.59 / 49.46 | 47.87 / 46.17 | 1.14 / 1.07 |
| grid / double | full | 157.34 / 145.96 | 153.16 / 146.02 | 139.26 / 139.98 | 1.10 / 1.04 |
| grid / double | early | — | 70.51 / 74.44 | 71.25 / 67.45 | 0.99 / 1.10 |
| path / small | full | 13.85 / 13.36 | 16.10 / 15.42 | 13.03 / 12.97 | 1.24 / 1.19 |
| path / small | early | — | 8.20 / 8.08 | 6.93 / 7.02 | 1.18 / 1.15 |
| path / large | full | 13.84 / 13.47 | 15.77 / 15.30 | 13.24 / 12.95 | 1.19 / 1.18 |
| path / large | early | — | 8.27 / 7.93 | 6.83 / 6.94 | 1.21 / 1.14 |
| path / double | full | 6.10 / 5.95 | 10.36 / 9.76 | 8.18 / 7.89 | 1.27 / 1.24 |
| path / double | early | — | 5.03 / 5.17 | 4.42 / 4.12 | 1.14 / 1.26 |

Across all 24 shape/weight/stop combinations the geometric mean loop/eager
ratio is 1.12x / 1.11x; finish/eager over full searches is
0.98x / 1.00x. The per-vertex view has measurable overhead in these local runs;
finish generally removes it. An eager public visitor remains outside this
component's scope; the benchmark retains that comparison for a later decision.

Integral distances select radix buckets: sparse small-weight searches take
110/124 ms versus 253/293 ms for lazy binary deletion; sparse large-weight
searches take 260/263 ms versus 417/431 ms. Floating distances select lazy
binary deletion: sparse doubles take 409/441 ms versus 477/496 ms for indexed
4-ary. These are category-wide choices, with no graph-shape heuristic.
Indexed heaps win on dense graphs and large-weight grids; lazy binary is
roughly twice as fast as radix on paths even with the singleton shortcut.
All alternatives remain reproducible benchmark rows. Pairing is competitive
on some dense rows but loses badly on sparse inputs and is omitted from the
library header. Native flags do not consistently improve these workloads.

Reproduce after building the benchmark (substitute the external build path):

```sh
timeout 300 /tmp/atl-dijkstra-gcc/benchmarks/graph-dijkstra \\
  --benchmark-samples 3 --benchmark-no-analysis --benchmark-warmup-time 0
```

## Pitfalls and notes

A tentative path is not a query result. Use `reachable` before requesting an
incoming edge. A settled target gives an exact path even if other vertices
remain unsettled; call `finish()` when all distances are needed. All sources
remain roots even with zero-weight connections. Parallel arcs retain their
identity, so a parent vertex alone cannot identify the chosen arc.

## How it works

Result arrays hold tentative distances, predecessors and incoming arcs.
A dense settled marker gates every public query. Removing a minimum key
settles a vertex; its row is deferred until the next increment. Strict
relaxation preserves roots and prevents zero-weight parent cycles. Both heaps
push a new entry for every improvement, skipping already settled vertices on
extraction. Radix buckets partition keys by their highest bit differing from
the last extracted distance, moving entries to lower buckets as that minimum
advances. A lone insertion remembers its bucket and can be extracted directly,
avoiding redistribution on path frontiers. Storage selection checks both the
scan reference type and row ownership, preventing references into destroyed
generated rows. Paths follow predecessors iteratively and reverse the sequence.

## See also

- [Graphs](graph.md): traits, CSR, generated rows and BFS.
- [Persistent heaps](persistent-heap.md): experimental k shortest walks.
