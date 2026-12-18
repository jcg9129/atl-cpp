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
         detail::dijkstra_distance Dist = weight_t<Graph>,
         dijkstra_queue Queue = typename detail::dijkstra_heap<Dist>::type>
    requires std::same_as<Dist, typename std::remove_reference_t<Queue>::key_type>
class dijkstra_view;
```

The factory signatures are:

```cpp
template<typename Dist = void, detail::dijkstra_graph Graph>
    requires detail::dijkstra_distance<detail::dijkstra_distance_t<Dist, Graph>>
constexpr auto dijkstra(Graph const &g, vertex_id source);

template<typename Dist = void, detail::dijkstra_graph Graph, typename Sources>
    requires vertex_range<Sources const>
          && detail::dijkstra_distance<detail::dijkstra_distance_t<Dist, Graph>>
constexpr auto dijkstra(Graph const &g, Sources const &sources);

template<detail::dijkstra_graph Graph, dijkstra_queue Queue>
constexpr auto dijkstra(Graph const &g, vertex_id source, Queue &&heap);

template<typename Dist, detail::dijkstra_graph Graph, dijkstra_queue Queue>
    requires std::same_as<Dist, typename std::remove_reference_t<Queue>::key_type>
constexpr auto dijkstra(Graph const &g, vertex_id source, Queue &&heap);

template<detail::dijkstra_graph Graph, typename Sources, dijkstra_queue Queue>
    requires vertex_range<Sources const>
constexpr auto dijkstra(Graph const &g, Sources const &sources, Queue &&heap);

template<typename Dist, detail::dijkstra_graph Graph, typename Sources,
         dijkstra_queue Queue>
    requires vertex_range<Sources const>
          && std::same_as<Dist, typename std::remove_reference_t<Queue>::key_type>
constexpr auto dijkstra(Graph const &g, Sources const &sources, Queue &&heap);
```

Each accepts either a single `vertex_id` or a range of sources:

| Call | Distance type / queue |
|---|---|
| `dijkstra(g, sources)` | graph weight type / default heap |
| `dijkstra<Dist>(g, sources)` | explicit Dist / default heap for Dist |
| `dijkstra(g, sources, heap)` | heap's key_type / supplied heap |
| `dijkstra<Dist>(g, sources, heap)` | explicit Dist must equal heap's key_type; otherwise rejected by constraints |

The heap overloads take `Queue &&heap`, preserving lvalue references and
moving rvalues into the view. Without a heap, `Dist = void` selects the graph
weight type. With a heap, an omitted Dist is deduced from its key type; an
explicit Dist, including void, must equal that key type. Request
wider sums with `dijkstra<std::int64_t>(g, source)` or a heap with
`key_type = std::int64_t`; conversion happens before addition.

Defaults are [`atl::radix_heap<Dist, vertex_id>`](radix-heap.md) for integral
Dist and IEEE binary32/binary64 floating Dist. Other floating representations
use [`atl::indexed_d_ary_heap<Dist, 4>`](indexed-d-ary-heap.md). Supplied queues
retain their own extraction strategy. There are no heap policy template
parameters on the factory, and the default never depends on graph shape.

The radix default is fastest on random and road-like inputs. On long, thin or
square grids (many vertices with few, similar-length arcs) the indexed 4-ary heap
is faster; pass it explicitly there, e.g.
`dijkstra(g, s, atl::indexed_d_ary_heap<Dist>{})`. See
[measured performance](#measured-performance).

\include shortest-paths/heap.cpp

### Queue contract

The public `template<typename Queue> concept dijkstra_queue` requires a
numeric `key_type`, `void push(key_type, vertex_id)`,
`std::pair<key_type, vertex_id> pop()`, a const `empty()` convertible to bool,
and `void reset(std::size_t n)`. Integral keys exclude bool; floating keys
are supported. Reset empties the queue for ids in [0, n) and restores its
insertion bound; Dijkstra calls it before inserting any sources. For an
unchanged domain, reset must retain capacity and cost O(queued entries + 1),
with a key-width constant for radix buckets. Push may
insert a duplicate or decrease the existing vertex's key. Pop returns a
minimum key and vertex. Pushed keys are at least the last popped key.
Lazy queues may return a vertex more than once; Dijkstra skips already-settled
vertices. Both public heaps model this contract.

A supplied lvalue heap is borrowed: keep it alive and exclusively available
to the search until the search is finished or destroyed, including across
early stops and moves. An rvalue heap is owned by the search. The view is move-only; `clone()`
returns an independent snapshot that owns a copy of the queue, even when the
original search borrows its queue. Cloning requires a copyable queue and
predecessor storage and costs linear time and storage in the retained state.

Each source is a root with `parent == vertex` and distance zero, including sources joined by zero-weight
arcs. Duplicate sources are ignored. Equal-distance settlement order and
choices among equally short paths are unspecified.

For `dijkstra_view<Graph, Dist, Queue>`, let `Edge = edge_t<Graph>`:

| Signature | Result |
|---|---|
| `constexpr dijkstra_view(Graph const &g, vertex_id source, Queue heap = Queue{})` | same search as the single-source factory |
| `constexpr dijkstra_view(Graph const &g, Sources const &sources, Queue heap = Queue{})` | same multi-source search, requires `vertex_range<Sources const>` |
| `constexpr iterator begin()` | start over from the sources, retaining storage |
| `constexpr std::default_sentinel_t end() const` | exhaustion sentinel |
| `constexpr auto rest()` | subrange from the current settlement and `std::default_sentinel`; starts if never begun |
| `constexpr dijkstra_view &restart(vertex_id source)` | reset and reseed in retained storage |
| `constexpr dijkstra_view &restart(Sources const &sources)` | reset and reseed with multiple sources |
| `constexpr dijkstra_view &finish() &` | settle and expand everything left, return `*this`; repeated calls are harmless |
| `constexpr dijkstra_view finish() &&` | on a temporary: finish, then return the search by move, so `auto s = dijkstra(g, src).finish();` costs no copy and `auto &s = dijkstra(g, src).finish();` does not compile |
| `constexpr bool reachable(vertex_id v) const` | whether `v` has settled |
| `constexpr Dist distance(vertex_id v) const` | exact settled distance, otherwise `std::numeric_limits<Dist>::max()` |
| `constexpr vertex_id parent(vertex_id v) const` | settled predecessor, self for roots, `none` for unsettled vertices |
| `constexpr Edge const &edge_to(vertex_id v) const` | the particular arc `parent(v) -> v` used by the search |
| `constexpr std::vector<vertex_id> path_to(vertex_id t) const` | vertices from a nearest source through `t`; empty if unsettled |
| `constexpr auto edges_to(vertex_id t) const` | owning range of reference wrappers transformed to `Edge const &`, in path order; empty for roots or unsettled vertices |

Direct `dijkstra_view(g, sources, heap)` deduction also uses the heap key type
and preserves borrowed lvalues versus owned rvalues. Without a heap, direct
deduction uses the graph weight type and its default queue.

The input iterator has `value_type = settled<Dist>`,
`difference_type = std::ptrdiff_t`, `iterator_concept = std::input_iterator_tag`,
`operator*() const` returning `settled<Dist>` by value (the parent is read on
dereference, so loops that ignore it never load it), prefix increment returning `iterator &`, void
postfix increment and equality with `std::default_sentinel_t`. The default
iterator compares equal to the sentinel. Iterator copies share one cursor.

### Early stop and lifetimes

Construction initializes sources and result storage without scanning edges or
settling roots. `begin()` settles a vertex; increment expands its entire row
and settles the next vertex. An immediate `break` scans nothing further.
Only settled results are visible: even an enqueued vertex reports unreachable
until yielded. Settled results are exact and survive resumption.

A new `begin()` starts over from the sources, invalidates prior cursors and
reuses storage, just as BFS and DFS do; it costs O(K) plus the reset. Iterating twice gives the same sequence
(for equal-distance ties, the queue determines order). Keep an iterator and
increment it to continue after `break`, or iterate `search.rest()`, a
`std::ranges::subrange` including the current settlement. `finish()` expands
the current vertex and runs to exhaustion; before the first begin it runs
from the sources. `restart(source)` and `restart(sources)` replace the roots.
For sparse runs, reset restores distance, predecessor and settlement state
only for vertices whose distance was first written, then clears the queue.
The touched list receives one entry per vertex, never per relaxation, and its
capacity is capped at n/64 IDs without an upfront reserve. Once the run exceeds
that bound, recording stops and the next reset clears the arrays. The dense
clear is bounded by a constant times the preceding run's discoveries, and the
next run starts with sparse bookkeeping again. Reset cost remains
O(previously touched vertices + queued entries + 1), with a key-width
constant for radix buckets; the first begin pays no reset. Capacity is retained
so repeating a run allocates no storage after the first run. Custom queues
must meet the same reset contract for an unchanged vertex domain. The search
must outlive its iterators. Settlements are yielded by value: bind them with `auto` or
`auto const &`; `auto &` does not compile. Moving or assigning the search
invalidates iterators.
The move-only search remains a ranges view. `clone()` snapshots its result
state and independently copies its queue; cursors still belong to the original
search. Range adaptor pipelines on named views need `std::move(search)` or
`search.clone()`. Use `std::ranges::ref_view(search)` when queries must observe
the original search. Moved-from searches are valid and empty under the
[graph view contract](graph.md#representations); `restart(...)`
restores their vertex storage and starts a new run on the same graph.
Reseeding, beginning and advancement provide the basic exception guarantee: after
an allocation, queue or graph scan exception the search stays valid and can be
destroyed, moved, begun again or restarted. Continuing the interrupted run
(incrementing, `rest()`, `finish()`) and its queries are unspecified until a
successful `begin()` or `restart(...)`. A custom queue must leave its contents
unchanged when `push` or `pop` throws, and copies of owned predecessor edges
must not throw. If collecting replacement sources
throws, the search has no sources or reached vertices, and every subsequent
`begin()` is empty until a successful `restart(...)`. After other failures, a
successful `begin()` or `restart(...)` restores the same state as a fresh search.
A replacement source range passed to `restart(sources)` must not read the search
being restarted; materialize any sources derived from it beforehand.
Fully consuming `std::ranges::ref_view(search) | std::views::take(k)` performs
an increment after the k-th yield, so it may settle one additional vertex; `take(0)` can still settle a root.

Keep the graph alive and unchanged while using the search. C++23 range-for
extends a temporary graph's lifetime through that loop; storing a search made
from a temporary graph leaves a dangling graph reference.

Incoming edges are borrowed when the scan yields an actual `Edge` lvalue and
the row is a graph reference or a borrowed range (CSR spans, for example).
Stable random-access rows store the parent id and exact row offset together;
other borrowed rows store an edge pointer. `edge_to` returns only a const
reference, valid while that graph storage lives unchanged. Owning generated rows, including inline arrays whose
iterators yield lvalues, and generated prvalue edges instead store copies.
Those references last until the next restart (including a new `begin()`),
move, assignment or destruction of the search.
Settled copies never change during continuation. `edges_to` owns its sequence
of references; its underlying edges follow the same lifetime rules.

## Complexity

Let n be the vertex count, K the supplied source count including duplicates,
r the settled vertices and e the scanned arcs. Construction takes O(n + K)
time and O(n + K) storage without scanning. Queries are O(1); `path_to` and
`edges_to` take O(path length + 1) time and storage. No operation recurses.
Each increment expands one row and may discard many stale heap entries;
constant-time increments are not promised.

With an indexed 4-ary heap, total time
O(n + K + (e + K) log(n + 1)) and O(n + K) storage, including the saved sources. Radix queues take
O(n + K + (e + K) b), with b the distance encoding bit width. Retained radix
bucket capacities have the conservative bound
O(n + (e + K) b): a bucket keeps its allocation after redistribution, so
historical peaks in different buckets can coexist. For a fixed built-in
distance type b is constant. A supplied queue adds its own initialization,
update, extraction and retained-capacity costs. Copied-edge storage adds
O(n) elements. Graph generation, edge copies and accessors add their own costs.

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

Dedicated server (Hetzner ccx23, AMD EPYC Milan, 4 vCPU), GCC 15.2, `-O2`,
assertions off; minimum of three runs of 25 samples (commit 37aaa72). Peak MB is
the extra live heap of one untimed run with the result alive (see below).
"atl loop" iterates the default search to the end; "eager loop" is a
hand-written search over the same arrays and heap.

Full search, ms (peak MB):

| input | atl `finish()` | atl loop | eager loop | atl indexed 4-ary | BGL | LEMON 4-ary | OR-Tools |
|---|---:|---:|---:|---:|---:|---:|---:|
| Rand-4/int | 78.4 (26) | 85.8 | 74.7 | 190 (23.1) | 267 (19.9) | 234 (18.9) | 390 (33.7) |
| Rand-4/double | 101 (58.7) | 107 | 116 | 283 (33.6) | 348 (24.1) | 312 (29.4) | 501 (50.5) |
| Rand-Len/1 | 5.7 (3.69) | 5.9 | 5.6 | 9 (2.88) | 10.3 (2.49) | 14 (2.36) | 13.6 (3.42) |
| Rand-Len/100 | 6.8 (3.98) | 7 | 6.6 | 12.8 (2.88) | 16.5 (2.49) | 19.3 (2.36) | 28.8 (4.21) |
| Rand-Len/10⁶ | 5 (3.43) | 5.2 | 4.9 | 11.7 (2.88) | 18 (2.49) | 18.9 (2.36) | 26.4 (5.78) |
| Rand-1:4 | 4.6 (0.373) | 5 | 5.3 | 5.1 (0.115) | 6.6 (0.09) | 17.1 (0.099) | 10.4 (0.476) |
| Square | 94 (12.9) | 95.7 | 92.8 | 81.8 (16.8) | 90.9 (16.8) | 105 (16.8) | 109 (29.5) |
| Wide | 40.9 (8.98) | 40.8 | 40.5 | 62.1 (9.18) | 78.8 (8.78) | 80 (9.18) | 89.4 (15.3) |
| Long | 19.2 (6.36) | 19.8 | 19.1 | 13.9 (8.39) | 14.8 (8.39) | 24.2 (8.39) | 25.4 (14.7) |
| PHard | 17.4 (11.5) | 18.1 | 18.1 | 25 (5.27) | 30.7 (5.25) | 35.4 (5.27) | 161 (10.5) |
| road NY | 23.2 (4.58) | 23.7 | 24.3 | 23.7 (5.34) | 22.8 (5.3) | 24.4 (5.32) | 24.8 (8.5) |

Early stop at the median vertex, ms:

| input | atl loop | eager loop | atl indexed 4-ary | BGL | LEMON 4-ary | OR-Tools |
|---|---:|---:|---:|---:|---:|---:|
| Rand-4/int | 52.5 | 47.1 | 109 | 153 | 130 | 132 |
| Rand-4/double | 65.8 | 70.4 | 162 | 201 | 172 | 167 |
| Rand-Len/1 | 4.8 | 4.3 | 3.6 | 7.3 | 9.6 | 8.1 |
| Rand-Len/100 | 4.1 | 3.9 | 7.5 | 9.4 | 10.8 | 11.4 |
| Rand-Len/10⁶ | 3.2 | 2.9 | 6.6 | 9.4 | 10 | 9.8 |
| Rand-1:4 | 1.9 | 1.8 | 1.9 | 3.1 | 9.3 | 5.4 |
| Square | 45.9 | 44.1 | 39.9 | 45 | 52.2 | 55.8 |
| Wide | 18.8 | 17.8 | 26.6 | 38.8 | 37.4 | 45 |
| Long | 9.9 | 9.7 | 7.4 | 7.6 | 12.3 | 13.5 |
| PHard | 8.9 | 8.8 | 12.4 | 15.2 | 17.4 | 70.7 |
| road NY | 9.3 | 10.5 | 8.9 | 9.4 | 11.2 | 11.5 |

- The radix default is 2.6-3.6x faster than Boost Graph on random inputs and
  PHard, 1.9x on Wide, and level on Square and road NY.
- On Long and Square the indexed 4-ary heap is the fastest contender (13.9 and
  81.8 ms); pass it explicitly on such grids.
- The radix heap keeps superseded entries until they surface, so its peak memory
  exceeds the indexed heaps' on dense random inputs (Rand-4 double: 58.7 MB vs
  33.6 MB for the 4-ary heap and 24.1 MB for Boost).
- Iterating the view costs about the same as `finish()` and as the eager loop:
  within 2-4% on most inputs; Rand-4 int (9% here, 3-6% in other runs on the same
  server type) and the sub-5 ms early-stop rows show the largest gaps.

The reproducible [benchmark](../benchmarks/graph/dijkstra.cpp) excludes graph
construction and includes per-search result and heap storage. It races lazy
binary deletion, indexed binary and 4-ary decrease-key, the public integral radix heap, and pool-backed pairing decrease-key.
The public indexed heaps are passed directly to the library search.
Adjacent restart rows retain the view and queue across invocations. Rand-4 int
also compares fresh views with restart for 1000 different sources, stopping
after 64 settlements. Dijkstra has no caller-marker API; the epoch-marker
comparison belongs to the BFS/DFS traversal benchmark. Restart rows have no
published timing table yet.
The plain `std::priority_queue` reference uses nested pair adjacency and retains
distances only, so its storage cost differs from the other contenders.
Pairing is omitted on integral Rand-4, all Rand-Len cases, Wide and PHard
to meet the run budget after exceeding the permitted cutoff in the local pilot.
Library `finish()`, iteration and an eager callback using the exact selected
library heap compare the cost of publishing each settlement. `finish()` drains
the search and therefore has only a full-search row. All other contenders have
both full-search and early-stop rows. The early target is the median vertex in
an untimed reference settlement order; ties can change the number of vertices
settled before the same target. Setup checks arc counts, endpoint ranges,
nonnegative lengths, generator reachability and candidate distances with `REQUIRE`.

Optional external rows use the same arcs, source, distance type and early target:

| Library | Static representation and search | Early stop |
|---|---|---|
| LEMON | `StaticDigraph`, `Dijkstra` with default `BinHeap`, `DHeap` of arity 4, and `RadixHeap` for `int` | `init(); addSource(s); processNextNode()` until the target is processed |
| Boost Graph Library | directed `compressed_sparse_row_graph`, `dijkstra_shortest_paths_no_color_map` with its default indexed 4-ary heap | visitor throws a private exception from `examine_vertex(target)`, caught at the search boundary |
| OR-Tools | `util::StaticGraph<>`, `BoundedDijkstraWrapper::RunBoundedDijkstra` with the maximum distance limit | `OneToOneShortestPath` on the same wrapper |

Each external row includes its library version in its name, so the benchmark
recorder retains versions with every run without a separate metadata format.
LEMON 1.3.1 uses allocator APIs removed in C++20; all its code is isolated in a
C++17 translation unit behind a header with no LEMON includes. Its radix heap
only supports `int` priorities, so it is omitted for `double` and `int64_t`.
The BGL and OR-Tools adapters compile as C++23. LEMON and BGL use the Boost
Software License 1.0; OR-Tools uses Apache 2.0.

Graph conversion, arc sorting and static graph construction happen once per
input outside timing. Each timed call constructs fresh library search state,
including its distance/predecessor arrays and heap: OR-Tools does not reuse a
wrapper's allocations between samples. The returned search owns the results;
copying distances or computing a checksum is unnecessary. Result storage differs
between libraries (atl also retains incoming edges and uses a settled marker
except with its built-in indexed heaps).
Every full distance, or the target distance for early stop, is checked against
the reference in untimed setup. LEMON processes the target's outgoing arcs before
returning; atl and BGL stop before that expansion. OR-Tools uses its documented
one-to-one stopping implementation. BGL's early rows include one exception per
search; their cost is measured along with the search. The no-color-map API avoids
a separate color array, so the plain color-map Dijkstra is not duplicated.
The direct OR-Tools wrapper avoids the thread-pool and many-to-many container
setup of `shortest_paths.h` and supports both integral and floating distances.

`ATL_BENCH_EXTERNAL` defaults to ON when at least one library is discoverable,
OFF otherwise. Missing libraries emit a configure message and omit their rows;
`-DATL_BENCH_EXTERNAL=OFF` builds without any external dependency. Fresh server
builds find Ubuntu's `liblemon-dev` and `libboost-graph-dev` in system locations
and OR-Tools under `/opt/or-tools`, so the recorder needs no additional flags.
For unpacked libraries, set `ATL_BENCH_EXTERNAL_PREFIX` to the prefix containing
`include` and `lib`, and `ATL_BENCH_ORTOOLS_PREFIX` to the OR-Tools prefix
(default `/opt/or-tools`). A previously configured OFF option needs explicitly
enabling after installing libraries. OR-Tools uses its CMake package when its
dependencies resolve, otherwise its shared libraries and Abseil libraries;
the benchmark has a build rpath for the library directory.

The shared [inputs](../benchmarks/graph/inputs.hpp) independently reimplement the
nonnegative distributions from **SPLIB (1994)** by **Boris V. Cherkassky,
Andrew V. Goldberg and Tomasz Radzik**, with acknowledgment to their work and
[source mirror](https://github.com/skvadrik/cherkassky_goldberg_radzik).
The source and `inputs/*` scripts define the distributions where the prose
documentation disagrees. Each instance has its own seeded `std::mt19937_64`;
streams need not match SPLIB bit for bit. Bounds below are inclusive.

| Family | Parameters | Lengths and source |
|---|---|---|
| Rand-4 | n=2^20, m=4n, seed=261 | cycle 1; random [0,10000]; source 0; `int` |
| Rand-4 floating | same graph and seed | same lengths stored as `double`; source 0 |
| Rand-Len | n=2^17, m=4n, C in {1,100,10^6}, seed=961 | cycle 1; random [0,C], except C=1 uses [1,1]; source 0; `int` |
| Rand-1:4 | n=4096, m=n²/4, seed=551 | cycle 1; random [0,10000]; source 0; `int` |
| Square | 1024 layers × 1024 vertices, seed=571 | double rings [0,10000]; forward/source [1000,10000]; `int` |
| Wide | 16 layers × 32768 vertices, seed=181 | same lengths as Square; `int` |
| Long | 32768 layers × 16 vertices, seed=181 | same lengths as Square; `int` |
| PHard | 8192 layers × 32 vertices, seed=611 | single rings 1; 64 extra arcs/layer [0,100]; forward [1000,10000] × dx²; `int64_t` |

Rand inputs contain a Hamiltonian cycle followed by independent random arcs
with distinct endpoints; parallel arcs are allowed. Grid inputs have an extra
source vertex with id X*Y and arcs to all vertices of layer zero. Ordinary
grids connect aligned vertices in consecutive layers. PHard reproduces
`-cc -cl1 -cm1 -ax64 -ix5 -ih5 -in0 -is1`: forward offsets are 1, 6, 11, 16,
21, clipped at the last layer. Its multipliers **multiply** the base length;
source lengths remain [1000,10000]. The header also provides Acyc-Pos
(`spacyc(n,m,max_len,seed)`): a length-one Hamiltonian path plus random
forward arcs with lengths [0,max_len]. Its optional n=2^20, m=16n race is
omitted to reserve the run budget for the required families. Negative-length
families are excluded.

The road input is **USA-road-t.NY**, from the **DIMACS 9th Shortest Paths
Implementation Challenge**, public domain: **264,346 nodes / 733,846 arcs**.
Set `ATL_BENCH_DATA` to the directory containing the plain-text
`USA-road-t.NY.gr`. The reader converts 1-based ids to 0-based ids and uses
**source vertex 0**, with `int64_t` weights and distances. An unset variable or
missing/unreadable file produces a Catch2 `SKIP`. Compressed files are not read.
The benchmark never downloads data. Malformed files fail instead of silently
skipping. Tiny local fixtures can exercise the same reader and road case.

Integral and IEEE binary32/binary64 distances select monotone radix buckets;
other floating representations select indexed 4-ary decrease-key. Queue
selection does not inspect graph shape.

Every timed row also uses the shared benchmark memory probe. The recorder's
`peak MB` column counts extra peak live `operator new` bytes in an untimed
search with the returned result alive, including fresh search arrays and heap,
excluding the prepared graph. See [benchmark conventions](conventions.md#benchmarks)
for units, allocation overhead, RSS cross-checks and lower-bound labeling.
Boost early-stop rows use a throwing visitor: exception-runtime storage bypasses
`new`, so their peak is a lower bound.

Reproduce after building the benchmark (substitute the external build path):

```sh
timeout 1200 /tmp/atl-dijkstra-gcc/benchmarks/graph-dijkstra \
  --benchmark-samples 25
```

Compare plain `-O2` and `-O2 -march=native`, with assertions disabled, and
record repeated dedicated-server runs using the repository benchmark recorder.

## Pitfalls and notes

A tentative path is not a query result. Use `reachable` before requesting an
incoming edge. A settled target gives an exact path even if other vertices
remain unsettled; call `finish()` when all distances are needed. All sources
remain roots even with zero-weight connections. Parallel arcs retain their
identity, so a parent vertex alone cannot identify the chosen arc.

## How it works

Result arrays hold tentative distances and predecessors, including exact incoming
arc coordinates for stable random-access rows.
A finite distance and absence from a built-in indexed heap identify a settled
vertex; other queues use a dense settled marker to gate public queries.
Removing a minimum key settles a vertex; its row is deferred until the next
increment. Strict relaxation preserves roots and prevents zero-weight parent cycles. The indexed
heap decreases an existing entry on improvement; the radix heap
pushes a new entry. Filtered radix extraction drops obsolete distances while
redistributing buckets, avoiding repeated moves of stale entries. Other lazy
queues skip already settled vertices on extraction. Radix buckets partition
keys by their highest bit differing from the last extracted distance, moving
entries to lower buckets as that minimum advances. Storage selection checks both the
scan reference type and row ownership, preventing references into destroyed
generated rows. Paths follow predecessors iteratively and reverse the sequence.

## See also

- [Graphs](graph.md): traits, CSR, generated rows and BFS.
- [Radix heap](radix-heap.md): monotone integral priority queue.
- [Indexed d-ary heap](indexed-d-ary-heap.md): bounded frontier storage and decrease-key.
- [Persistent heaps](persistent-heap.md): experimental k shortest walks.
