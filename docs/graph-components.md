# `atl::graph` components

Use `scc` for directed mutual reachability, `two_edge_connected_components`
for undirected bridge contraction, and `biconnected_components` for edge
blocks and articulation points. These are static whole-graph decompositions;
use disjoint sets when edges arrive incrementally and only connectivity matters.

```cpp
#include <atl/graph/scc.hpp>
#include <atl/graph/two_edge_connected_components.hpp>
#include <atl/graph/biconnected_components.hpp>
```

All three accept `template<detail::scannable_graph Graph>` and take
`Graph const &g`. This builds on `adjacency_graph`: targets come from
`target(edge)`; reference-returning rows must be const-iterable forward
ranges, while value-returning rows must be sized random-access ranges,
default-initializable and assignable. CSR, nested vectors, stable list rows,
and generated adjacency need no algorithm-specific wrapper. Write n for the
vertex count and m for the number of stored arcs (both directions count in an
undirected graph). See the
[graph vocabulary and representations](graph.md).

## Strongly connected components: `scc`

\include graph-components/scc.cpp

Expected stdout:

\include graph-components/scc.out

### API

```cpp
template<detail::scannable_graph Graph>
constexpr vertex_partition scc(Graph const &g);
```

Returns an owning `vertex_partition` from `<atl/graph/partition.hpp>`:
`component[v]` is dense in `[0, count())`, `same(u, v)` compares classes,
and `groups()` materialize vertices in ascending order within
each component. See [partitions](graph.md#vertex-groups-and-partitions).
Component ids form a topological order of the condensation:
`component[u] <= component[v]` on every edge. Ascending ids support DAG
DP; unrelated components have no prescribed relative order.

### Complexity and preconditions

O(n + m) time and O(n) auxiliary storage, assuming O(1) graph access,
target extraction and iterator operations. Accessor and generated-row costs
are additional. Search state lives in heap vectors; path depth does not add
recursive calls, including on a path of a million vertices.

Asserted with `ATL_ASSERT`: `vertex_count(g) < none` (`none == 2^32 - 1`)
and every edge target is in `[0, vertex_count(g))`. Integral endpoint
conversion also checks representability in `vertex_id`. Index-resumed rows
contain at most `none` arcs (asserted by the shared scanner). Documented only:
adjacency remains unchanged, repeated access preserves row order, and
reference-returning rows remain valid during the call. Allocations may throw;
assertion-disabled calls still require these preconditions. An empty graph
returns zero components.

Before searching, a terminal suffix whose edges only reach the same or larger
vertices is settled as singleton components. If a later close contains every
vertex of the remaining prefix, that prefix is filled with component zero in
one pass and the suffix labels are normalized directly. Both shortcuts retain
the same partition and topological ordering of component ids, though unrelated
components may receive different numeric ids, and need no additional storage.

### Measured performance

The library single-array iterative Tarjan search races Tarjan with separate low-links,
Tarjan expressed through DFS events, Gabow path boundaries and Kosaraju's
transpose plus second traversal. Kosaraju uses O(n + m) heap storage for its
transpose and traversal buffers; the other SCC engines use O(n) auxiliary
storage. Shapes use n=1e6 unless stated otherwise in the table. The
nested-vector and forward-only cases run the library algorithm; groups() materializes an already computed partition.

[benchmarks/graph/scc.cpp](../benchmarks/graph/scc.cpp).

Fixed-seed Graph500-style R-MAT inputs use a skewed quadrant distribution, a fixed edge
factor, shuffled arcs and permuted vertex labels; the exact generator parameters are in
[inputs.hpp](../benchmarks/graph/inputs.hpp). Unpacked [SNAP edge
lists](https://snap.stanford.edu/data/) and the [DIMACS New York road
graph](http://www.dis.uniroma1.it/challenge9/download.shtml) are read from
`ATL_BENCH_DATA`, with missing files reported as skipped rows (Leskovec and Krevl, SNAP
Datasets, 2014; the 9th DIMACS Challenge); directed SNAP arcs and road arcs are used as
given.

Benchmarks are built in CI and
measured separately.

AMD EPYC-Milan (4 dedicated vCPU), GCC 15.2.0, `-O2 -DNDEBUG`, 2026-12-10; Boost
1.83.0, LEMON 1.3.1, OR-Tools 9.15 (C++17 adapters). Minimum of 3 runs of 15
samples, milliseconds; n=1e6 unless stated. Every contender's partition is
checked against the library's outside timing.

| Input | library | Gabow | Tarjan | Tarjan via events | Kosaraju | OR-Tools | Boost Graph | LEMON |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| random m=4e6 | 99.7 | 120 | 145 | 146 | 178 | 108 | 256 | 425 |
| random n=1e5 m=4e5 | 4.8 | 5.5 | 5.5 | 6.0 | 9.1 | 5.1 | 7.7 | 14.0 |
| random n=4e6 m=1.6e7 | 1124 | 1349 | 1422 | 1416 | 1622 | 975 | 2022 | 3187 |
| one giant SCC, m=4e6 | 103 | 116 | 147 | 132 | 184 | 110 | 230 | 385 |
| many tiny SCCs (cycles of 2-8) | 9.6 | 9.7 | 9.7 | 10.0 | 17.8 | 8.5 | 14.7 | 16.1 |
| giant cycle + chords | 13.7 | 14.7 | 15.7 | 15.4 | 55.9 | 51.1 | 53.8 | 60.5 |
| 2000x2000 grid, both directions | 37.7 | 39.7 | 42.2 | 42.0 | 81.7 | 89.5 | 214 | 137 |
| 2000x2000 grid, right/down | 9.3 | 9.6 | 8.2 | 8.2 | 8.1 | 30.4 | 177 | 46.7 |
| deep DAG | 6.9 | 6.9 | 6.7 | 7.1 | 6.7 | 14.0 | 41.3 | 32.3 |
| path | 1.7 | 1.8 | 1.7 | 1.7 | 1.4 | 7.6 | 15.3 | 9.0 |

Peak additional memory is slightly above OR-Tools' on the large random input
(92.6 versus 90.7 MB), and lower on the right/down grid (16 versus 32 MB).
All engines keep the active vertex's state in registers, save only
suspended parents, and resume rows from a compact position. Before the search,
every engine settles the trailing run of vertices whose arcs all point to
themselves or to larger, already settled vertices: they are singleton
components in topological order. This is what makes the right/down grid, the
deep DAG and the path fast. The scan settles the maximal eligible terminal
suffix, stopping at the first row with a smaller target; a graph with an
arbitrarily ordered prefix can still have a large eligible suffix. OR-Tools
still wins on the large random input and on many tiny SCCs
(about 13%). The engines remain in
`experimental/atl/experimental/graph/scc_variants.hpp` as `scc_by_tarjan_events`,
`scc_by_tarjan`, `scc_by_gabow` and `scc_by_kosaraju`.

`groups()` returns a `vertex_groups` range of read-only spans over one members
array plus offsets, using at most two allocations even for millions of singletons.

### Pitfalls and notes

Self-loops and parallel arcs are supported. Do not infer reachability merely
from ordered ids: the ordering is a necessary condition along edges.
`groups()` owns independent storage. SCC uses an index scan
position on random-access rows; forward-only rows retain iterators.
The row adapter allocates separate adjacency storage, so the timing comparison
also includes memory-layout effects and does not isolate scan-position cost.

## Condensation: `condensation`

```cpp
#include <atl/graph/condensation.hpp>
```

\include graph-components/condensation.cpp

Expected stdout:

\include graph-components/condensation.out

### API, complexity and preconditions

```cpp
struct keep_parallel_arcs_t { explicit keep_parallel_arcs_t() = default; };
inline constexpr keep_parallel_arcs_t keep_parallel_arcs{};
template<detail::scannable_graph Graph>
constexpr csr<vertex_id> condensation(Graph const &g, vertex_partition const &partition);
template<detail::scannable_graph Graph>
constexpr csr<vertex_id> condensation(Graph const &g, vertex_partition const &partition,
                                      keep_parallel_arcs_t);
```

Returns an unweighted graph over `partition.count()` component ids, including
unused ids. Every original arc between different classes contributes its
component pair. Internal arcs, including self-loops, are always dropped. By
default there is one arc per pair; `keep_parallel_arcs` retains original
multiplicities for path counting. Weights are ignored. Each output row scans
member vertices in ascending original vertex order, then arcs in their original
row order. Deduplication retains only the first occurrence of each target.

Time and storage are O(n + m + partition.count()), normally O(n + m) for SCCs.
The extra component-count term matters for arbitrary partitions with unused ids.
Graph access costs are additional; allocations may throw. The graph has the same
asserted and documented preconditions as `scc`. Asserted additionally: one valid
component id per graph vertex, `count() + 1` fits `size_t`, and stored output arcs
fit `uint32`. Public partition arrays must preserve their invariants.

### Measured performance

No timings recorded; the implementation leaves SCC and CSR construction unchanged.

### Pitfalls and notes

An SCC partition guarantees a DAG, with arcs from smaller to larger ids.
Arbitrary partitions are accepted and can produce cycles. Multiplicity changes
path counts, so select the tag when original parallel choices matter.

### How it works

A stable grouping puts member vertices in ascending order within each class.
Scanning one component at a time lets a target marker store the last source
component that emitted it. Thus deduplication needs neither sorting nor clearing
a marker array per row, and every original arc is scanned once.

## Two-edge-connected components: `two_edge_connected_components`

\include graph-components/bridges.cpp

Expected stdout:

\include graph-components/bridges.out

### API

```cpp
template<detail::scannable_graph Graph>
constexpr vertex_partition two_edge_connected_components(Graph const &g);
```

The return type and grouping operations match `scc`. Removing all bridges
leaves these vertex classes: an input edge `{u, v}` is a bridge iff
`!result.same(u, v)`. Contracting the classes gives a bridge forest. Root
each connected component's bridge tree at the class holding its lowest
vertex; parents have smaller ids than children. No order is promised across
connected components. Isolated vertices form singleton classes.

### Complexity and preconditions

O(n + m) time and O(n) auxiliary heap storage under the same access-cost
assumptions as SCC, with no recursion proportional to graph depth.
The vertex-count and target-range preconditions are asserted as for SCC.
Documented only: each undirected edge supplies both directed arcs, including
each parallel copy; row order and lifetimes satisfy the shared scan contract.
A self-loop may occur without affecting the result. Asymmetric input violates
the contract and is not checked. The empty graph has zero classes.
Allocation failures propagate.

### Measured performance

The single-array library search races low-link arrays, Gabow boundaries and
two-pass chain decomposition with parent walks. Each call computes a whole
partition; adjacency construction and correctness comparisons are outside timing.
The comparison includes random graphs at n=1e5, n=1e6 and n=4e6 (m=4n),
a million-vertex cactus, a random tree with a few chords, a 2000x2000 grid,
a million-vertex path, and parallel edges, alongside the original shapes.
Every row reports peak search allocation through `benchmarks/memory.hpp`.
With `ATL_BENCH_EXTERNAL=ON`, available LEMON rows use
`biEdgeConnectedComponents` and `biEdgeConnectedCutEdges`; Boost derives
bridges from singleton edge blocks of `biconnected_components`.
Boost's prepared graph collapses parallel copies and retains multiplicities:
a singleton block is a bridge only at multiplicity one. Self-loops are omitted
from that prepared graph. Preparation is excluded from timing and search memory.
Native class results are checked up to relabeling; native bridge flags are
checked in original edge order and their non-bridge partition is checked too.
The table below predates these additional rows.

[benchmarks/graph/two_edge_connected_components.cpp](../benchmarks/graph/two_edge_connected_components.cpp).

Fixed-seed Graph500-style R-MAT inputs use a skewed quadrant distribution, a fixed edge
factor, shuffled arcs and permuted vertex labels; the exact generator parameters are in
[inputs.hpp](../benchmarks/graph/inputs.hpp). Unpacked [SNAP edge
lists](https://snap.stanford.edu/data/) and the [DIMACS New York road
graph](http://www.dis.uniroma1.it/challenge9/download.shtml) are read from
`ATL_BENCH_DATA`, with missing files reported as skipped rows (Leskovec and Krevl, SNAP
Datasets, 2014; the 9th DIMACS Challenge); directed SNAP inputs are symmetrized for this
undirected benchmark and road arcs are used as given.

Benchmarks are built in CI and
measured separately.

AMD EPYC-Milan (4 dedicated vCPU), GCC 15.2.0, `-O2 -DNDEBUG`, 2026-12-10; Boost
1.83.0, LEMON 1.3.1 (C++17 adapters). Minimum of 3 runs of 15 samples,
milliseconds; n=1e6 unless stated. Boost has no bridge finder, so its row derives
bridges from `biconnected_components` (a bridge is a one-edge block). Every
contender's partition and bridge set are checked outside timing.

| Input | library | low link | Gabow | chain decomposition | Boost Graph | LEMON components |
|---|---:|---:|---:|---:|---:|---:|
| random m=4e6 | 208 | 222 | 216 | 335 | 674 | 1050 |
| random n=1e5 m=4e5 | 7.8 | 7.1 | 7.2 | 12.5 | 42.6 | 19.4 |
| random n=4e6 m=1.6e7 | 1654 | 1751 | 1622 | 2580 | 3398 | 5481 |
| giant cycle + chords | 17.3 | 16.4 | 15.9 | 37.9 | 225 | 307 |
| deep path + chords | 17.5 | 16.2 | 16.0 | 39.1 | 220 | 320 |
| cactus | 8.2 | 8.1 | 7.6 | 16.1 | 103 | 26.6 |
| random tree | 30.8 | 38.9 | 34.0 | 55.5 | 276 | 136 |
| many bridges (tree plus few chords) | 31.4 | 38.9 | 34.0 | 55.3 | 276 | 141 |
| 2000x2000 grid | 43.6 | 40.3 | 41.0 | 70.3 | 669 | 103 |
| path | 7.5 | 7.2 | 7.8 | 10.3 | 31.8 | 14.6 |
| parallel edges | 8.6 | 7.7 | 7.9 | 11.8 | 32.8 | 18.5 |

The library's single discovery/low-link/component array wins on trees and
bridge-heavy graphs and has the smallest peak memory on every row (random
n=4e6: 91.6 MB against 124-139 MB for the other engines; random tree: 4 MB
against 8-19 MB). On cycle-heavy shapes and grids low link or Gabow can be
faster. Boost and LEMON are slower on all displayed rows. The
contenders are `two_edge_connected_components_by_low_link`,
`two_edge_connected_components_by_gabow` and
`two_edge_connected_components_by_chain_decomposition` in
`experimental/atl/experimental/graph/two_edge_connected_components_variants.hpp`.
Chain decomposition is the readable independent algorithm; tests certify
all variants against edge deletion. Experimental low-link and Gabow ids
promise the same partition, without the library's parent-order guarantee.

### Pitfalls and notes

An undirected edge list must be doubled; `undirected_csr` does this.
Exactly one arc to a DFS parent is skipped, so an additional parallel copy
is a back edge and prevents a false bridge. Self-loops alter no class.
Do not equate bridge components with vertex blocks: two cycles sharing
only a cut vertex are one bridge component and two blocks.

## Biconnected components: `biconnected_components`

\include graph-components/blocks.cpp

Expected stdout:

\include graph-components/blocks.out

### API

```cpp
template<detail::scannable_graph Graph>
constexpr block_decomposition biconnected_components(Graph const &g);

struct block_decomposition {
    std::vector<uint32> block;
    std::vector<vertex_id> top_vertices;
    constexpr std::size_t count() const;
    constexpr uint32 edge_block(vertex_id u, vertex_id v) const;
    constexpr std::vector<uint8> cut_vertex_mask() const;
    constexpr vertex_groups groups() const;
};
```

Here `uint32` and `uint8` are atl's integer aliases. Blocks partition
non-self-loop edges; cut vertices can occur in several blocks. Tree edges
correspond to non-root vertices. `block[v]` names the block of the tree edge
above `v`, or `none` for a DFS root or isolated vertex. A non-isolated,
non-cut vertex has only one block, but its entry is still `none` when it is
a DFS root. For a cut vertex the entry describes this DFS tree, rather than
every incident block. `top_vertices[b]` supplies block b's shallowest vertex.
Block ids are dense with no ordering guarantee.

| Operation | Parameters and return | Time / additional storage |
|---|---|---|
| `count()` | Number of blocks | O(1) / O(1) |
| `edge_block(u, v)` | Block id of an existing non-self-loop edge, either orientation | O(1) / O(1) |
| `cut_vertex_mask()` | One 0/1 articulation flag per vertex | O(n + count()) / O(n) |
| `groups()` | Flat vertex lists: top first, then non-root members in ascending vertex order | O(n + count()) / O(n + count()) |

The aggregate's public arrays must preserve a valid DFS block encoding:
vertex count is below `none`, block ids are valid or `none`, tops are valid
vertices outside their own non-root entries, and each block has a non-root
member. Groups and masks are independent copies. Spans obtained from flat
groups borrow that result's members and are invalidated by reallocation or
destruction of that storage.

### Complexity and preconditions

The search is O(n + m) time and O(n) auxiliary heap storage under the access
assumptions given for SCC. Depth uses explicit heap frames. The vertex-count,
valid-target, row-lifetime and symmetric-adjacency preconditions match
`two_edge_connected_components`; only the count and targets are asserted.
Allocation failures propagate. `edge_block` asserts in-range distinct
endpoints; existence of the edge is documented only, and cannot be inferred
from its structural assertions.

For `groups()`, the total membership count must fit `uint32` (asserted),
and `count() + 1` must fit `size_t` (asserted). Total membership is the number
of non-root vertices plus the block count, at most twice the number of
non-root vertices. In particular a long path needs two entries per block,
so n alone does not bound the flat offsets.

### Measured performance

The library Gabow search uses bare discovery-index boundaries and reads the
parent from the adjacent frame. Contenders store paired vertex/index
boundaries, separate low-links, or single-array state
with larger frames. Chain decomposition computes only cuts; groups() is timed
on the library result independently. Unless a row states another size, n=1e6.

[benchmarks/graph/biconnected_components.cpp](../benchmarks/graph/biconnected_components.cpp).

Fixed-seed Graph500-style R-MAT inputs use a skewed quadrant distribution, a fixed edge
factor, shuffled arcs and permuted vertex labels; the exact generator parameters are in
[inputs.hpp](../benchmarks/graph/inputs.hpp). Unpacked [SNAP edge
lists](https://snap.stanford.edu/data/) and the [DIMACS New York road
graph](http://www.dis.uniroma1.it/challenge9/download.shtml) are read from
`ATL_BENCH_DATA`, with missing files reported as skipped rows (Leskovec and Krevl, SNAP
Datasets, 2014; the 9th DIMACS Challenge); directed SNAP inputs are symmetrized for this
undirected benchmark and road arcs are used as given.

The biconnected-components comparison also includes random graphs with
n=100,000 and 4,000,000 (m=4n), a million-vertex cactus, a random tree with
1,000 extra chords, a 2000 by 2000 grid and a million-vertex path. Existing
row names remain available. Each row reports the harness's peak live heap
allocation, including the returned result; graph construction is outside the
search measurement. Optional Boost Graph and LEMON rows use separate C++17
adapter translation units with separate block and articulation-only rows.
Boost runs its algorithms over a compact undirected CSR incidence adapter;
LEMON uses SmartGraph. Each row invokes its named API once.
Boost's adapter collapses parallel copies before searching and maps the native
edge labels back to the original edges for validation; self-loops are excluded
from external searches, matching atl's block contract. Every block contender
is checked outside timing for the same partition of non-loop edges up to a
bijection of labels and the same articulation mask. The chain contender is
checked for articulation points only.

Benchmarks are built in CI and
measured separately.

AMD EPYC-Milan (4 dedicated vCPU), GCC 15.2.0, `-O2 -DNDEBUG`, 2026-12-10; Boost
1.83.0, LEMON 1.3.1 (C++17 adapters). Minimum of 3 runs of 15 samples,
milliseconds; n=1e6 unless stated. External rows show the faster of the two
builds in the run, since their code is identical in both.

| Input | library (Gabow) | single array | low link | paired boundaries | Boost Graph | LEMON |
|---|---:|---:|---:|---:|---:|---:|
| random n=1e5 m=4e5 | 6.2 | 6.0 | 6.2 | 6.3 | 12.4 | 23.0 |
| random m=4e6 | 215 | 208 | 206 | 208 | 381 | 990 |
| random n=4e6 m=1.6e7 | 1443 | 1568 | 1622 | 1564 | 2312 | 5242 |
| giant cycle + chords | 16.0 | 16.4 | 15.7 | 16.5 | 46.3 | 341 |
| deep path + chords | 16.1 | 16.5 | 16.1 | 16.8 | 79.0 | 320 |
| deep path + chords, n=4e6 | 84.3 | 114 | 85.9 | 121 | 522 | 1892 |
| cactus | 8.5 | 8.0 | 7.2 | 8.2 | 22.4 | 22.7 |
| random tree | 36.4 | 33.1 | 46.0 | 36.0 | 165 | 147 |
| many bridges (tree plus few chords) | 33.8 | 32.0 | 38.7 | 35.8 | 170 | 156 |
| 2000x2000 grid | 39.8 | 39.8 | 36.6 | 53.8 | 295 | 118 |
| path | 7.9 | 7.5 | 6.7 | 8.1 | 20.8 | 16.7 |

The library's Gabow search shares its discovery and output storage, keeps the
current boundary in a register and emits each block in one counted pass when it
closes. It is fastest on both n=4e6 inputs, within 4% of the best engine on the
random, cycle and deep-path rows, and 6-18% behind on trees, bridges, the grid,
the cactus and the path, where single array or low link wins. Its peak memory is
the lowest of the full-result engines (random n=4e6: 74.8 MB against 90.8-91.6
MB). Boost and LEMON are slower on all displayed rows.

### Pitfalls and notes

Self-loops belong to no block and influence no articulation point. An
isolated or loop-only vertex has `block[v] == none` and appears in no group.
Parallel copies share a block. A bridge itself is a two-vertex block.
The top need not be the lowest-numbered member, so a whole group need not be
sorted; cut vertices occur in every group they touch. A root is an
articulation point when it is top of at least two blocks; a non-root needs
at least one such block. Saturating the count at two prevents overflow
on high-degree stars.

## How it works

### SCC

Tarjan's low-link search keeps discovery ranks in the component array and the
active low link in a local variable. Suspended frames hold the parent vertex,
scan position and low link; completed non-roots wait on an open stack. A closing
root labels its exact open suffix: the number of members is the current rank
counter minus its discovery rank minus one. It then returns those discovery
ranks for reuse. Live ranks grow upward and final component ids descend from
n, so a single minimum comparison ignores finished vertices. A final shift
makes ids dense and topological. Each frame, vertex and arc is processed a
constant number of times.

Before the search, a terminal suffix of singleton components is settled while
each row targets only itself or already settled larger vertices. Forward-labelled
paths and DAGs can finish in this scan without DFS stacks. The historical timing
tables above describe the implementation measured on their stated dates.

### Bridge components

The same single-array invariant closes a component whenever no path from its
subtree reaches a proper ancestor. The incoming tree edge is then a bridge.
Skipping one reverse parent arc admits every parallel back edge. Final ids
descend as components close, so shifting preserves parent-smaller-than-child
order in each bridge tree. Every stack entry is pushed and popped once.

### Blocks

Gabow's pending boundaries store parent discovery indices. A back edge to w
pops boundaries whose parent lies strictly below w; equality preserves a
parallel-pair block. The live indices increase up the stack, so at a child's
postorder equality with its parent's index identifies its surviving boundary.
The parent's frame is immediately below the child. A surviving boundary
closes a block and pops its still-open subtree vertices. Each boundary is
popped at most once, establishing linear time. Tree-edge labels plus each
block's top recover any non-self-loop edge's block in O(1): two blocks share
at most one vertex, so one endpoint's entry either contains the other or
that other endpoint must supply the block.

Algorithm references: Tarjan (1972), “Depth-first search and linear graph
algorithms”; Pearce (2005), “An Improved Algorithm for Finding the
Strongly Connected Components of a Directed Graph”; Gabow (2000),
“Path-based depth-first search for strong and biconnected components”;
Schmidt (2013), “A simple test on 2-vertex- and 2-edge-connectivity”.
These are algorithm references; implementations are independent.

## See also

- [Graph vocabulary, CSR and traversal](graph.md).
- [Disjoint sets](dsu.md) for incremental connectivity.
- [Time divide and conquer](time-divide-and-conquer.md) for offline connectivity.

## Reusing result storage

Each connectivity algorithm also accepts a caller-owned output as its final
argument and returns `void`: `scc(g, partition)`,
`two_edge_connected_components(g, partition)` and
`biconnected_components(g, blocks)`. A default `vertex_partition` has zero
vertices and zero components. Calls overwrite prior contents and retain vector
capacities, including when reusing a result across different graph sizes.
The owning forms are wrappers over these overloads. DFS frame stacks remain
local scratch; there are no hidden caches. If graph access or allocation throws,
output contents are unspecified; run the algorithm again before querying them.

```cpp
vertex_partition partition;
scc(first_graph, partition);
scc(next_graph, partition); // reuses component capacity
```

## Direct bridge list: `bridges`

```cpp
#include <atl/graph/two_edge_connected_components.hpp>

template<detail::scannable_graph Graph>
constexpr std::vector<arc<>> bridges(Graph const &g);
template<detail::scannable_graph Graph>
constexpr void bridges(Graph const &g, std::vector<arc<>> &out);
```

The bridge example above demonstrates the reuse form while preserving its
partition-count output.

The graph concepts, symmetric-adjacency preconditions and supported multigraphs
are the same as for `two_edge_connected_components`. Each bridge appears once
as the existing unweighted `arc<>` type: `from` is its DFS parent and `to` its
DFS child. Roots are visited in ascending vertex order, rows in adjacency order,
and bridges are emitted when their child finishes. The resulting order is
deterministic for stable adjacency. Parallel copies and self-loops are never
bridges. Isolated vertices add nothing; an empty graph returns an empty list.

The shared 2ECC DFS emits a bridge directly when its child's subtree has no
back edge to the parent or an earlier ancestor, after skipping one reverse
tree arc. It does not construct a partition first. Time is
O(n + m), with O(n) auxiliary storage and explicit heap frames. The output
version returns `void`, clears stale bridges and retains the vector's capacity;
its DFS scratch is local and may still allocate. Allocation and graph-access
failures propagate and leave output contents unspecified.
