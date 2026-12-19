# `atl::graph::topological_order`

Order the vertices of a directed acyclic graph, optionally by priority. A cyclic
graph returns one directed cycle instead. Use this for dependency scheduling;
use [SCCs](graph-components.md) when cycles should be contracted.

```cpp
#include <atl/graph/topological_order.hpp>
```

\include topological-order/positions.cpp

Expected stdout:

\include topological-order/positions.out

## API

```cpp
struct topological_order_result {
    std::vector<vertex_id> order;
    std::vector<vertex_id> cycle;
    constexpr explicit operator bool() const noexcept;
};
template<typename Compare>
concept vertex_compare = std::strict_weak_order<Compare &, vertex_id, vertex_id>;
template<detail::scannable_graph Graph>
constexpr topological_order_result topological_order(Graph const &g);
template<detail::scannable_graph Graph>
constexpr void topological_order(Graph const &g, topological_order_result &out);
template<detail::scannable_graph Graph, vertex_compare Compare = std::less<>>
constexpr topological_order_result lexicographic_topological_order(Graph const &g, Compare cmp = {});
template<detail::scannable_graph Graph, vertex_compare Compare>
constexpr void lexicographic_topological_order(Graph const &g, Compare cmp, topological_order_result &out);
```

`order` contains every vertex exactly once for a DAG. Otherwise it is empty and
`cycle` lists distinct vertices c0, c1, … with arcs between consecutive vertices
and a closing arc back to c0. A self-loop returns `{v}`. The explicit boolean
conversion reports whether the graph is a DAG; the empty graph is a DAG.

`topological_order(g)` uses a FIFO ready queue.
`lexicographic_topological_order(g, cmp)` uses a binary heap and always takes
the smallest available vertex under `cmp`: `std::less<>` gives the
lexicographically smallest order, `std::greater<>` the largest, and a key lambda
supplies a custom priority. Omitting `cmp` selects `std::less<>`. For a strict
weak order this promises greedy minimum-ready selection. A total order on
vertices gives a globally lexicographically smallest sequence. Equivalent keys
have unspecified tie order, and choosing among them can change later unequal
priorities; add the vertex id to the key for a total order and deterministic ties.

The output overloads return `void` and reuse both vectors' capacities. Calls
clear stale orders and cycles, so one result can alternate between DAGs and
cyclic graphs of different sizes. Narrow in-degrees use the cycle buffer during
Kahn; cycle recovery reuses the order buffer for predecessors. Wide in-degrees
use local 64-bit scratch. Owning calls wrap the same engines and free the unused
buffer before returning. If graph access,
comparison or allocation throws, output contents are unspecified until the next
successful call.

## Complexity and preconditions

`topological_order` takes O(n + m) time and O(n) auxiliary storage, without a binary
heap. `lexicographic_topological_order` uses a binary heap, O((n + m) log(n + 1)) time and
O(n) storage. Cycle recovery adds O(n + m) time. Both avoid recursion. Comparison,
graph access and generated-row costs are additional; allocations may throw.

Asserted with `ATL_ASSERT`: `vertex_count(g) < none`, every target is below the
vertex count, integral endpoints fit `vertex_id`, and index-resumed rows have at
most `none` arcs. Documented only: adjacency is unchanged, repeated row access
preserves order, reference rows remain valid, and `cmp` is a strict weak order.
The same scannable graph types as [SCC](graph-components.md) are supported.

## Measured performance

[benchmarks/graph/topological_order.cpp](../benchmarks/graph/topological_order.cpp)
compares iterative Kahn FIFO, Kahn LIFO and DFS reverse postorder over the same
CSR, alongside the library FIFO and lexicographic functions and a binary-heap
lexicographic baseline. Deterministic inputs cover random DAGs at three sizes,
a wide 16-level DAG, a deep DAG containing a full path, a right/down grid and a
cyclic graph. Construction and order/cycle validation happen outside timing.
Each row reports peak additional live allocation bytes through the benchmark
memory harness, including its returned result.

Fixed-seed Graph500-style R-MAT inputs use a skewed quadrant distribution, a fixed edge
factor, shuffled arcs and permuted vertex labels; the exact generator parameters are in
[inputs.hpp](../benchmarks/graph/inputs.hpp). The DAG variant drops loops, orients arcs
by label and permutes labels again so vertex order does not reveal a topological order;
cyclic SNAP graphs (Leskovec and Krevl, SNAP Datasets, 2014) and road graphs from the
9th DIMACS Challenge are excluded.

With `ATL_BENCH_EXTERNAL=ON`, available Boost Graph `topological_sort` and LEMON
`topologicalSort`/`checkedTopologicalSort` rows use prepared CSR representations
with the same vertices, arcs and row order. Adapters are separate C++17
translation units; their names include library versions. Cyclic inputs use
Boost's DAG exception and LEMON's checked API. External rows return a DAG test
and, on success, a complete order; atl and the handwritten candidates also
report a cycle. Boost's exception-runtime allocations can bypass the allocation
harness, so its cyclic row's peak is a lower bound. Benchmarks are built
separately from tests.

AMD EPYC-Milan (4 dedicated vCPU), GCC 15.2.0, `-O2 -DNDEBUG`, 2026-12-10; Boost
1.83.0, LEMON 1.3.1 (C++17). Minimum of 3 runs of 15 samples, milliseconds /
peak MB. "before" is the previous library on the same server in the same run.
The n=1e6 random, wide and deep rows varied up to 1.9x between runs on this
server and are left out.

| Input | library | library before | hand Kahn | DFS postorder | Boost Graph | LEMON |
|---|---:|---:|---:|---:|---:|---:|
| random n=1e5 m=4e5 | 3.2 / 0.8 | 4.3 / 1.2 | 3.1 | 3.5 | 4.7 / 0.8 | 5.9 / 0.8 |
| random n=4e6 m=1.6e7 | 330 / 32 | 415 / 48 | 307 | 397 | 877 / 32 | 949 / 33 |
| 2000x2000 grid, right/down | 46.8 / 32 | 55.0 / 48 | 47.9 | 51.7 | 58.3 / 32 | 33.0 / 33 |
| cyclic n=1e6 m=4e6 | 18.2 / 12 | 23.5 / 16 | 16.4 | 116 | 251 / 58 | 198 / 8 |

In-degree counters are 32-bit whenever the arc count fits, which is what cut a
third of the memory and most of the time. Kahn's FIFO beats DFS reverse
postorder on these rows, most of all on cyclic input, where Kahn stops as soon
as the ready queue empties while DFS must reach a back arc. LEMON wins on the
grid: its DFS walks the row-major ids backwards, while FIFO visits the grid by
anti-diagonals, whose consecutive vertices are 1999 ids apart in CSR rows and
counters. The lexicographic overload is faster still there (19.6 ms), since it
visits ids in increasing order.

## Pitfalls and notes

“Smallest positions for small labels” means lexicographically minimizing the
position vector `(position[0], position[1], …)`, rather than the sequence of labels.
Run `lexicographic_topological_order(reversed_csr(g), std::greater<>{})` and reverse its `order`
after checking success. This removes the largest available sink and places it at
the end, preserving earlier positions for smaller labels.

The example uses 1-based output labels: arc 3→1 with vertex 2 free gives
lexicographically smallest order `2 3 1`, while the positions recipe gives
`3 1 2`. Self-loops and parallel arcs work in both functions. Weights are ignored.

## How it works

Kahn's invariant is that the ready vertices have zero remaining indegree. Each
arc is counted once; arcs leaving removed vertices are decremented once.
On a DAG all arcs are removed; a cyclic remainder keeps some arcs. In-degree
counters use 32 bits when the total arc count fits, with a 64-bit fallback for larger graphs (including
parallel arcs). CSR supplies this count directly; other adapters count their
rows before selecting the counter width. The FIFO overload reuses its output
vector as the queue. The priority overload reverses the heap comparator to
expose the user's smallest ready vertex. If removal stops early, each remaining vertex has
a remaining predecessor. A linear scan chooses one predecessor per remaining
vertex, then a walk reaches a repeated vertex. Reversing that cycle's predecessor
sequence produces forward directed arcs.

## See also

[Graph storage and reversal](graph.md), [condensation and SCC](graph-components.md).
