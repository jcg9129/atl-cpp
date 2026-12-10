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
template<detail::scannable_graph Graph, vertex_compare Compare>
constexpr topological_order_result topological_order(Graph const &g, Compare cmp);
```

`order` contains every vertex exactly once for a DAG. Otherwise it is empty and
`cycle` lists distinct vertices c0, c1, … with arcs between consecutive vertices
and a closing arc back to c0. A self-loop returns `{v}`. The explicit boolean
conversion reports whether the graph is a DAG; the empty graph is a DAG.

The plain overload uses a FIFO ready queue. The comparator overload always takes
the smallest available vertex under `cmp`: `std::less<>` gives the
lexicographically smallest order, `std::greater<>` the largest, and a key lambda
supplies a custom priority. Equivalent keys have unspecified tie order; add the
vertex id to the key when a deterministic tie break matters.

## Complexity and preconditions

The FIFO overload takes O(n + m) time and O(n) auxiliary storage, without a binary
heap. The comparator overload uses a binary heap, O((n + m) log(n + 1)) time and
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
CSR, alongside the library FIFO and lexicographic overloads and a binary-heap
lexicographic baseline. Deterministic inputs cover random DAGs at three sizes,
a wide 16-level DAG, a deep DAG containing a full path, a right/down grid and a
cyclic graph. Construction and order/cycle validation happen outside timing.
Each row reports peak additional live allocation bytes through the benchmark
memory harness, including its returned result.

With `ATL_BENCH_EXTERNAL=ON`, available Boost Graph `topological_sort` and LEMON
`topologicalSort`/`checkedTopologicalSort` rows use prepared CSR representations
with the same vertices, arcs and row order. Adapters are separate C++17
translation units; their names include library versions. Cyclic inputs use
Boost's DAG exception and LEMON's checked API. External rows return a DAG test
and, on success, a complete order; atl and the handwritten candidates also
report a cycle. Boost's exception-runtime allocations can bypass the allocation
harness, so its cyclic row's peak is a lower bound. Benchmarks are built
separately from tests; algorithm-family selection requires server measurements.

## Pitfalls and notes

“Smallest positions for small labels” means lexicographically minimizing the
position vector `(position[0], position[1], …)`, rather than the sequence of labels.
Run `topological_order(reversed_csr(g), std::greater<>{})` and reverse its `order`
after checking success. This removes the largest available sink and places it at
the end, preserving earlier positions for smaller labels.

The example uses 1-based output labels: arc 3→1 with vertex 2 free gives
lexicographically smallest order `2 3 1`, while the positions recipe gives
`3 1 2`. Self-loops and parallel arcs work in both overloads. Weights are ignored.

## How it works

Kahn's invariant is that the ready vertices have zero remaining indegree. Each
arc is counted once and removed once. In-degree counters use 32 bits when the
total arc count fits, with a 64-bit fallback for larger graphs (including
parallel arcs). CSR supplies this count directly; other adapters count their
rows before selecting the counter width. The FIFO overload reuses its output vector
as the queue. For sparse graphs with a wide ready frontier, a bounded cache can
save short outgoing rows when a vertex becomes ready, while deferring degree
updates until its FIFO removal. Oversized rows or frontiers resume the ordinary
scan. The priority overload reverses the heap comparator to expose the
user's smallest ready vertex. If removal stops early, each remaining vertex has
a remaining predecessor. A linear scan chooses one predecessor per remaining
vertex, then a walk reaches a repeated vertex. Reversing that cycle's predecessor
sequence produces forward directed arcs.

## See also

[Graph storage and reversal](graph.md), [condensation and SCC](graph-components.md).
