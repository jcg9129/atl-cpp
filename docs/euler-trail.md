# Euler trails

`atl::graph::euler_trail` and `atl::graph::euler_trail_undirected` find a walk
using every directed or undirected edge exactly once, automatically choosing
an open trail or a circuit. Use them for edge traversal and route reconstruction;
[graph traversals](graph.md) instead discover vertices without covering every edge.

```cpp
#include <atl/graph/euler_trail.hpp>
```

\include euler-trail/walk.cpp

Expected stdout:

\include euler-trail/walk.out

## API

```cpp
struct euler_trail_info {
    bool is_feasible{};
    vertex_id start = none;
};
struct euler_trail_result {
    bool is_feasible{};
    vertex_id start = none;
    std::vector<vertex_id> edge_ids{};
};
template<edge_list EdgeList>
constexpr euler_trail_info euler_trail(vertex_id n, EdgeList const &edges, std::vector<vertex_id> &out);
template<edge_list EdgeList>
[[nodiscard]] constexpr euler_trail_result euler_trail(vertex_id n, EdgeList const &edges);
template<edge_list EdgeList>
constexpr euler_trail_info euler_trail_undirected(vertex_id n, EdgeList const &edges, std::vector<vertex_id> &out);
template<edge_list EdgeList>
[[nodiscard]] constexpr euler_trail_result euler_trail_undirected(vertex_id n, EdgeList const &edges);
template<detail::euler_indexed_graph Graph>
constexpr euler_trail_info euler_trail(Graph const &g, std::vector<vertex_id> &out);
template<detail::euler_indexed_graph Graph>
[[nodiscard]] constexpr euler_trail_result euler_trail(Graph const &g);
template<detail::euler_indexed_graph Graph>
constexpr euler_trail_info euler_trail_undirected(Graph const &g, std::vector<vertex_id> &out);
template<detail::euler_indexed_graph Graph>
[[nodiscard]] constexpr euler_trail_result euler_trail_undirected(Graph const &g);
```

| Operation | Parameters and result |
|---|---|
| `euler_trail(n, edges)` | Directed edges with extractable `source`/`target`; returns feasibility, start and edge-list indices in walking order. |
| `euler_trail_undirected(n, edges)` | Each list record is one undirected edge, regardless of its stored orientation. Same result type. |
| Either function with `out` | Returns `euler_trail_info`, clears/refills the caller's `std::vector<vertex_id>`, retaining capacity. |
| Either function with `g` | An adjacency graph with explicit dense IDs; returns those IDs with the same result/output conventions. |

`edge_list` requires a const-iterable forward range; records may use `.from` and
`.to` or `graph_traits` endpoint accessors. Weights and other payloads are ignored.
The new internal `euler_indexed_graph` constraint requires an `adjacency_graph`
whose value and reference elements have a non-bool, non-character integral `.id`
member. It adds no public edge type or accessor. For example:

```cpp
#include <vector>

struct indexed_edge { atl::graph::vertex_id to{}, id{}; };
std::vector<std::vector<indexed_edge>> rows{{{1, 0}}, {{0, 0}}};
auto trail = atl::graph::euler_trail_undirected(rows); // open trail 0 -> 1
```

For directed adjacency, every ID in `[0,m)` appears once. For undirected
adjacency it appears on two opposite arcs; a loop has two arcs at the same
vertex. IDs may be in any adjacency order. This works with nested ranges and
`csr<indexed_edge>` (use `csr::adopt` for prepared rows, or an explicit projection
when constructing directed CSR from records carrying IDs). The default CSR
construction drops IDs, so an ordinary `csr<vertex_id>` cannot be passed here.
Adjacency collection restores edge-list order by ID; it uses the same CSR engine.

For a nonempty directed graph, one vertex may have outdegree minus indegree 1
and another the opposite imbalance: they become the start and end. A balanced
graph returns a circuit starting at the smallest nonisolated vertex. Undirected
trails start at the smaller of the two odd-degree vertices; with all degrees
even they start at the smallest nonisolated vertex. Other degree patterns fail.
A disconnected set of edges also fails, including balanced components; directed
connectivity here is weak connectivity. Isolated vertices are ignored.

On failure, `is_feasible == false`, `start == none` and the output is empty.
With zero edges, success is true and the trail is empty, with `start == none`,
even if vertices exist. An allocation or graph-access exception propagates;
caller output remains valid with unspecified contents and can be reused.

## Complexity

Every overload takes O(n + m) time and additional heap memory, including
construction and output. The caller-output overloads first clear `out`, which
also costs its previous size, and keep its capacity. Undirected CSR holds two arcs per edge. The implementation uses an
explicit heap stack, with no recursion or comparison sorting. Adjacency access
and endpoint/ID conversion costs are additional. All overloads are `constexpr`.

## Preconditions

Asserted with `ATL_ASSERT`: n and m are below 2^31; every endpoint is in `[0,n)`;
adjacency IDs are representable, dense and occur with the multiplicities and
opposite endpoints described above. IDs use `vertex_id`, the same 32-bit alias
as other edge-list algorithms. The doubled undirected arc count fits 32 bits.
Heap allocation must still fit the host's address space (including on x86).

Documented only: ranges and graph access are stable throughout the call,
repeated row access gives the same arcs, endpoint conversions preserve their
values, and output does not alias the input. Forward-only and noncommon edge
ranges are accepted. Adjacency rows can be input ranges if repeated calls
supply the same data. Degree and connectivity failures are ordinary results,
rather than precondition violations.

## Measured performance

A reproducible multi-run performance table is pending. Run
[benchmarks/graph/euler_trail.cpp](../benchmarks/graph/euler_trail.cpp) for
whole-call latency and peak live heap via `atl_bench::measure`. It validates every
result before timing, including edge identity, consecutive endpoints and end
vertex. Fixed-seed cycle unions reach n=1e6 and m about 2e6. Other rows cover a
million-edge cycle, two million self-loops, hub cycles, deeply nested two-edge
cycles, four million parallel edges, and an open chain. Both graph kinds race
CSR `(library)` against `by vector rows`.

The contender in
[experimental/atl/experimental/graph/euler_trail_variants.hpp](../experimental/atl/experimental/graph/euler_trail_variants.hpp)
provides `euler_trail_by_vector_rows` and `euler_trail_undirected_by_vector_rows`, with the
same eight overload shapes and result structs. It uses separate growing vectors
per vertex with the same walk engine, taking O(n + m) amortized time and storage.
This isolates the layout and allocation tradeoff; no winner is claimed before a
repeated benchmark. Fuzz tests certify both against independent closure and
degree conditions, plus exhaustive edge-subset search for tiny inputs.

## Pitfalls and notes

An undirected record's stored orientation does not indicate its walking
direction. Start at `start` and choose the other endpoint of each returned edge;
loops leave the current vertex unchanged. Parallel edges have different IDs.
Supplying both orientations in an undirected edge list creates two edges;
paired orientations are required only by the adjacency overload.

A successful empty trail has no vertex to dereference. A failed result has no
partial trail. The order is deterministic for stable inputs, but there is no
lexicographic guarantee. There is no caller-selected start or trail cover.
The component intentionally requires identity on undirected adjacency, unlike
vertex-oriented component algorithms' skip-one-parent-arc convention: covering
each physical edge once needs its shared identity, including for parallel loops.

## How it works

Euler's degree conditions select the start. Counting-sort construction counts
row sizes, prefix-sums offsets and scatters `(target, original ID)` pairs without
staging a second indexed edge list. Offsets double as write cursors and are
shifted back before adopting the existing CSR storage type.

Hierholzer's algorithm keeps `(vertex, incoming edge ID)` frames. Per-vertex
cursors advance monotonically; undirected traversal marks a shared ID once and
skips its reverse arc. When a frame has no remaining edge, its incoming ID is
appended. Reversing these completed IDs splices the cycles into walking order.
Each arc is inspected a constant number of times, and each edge has at most one
stack frame. Once degrees are valid, consuming fewer than m edges certifies a
separate edge component, so no separate connectivity traversal is needed.

References: Leonhard Euler, *Solutio problematis ad geometriam situs pertinentis*
(1736); Carl Hierholzer, *Ueber die Möglichkeit, einen Linienzug ohne Wiederholung
und ohne Unterbrechung zu umfahren* (1873). Implemented independently.

## See also

[Graph storage and traversals](graph.md), [graph components](graph-components.md),
[minimum spanning forests](minimum-spanning-forests.md).
