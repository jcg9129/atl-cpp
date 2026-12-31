# `atl::graph::lca`: heavy-light decomposition

The static forest index is also a heavy-light decomposition. Put values in its
heavy-first preorder to turn paths into logarithmically many intervals and
subtrees into one interval. Combine it with a range structure when values
change but edges do not; changing topology needs a dynamic forest.

```cpp
#include <atl/graph/lca.hpp>
#include <atl/ds/segment_tree.hpp>
#include <atl/ds/lazy_segment_tree.hpp>
```

\include heavy-light/path-sum.cpp

## API

Use the constructors and contracts in [Lowest common ancestors](lca.md).
All positions below index `order()`, rather than vertex ids.

| Signature | Meaning |
|---|---|
| `constexpr uint32 entry_time(vertex_id v) const` | position of v |
| `constexpr uint32 exit_time(vertex_id v) const` | exclusive subtree end |
| `constexpr std::vector<uint32> const &order() const` | vertex ids in heavy-first preorder |
| `constexpr vertex_id head(vertex_id v) const` | highest vertex of v's heavy chain |
| `constexpr uint32 chain_end(vertex_id v) const` | exclusive chain end; equal for all vertices in a chain |
| `template<path_segment_event F> constexpr void path(vertex_id u, vertex_id v, F f, bool includes_top = true) const` | call `f(lower, upper, reversed)` for each nonempty path segment, in u-to-v order |

Initialize `ordered[tree.entry_time(v)] = value[v]`. A chain is
`[entry_time(head(v)), chain_end(v))`; a subtree is
`[entry_time(v), exit_time(v))`. `reversed` means walking a segment from
`upper - 1` down to `lower`. All functions above are constexpr.

## Complexity

Preprocessing takes O(n) time and storage. Chain heads, chain ends and subtree
bounds take O(1); `path` takes O(log n), plus callback costs, without allocation.
Each light edge at least halves the remaining subtree size.
With [segment_tree](segment-tree.md) or
[lazy_segment_tree](lazy-segment-tree.md), path operations take O(log² n)
and subtree operations O(log n), assuming constant-time algebra operations.
Chain ends cost one additional n-element uint32 array (4n bytes).

## Preconditions

Asserted under `ATL_ASSERT`: nonempty forest with n < 2^31, valid vertex ids,
and connected endpoints for `path`. Parent-array inputs must form a forest.
Graph symmetry and acyclicity are documented-only requirements. The range
structure's operation must be associative with its stated identity; lazy
updates must satisfy its action and tag-composition laws. Choose value types
whose arithmetic does not overflow.

The rerooting recipe below assumes a single tree, or vertices in the same
component with the whole-tree interval replaced by that component's interval.
Heavy-child ties are unspecified. Graph and parent-array constructors can pick
different valid orders; initialize values using the particular index you query.

## Measured performance

The decomposition is the LCA index: build latency and `path` segment
throughput are measured in [Lowest common ancestors](lca.md)
from [benchmarks/graph/lca.cpp](../benchmarks/graph/lca.cpp).

## Patterns and pitfalls

### Path sums, edges and subtrees

The quick example uses atl's segment tree for vertex sums and edge sums.
For a commutative operation, ignore `reversed`. Store the edge from parent(v)
to v at v's position, put the identity in root slots, and pass
`includes_top = false` to omit the LCA's incoming edge. This also makes a
zero-edge path empty. For edges wholly inside v's subtree, query
`[entry_time(v) + 1, exit_time(v))`.

A vertex update calls `set(entry_time(v), value)`. Subtree queries call
`fold(entry_time(v), exit_time(v))`; a lazy subtree update uses the same bounds.

### Path updates and queries

For range add / range sum, the lazy tree's aggregate carries both sum and
width. Mapping an add tag changes the sum by `added * width`; composing add
tags adds them. Use the same `path` decomposition for updates and queries:

\include heavy-light/lazy-path.cpp

### Noncommutative folds

Segment order matters for string concatenation, matrix multiplication and
function composition. Start with the identity and append each segment's fold
in callback order. Store forward and backward aggregates at every segment-tree
node: combining a then b gives forward(a) followed by forward(b), and
backward(b) followed by backward(a). Select the backward fold for a reversed
segment. This example uses strings to make the direction visible; string
concatenation costs more than O(1).

\include heavy-light/ordered-fold.cpp

Alternatively maintain a second tree on reversed preorder. For a reversed
segment `[l, r)`, query `[n - r, n - l)` there; keep point updates synchronized.
The monoid must still represent concatenation in traversal order. Reversing
the list of segments alone does not reverse the vertices within a segment.

### Rerooted subtrees

There is no separate rerooting API. For a tree rooted temporarily at r, the
subtree of v is:

- If r == v: the whole tree `[0, n)`.
- If `!is_ancestor(v, r)`: `[entry_time(v), exit_time(v))`.
- Otherwise let `c = path_vertex(v, r, 1)`, the child of v toward r. Take
  everything except `[entry_time(c), exit_time(c))`, represented by
  `[0, entry_time(c))` and `[exit_time(c), n)`.

Query or update those intervals directly; skip empty pieces if a consumer
requires nonempty ranges. Combining the complement intervals gives a fold in
the stored preorder. Rerooting does not reorder a noncommutative aggregate.
For forests, the component interval is
`[entry_time(root(v)), exit_time(root(v)))`; use its bounds instead of 0 and n.

### Chains, heavy children and sack

`head(v)` identifies v's chain. Its local offset is
`entry_time(v) - entry_time(head(v))`, and its length is
`chain_end(v) - entry_time(head(v))`. Allocate a structure only at chain heads;
process each distinct head once to keep initialization linear.

\include heavy-light/chains-reroot.cpp

A non-leaf satisfies `exit_time(v) > entry_time(v) + 1`. Its heavy child is
`order()[entry_time(v) + 1]`, a child with largest subtree size. A leaf has no
heavy child: its next position may belong to another subtree or be past the end.
There is no extra `heavy_child` accessor.

DSU on tree (the sack technique) solves light children without retaining their
data, keeps the heavy child's data, then adds the light subtrees and v into
that retained aggregate. Each light subtree is already a contiguous interval,
so iterating it needs no new DFS. Clearing or retaining the resulting sack
is a choice made by the consumer; the index stores no aggregation state.

Dynamic DP on a fixed tree can aggregate light children separately and store
heavy-child transitions in per-chain structures. Updating a vertex recomputes
a chain aggregate and propagates through the parent of its head. Jumping
between heads crosses O(log n) light edges; the DP algebra determines the
cost within each chain.

## How it works

The index chooses a largest-subtree child at every non-leaf. Heavy-first
preorder places that child immediately after its parent, so each chain is
contiguous and depth-ordered while every subtree remains an interval.
The graph constructor roots by BFS, computes sizes and heavy children in
reverse order, then assigns preorder slots in a forward sweep. The parent-array
constructor builds child CSR, moves a heavy child first, and emits preorder
with an explicit DFS stack. Both compute downward chain lengths during the
size pass. `chain_end(v)` adds that length to `entry_time(v)`, so preprocessing
needs no conversion writes or additional traversal for chain ends.

`path` emits u-side chains immediately and buffers v-side chains to flush in
reverse encounter order. Once both endpoints share a head, it emits their
shared-chain interval, excluding the shallower endpoint when requested.
The LCA engine separately uses Schieber–Vishkin labels for constant-time LCA;
heavy chains supply ancestor and path jumps. This composition follows the
standard largest-child heavy-light decomposition; see Sleator and Tarjan,
*A Data Structure for Dynamic Trees*, for the heavy/light size argument.

## See also

- [Lowest common ancestors](lca.md): full API and forest semantics.
- [Segment tree](segment-tree.md) and [lazy segment tree](lazy-segment-tree.md).
- [Centroid decomposition](centroid-decomposition.md): a different path-aggregation partition.
- [Link-cut tree](link-cut-tree.md): topology changes.
