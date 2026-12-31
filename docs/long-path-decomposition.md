# `atl::graph::long_path_decomposition`

Build a static rooted forest once for constant-time k-th ancestors and a compact
layout for depth-indexed subtree DP. Each non-leaf chooses a child of maximum
height, its **long child**. Following these children partitions the forest into
long chains. Height counts vertices: a leaf has height 1.
Copies own independent preprocessing. Copy assignment preserves the original
index if copying throws; nonthrowing moves allocate nothing and leave the source
with size zero. Self-move is a no-op, as for `lca`.

```cpp
#include <atl/graph/long_path_decomposition.hpp>
```

\include long-path-decomposition/quick.cpp

## API

`vertex_id`, `uint32` and `none` use the [graph vocabulary](graph.md).

| Signature | Meaning |
|---|---|
| `template<adjacency_graph Graph> constexpr long_path_decomposition(Graph const &g, vertex_id root)` | root that component at `root`, every other component at its smallest id |
| `template<adjacency_graph Graph> constexpr explicit long_path_decomposition(Graph const &g)` | root each component at its smallest id |
| `template<typename Parents> requires vertex_range<Parents const> && std::convertible_to<std::ranges::range_reference_t<Parents const>, vertex_id> constexpr explicit long_path_decomposition(Parents const &parents)` | parent array; `none`, signed -1 or self marks a root |
| `constexpr std::size_t size() const` | indexed vertices |
| `constexpr uint32 depth(vertex_id v) const` | edges from the component root |
| `constexpr vertex_id parent(vertex_id v) const` | parent; `none` at a root |
| `constexpr vertex_id root(vertex_id v) const` | component root |
| `constexpr uint32 height(vertex_id v) const` | vertices on a longest downward path |
| `constexpr vertex_id long_child(vertex_id v) const` | maximum-height child; `none` at a leaf |
| `constexpr vertex_id top(vertex_id v) const` | top of v's long chain |
| `constexpr std::vector<uint32> const &order() const` | borrowed long-first preorder; invalidated by assignment or destruction |
| `constexpr uint32 slot(vertex_id v) const` | position in `order()` and start of v's DP array |
| `constexpr uint32 exit_slot(vertex_id v) const` | exclusive subtree end in `order()` |
| `constexpr vertex_id ancestor(vertex_id v, uint32 k) const` | k-th ancestor, starting at v; `none` past its root |
| `constexpr std::vector<uint32> postorder() const` | owning long-child-first postorder, computed on demand |
| `constexpr void postorder(std::vector<uint32> &out) const` | replace output, reusing its capacity |

Every long child immediately follows its parent. A subtree occupies
`[slot(v), exit_slot(v))`; a long chain is contiguous from its top to its leaf.
Allocate an n-entry buffer: v's depth array occupies
`[slot(v), slot(v) + height(v))`. Its long child's array begins one slot later,
so the parent inherits it without a copy. Short-child arrays are disjoint from
this slice and can be merged before their contents are discarded.

The following hand-written DP finds, for every vertex, the depth below it with
the most vertices in its subtree, choosing the smallest depth on ties. A saved
answer survives later parent merges; the child's histogram does not. Each
short-child merge costs its height. Those children are chain tops, whose heights
sum to at most n, so total merging time and buffer space are O(n).
There is no generic DP driver in this component.

\include long-path-decomposition/depth-mode.cpp

## Complexity

Layout construction takes O(n), with nine n-entry arrays: parent, depth, root,
height, long child, chain top, order, slot and subtree end. All queries take O(1)
worst case, except both postorder overloads take O(n). The reuse overload makes
no allocation when capacity is sufficient, uses O(1) auxiliary space, and stores
no additional array in the index. Graph-access costs are additional. Traversals
use heap buffers without per-vertex recursion. Allocation failures propagate.

The production class provisionally uses **ladders plus full jump rows**. The
alternatives in
[`long_path_decomposition_variants.hpp`](../experimental/atl/experimental/graph/long_path_decomposition_variants.hpp)
have the same public constructors, layout, queries and copy/move contract.
Let L = bit_width(maximum depth), ell be the number of leaves, b = bit_width(n),
and m be the number of macro jump nodes. L = 0 for isolated vertices.
A word here is one 32-bit id, not a pointer-sized machine word.

| Engine | Build | Stored words including layout | Words per vertex (upper bound) | Query |
|---|---|---|---|---|
| full jumps (library) | O(n(1 + L)) | <= (12 + L)n | 12 + L | O(1) |
| `long_path_decomposition_by_leaf_jumps` | O(n + ell L) | <= 13n + ell L | 13 + (ell/n)L | O(1) |
| `long_path_decomposition_by_macro_micro` | O(n) | <= 17n + mL <= 21n | <= 21 | O(1) |

These count vector entries, excluding vector control objects, allocator rounding
and spare capacity. Parent-range collection can retain geometric spare capacity;
macro order reserves n entries even when the skeleton is smaller. Temporary
rooting, cursor and root-path arrays add O(n) peak words; the benchmark measures
allocator peak bytes during construction, including those temporaries.
On a depth-499999 path L = 19, so the respective bounds are 31, approximately 13,
and at most 21 words per vertex. These are storage bounds, not measurements.

Full jumps avoid the leaf redirection and micro/macro dispatch on the query
path. That is the reason for the provisional default; it is a hypothesis, pending
a dedicated-server build/query/memory comparison. The default uses O(n log n)
space even though the layout and the macro/micro contender need only O(n).

## Preconditions

Asserted under `ATL_ASSERT`: nonempty input, n < 2^31, valid explicit root,
valid parent ids and an acyclic parent array; every queried v is below size().
Parent conversion follows `lca`: signed -1 denotes `none`, nonnegative ids must
fit vertex_id, and self denotes a root. Other negative values are invalid.

Documented only: graph inputs are symmetric forests with stable adjacency.
Targets are checked while rooting. Graphs are not checked for cycles or symmetry.
Long-child ties and sibling order are unspecified. Constructors can choose
different valid tied children; depend on layout invariants, not an exact order.

## Measured performance

Dedicated-server measurements are pending; see
[benchmarks/graph/long_path_decomposition.cpp](../benchmarks/graph/long_path_decomposition.cpp).

## Pitfalls and notes

`none` is a sentinel, never a query vertex. `ancestor(v, none)` returns `none`.
Depth counts edges while height counts vertices. Slot names describe buffer
positions, not vertex ids. A long child maximizes height, whereas `lca`'s heavy
child maximizes subtree size; their chains need not agree. Topology changes
require reconstruction. Borrowed order references follow their storage owner.

A DP may overwrite a long child's slice when processing its parent. Save final
per-vertex answers separately. Long-first postorder ensures the long child's
subtree is completely processed before short subtrees; it is not simply the
reverse of preorder. The linear engine relies on the fixed 32-bit vertex domain;
it does not claim arbitrary-width bit selection in constant time.

## How it works

Graph builders root all components by BFS. Parent-array construction counts
children into CSR, then runs a parent-first queue; visiting fewer than n vertices
asserts a parent cycle. A reverse pass computes heights, long children and
subtree sizes. A forward pass places the long child immediately after its
parent and reserves its entire subtree before placing short subtrees, using
per-parent cursors. No recursive DFS is needed. In postorder, v is placed at
`exit_slot(v) - depth(v) - 1`: at the end of its preorder subtree, exactly its
depth-many ancestors remain unfinished. This gives the postorder directly,
including across components, without storing children or an extra index array.

**Full jumps and ladders.** Extend each long chain upward by its length, clipped
at the root. Original chains partition the forest, so total ladder entries are
at most 2n. Store one ladder position per vertex and a power-of-two ancestor row
for every vertex. A query with k > 0 takes j = floor(log2 k), jumps 2^j edges,
then reads k - 2^j entries upward in the destination's ladder. That destination
has a descendant 2^j edges below it, so its long chain has enough height for
the remaining distance after extension. Zero and past-root queries are handled
before the jump. Rows are filled from an iterative preorder root-path buffer.

**Leaf jumps.** Keep jump rows only at leaves; propagate each long-chain bottom's
row id upward through its chain. From v, redirect to that bottom and query
k + height(v) - 1 edges above it with the same one-jump/one-ladder method. This
sum is at most the bottom's depth for a finite query and stays below 2^31.
Building rows directly from root paths avoids constructing a temporary full
table. Even for ancestor(v, 0), an internal vertex uses the leaf's row.

**Macro/micro.** Retain the skeleton of vertices whose subtree has at least b
vertices. Its leaves have disjoint original subtrees of size at least b, so
there are at most n/b leaves, and fewer branch vertices. Mark skeleton roots,
branch vertices, children of branch vertices, and every b-th vertex along unary
paths as jump nodes. Roots, branches and branch children contribute fewer than
3n/b nodes; spacing contributes at most n/b, so m <= 4n/b. Since L <= b, jump
rows cost at most 4n words. Filtering preorder to the skeleton makes every
unary path contiguous; an anchor and a position answer queries within that path.

The removed components are rooted subtrees with fewer than b <= 31 vertices.
For each vertex, store a 32-bit mask of its local ancestors, using local preorder
positions as bits. A local query selects the appropriate set bit with exactly
five popcount-based binary selection steps. A nonlocal query crosses to the
component's skeleton parent, then its nearest jump-node anchor. It uses at most
one micro lookup, one unary-path lookup, and one full jump plus ladder lookup.
Jump rows and ladders are built in O(n + mL) = O(n) time and O(n) peak space.

This is a size-pruned macro/micro variant: it replaces the requested universal
micro-tree lookup tables with per-vertex ancestor masks and fixed-width select.
It retains O(n) space, O(n) build and worst-case O(1) query within the documented
32-bit domain. It is not presented as an implementation of the exact
Alstrup-Holm or Dietz construction.

References: Bender and Farach-Colton, *The Level Ancestor Problem Simplified*
(2004), for long-path ladders and jump pointers; Alstrup and Holm,
*Improved Algorithms for Finding Level Ancestors in Dynamic Trees* (2000),
and Dietz, *Finding Level-Ancestors in Dynamic Trees* (1991), for linear-space
level-ancestor methods. The depth-DP layout applies the long-path technique:
reuse the longest child's depth array, then merge each short chain's array once.

## See also

- [Graph vocabulary and traversal](graph.md).
- [Lowest common ancestors](lca.md).
- [Centroid decomposition](centroid-decomposition.md).
