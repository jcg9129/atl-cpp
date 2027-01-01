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
The hand-written loop remains the reference; a candidate generic driver lives
separately in the experimental tree.

\include long-path-decomposition/depth-mode.cpp

## Depth-DP driver (experimental)

The candidate in
[`long_path_depth_dp.hpp`](../experimental/atl/experimental/graph/long_path_depth_dp.hpp)
is available with the experimental include directory:

```cpp
#include <atl/experimental/graph/long_path_depth_dp.hpp>

// Synopsis; the header constrains Init, Merge and Finish as described below.
template<typename T, typename Init, typename Merge, typename Finish>
constexpr void atl::experimental::depth_dp(
    atl::graph::long_path_decomposition const &lpd, std::span<T> buffer,
    Init &&init, Merge &&merge, Finish &&finish);
```

The constraints `depth_dp_init_callback`, `depth_dp_vertex_callback` and
`depth_dp_merge_callback` require lvalue invocation with these arguments
(ids and the parent span as const lvalues, the child span as a temporary):

- `init(v, long_child, std::span<T> a)`: once per vertex, with `height(v)` entries
  indexed by depth below v. `long_child` is its id, or `atl::graph::none` at a
  leaf. `a[1..]` is the finished long-child array; write `a[0]`. The supplied id
  avoids reloading it through the index after writing the buffer.
- `merge(v, child, std::span<T> a, std::span<T const> c)`: once per short
  child, in unspecified order. The disjoint, finished child slice has
  `height(child)` entries; typically merge `c[d]` into `a[d + 1]`. The child id
  gives access to user-owned per-vertex state.
- `finish(v, std::span<T> a)`: once after all merges. Record answers here;
  ancestors can overwrite this array later. Running best depths and lazy tags
  remain in user code, which must maintain their meaning on inheritance. A
  running best can be a scalar shared by reference between callbacks: set it in
  `init`, update it in `merge`, and save it to `best[v]` only in `finish`.

`buffer.size() == lpd.size()` is asserted under `ATL_ASSERT`. Supply live states;
initial contents need not be identities. Callbacks are borrowed without copies,
invoked as lvalues, and must preserve the index and buffer storage. Spans carry
lengths directly; this candidate has no separate raw-pointer API.

The driver walks `order()` backwards, finishing every child before its parent.
Each vertex's slice is the suffix of its long chain starting at that vertex,
disjoint from short subtrees, so short subtrees may finish first. The traversal
position is already `slot(v)`; it constructs slices directly and saves the
subtree end before callbacks. If there are no short children, it invokes `init`
and `finish` together on a separate fast path; their call counts and arguments
are unchanged. It enumerates short children by skipping the long subtree and
jumping across subtree intervals. Driver overhead is O(n) callbacks and O(1)
auxiliary space, with no allocation, recursion, or materialized postorder.
Linear merges cost O(n) total: short children are distinct chain tops whose
heights sum to at most n. User buffer/state/answers are additional storage.

This remains experimental pending a dedicated-server rerun; promotion requires
matching hand-written speed. The `long path depth dp` case in [the
benchmark](../benchmarks/graph/long_path_decomposition.cpp) races `<shape> |
dominant depth (by hand)`, `(by driver)`, `(by small to large)` and
corresponding `offline depth queries` and `weighted depth sums` rows: eight
shapes, 500000 vertices, 500000 random queries (including misses), signed int64
weights, K = 3. Every answer is compared before timing. Layout/child lists/query
bucketing and hand/driver buffers are excluded. Hand and driver use the same
reverse traversal, direct buffer pointers, cached subtree ends, a separate fast
path for vertices without short children, and local running best. The hand loops
save child heights before merging; callback spans carry those same lengths. Both
offline-query loops accumulate the computed count directly, avoiding a reload
through the answer array. The small-to-large baseline moves reversed growable
vectors; its O(n) amortized element work includes scratch allocation/destruction
in timing. The hand-written example above uses the same traversal and local best
as its benchmark row.

The driver passes the long child to `init` (it has already loaded it), caches
the subtree end of the short-child loop, uses the reverse-preorder position as
`slot(v)`, and takes a separate branch for vertices without short children, so
the common init-then-finish case carries no merge-loop join. It is declared
`ATL_ALWAYS_INLINE` so that the compiler can keep caller state captured by
reference, such as a running checksum, in registers across the three callbacks;
inlining makes that possible but does not guarantee it. For the same reason, keep
running scalars in locals captured by the lambdas. Hold depth indices such as a
running best depth in `std::size_t` rather than narrowing on every update; give
sums and checksums a wide enough type of their own (the benchmark uses `int64`).
Dedicated-server results for this version are pending; see
[benchmarks/graph/long_path_decomposition.cpp](../benchmarks/graph/long_path_decomposition.cpp).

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
path; measured below, they are the fastest of the three on most shapes. The default
uses O(n log n) space even though the layout and the macro/micro contender need only O(n).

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

[benchmarks/graph/long_path_decomposition.cpp](../benchmarks/graph/long_path_decomposition.cpp)
builds each engine on 500000 vertices and answers 500000 random `(v, k)`
queries with k uniform in `[0, depth(v)]`. Every answer is checked against
binary lifting before timing. The alternative engines are defined in
[`long_path_decomposition_variants.hpp`](../experimental/atl/experimental/graph/long_path_decomposition_variants.hpp);
`by heavy-light lca` is `lca::ancestor` (O(log n)).

Intel Xeon Platinum 8168 (4 dedicated vCPU), x86-64 Linux,
GCC 15.2.0, RelWithDebInfo, assertions off, 2026-12-31.
Flags: `-O2 -g -DNDEBUG -std=c++23` (plain),
`-march=native -O2 -g -DNDEBUG -std=c++23` (native).
Minimum of the per-run means, milliseconds; 3 runs of 25 samples per row.

Throughput of 500000 ancestor queries, plain / native ms:

| contender | random recursive | path | star | caterpillar | binary tree | broom | distinct chain lengths | deep spine short branches |
|---|---|---|---|---|---|---|---|---|
| library (full jumps) | 11.3 / 10.9 | 16.8 / 16.1 | 2.9 / 2.8 | 15.5 / 16.1 | 12.0 / 10.5 | 14.5 / 14.3 | 14.8 / 14.9 | 14.1 / 13.4 |
| by leaf jumps | 17.0 / 18.8 | 7.7 / 7.5 | 7.6 / 7.5 | 19.0 / 19.5 | 17.5 / 17.6 | 16.5 / 15.5 | 11.6 / 11.7 | 20.2 / 19.1 |
| by macro micro | 27.9 / 24.4 | 22.6 / 23.5 | 26.6 / 16.6 | 27.9 / 27.1 | 22.3 / 20.1 | 21.7 / 20.2 | 24.1 / 24.6 | 26.3 / 25.2 |
| by heavy-light lca | 26.5 / 27.0 | 5.7 / 6.0 | 9.7 / 10.4 | 10.5 / 11.1 | 48.7 / 52.0 | 8.8 / 9.3 | 6.7 / 6.8 | 9.7 / 10.0 |
| by binary lifting | 6.7 / 6.3 | 118 / 110 | 2.8 / 2.5 | 106 / 99.4 | 6.7 / 6.8 | 67.3 / 61.5 | 26.4 / 23.1 | 49.6 / 47.7 |

Build latency, plain / native ms:

| contender | random recursive | path | star | caterpillar | binary tree | broom | distinct chain lengths | deep spine short branches |
|---|---|---|---|---|---|---|---|---|
| library (full jumps) | 199 / 198 | 56.7 / 56.7 | 14.9 / 15.1 | 56.7 / 56.5 | 23.8 / 23.6 | 54.2 / 53.8 | 141 / 145 | 53.0 / 52.7 |
| by leaf jumps | 188 / 190 | 13.6 / 14.8 | 15.4 / 16.2 | 23.6 / 23.5 | 22.3 / 22.8 | 24.1 / 24.0 | 131 / 137 | 25.8 / 25.5 |
| by macro micro | 195 / 199 | 18.0 / 19.3 | 17.9 / 18.4 | 18.4 / 19.3 | 25.1 / 26.3 | 17.8 / 18.9 | 134 / 141 | 17.1 / 17.9 |
| by heavy-light lca | 152 / 156 | 10.1 / 9.7 | 10.3 / 10.5 | 9.7 / 9.7 | 12.1 / 12.4 | 10.1 / 10.7 | 123 / 127 | 9.4 / 9.2 |
| by binary lifting | 62.0 / 63.9 | 40.0 / 40.5 | 4.4 / 4.2 | 37.5 / 38.3 | 7.6 / 7.8 | 38.1 / 39.1 | 61.1 / 62.2 | 37.2 / 37.8 |

Peak heap during construction, MB (plain):

| contender | random recursive | path | star | caterpillar | binary tree | broom | distinct chain lengths | deep spine short branches |
|---|---|---|---|---|---|---|---|---|
| library (full jumps) | 36 | 64 | 28 | 62 | 36 | 62 | 44 | 62 |
| by leaf jumps | 31 | 26 | 28 | 44 | 31 | 44 | 24 | 50 |
| by macro micro | 36 | 38 | 36 | 37 | 37 | 37 | 35 | 37 |
| by heavy-light lca | 26 | 26 | 26 | 26 | 26 | 26 | 26 | 26 |
| by binary lifting | 14 | 42 | 6 | 40 | 14 | 40 | 24 | 40 |

Full jumps answer fastest among the constant-time engines on six of the eight
shapes and are the default. Leaf jumps win on paths and chains and build
2-4x faster on deep trees with up to 2.5x less memory; macro/micro saves memory
only on deep trees and never answers fastest. On deep trees (path, caterpillar,
broom, spine, distinct chains), `lca::ancestor` answered faster than every
constant-time engine while building faster in less memory: its heavy-path walk
crosses few chains there. When only k-th ancestors are needed, prefer
[`lca`](lca.md); use `long_path_decomposition` for the depth-DP layout, or for
k-th ancestors on shallow, bushy trees (random recursive, binary), where its
full jumps answered 2.3-4x faster than `lca`.

## Pitfalls and notes

`none` is a sentinel, never a query vertex. `ancestor(v, none)` returns `none`.
Depth counts edges while height counts vertices. Slot names describe buffer
positions, not vertex ids. A long child maximizes height, whereas `lca`'s heavy
child maximizes subtree size; their chains need not agree. Topology changes
require reconstruction. Borrowed order references follow their storage owner.

A DP may overwrite a long child's slice when processing its parent. Save final
per-vertex answers separately. Long-first postorder ensures the long child's
subtree is completely processed before short subtrees; it is not simply the
reverse of preorder. Depth-array DP only needs children before parents, so the
experimental driver can use reverse preorder instead. The linear engine relies
on the fixed 32-bit vertex domain; it does not claim arbitrary-width bit
selection in constant time.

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
