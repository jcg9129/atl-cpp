# `atl::persistent_heap`, `atl::persistent_heap_forest`

**A fully persistent meldable priority queue.** `push`, `pop`, `meld` and
`push_range` return a new version and leave every old one intact, at
O(log n) expected new nodes per push, pop or meld; `push_range` creates
O(N + log n) expected new nodes for N elements. Reach for it when a search or a DP
needs many heaps that share most of their elements: the sidetrack heaps of
k shortest walks (`H[v]` = `H[parent]` plus `v`'s own edges), the
k-th best of a combinatorial choice, tree DPs that meld the children's heaps
but must keep each child's heap. Two forms share one engine: the class
`persistent_heap` (every version a self-contained object, the persistent
family's shape) and `persistent_heap_forest` (one object owns the pool, a
version is a `uint32` id), which avoids shared-pointer traffic per version.
When no old version is ever read again, use
[`meldable_heap_forest`](meldable-heap-forest.md) instead: it melds in O(1)
and frees popped nodes.

```cpp
#include <atl/ds/persistent_heap.hpp>
```

\include persistent-heap/basic.cpp


## API

`template<std::semiregular T, typename Compare = std::less<>>` for both forms;
`std::strict_weak_order<Compare&, T const&, T const&>` constrains ordering.
The class is runtime-only (`std::shared_ptr`); the forest is constexpr.
Allocation failures propagate; mutations are not transactional when a callable,
element operation or allocation throws.
Comparators, algebra callables and input ranges may read any version, but must not
create versions or reserve in the same pool while an operation runs. A handle consumed
by an `&&` overload is unreadable from the start of that call; read a copy instead.

`T` is `std::semiregular`: the pool's null node holds a `T{}`, and path
copying copies elements. `top` is the comp-largest element, as in
`std::priority_queue`: `std::less<>` gives a max-heap, `std::greater<>` a
min-heap.

Default construction requires `std::default_initializable<Compare>`; supply
a capturing-lambda comparator explicitly.

### `persistent_heap`

| member | description | complexity (expected; allocating time amortized) |
|---|---|---|
| `persistent_heap() requires std::default_initializable<Compare>` | empty, with a new pool | O(1) |
| `explicit persistent_heap(Compare comp)` | empty, ordered by `comp`, with a new pool | O(1) |
| `explicit persistent_heap(R &&values, Compare comp = {})` | a heap of an input range, with a new pool; elements moved only out of an owning rvalue range | O(n) |
| `size()` → `std::size_t`, `empty()` → `bool` | element count | O(1) |
| `top()` → `T const &` | the comp-largest element, a reference into the pool | O(1) |
| `push(T value)` → `persistent_heap` | the heap with `value` added | O(log n) |
| `emplace(Args &&...args)` → `persistent_heap` | `push(T(args...))` | O(log n) |
| `pop()` → `persistent_heap` | the heap without its top | O(log n) |
| `meld(persistent_heap const &other)` → `persistent_heap` | the elements of both (`other` may be `*this`) | O(log n + log m) |
| `push_range(R &&values)` → `persistent_heap` | every element of `values` added: an O(k) array-built heap, then one meld | O(k + log n) |
| `root()` → `node_view` | the root of the heap tree | O(1) |
| `arena_size()` → `std::size_t` | nodes in the shared pool, the null node included | O(1) |
| `reserve(std::size_t operations)` | pool room for that many operations on versions of about this size | O(pool entries) if relocated |

Every version-returning member is `[[nodiscard]]` and has a `const &` and a
`&&` overload; the `&&` one moves the pool handle instead of copying it, so
the linear idiom `h = std::move(h).push(x)` skips the atomic refcount traffic
([conventions](conventions.md)). The consumed heap may only be destroyed or assigned to.

`push_range` accepts borrowed ranges referring to values in the same pool.
It snapshots the input into O(k) temporary storage only when the pool already
has values and the range is unsized or does not fit in the remaining arena
capacity. Bulk construction in a new pool and sized insertions that fit use
the direct path without a temporary buffer.

Forest copy assignment constructs a replacement pool before replacing the
old one. Allocation failure while constructing that replacement preserves the
destination's existing ids and values; committing it needs a comparator whose
assignment does not throw.

Move construction and assignment leave the source empty while sharing its pool,
so its comparator is kept, including on self-move.

CTAD: `persistent_heap(R &&)` and `persistent_heap(R &&, Compare)`
deduce `T` as the range's value type.

**`node_view`** is a read-only position in a version's heap tree: `empty()`,
`value()` (a reference into the pool), `left()`, `right()`. Each subtree is
heap-ordered, so a child's value is never comp-larger than its parent's.
Searches that treat heap nodes as graph nodes walk views instead of
popping, and make no node. A view holds a pointer to the pool, not a share of
it: it is valid while some version of that pool lives.

### `persistent_heap_forest`

A version is a `uint32` id, its root node; `empty_heap` (0) is the empty heap.
Every id stays valid while the forest lives. Every subtree of a version is a
version too, so `left` and `right` are the forest's `node_view`.

| member | description | complexity (expected; allocating time amortized) |
|---|---|---|
| `explicit persistent_heap_forest(Compare comp = {})` | an empty forest | O(1) |
| `static constexpr uint32 empty_heap` | the id of the empty heap, 0 | |
| `empty(uint32 heap)` → `bool` | whether `heap` is the empty heap | O(1) |
| `top(uint32 heap)` → `T const &` | its comp-largest element, a reference into the pool | O(1) |
| `left(uint32 heap)`, `right(uint32 heap)` → `uint32` | the versions formed by the root's two subtrees | O(1) |
| `push(uint32 heap, T value)` → `uint32` | `heap` with `value` added | O(log n) |
| `emplace(uint32 heap, Args &&...args)` → `uint32` | `push(heap, T(args...))` | O(log n) |
| `pop(uint32 heap)` → `uint32` | `heap` without its top | O(log n) |
| `meld(uint32 a, uint32 b)` → `uint32` | the elements of both (`a == b` allowed) | O(log n + log m) |
| `push_range(uint32 heap, R &&values)` → `uint32` | every element of `values` added; `push_range(empty_heap, values)` builds a heap | O(k + log n) |
| `arena_size()` → `std::size_t`, `reserve(std::size_t node_count)` | pool size; pool room for that many nodes | |

No element count is kept per version (it would need a record per id); keep one
beside the id if you need it.

### K shortest walks

The Eppstein graph component, experimental contenders and graph measurements
are documented in [K shortest paths](k-shortest-paths.md).

## Complexity

Allocating operations amortize arena growth, and new-node counts exclude it; see the
[storage and allocation conventions](conventions.md#storage-and-allocation-costs).

Each `push`, `pop` and `meld` walks one coin-picked path and copies the nodes
on it: expected length at most `log2(n_a + 1) + log2(n_b + 1)` for any heap
shapes, so O(log n) expected structural work and new nodes per operation,
for every version, old ones included. Each operation flips fresh coins. Time
also amortizes arena growth. The structural bound averages over the coins, not
over the input. `push_range` and the range constructor build their block in
O(k) with no meld inside; `push_range` then melds it into the version,
using O(k + log n) expected time and new nodes in total. Nodes are never freed while a version of the pool
lives: memory is the total over all operations. A node holds `T` and two
`uint32` links: `sizeof(T) + 2 * sizeof(uint32)` bytes of fields, plus any
alignment padding. A payload's byte count alone does not determine node size.

## Preconditions

Asserted (`atl_assert`, active under `-DATL_ASSERT`):

- `top`, `pop`, `node_view::value` / `left` / `right`, the forest's `top` /
  `pop` / `left` / `right`: not empty.
- `persistent_heap::meld(other)`: non-empty operands share one pool, that is, both
  derive from one heap. A default-constructed heap starts a new pool, so build
  a family of heaps from one empty heap: `std::vector<persistent_heap<T>> h(n,
  empty)`. Empty operands, including consumed versions, are identities.
- Operations accessing nodes check forest ids (`id < arena_size()`).
  `empty(id)` only compares with zero; callers still supply a valid id.
- A class version holds fewer than 2^32-1 elements; the pool holds fewer than
  2^32-1 nodes. Forest logical sizes have no stored count.

Documented only: `Compare` is a strict weak order. References from `top` and
`node_view::value` are invalidated by a later operation on any version sharing
the pool (the pool is a `std::vector` that may grow); copy the value out first.

## Measured performance

`benchmarks/ds/persistent_heap.cpp` races randomized, rank-leftist and
weight-biased melds, class versus forest versions, lazy shifts and in-arena
versus temporary-vector heapify. Loops measure whole scripts including allocation.
The graph workloads are recorded on [K shortest paths](k-shortest-paths.md).

AMD EPYC-Milan (4 dedicated vCPU), x86-64 Linux,
GCC 15.2.0, RelWithDebInfo, assertions off, 2026-11-22.
Flags: `-O2 -g -DNDEBUG -std=c++23` (plain),
`-march=native -O2 -g -DNDEBUG -std=c++23` (native).
Minimum of the per-run means, milliseconds; 5 runs of 25 samples per row.

| shape | by vector heapify | library in-arena heapify |
|---|---:|---:|
| range build, 1e6 | 6.3 / 6.4 | 5.8 / 5.8 |
| 1e5 push_range(3), class | 26 / 28.9 | 24.6 / 26.3 |
| 1e5 push_range(3), forest | 26.3 / 28.8 | 24.8 / 26.5 |

Generic shapes use the measurement setup below. All experimental rows use vector heapify. The library class loses the
DAG workload to randomized meld (97.7/130 versus 78.8/104 ms), and
keep-all to rank-leftist (967/1030 versus 679/716 ms). The forest DAG
comparison favors the library plain (57.1 versus 57.8 ms), but randomized
meld native (72.6 versus 75.8 ms).

AMD EPYC-Milan (4 dedicated vCPU), x86-64 Linux,
GCC 15.2.0, RelWithDebInfo, assertions off, 2026-11-22.
Flags: `-O2 -g -DNDEBUG -std=c++23` (plain),
`-march=native -O2 -g -DNDEBUG -std=c++23` (native).
Minimum of the per-run means, milliseconds; 5 runs of 25 samples per row.

| shape | library class | library forest |
|---|---:|---:|
| DAG 5e5 | 97.7 / 130 | 57.1 / 75.8 |
| linear 1e6 push/pop 2:1 | 87 / 87.7 | — |
| keep-all 1e6 push + 2e5 pop | 967 / 1030 | — |
| linear, by mutable rank-leftist forest | 26.9 / 25.9 | — |

AMD EPYC-Milan (4 dedicated vCPU), x86-64 Linux,
GCC 15.2.0, RelWithDebInfo, assertions off, 2026-11-22.
Flags: `-O2 -g -DNDEBUG -std=c++23` (plain),
`-march=native -O2 -g -DNDEBUG -std=c++23` (native).
Minimum of the per-run means, milliseconds; 5 runs of 25 samples per row.

| shape | by rank leftist | by weight biased | by randomized meld |
|---|---:|---:|---:|
| DAG class | 127 / 152 | 123 / 163 | 78.8 / 104 |
| DAG forest | 98.4 / 116 | 103 / 122 | 57.8 / 72.6 |
| DAG class, unused lazy tags | 121 / 144 | 131 / 156 | 145 / 173 |
| DAG class, 10% shifts | 140 / 160 | 144 / 178 | 157 / 194 |
| linear class | 108 / 113 | 108 / 113 | 86.9 / 92.3 |
| linear forest | 107 / 115 | 108 / 115 | 86.9 / 94.1 |
| linear class, unused lazy tags | 152 / 159 | 146 / 160 | 119 / 123 |
| keep-all class | 679 / 716 | 752 / 790 | 959 / 1010 |
| keep-all forest | 651 / 679 | 718 / 765 | 910 / 975 |
| range build class | 7.2 / 7.6 | 7.3 / 7.7 | 6.3 / 6.5 |

`benchmarks/ds/persistent_heap_tuning.cpp` varies root ordering and whether
fresh nodes are reused. Complete forest-walk tuning measurements are on [K shortest paths](k-shortest-paths.md).

AMD EPYC-Milan (4 dedicated vCPU), x86-64 Linux,
GCC 15.2.0, RelWithDebInfo, assertions off, 2026-11-22.
Flags: `-O2 -g -DNDEBUG -std=c++23` (plain),
`-march=native -O2 -g -DNDEBUG -std=c++23` (native).
Minimum of the per-run means, milliseconds; 5 runs of 25 samples per row.

| method / knob | DAG 5e5 | linear 1e6 | keep-all |
|---|---:|---:|---:|
| by rank leftist / branch, reuse fresh | 119 / 120 | 109 / 105 | 703 / 676 |
| by rank leftist / select, reuse fresh | 145 / 144 | 111 / 110 | 738 / 710 |
| by rank leftist / branch, copy fresh | 127 / 130 | 116 / 112 | 721 / 685 |
| by weight biased / branch, reuse fresh | 126 / 130 | 110 / 108 | 774 / 746 |
| by weight biased / select, reuse fresh | 153 / 143 | 114 / 112 | 837 / 807 |
| by weight biased / branch, copy fresh | 128 / 130 | 115 / 112 | 769 / 743 |
| by randomized meld / branch, reuse fresh | 75.8 / 74 | 89.5 / 86.7 | 963 / 936 |
| by randomized meld / select, reuse fresh | 89.6 / 85.6 | 91 / 86.2 | 1130 / 1100 |
| by randomized meld / branch, copy fresh | 80 / 85.3 | 92.8 / 87.5 | 945 / 911 |


Graph tuning and sidetrack-heap construction records moved to
[K shortest paths](k-shortest-paths.md#measured-performance).

## Pitfalls and notes

Construct same-pool versions from one origin; independently constructed heaps
cannot meld. A class handle keeps its pool alive; node_view is a borrowed
pointer plus id and does not own the pool. Views and forest ids stay meaningful
through pool growth; references returned by value()/top() may be invalidated.
No node is reclaimed until the owning pool dies. The forest keeps no per-version
element count, so logical size can exceed uint32 through repeated self-meld;
class versions check their uint32 element count. User arithmetic must fit.

## How it works

A **randomized meldable heap** is a heap-ordered
binary tree with no balance information. To meld two heaps, keep the
comp-larger root, then meld the other heap into one of its two children,
picked by a fair coin. `push` melds a one-node heap; `pop` melds the root's
two subtrees. A random walk down any binary tree of n nodes ends after at most
`log2(n + 1)` steps in expectation (each step halves the expected share of
nodes below, by the coin), so a meld costs O(log n) expected whatever the
trees look like.

**Path copying.** A meld changes only the nodes on the path it walks, so
copying them (and pointing the copies at the untouched subtrees) leaves the
old heaps intact. Because the bound needs only fresh coins and holds for any
tree shape, it holds per operation on every version: any version can be
pushed, popped or melded with any other of its pool, any number of times.
Amortized heaps (skew, pairing) do not survive this: their bounds charge an
expensive operation to earlier cheap ones, and a persistent user can repeat
the expensive one on the same old version forever. Leftist heaps survive it
with a worst-case bound, and lost the race on constant factors.

**This code.** Nodes live in one append-only `detail::persistent_arena`
(`std::vector`, `uint32` ids, id 0 the null node); a class version is a
`shared_ptr` to the pool plus its root id and size, a forest version just the
id. The meld is iterative and top-down: each step copies the kept root, hangs
the copy in the hole the preceding step left, and continues into the
coin-picked child; the coins come from one splitmix64 output spent a bit at a
time. A node made by the running operation (the pushed leaf, the block of a
`push_range`) is changed in place instead of copied again . `push_range` and the range constructor build their block
directly in consecutive arena nodes, then link the implicit complete binary
tree and sift values down by holes in a descending pass. A temporary value
vector is used only in the aliasing case described above; one meld joins the
fresh block to the version.

## See also

- [Bipartite matching](bipartite-matching.md): unweighted matching and DAG covers.
- [Graphs](graph.md): directed edge vocabulary.
- [`meldable_heap_forest`](meldable-heap-forest.md): many ephemeral heaps on
  one pool, O(1) meld, lazy add-to-all.
- [`persistent_list`](persistent-list.md), [`persistent_sequence`](persistent-sequence.md):
  the other members of the persistent family (shared pool, `const &` / `&&`
  pairs).
