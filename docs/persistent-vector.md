# `atl::persistent_vector`

A growable persistent indexed sequence with concat, slice and insertion. The full vector allows branching. The semi-persistent variant allows mutation only of the newest version.

```cpp
#include <atl/ds/persistent_vector.hpp>
```

\include persistent-vector/basic.cpp

## API

### Template parameters

| parameter | meaning |
|---|---|
| `T` | element type |
| `Radix` | trie branching factor, a power of two from 2 through 65536, inclusive (default 16) |

`bool` is not supported for `T` in `persistent_vector` or its internal `detail::rrb_tree_pool`; use `uint8` or a small struct instead.

### Member functions

The following table covers both variants unless marked otherwise. Bounds assume a fixed radix except where shown.

| function | description | complexity |
|---|---|---|
| `persistent_vector()` | empty vector | O(1) |
| `persistent_vector(Range&& values)` | build from a sized range (moves out of an owning rvalue range; copies from an lvalue or an rvalue span/view) | O(n) |
| `persistent_vector(std::size_t n, T value = {})` | `n` copies of `value` | O(n) |
| `size()` → `std::size_t` | number of elements | O(1) |
| `empty()` → `bool` | whether `size() == 0` | O(1) |
| `operator[](std::size_t i)` → `T const&` | element at `i` | O(log n) |
| `front()` → `T const&` | first element (precond: non-empty) | O(log n) |
| `back()` → `T const&` | last element (precond: non-empty) | O(1) |
| `begin()` / `end()` | leaf-caching forward iterator (`persistent_vector` only): one root descent per leaf; `std::ranges::` algorithms apply; invalidated like `operator[]` | O(log_Radix n) at a leaf boundary, O(1) otherwise; full traversal O(n + ceil(n/Radix) log_Radix n) |
| `a == b` | element-wise equality (`persistent_vector` only; O(1) for two handles of one version) | O(n + ceil(n/Radix) log_Radix n) |
| `reserve(std::size_t pushes)` | pre-grow the arenas for that many further `push_back`s onto this version (`persistent_vector` only) | O(shared pool entries) if relocated |
| `push_back(T value)` → `persistent_vector` | a new version with `value` appended | O(log n) structural work; O(Radix + log_Radix n) amortized for monotone strict growth |
| `pop_back()` → `persistent_vector` | a new version with the last element removed (precond: non-empty) | O(log n) structural work; time amortizes arena growth |
| `set(std::size_t i, T value)` → `persistent_vector` | a new version with `[i] = value` | O(log n) |
| `emplace_back(Args&&...)` → `persistent_vector` | `push_back` of a `T` constructed in place from `args` | same as `push_back` |

Only `persistent_vector` provides these operations.

| function | description | complexity |
|---|---|---|
| `concat(persistent_vector const& other)` → `persistent_vector` | the concatenation `*this ++ other` | O(log n) plus O(`other.size()`) if the arenas differ |
| `slice(std::size_t from, std::size_t to)` → `persistent_vector` | the subrange `[from, to)` | O(log n) |
| `insert(std::size_t i, T value)` → `persistent_vector` | a copy with `value` inserted before index `i` | O(log n) |
| `emplace(std::size_t i, Args&&...)` → `persistent_vector` | `insert` before `i` of a `T` constructed from `args` | O(log n) |

Versions use shared pool ownership and are runtime-only (`std::shared_ptr`).
Copying a version costs O(1). Version-returning members have `const &` and `&&`
overloads. The latter consumes the handle. The moved-from object is valid, empty
and reusable. A moved-from or consumed `semi_persistent_vector` belongs to no
family: each update from it starts a new independent family, so the newest-version
rule applies only to the results. Updates copy whole leaves (`Radix` elements) through
local variables, so store very large element types by handle or pointer. Allocation
failure propagates an exception. For non-throwing element types, `std::bad_alloc`
leaves containers valid and all previously existing versions unchanged. A failed
semi-persistent update leaves the last successful version latest and usable for
retrying the update or performing a different one. A consuming (`&&`) update may
leave its source empty on failure; a saved copy of the latest handle remains usable.
Throwing element operations or callables do not have a transactional guarantee.
Explicit default constructors are supported for semiregular element types.

The full vector's forward iterator uses `std::int64_t` as its `difference_type`,
so distances cover the entire uint32 logical size domain on 32-bit targets too.

## Complexity

Allocating operations amortize arena growth, and new-node counts exclude it; see the
[storage and allocation conventions](conventions.md#storage-and-allocation-costs).

Write `m = Radix` and `h = O(log_m n)` for the trie height. Build takes
O(n). Indexing takes O(1 + h), and a point update copies at most one
O(m)-sized node per level. Shared-arena concat, slice and insertion examine
O(m) nodes of up to m slots per level, taking O(m²(1 + h)) time and allocating
at most O(m(1 + h)) nodes. Cross-arena concat first copies the right operand
in O(`other.size()`). A full iterator scan costs O(n + ceil(n/m) log_m n)
because it descends from the root once per leaf.

Full-vector tail changes copy O(m) values. In a run of strict pushes, one
push in m also copies a path of O(1 + h) branches, giving O(m + h)
amortized time. A relaxed spill or refill can require boundary redistribution.
Fresh growth of the semi-persistent vector allocates O(1) amortized nodes
per push. A spill still descends the full trie path; unchanged child IDs do
not consume modification slots, so amortized node allocation does not grow with that
traversal length. A single spill that builds a missing path can still allocate O(h) nodes. Both pools retain their allocated nodes until the arena dies.
These bounds charge arena growth amortized over allocations.

**Mixed pushes and pops can cost O(log n) per operation in both variants.**
With a full trie and full tail, a push creates a new root and a right path.
A pop returns to that same full boundary. Alternating the two repeats the
path cost even in a linear history. Branching from a full version can also
repeat a spill.

## Preconditions

`ATL_ASSERT` checks indices and ranges, nonempty front/back/pop,
logical size <= 2^32-1, available 32-bit pool ids, and reserve arithmetic.
Both fill constructors check the logical size before allocating temporary storage.
Partial-vector mutations require the latest version. Its signed version stamp
must remain below 2^31-1 before mutation. `T` is `std::semiregular`. The
largest radix, 65536, uses every possible 16-bit child index. Wider nodes
increase copy and workspace costs. Ranges are sized. Lvalues and views copy,
while owning rvalues and yielded prvalues may move.

## Measured performance

Vector workloads are measured by `benchmarks/ds/persistent_vector.cpp`
(2026-11-22, AMD
EPYC-Milan (4 dedicated vCPU), GCC 15.2.0, RelWithDebInfo, assertions off; plain
`-O2` / `-O2 -march=native`, five runs of 25 samples). One million
keep-all pushes take 175/186 ms for full persistence versus 5.9/9.6 ms
for semi-persistence; these offer different version-access contracts.
The list handle-copy comparison is on the [list page](persistent-list.md).

## External benchmark comparisons

The benchmark includes a separate common workload against immer 0.8.1 (Boost
Software License 1.0). It compares push_back/at and point set/at, without
concat, slicing or positional edits. Every produced version stays alive until
the replay ends on both sides; reads address the same old versions. Point
updates fork old versions; pushes advance the latest version. Construction,
mutations, old-version reads, checksums and destruction are included. Small
independent oracles scan every retained version, and each external row is
checked against the atl checksum before timing. Peak allocation MB uses the same
census as the [map comparisons](treap-map.md#external-benchmark-comparisons).
immer runs with its default memory policy; its free lists keep a bounded number of
nodes, so they barely change the census; all calls use persistent const handles.

Install `libimmer-dev` (0.8.1), or put its headers under
`<prefix>/include/immer` and configure with `-DATL_BENCH_EXTERNAL=ON
-DATL_BENCH_EXTERNAL_PREFIX=<prefix>`. The headers stay private to the adapter;
missing headers omit the external rows with a configure status message. immer
0.8.1 has no public version macros, so the adapter labels the supported version
explicitly. `ATL_BENCH_EXTERNAL=OFF` disables external rows. `--skip-benchmarks`
checks checksums without timing; `ATL_BENCH_ROW` filters row names for timing
and memory probes. No dependency is downloaded.

## Pitfalls and notes

References and iterators into a pool can be invalidated by mutations or reserve on any version sharing it. Copy values that must survive an update.

## How it works

The full vector stores the last leaf separately as a tail. Strict branches
use radix digits. Relaxed branches store cumulative child sizes and start
their search at the radix digit. Leaves and branches have separate arenas
whose numeric ids can overlap. The constant-time equality shortcut therefore
checks the pool, size, height, root and tail together.

### Boundary redistribution

Concat descends the right edge of the left trie and the left edge of the
right trie. The shorter operand joins at its own height. The left tail goes
between the tries and the right tail becomes the result's tail. Insertion
uses the same merge on the two sides of a cut with the inserted value in
between. A slice repairs each cut with the other side empty.

On the way up, the merge repacks values at leaf level and child ids at each
higher level. It shares aligned nodes and untouched subtrees, and removes
unary roots. At **each level**, any run of at most D consecutive nodes,
including runs across parent boundaries, has at most one partially occupied
node. Here D is 4 for radix 2 and 5m otherwise. The tail is outside this
invariant.

For each operand the merge exposes up to W adjacent nodes per level, where
W is 12 for radix 2 and D + 12 otherwise. If more nodes lie outside the
window, even after excluding the cut node and W child slots covered by the
recursive merge, the window retains at least (D − 1)m slots. Packing leaves
at most one partial node near the join, separated from untouched nodes by
at least D − 1 full nodes. A partial node can also keep its original distance
from an outer edge. Appending a full tail needs only the last D nodes, since
no level loses nodes.

### Height and search bounds

A run of k nodes contains at least
`f(k) = km − ceil(k/D)(m − 1)` occupied slots. For k ≥ 2 this is at least
`k sqrt(m)`. A non-leaf root starts with at least two children, so iterating
this lower bound gives logarithmic height even at radix 2. Within one
branch at most one child is partial, so its immediate child slots are
packed into the minimum number of nodes.

The same recurrence bounds the search by element count. For a branch at
height h, start with k consecutive children and apply `f` h times to get
a lower bound on the number of elements they cover. Each child holds at
most `m^h` elements. If the first k children cover s elements, the radix
estimate for the next child starts at `floor(s / m^h)`.

For every supported radix and 32-bit size, the recurrence gives
`k − floor(s / m^h) ≤ 2` when there is a next child. Later elements in
that child need at most as many corrections. Across a whole branch this
gives at most `ceil(size / m^h) + 2` children. The tests check both bounds
for every radix, child count and reachable height.

The semi-persistent vector uses a strict trie with one modification slot
per node and version stamps. Fresh tail slots can be filled in place.
Revisiting a filled slot uses the modification slot or copies the affected
node. The latest-version check prevents branching mutations.

## See also

- [`persistent_array`](persistent-array.md) — fixed-size persistent array
- [`persistent_list`](persistent-list.md) — front-oriented persistent sequence
