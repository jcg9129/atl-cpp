# `atl::treap_map` / `atl::treap_set`

An ordered map and set with unique keys, order statistics and ordered value folds. Use it for online keys and positional queries such as rank; a dense integer universe can use a hierarchical bitset with less overhead.

```cpp
#include <atl/ds/treap_map.hpp>
```

\include treap-map/quick-start.cpp

Expected stdout:

\verbinclude treap-map/quick-start.out

## API

```cpp
template<std::semiregular Key, typename Value = void,
         typename Compare = std::ranges::less, typename Op = void>
class treap_map;
```

`treap_set<Key, Compare, Op>` aliases the class with
`Value = void`. `Compare const &` orders two const keys with a strict weak
order. `Value` is semiregular or void. With `Op`, `atl::binary_operation`
checks a const operation on two const mapped values (keys for a set), returning
a value convertible to that type. Fold methods require this tier. An
`entry` contains `Key const &key` and, for a map, `Value const &value`.
`key_type` is `Key`; `size_type` is `std::size_t`.

| signature | behavior |
|---|---|
| `treap_map()` / `explicit treap_map(Compare comp)` | empty, without a fold tier |
| `treap_map(fold_type identity, std::type_identity_t<OpArg> op, Compare comp = {})` | empty fold tier; `OpArg = Op` must equal `Op` |
| `treap_map(sorted_unique_t, R&& entries, Compare comp = {})` | plain tier, sorted unique keys or `(key, value)` tuples |
| `treap_map(sorted_unique_t, R&& entries, fold_type identity, std::type_identity_t<OpArg> op, Compare comp = {})` | sorted unique fold tier |
| `bool insert(Key key)` | set tier; true if new |
| `bool insert(Key key, std::type_identity_t<V> value)` | map tier; keep an existing value |
| `bool insert_or_assign(Key key, std::type_identity_t<V> value)` | map tier; true if new |
| `V const& update(Key key, Update&& f)` | map tier; replace with `f(value)` or insert `f(Value{})`; exactly one invocation |
| `bool contains(Lookup const& k) const` | membership |
| `V const& at(Lookup const& k) const` / `V const* find(Lookup const& k) const` | map tier; assert presence / return null on a miss |
| `bool erase(Lookup const& k)` | true if a key was removed |
| `std::size_t erase(Lo const& lo, Hi const& hi)` | remove keys in `[lo, hi)`, return count |
| `treap_map split(Lookup const& k)` | retain keys ordered below k; return the remaining tree on the same pool |
| `std::size_t rank(Lookup const& k) const` | number of keys ordered below k |
| `entry kth(std::size_t i) const` | entry at zero-based rank i |
| `std::optional<entry> next(Lookup const& k) const` / `prev(Lookup const& k) const` | inclusive successor / predecessor under `Compare` |
| `fold_type fold(Lo const& lo, Hi const& hi) const` / `fold_type fold() const` | ordered value fold; identity for an empty range |
| `void for_each(Visit visit) const` | in-order `visit(key)` or `visit(key, value)` |
| `void for_each(Lo const& lo, Hi const& hi, Visit visit) const` | visit just `[lo, hi)` |
| `treap_map sibling() const` | empty handle sharing the pool |
| `void reserve(std::size_t n)` | reserve room for this many additional keys, counting recycled slots |
| `std::size_t size() const noexcept` / `bool empty() const noexcept` | element count / emptiness |
| `void clear()` | recycle this handle's nodes |
| `void merge_union(treap_map&& other)` | absorb a distinct same-pool tree, empty it; this map wins duplicate values |

`fold_type` is the mapped type or, for a set, `Key`. Map-tier `V` defaults to
`Value` and must equal it. Lookup templates use `ordered_lookup_key`: a
transparent comparator permits direct heterogeneous ordering; other arguments
convert to `Key`. Mixed arithmetic types always convert to `Key`, so
`contains(1.5)` on int keys looks up 1. Bounds are ordered by `Compare`; an inverted or empty interval selects no keys. Sorted-range
constructors accept input ranges whose forwarded elements convert to keys or
whose tuple components construct the key and mapped type. Owning rvalues move;
views and borrowed/lvalue ranges copy; prvalues move. Update and visit
constraints check lvalue invocation and the update's convertible result.

Copy construction/assignment deep-clones nodes into the source pool. Assignment
builds a temporary before replacing the destination. Moves
transfer the handle. Destruction recycles the owned nodes if another handle
shares the pool. The last handle releases the pool directly. These containers
are runtime-only because their ownership uses `std::shared_ptr`.

## Complexity

Single-key operations, range folds and split take expected O(log n) under the
priority assumptions below. Allocating operations amortize pool growth.
Whole-tree folds, size, emptiness and sibling take O(1); range erasure and
visitation add O(number of selected keys). Copying and sorted construction
take amortized O(n); clearing and full visitation take O(n).
Destruction recycles O(n) live nodes. Move construction takes O(1);
move assignment first recycles the destination. A growing reserve takes O(pool
size). Memory is O(allocated pool slots), including recycled slots and nodes
owned by related handles. Costs assume constant-time payload operations.

With independent unbiased priorities, union takes expected O(m log(1 + n/m)),
for m <= n. On a duplicate key, union keeps the larger of the two priorities
(whichever value wins), so a key merged k times holds the best of k draws.
Depth is then bounded as in a treap of every element merged in, duplicates
included: expected O(log N) for N such elements, not O(log n) in the distinct
keys. Priorities are 32-bit, so ties add an O(N / 2^32) term that matters
only past billions of merged elements. Inputs must not depend on the seed;
worst-case depth is linear.

Copying takes amortized O(n) across the shared pool; insertion takes expected
amortized O(log n) when the priority hypothesis holds. A call growing the pool
also relocates O(P) slots. Destruction or assignment releasing its last owner
adds O(P), even for an empty handle. See the
[storage and allocation conventions](conventions.md#storage-and-allocation-costs).

## Preconditions

Asserted with `ATL_ASSERT`: `i < size()` for `kth`, presence for `at`, a
strictly increasing sorted build, a valid pool for mutating/pool-dependent
operations, and fewer than 2^32 pool slots when adding a node. Reserve growth
must fit the 32-bit slot space and `size_t`.
`merge_union` additionally asserts a distinct source on the same pool.

Documented only: comparator ordering laws; associativity and a two-sided fold
identity; arithmetic results within the payload type's bounds. Update and traversal
callbacks may read this map and siblings, but must not insert into or erase
from this map or any handle sharing its pool during the operation.
Sibling reservation is allowed; callback arguments are invalidated by pool relocation.
Returned references and entries are invalidated by pool reallocation, erasure
of their node, or destruction/assignment of the owning tree. A sibling's
allocation can invalidate a reference too. Allocation and callable exceptions propagate from non-noexcept operations.
Mutation has no transactional rollback guarantee.

## Exceptions

The basic guarantee means every handle remains usable, with consistent node
ownership and sizes. The strong guarantee also preserves its contents. The
restricted guarantee permits only destruction, clear or assignment of the
affected handle: contents, aggregates and pending tags may be unspecified.
Every live node remains reachable exactly once from one owning handle; sizes
remain consistent, and bystander handles on the same pool are unaffected.
Clear or assignment from a valid active source restores ordinary use.

| operation / failure | guarantee |
|---|---|
| constructors, sorted construction | failed construction releases its nodes; existing handles are unchanged |
| copy construction, copy assignment | strong for source and destination on allocation, payload or algebra failure while cloning |
| `contains`, `at`, `find`, `rank`, `kth`, `next`, `prev`, either `fold`, either `for_each` | strong, including comparator, visitor and algebra exceptions; reads do not restructure |
| `reserve` | strong for contents; pool capacity and reference validity may change |
| single-key `insert`, `insert_or_assign`, `update`, `erase`: comparator or lookup conversion failure | strong; comparisons precede structural changes |
| `insert`, `insert_or_assign`: constructing a new node | strong; construction precedes restructuring |
| `insert`, `insert_or_assign`: relinking and pulling | restricted on payload or algebra failure; a new node may be retained |
| `insert_or_assign`: replacing an existing value | basic without a fold, otherwise restricted on value or aggregate failure |
| `update`: callback or constructing the new node | strong when the callback or construction fails before changing a node |
| `update`: assigning, rotating or pulling | basic without a fold for an existing value assignment; otherwise restricted |
| either `erase` | restricted on payload or algebra failure and on comparator failure during range erasure. Removed nodes are recycled after a successful join |
| `split` | restricted on comparator, payload or algebra failure; failure retains all nodes in the original handle |
| `merge_union` | destination permits only clear, assignment or destruction after allocation, comparator, payload or algebra failure; source is emptied even on failure, with surviving nodes owned by the destination; duplicate keys may already have been discarded |
| `clear` | nonthrowing; optional reset failures cannot prevent recycling |
| moves, destruction, `size`, `empty`, `sibling` | nonthrowing |

Fold-free union is nonthrowing when key copying, comparison (including its
conversion to bool), and mapped-value move assignment are nonthrowing.

Cleanup never invokes algebra and needs no free-list allocation. Recycling attempts to reset
nontrivial payloads and tags; reset exceptions are suppressed, leaving that
object in its slot until reuse or pool destruction. Callable side effects
outside the containers are not rolled back. Recovery after an exception may
visit the affected tree to repair sizes; this does not change successful-call
complexities.

## Measured performance

Measurements from `benchmarks/ds/treap_map.cpp`
(2026-12-16, Intel Xeon Platinum, 4 vCPU, GCC 15.2.0,
RelWithDebInfo, assertions off, plain `-O2`, five samples). It compares mixed
insert/erase/rank with a `std::map` membership stand-in (the query costs are
not equivalent), and tree union with inserting every incoming key separately.
Both union loops include the same deep-copy setup. The 1e4-key union
into a copy of 1e6 takes 83.6 ms for the library versus 91.8 ms
by element insertion. The mixed library stream takes 113 ms versus
124 ms for the standard-map stand-in, which omits rank queries;
that is not an equivalent-operation speed comparison. For equivalent operations
against other libraries, see [External benchmark comparisons](#external-benchmark-comparisons).

## Pitfalls and notes

`next` and `prev` are inclusive bounds. A fold needs an explicit identity;
`Value{}` is the starting value of an absent-key update and need not be that
identity. Reserve counts additional keys in the shared pool. Recycled nodes
remain allocated until the pool is released.

## How it works

Pool id zero is the empty subtree. Each node stores a random priority,
size and optional ordered aggregate. Single-key mutations record the search
path as node ids and directions. A long path can spill beyond the local
buffer. The last left turn gives the lower-bound candidate. On a hit, only
the candidate's ancestors stay on the path. All comparisons and path
allocations finish before links change.

Insertion rotates a new leaf up to restore priority order. Each rotation
transfers the old subtree's size to its new root. Erasure joins the removed
node's children. Both operations adjust ancestor sizes before repairing
their aggregates, so a throwing fold cannot leave stale sizes. Assignments
repair aggregates without changing sizes. Merge follows priority order and split
follows a monotone key boundary, pulling sizes and aggregates on the return
walk. Range folds descend along two boundaries without changing links.
Sorted construction maintains a Cartesian tree's right spine, pulling each
node once. Union splits the other tree around the higher-priority root and
recurses into matching sides, preserving this map's duplicate value.

## See also

[B-tree map](btree-map.md),

 [Treap sequence](treap-sequence.md), [Splay engine](splay-engine.md),
[Splay map](splay-map.md),
[Hierarchical bitset](hierarchical-bitset.md).

## External benchmark comparisons

The treap and splay map benchmarks include separate common-operation streams
for insert-or-assign/erase/find, insert-or-assign/erase/rank/select, and
insert-or-assign/erase/range sum. GNU pb_ds red-black and splay trees use native
order-statistics updates for the first two streams and a custom subtree-sum
node update for the third. The sum adapter erases and reinserts on assignment
because writing a pb_ds mapped value does not refresh metadata; that extra work
is timed. Sum queries subtract two prefix sums. This comparison applies to
addition, not arbitrary ordered monoids. Boost.Intrusive `treap_set`,
`splay_set` and `avl_set` compare only insert-or-assign/erase/find. Their adapters
own and individually allocate/free the nodes, including treap priorities.
Rows explicitly identify missing aggregates. Abseil `absl::btree_map` adds
only insert-or-assign/erase/find, with no rank/select or range sum. Its row
uses the same basic operation stream and checksum as atl.

The [treap sequence](treap-sequence.md) and [splay sequence](splay-sequence.md)
benchmarks compare GNU rope with separate positional insert/erase/read and
split/concat rotation streams. These streams have no folds, lazy tags or
reversal on either side. A rope split uses two `substr` calls and concat uses
rope concatenation; shared rope storage and atl's shared node pools retain
their native ownership behavior. Both sequence and map streams include
construction, queries, mutations, a final ordered hash and destruction.
Checksums include query results and the final keys/values or sequence contents,
and every external row is checked against its atl counterpart before timing.

These comparison rows use the graph benchmarks' allocation census: one untimed
replay emits `ATL_BENCH_MEMORY` with peak live bytes and allocation count for
each row. The benchmark recorder converts bytes to peak MB. This measures
allocations during replay, excluding prebuilt input streams; it is not process
RSS. The existing union rows exclude their prebuilt tree and shared pool from
the census; reused pool storage is outside the reported increment.
`ATL_BENCH_ROW` selects row-name substrings for timing and memory probes;
correctness checks still run. `--skip-benchmarks` checks checksums and memory
passes without timing. `ATL_BENCH_RSS=1` additionally audits external rows.

External headers remain private to adapter translation units. Configure with
`-DATL_BENCH_EXTERNAL=ON` to enable available libraries or `OFF` to omit all
external rows. Missing dependencies produce configure status messages.
GNU pb_ds and rope require GCC's libstdc++, including when using Clang; they
are omitted with libc++ or MSVC. Boost header detection reuses the graph
external include prefix. No dependency is downloaded or vendored by this setup.

Abseil is distributed under Apache-2.0. Row names read its LTS release and
patch macros (validated version: 20250814.1). Header detection looks for
`absl/container/btree_map.h` under `ATL_BENCH_ORTOOLS_PREFIX/include`
(default `/opt/or-tools/include`) and `ATL_BENCH_EXTERNAL_PREFIX/include`.
Only `absl_raw_logging_internal` and `absl_throw_delegate` are linked from
`lib`, `lib64` or the architecture library directory next to the headers;
a configure-time btree link check omits the rows if this minimal set fails.
The adapter uses C++17 when `absl/base/options.h` disables standard ordering,
or C++20 when it enables it, to match the compiled comparison-helper ABI.
`ATL_BENCH_ABSL_CXX_STANDARD` can override this for other installations.
To use a standalone prefix exclusively, set `ATL_BENCH_ORTOOLS_PREFIX` to an
absent directory and `ATL_BENCH_EXTERNAL_PREFIX` to that prefix.

Persistent [vector](persistent-vector.md#external-benchmark-comparisons),
[array](persistent-array.md#external-benchmark-comparisons) and
[treap sequence](persistent-sequence.md#external-benchmark-comparisons)
benchmarks also compare retained versions with immer 0.8.1
(Boost Software License 1.0), found as private headers under the external
prefix or the system include directories.
