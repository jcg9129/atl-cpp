# `atl::splay_map` / `atl::splay_set`

A deterministic ordered map and set that moves accessed keys toward the root. Use it for successor sweeps and concentrated accesses; uniformly random traffic also pays for restructuring.

```cpp
#include <atl/ds/splay_map.hpp>
```

\include splay-map/quick-start.cpp

Expected stdout:

\verbinclude splay-map/quick-start.out

## API

```cpp
template<std::semiregular Key, typename Value = void,
         typename Compare = std::ranges::less, typename Op = void, typename Layout = atl::splay_layout_split>
class splay_map;
```

`splay_set<Key, Compare, Op, Layout>` aliases the class with
`Value = void`. `Compare const &` orders two const keys with a strict weak
order. `Value` is semiregular or void. With `Op`, `atl::binary_operation`
checks a const operation on two const mapped values (keys for a set), returning
a value convertible to that type. Fold methods require this tier. An
`entry` contains `Key const &key` and, for a map, `Value const &value`.
`key_type` is `Key`; `size_type` is `std::size_t`.

| signature | behavior |
|---|---|
| `splay_map()` / `explicit splay_map(Compare comp)` | empty, without a fold tier |
| `splay_map(fold_type identity, std::type_identity_t<OpArg> op, Compare comp = {})` | empty fold tier; `OpArg = Op` must equal `Op` |
| `splay_map(sorted_unique_t, R&& entries, Compare comp = {})` | plain tier, sorted unique keys or `(key, value)` tuples |
| `splay_map(sorted_unique_t, R&& entries, fold_type identity, std::type_identity_t<OpArg> op, Compare comp = {})` | sorted unique fold tier |
| `bool insert(Key key)` | set tier; true if new |
| `bool insert(Key key, std::type_identity_t<V> value)` | map tier; keep an existing value |
| `bool insert_or_assign(Key key, std::type_identity_t<V> value)` | map tier; true if new |
| `V const& update(Key key, Update&& f)` | map tier; replace with `f(value)` or insert `f(Value{})`; exactly one invocation |
| `bool contains(Lookup const& k)` | membership |
| `V const& at(Lookup const& k)` / `V const* find(Lookup const& k)` | map tier; assert presence / return null on a miss |
| `bool erase(Lookup const& k)` | true if a key was removed |
| `std::size_t erase(Lo const& lo, Hi const& hi)` | remove keys in `[lo, hi)`, return count |
| `splay_map split(Lookup const& k)` | retain keys ordered below k; return the remaining tree on the same pool |
| `std::size_t rank(Lookup const& k)` | number of keys ordered below k |
| `entry kth(std::size_t i)` | entry at zero-based rank i |
| `std::optional<entry> next(Lookup const& k)` / `prev(Lookup const& k)` | inclusive successor / predecessor under `Compare` |
| `fold_type fold(Lo const& lo, Hi const& hi)` / `fold_type fold() const` | ordered value fold; identity for an empty range |
| `void for_each(Visit visit) const` | in-order `visit(key)` or `visit(key, value)` |
| `void for_each(Lo const& lo, Hi const& hi, Visit visit)` | visit just `[lo, hi)` |
| `splay_map sibling() const` | empty handle sharing the pool |
| `void reserve(std::size_t elements)` | reserve room for this many additional keys, counting recycled slots |
| `std::size_t size() const noexcept` / `bool empty() const noexcept` | element count / emptiness |
| `void clear()` | recycle this handle's nodes |

`Layout` is `atl::splay_layout_split` or `atl::splay_layout_interleaved`.
Split storage separates the 16-byte link/size record from the payload.

`fold_type` is the mapped type or, for a set, `Key`. Map-tier `V` defaults to
`Value` and must equal it. Lookup templates use `ordered_lookup_key`: a
transparent comparator permits direct heterogeneous ordering; other arguments
convert to `Key`. Mixed arithmetic types always convert. Bounds are ordered
by `Compare`; an inverted or empty interval selects no keys. Sorted-range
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

Single-key operations, range folds and split take amortized O(log n).
Whole-tree folds, size, emptiness and sibling take O(1); range erasure and
visitation add O(number of selected keys). Copying and sorted construction
take amortized O(n); clearing and full visitation take O(n). Destruction
recycles O(n) live nodes, plus the final-owner cost below. Move construction takes O(1);
move assignment first recycles the destination. A growing reserve takes O(pool
size). Memory is O(allocated pool slots), including recycled slots and nodes
owned by related handles. Costs assume constant-time payload operations.

A single splay can take O(n); the logarithmic bound is amortized over accesses. Full traversal and recycling use parent pointers without recursion.

Allocating operations, including copies, amortize pool growth. Copying n nodes
can take O(P + n) in a growing call. Destruction and assignment recycle the
handle's live nodes; releasing the last pool owner adds O(P). See the
[storage and allocation conventions](conventions.md#storage-and-allocation-costs).

## Preconditions

Asserted with `ATL_ASSERT`: `i < size()` for `kth`, presence for `at`, a
strictly increasing sorted build, a valid pool for mutating/pool-dependent
operations, and fewer than 2^32 pool slots when adding a node. Reserve growth
must fit the 32-bit slot space and `size_t`.

Documented only: comparator ordering laws; associativity and a two-sided fold
identity; arithmetic results within the payload type's bounds. Update and traversal
callbacks may read this map and siblings, but must not insert into or erase
from this map or any handle sharing its pool during the operation.
Traversal callbacks may only make const reads of this map (no splaying lookups).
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
| `reserve` | strong for contents; pool capacity and reference validity may change |
| `insert`, `insert_or_assign`, `update`: search | basic without a fold, otherwise restricted on comparator or aggregate failure during splaying |
| `insert`, `insert_or_assign`, `update`: constructing a new node after search | strong for contents; construction precedes linking |
| `insert`, `insert_or_assign`, `update`: linking and pulling | restricted on payload or algebra failure; a new node may be retained |
| `insert_or_assign`, `update`: replacing an existing value | basic without a fold, otherwise restricted on value or aggregate failure; a throwing update callback preserves contents |
| either `erase`, `split` | restricted on comparator, payload or algebra failure; every detached part is retained or recycled safely |
| `contains`, `at`, `find`, `rank`, `kth`, `next`, `prev`, range `fold`, range `for_each` | basic without a fold, otherwise restricted on comparator, payload or algebra failure while restructuring |
| whole `fold`, whole `for_each` | strong, including a throwing visitor; neither restructures |
| range `for_each`: visitor failure after isolation succeeds | basic; contents and aggregates remain valid |
| `clear` | nonthrowing; optional reset failures cannot prevent recycling |
| moves, destruction, `size`, `empty`, `sibling` | nonthrowing |

Cleanup never invokes algebra and needs no free-list allocation. Recycling attempts to reset
nontrivial payloads and tags; reset exceptions are suppressed, leaving that
object in its slot until reuse or pool destruction. Callable side effects
outside the containers are not rolled back. Recovery after an exception may
visit the affected tree to repair sizes; this does not change successful-call
complexities.

## Measured performance

`benchmarks/ds/splay_map.cpp` measures end-to-end throughput including setup.
The library uses top-down descent and split storage; other splay contenders
change descent or layout. The treap and standard map provide balancing baselines.

Milliseconds. Columns use the benchmark labels. `by std map / library` divides the
standard-map time by the library time; values above one mean that the library took
less time.

Intel Xeon Platinum 8168 (4 vCPU), x86-64 Linux, GCC 15.2.0, RelWithDebInfo,
assertions off, 2026-12-20, commit b9876f5. Flags: `-O2 -g -DNDEBUG -std=c++23`.
Minimum of the per-run means, milliseconds; 3 runs of 25 samples per row.

| workload | n | by std map | by treap map | library | by top down interleaved | by bottom up interleaved | by bottom up split | by std map / library | library peak MB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| uniform insert/find/erase | 2e5 | 141 | 80.2 | 116 | 123 | 147 | 147 | 1.22x | 20.8 |
| uniform insert/find/erase | 1e6 | 1291 | 921 | 1312 | 1312 | 1543 | 1576 | 0.98x | 104.0 |
| Zipf s=1.0 finds | 2e5 | 73.6 | 48.5 | 57.8 | 60.4 | 70.8 | 72.7 | 1.27x | 9.6 |
| Zipf s=1.5 finds | 2e5 | 31.7 | 24.5 | 18.5 | 19.8 | 21.0 | 21.4 | 1.71x | 9.6 |
| Zipf s=1.0 finds | 1e6 | 674 | 546 | 537 | 543 | 620 | 643 | 1.26x | 48.0 |
| Zipf s=1.5 finds | 1e6 | 221 | 192 | 108 | 141 | 147 | 123 | 2.05x | 48.0 |
| successor chains, length 1,000 | 2e5 | 34.8 | 27.0 | 11.5 | 12.8 | 12.7 | 12.4 | 3.03x | 9.6 |
| successor chains, length 1,000 | 1e6 | 214 | 179 | 70.6 | 109 | 109 | 77.2 | 3.03x | 48.0 |
| working-set finds, window 1,000 | 2e5 | 39.1 | 23.1 | 36.5 | 40.6 | 45.5 | 47.0 | 1.07x | 9.6 |
| working-set finds, window 1,000 | 1e6 | 224 | 155 | 193 | 243 | 267 | 244 | 1.16x | 48.0 |
| sorted inserts | 2e5 | 36.4 | 19.7 | 5.0 | 5.4 | 4.4 | 4.6 | 7.28x | 13.6 |
| sorted inserts | 1e6 | 222 | 133 | 26.1 | 53.6 | 49.0 | 24.6 | 8.51x | 54.5 |

The library beats `std::map` on every workload except uniform operations at n=1e6
(1312 against 1291 ms). It is the fastest structure wherever access has locality:
Zipf finds at n=1e6, successor chains (70.6 against 214 ms at n=1e6) and sorted
inserts (26.1 against 222 ms). The balanced `treap_map` wins uniform operations, Zipf
s=1.0 at n=2e5 and working-set finds, where splaying restructures without a
locality payoff. Among the splay contenders the library is fastest on every row
except sorted inserts, where bottom-up splay takes 4.4 ms at n=2e5 and the
bottom-up split layout 24.6 ms at n=1e6 (library 5.0 and 26.1 ms).

`benchmarks/ds/splay_map.cpp` also runs a common insert/erase/find stream against
external ordered sets (same machine and record; the external contenders maintain no
aggregates, which the library always supports):

| contender | ms | peak MB |
|---|---:|---:|
| library | 126 | 2.62 |
| pb_ds rb tree (no aggregate) | 85.6 | 2.42 |
| pb_ds splay tree (no aggregate) | 159 | 2.42 |
| Boost.Intrusive treap_set (no aggregate) | 94.4 | 1.73 |
| Boost.Intrusive splay_set (no aggregate) | 119 | 1.73 |
| Boost.Intrusive avl_set (no aggregate) | 86.1 | 2.42 |
| absl::btree_map (no rank/select/range sum) | 37.5 | 0.98 |

Among splay trees, Boost.Intrusive `splay_set` takes 119 ms against the library's
126 ms, and pb_ds's splay tree 159 ms. Balanced trees and the B-tree are faster on
this uniform stream, as in the table above.

## Pitfalls and notes

`next` and `prev` are inclusive bounds. A fold needs an explicit identity;
`Value{}` is the starting value of an absent-key update and need not be that
identity. Reserve counts additional keys in the shared pool. Recycled nodes
remain allocated until the pool is released.

Keyed reads other than whole-tree folds and traversal restructure the tree and are non-const. Const traversal does not splay; `merge_union` is unavailable.

## How it works

The map splays during key descent. A successful search moves its key to
the root; a miss moves its final neighbour. Insertion reuses that neighbour;
erasure joins the root's children. Two splays expose a key range for folds,
visits and erasure. Descent builds two temporary chains. With an aggregate,
assembly walks each chain from its tail to restore the ordered folds. Node
zero holds the identity. Without an aggregate, the decrease in the remaining
subtree size gives the number of nodes added to a chain. Descent records
prefix sizes and restores subtree sizes in a forward pass during assembly.
Sorted construction and copies use the engine's balanced build.

## See also

[B-tree map](btree-map.md),

 [Treap sequence](treap-sequence.md), [Splay engine](splay-engine.md),
[Treap map](treap-map.md),
[Hierarchical bitset](hierarchical-bitset.md).

Optional external benchmark rows, common-operation fairness notes and dependency
setup are described in [external benchmark comparisons](treap-map.md#external-benchmark-comparisons).
