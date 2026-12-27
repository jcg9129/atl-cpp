# `atl::btree_map` / `atl::btree_set`

An ordered map and set with unique keys, order statistics and optional
ordered folds. Packed nodes reduce pointer chasing for online insert, erase
and lookup streams.

```cpp
#include <atl/ds/btree_map.hpp>
```

**Any mutation may invalidate every pointer or reference returned by `find`,
`at`, `update`, `kth`, `next` or `prev`.** Copy out anything needed across a
mutation. This includes mutations that only replace a value.

\include btree-map/quick-start.cpp

Expected stdout:

\verbinclude btree-map/quick-start.out

## API

```cpp
template<typename Key, typename Value = void,
         typename Compare = std::ranges::less, typename Op = void>
class btree_map;
```

`btree_set<Key, Compare, Op>` aliases `btree_map<Key, void, Compare, Op>`.

`bool` is not supported for `Key` in `btree_set` (`btree_map` with `Value = void`); use `uint8` or a small struct instead.
Keys and mapped values must be nothrow move constructible and nothrow move
assignable (checked with `static_assert`). Unused slots do not construct keys
or values. Plain maps support move-only mapped values and keys without
default constructors.
`Compare const &` orders const keys with a strict weak order. Comparator
equivalence defines uniqueness, and assignment preserves the stored key.

`key_type` is `Key` and `size_type` is `std::size_t`. An `entry` contains
`Key const &key` and, for a map, `Value const &value`.

`fold_type` is `Value` for a map and `Key` for a set. By default `Op = void`
disables folds. To enable them, supply an associative operation and its
two-sided identity. `atl::binary_operation` checks that `Op const &` accepts
two const operands and returns a result convertible to `fold_type`. Fold
queries return by value and require a copyable fold type. Operands follow
key order, so the operation can be noncommutative.

| signature | behavior |
|---|---|
| `btree_map()` / `explicit btree_map(Compare comp)` | empty plain tree |
| `btree_map(fold_type identity, std::type_identity_t<OpArg> op, Compare comp = {})` | empty fold tree, with `OpArg = Op` |
| `btree_map(sorted_unique_t, R&& entries, Compare comp = {})` | plain tree from sorted unique keys or `(key, value)` tuples |
| `btree_map(sorted_unique_t, R&& entries, fold_type identity, std::type_identity_t<OpArg> op, Compare comp = {})` | fold tree from sorted unique entries |
| `btree_map(btree_map const&)` / copy assignment | independent pools, requires copyable payloads, comparator and any operation |
| `btree_map(btree_map&&) noexcept` / move assignment | transfer ownership; source becomes empty |
| `bool insert(Key key)` | set tier; true if new |
| `bool insert(Key key, std::type_identity_t<V> value)` | map tier; keep an existing value |
| `bool insert_or_assign(Key key, std::type_identity_t<V> value)` | map tier; true if new |
| `V const& update(Key key, Update&& f)` | map tier; replace with `f(value)` or insert `f(Value{})`; exactly one invocation |
| `bool contains(Lookup const& k) const` | membership |
| `V const& at(Lookup const& k) const` / `V const* find(Lookup const& k) const` | map tier; assert presence / return null on a miss |
| `bool erase(Lookup const& k)` | true if present |
| `std::size_t erase(Lo const& lo, Hi const& hi)` | remove `[lo, hi)`; return count |
| `std::size_t rank(Lookup const& k) const` | number of keys strictly before k |
| `entry kth(std::size_t i) const` | zero-based ordered entry |
| `std::optional<entry> next(Lookup const& k) const` / `prev(Lookup const& k) const` | inclusive successor / predecessor under `Compare` |
| `fold_type fold(Lo const& lo, Hi const& hi) const` | ordered fold over `[lo, hi)`, identity for empty or inverted ranges; requires `std::copy_constructible<fold_type>` |
| `fold_type fold() const` | ordered fold over the whole tree, identity if empty; requires `std::copy_constructible<fold_type>` |
| `void for_each(Visit visit) const` | in-order `visit(key)` or `visit(key, value)` |
| `void for_each(Lo const& lo, Hi const& hi, Visit visit) const` | visit just `[lo, hi)` |
| `void reserve(std::size_t n)` | preallocate nodes for n additional keys, including splits of existing full nodes and recycled slots |
| `std::size_t size() const noexcept` / `bool empty() const noexcept` | element count / emptiness |
| `void clear() noexcept` | destroy all entries and release node storage |

Map-tier `V` defaults to `Value` and must equal it. `update` requires a
default-initializable mapped type and invokes its callable with a const value.
Lookup templates use `ordered_lookup_key`, as in `treap_map`: transparent
comparators permit direct heterogeneous ordering. Exact `Key` arguments are used by reference, including move-only keys with nontransparent comparators; other convertible arguments
are converted to `Key` once. Mixed arithmetic types always convert. Bounds
need only compare with `Key`, not with each other. Empty and inverted ranges
select no entries. Sorted constructors accept input ranges and follow the
library forwarding rule: owning rvalues and prvalues move; views, borrowed
ranges and lvalues copy. The container is runtime-only because raw slots use
explicit object lifetimes and pointer casts.

A moved-from map may be destroyed, assigned, cleared or queried for emptiness;
folds and mutations needing storage require an active map.

## Complexity

Single-key operations, rank/select and range folds take O(log n) node visits.
The whole-tree fold, size and emptiness take O(1). Range erasure takes
O(log n + removed) node work. Range visits take O(log n + visited).
For a fixed node capacity B, a mutation recomputes O(log n) subtotals
with O(B) calls to `Op` per subtotal. Discarding a subtree needs no calls
to `Op`. A range fold uses O(B log n) calls and a whole-tree fold uses none.

Full visits, copies and sorted construction take O(n). Clear and destruction
take time proportional to allocated pool slots. Move construction takes O(1)
and move assignment first destroys the destination. Reserve costs O(new pool
slots). Memory is O(allocated slots), including recycled nodes and block
rounding. Costs assume constant-time payload and algebra operations.

`reserve(n)` bounds the possible leaf and branch populations after n additional
keys, using minimum occupancy, and subtracts live nodes before reserving
the deficit. It covers splits of existing full leaves and internal nodes.

## Preconditions

With `ATL_ASSERT`, the tree checks `i < size()` for `kth`, presence for
`at`, strictly increasing input for sorted construction, an active map for
mutations, reserve and folds, valid fold caches for queries and representable
32-bit node indices. The leaf tag leaves 31 index bits in each pool. Reserve
requests must be below 2^31.

The caller is responsible for the ordering and algebraic laws and for keeping
arithmetic results representable. Sorted input must agree with the supplied
comparator. Update and traversal callbacks may read the same map, but must not insert into or erase from it during the operation.
Destructors must not throw.

## Exceptions

The strong guarantee preserves the entries, size and existing aggregates.
A failed allocation can leave extra unused pool capacity. User callables
may retain their own side effects.

| Operation or failure | Guarantee |
|---|---|
| Constructors, including sorted construction | A failed construction releases all owned storage. |
| Copy construction or assignment | Strong for both maps. Assignment finishes a temporary before replacing the destination. |
| Lookups, rank/select, either `fold` or `for_each` | Strong, including comparison, result construction, callback and algebra failures. |
| `reserve` | Strong for contents and aggregates. |
| `insert`, `insert_or_assign`, `update`, either `erase` | Strong on comparison, lookup conversion, pool allocation or entry construction failure. A throwing update callback also leaves the map unchanged. |
| Evaluating `Op` or converting its result during a mutation | Restricted for folds. The entire entry change has taken effect. Ownership, counts, size and order remain valid. |
| Moves, destruction, `clear`, `size`, `empty` | Nonthrowing. |

After a failed aggregate evaluation, all operations except the two folds
remain available. Before querying a fold, clear the map, replace it with a
valid map or successfully change an entry. An insertion of a duplicate or
erasure of a missing key makes no change and does not repair aggregates.
The next change also recomputes any missing subtotals from earlier
failures, which may add recovery work. Cleanup never invokes `Op`.

## Measured performance

Measurements from `benchmarks/ds/btree_map.cpp`
(2026-12-16, Intel Xeon Platinum 8280, 4 vCPU, GCC 15.2.0,
RelWithDebInfo, assertions off, plain `-O2`, five samples). On the common
stream of 400k insert-or-assign/erase/find operations with keys below 1e5,
the library takes 44.6 ms against 36.3 ms for `absl::btree_map`, 79.4 ms for
the GNU pb_ds red-black tree and 81.6 ms for Boost.Intrusive `avl_set`. With
rank and select queries in place of finds it takes 48.6 ms against 86.0 ms for
the pb_ds red-black tree with order statistics (Abseil has no rank queries).
Peak tracked memory on the common stream is 0.94 MB (Abseil 0.98 MB). In-node
linear search takes 42.9 ms against 58.2 ms for binary search on `int`/`int`.
With a `std::plus<>` fold and range sums in place of finds it takes 99.5 ms
against 124 ms for the pb_ds red-black tree with a custom sum update (a later
run on the same server type; maps without a fold were unchanged in that run).
Row details and fairness notes are in
[External benchmark comparisons](treap-map.md#external-benchmark-comparisons).

## Pitfalls

Every mutation may invalidate all returned references and pointers. References
in `entry` do not extend the container's lifetime. `prev(k)` includes an equal
key, matching `treap_map`; it is not a strict predecessor. Range bounds follow
`Compare`, including descending orders. On a miss, `update` passes `Value{}`
to the callback even if the supplied identity differs. The tree has no
iterator, split, union, sibling or shared-pool APIs.

## How it works

Leaves and internal nodes store separate contiguous key and value arrays.
Capacity uses a 256-byte payload budget, clamped to 4 through 255 keys. An
extra uninitialized slot supports insertion overflow. Internal nodes add
32-bit child handles and one subtree count per child. Internal separators
also own entries. With folds enabled, an internal node stores one optional
subtotal per child alongside the counts. The tree stores a single additional
total for the root. Leaves have the same layout in both tiers. Plain trees
omit all aggregate storage and maintenance.

A range fold follows the lower and upper bounds down the tree. It combines
the selected slice of each boundary leaf and uses cached subtotals for
fully covered children between the paths. Each internal separator contributes
its own operand between the left and right child results.

Two owning pools allocate fixed-size blocks and recycle node indices through
free lists. Reusing a node allocates nothing. Comparisons first record an
iterative descent. Insert preallocates all split nodes before moving entries;
full nodes split upward and can grow a new root. Erase replaces an internal
entry by its predecessor, then borrows or merges upward and shrinks an empty
root. Every shift uses nonthrowing moves.

Range erasure resolves both ranks before mutation. It trims the boundary
children and recycles fully covered subtrees. When a cut spans children,
the last retained entry on the left can replace the separating key.
Underfull nodes borrow or merge on the way back up. An empty branch with
one child waits until its parent can supply a sibling. Empty roots collapse
until the root has entries or the tree is empty.

Child handles, counts and cached subtotals move together. A changed child
loses its cached subtotal. Once all structural edits are complete, a
bottom-up pass follows only missing subtotals and publishes the root total
last. This keeps comparisons and potentially throwing algebra out of the
structural edits.

Sorted construction stages the input, chooses the height and distributes
subtree sizes evenly. An explicit stack assigns contiguous input intervals
to children and finishes them before constructing parent separators. A fold
tree then computes all subtotals once. Arithmetic keys up to eight bytes
with the default comparator use linear in-node search. Other keys use
binary search.

## See also

[Treap map](treap-map.md), [Splay map](splay-map.md),
[Hierarchical bitset](hierarchical-bitset.md).
