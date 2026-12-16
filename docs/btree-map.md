# `atl::btree_map` / `atl::btree_set`

An ordered map and set with unique keys and order statistics. Packed nodes
reduce pointer chasing for online insert, erase and lookup streams.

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
         typename Compare = std::ranges::less>
class btree_map;
```

`btree_set<Key, Compare>` aliases `btree_map<Key, void, Compare>`. Keys and
mapped values must be nothrow move constructible and nothrow move assignable
(checked with `static_assert`). Unused slots do not construct keys or values;
move-only mapped values and keys without default constructors are supported.
`Compare const &` orders const keys with a strict weak order. Comparator
equivalence defines uniqueness, and assignment preserves the stored key.

`key_type` is `Key`; `size_type` is `std::size_t`. An `entry` contains
`Key const &key` and, for a map, `Value const &value`.

| signature | behavior |
|---|---|
| `btree_map()` / `explicit btree_map(Compare comp)` | empty tree |
| `btree_map(sorted_unique_t, R&& entries, Compare comp = {})` | sorted unique keys or `(key, value)` tuples |
| `btree_map(btree_map const&)` / copy assignment | independent pools; requires copyable payloads and comparator |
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
| `void for_each(Visit visit) const` | in-order `visit(key)` or `visit(key, value)` |
| `void for_each(Lo const& lo, Hi const& hi, Visit visit) const` | visit just `[lo, hi)` |
| `void reserve(std::size_t n)` | preallocate nodes for n additional keys, counting recycled slots |
| `std::size_t size() const noexcept` / `bool empty() const noexcept` | element count / emptiness |
| `void clear() noexcept` | destroy all entries and release node storage |

Map-tier `V` defaults to `Value` and must equal it. `update` requires a
default-initializable mapped type and invokes its callable with a const value.
Lookup templates use `ordered_lookup_key`, as in `treap_map`: transparent
comparators permit direct heterogeneous ordering; other convertible arguments
are converted to `Key` once. Mixed arithmetic types always convert. Bounds
need only compare with `Key`, not with each other. Empty and inverted ranges
select no entries. Sorted constructors accept input ranges and follow the
library forwarding rule: owning rvalues and prvalues move; views, borrowed
ranges and lvalues copy. The container is runtime-only because raw slots use
explicit object lifetimes and pointer casts.

A moved-from map may be destroyed, assigned, cleared or queried for emptiness;
mutations needing storage require an active map.

## Complexity

Single-key operations and rank/select take O(log n) node visits. Node capacity
is a compile-time constant for each payload type. Lookup does not read subtree
counts. Size and emptiness take O(1). Range erasure takes
O(log n + removed * log n); range visits take O(log n + visited). Full visits,
copies and sorted construction take O(n). Clear and destruction take time
proportional to allocated pool slots; move construction takes O(1), and move
assignment first destroys the destination. Reserve costs O(new pool slots).
Memory is O(allocated slots), including recycled nodes and block rounding.
Costs assume constant-time payload operations.

## Preconditions

Asserted with `ATL_ASSERT`: `i < size()` for `kth`, presence for `at`, strictly
increasing input for sorted construction, an active map for mutations and
reserve, and representable 32-bit node indices. The leaf tag leaves 31 index
bits in each pool. Reserve requests must be below 2^31.

Documented only: comparator ordering laws; callbacks must not mutate the map
during visitation or update; destructors must not throw. Sorted construction
requires the input order to agree with the supplied comparator.

## Exceptions

Insert, insert-or-assign, update and both erase overloads provide the strong
guarantee for allocation or comparison failures: contents and size are
unchanged. Insert arguments are constructed before mutation. Updates prepare
the callable result before changing an entry; a throwing callable leaves the
map unchanged. User callables and comparators may retain their own side effects.

Destruction, clear and moves are noexcept. Copy assignment builds a temporary
before replacing the destination. A failed reserve can retain additional
unused pool blocks while preserving entries. Visiting propagates callback and
comparison exceptions without changing the map.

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
Row details and fairness notes are in
[External benchmark comparisons](treap-map.md#external-benchmark-comparisons).

## Pitfalls

Every mutation may invalidate all returned references and pointers. References
in `entry` do not extend the container's lifetime. `prev(k)` includes an equal
key, matching `treap_map`; it is not a strict predecessor. Range bounds follow
`Compare`, including descending orders. There are no iterator, aggregate,
split, union, sibling or shared-pool APIs in phase 1.

## How it works

Leaves and internal nodes store separate contiguous key and value arrays.
Capacity uses a 256-byte payload budget, clamped to 4 through 255 keys. An
extra uninitialized slot supports insertion overflow. Internal nodes add
32-bit child handles and one subtree count per child. Internal separators
also own entries. A future aggregate can sit alongside each child count.

Two owning pools allocate fixed-size blocks and recycle node indices through
free lists. Reusing a node allocates nothing. Comparisons first record an
iterative descent. Insert preallocates all split nodes before moving entries;
full nodes split upward and can grow a new root. Erase replaces an internal
entry by its predecessor, then borrows or merges upward and shrinks an empty
root. Every shift uses nonthrowing moves. Range erasure resolves both ranks
before mutation, then erases positions without further comparisons.

Sorted construction stages the input, chooses the height and distributes
subtree sizes evenly. An explicit stack assigns contiguous input intervals to children and finishes
them before constructing parent separators; this builds O(n) nodes and entries
without repeated insertion or recursion. Arithmetic keys up to eight bytes
with the default comparator use linear in-node search; other keys use binary
search. The benchmark report records the local search-strategy comparison.

## See also

[Treap map](treap-map.md), [Splay map](splay-map.md),
[Hierarchical bitset](hierarchical-bitset.md).
