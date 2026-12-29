# `atl::indexed_d_ary_heap`

A priority queue with one entry per id and push-or-improve updates: a min-heap
by default, a max-heap with `std::greater<>`, or any strict weak order. Use it
for integral or floating priorities when a fixed id domain and bounded frontier
storage are useful, including [Dijkstra](shortest-paths.md) (which needs the
default order).

```cpp
#include <atl/ds/indexed_d_ary_heap.hpp>
```

\include indexed-d-ary-heap/basic.cpp

## API

`template<typename Key, std::size_t Arity = 4, typename Compare = std::less<>>
requires std::movable<Key> && (Arity >= 2) &&
std::strict_weak_order<Compare const &, Key const &, Key const &> class
indexed_d_ary_heap` lives in `atl`. The top is the key that compares before
all others under `Compare`. Aliases are `key_type = Key`,
`key_compare = Compare`, `id_type = uint32`, and
`entry_type = std::pair<Key, uint32>`. All operations are constexpr when
key operations permit. Equal-priority extraction order is unspecified.

| Signature | Meaning / complexity |
|---|---|
| `constexpr explicit indexed_d_ary_heap(std::size_t n = 0, Compare compare = Compare())` | empty queue over ids in [0, n); O(n) |
| `constexpr void push(Key key, id_type id)` | insert an absent id or move its key toward the top; a key that does not compare before the current one is ignored; O(log_Arity(n + 1)), amortized for allocation |
| `constexpr entry_type pop()` | remove and return the top key and id; O(Arity log_Arity(n + 1)) |
| `constexpr entry_type const &top() const` | top key and id; O(1) |
| `constexpr Compare const& key_comp() const &` | the stored key order, borrowed until the heap is destroyed or assigned; on an rvalue heap it returns the comparator by value instead; O(1) |
| `constexpr bool contains(id_type id) const` | membership; O(1) |
| `constexpr Key const &key(id_type id) const` | priority of a present id; O(1) |
| `constexpr bool empty() const`, `constexpr std::size_t size() const` | emptiness / present id count; O(1) |
| `constexpr void clear()` | empty, retaining the domain and capacity; O(size()) |
| `constexpr void reset(std::size_t n)` | empty and replace the domain with [0, n); O(n + size()) |

## Complexity

Storage is O(n) for positions and at most n live entries; retained capacity
can reflect an earlier, larger domain. Sifting up visits one parent per
level; sifting down checks up to Arity children per level. Arity four is the
default; `indexed_d_ary_heap<Key, 2>` gives a binary heap.

## Preconditions

Asserted under `ATL_ASSERT`: n fits `id_type`; supplied ids are in [0, n);
key requires a present id; top/pop require a nonempty queue.
Documented only: `Compare` is a strict weak order on the keys used. In
particular, floating keys must not be NaN. There is no monotonicity restriction on insertion.

With non-throwing key and comparator operations, allocation failure leaves the
queue valid and usable. Copy assignment constructs a replacement before changing
the destination, so `std::bad_alloc` leaves it unchanged. Failed `reset` can clear
the queue; call `reset` successfully to establish its id domain before reuse.
The comparator must not read the queue: entries move between slots while it runs.
After `std::move(h).key_comp()` the queue may only be destroyed, assigned or reset.
Moves leave the source empty with no id domain; use `reset(n)` before inserting.
Self-move also empties the queue.

## Measured performance

Numbers pending for the public heap on the benchmark server. The
[Dijkstra benchmark](../benchmarks/graph/dijkstra.cpp) includes
`library indexed 4-ary` and `library indexed binary` rows on every input.

## Pitfalls and notes

A popped id may be inserted again. Clear retains the domain; reset changes
it. References from key/top can be invalidated by any mutation. Push ignores
keys that move an existing id away from the top (larger keys for the default
min-heap); a popped id may be reinserted with any key. Dijkstra rejects heaps
not ordered by `std::less` at compile time.

## How it works

A vector stores key/id pairs in a d-ary heap; a second vector of 32-bit
positions maps each id to its position or an absent sentinel. Comparisons
inspect keys alone. Every move updates this position map.
Insertion and improvement sift upward. Pop removes the root and sifts the
last entry down through the child that compares first. Clear touches only present ids.

## See also

- [Radix heap](radix-heap.md)
- [Shortest paths](shortest-paths.md)
