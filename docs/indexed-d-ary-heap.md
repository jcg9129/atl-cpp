# `atl::indexed_d_ary_heap`

A min-priority queue with one entry per id and push-or-decrease updates. Use
it for integral or floating priorities when a fixed id domain and bounded
frontier storage are useful, including [Dijkstra](shortest-paths.md).

```cpp
#include <atl/ds/indexed_d_ary_heap.hpp>
```

\include indexed-d-ary-heap/basic.cpp

## API

`template<std::totally_ordered Key, std::size_t Arity = 4> requires
std::movable<Key> && (Arity >= 2) class indexed_d_ary_heap` lives in `atl`.
Aliases are `key_type = Key`, `id_type = uint32`, and
`entry_type = std::pair<Key, uint32>`. All operations are constexpr when
key operations permit. Equal-priority extraction order is unspecified.

| Signature | Meaning / complexity |
|---|---|
| `constexpr explicit indexed_d_ary_heap(std::size_t n = 0)` | empty queue over ids in [0, n); O(n) |
| `constexpr void push(Key key, id_type id)` | insert an absent id or decrease its key; equal or larger keys are ignored; O(log_Arity(n + 1)), amortized for allocation |
| `constexpr entry_type pop()` | remove and return minimum key and id; O(Arity log_Arity(n + 1)) |
| `constexpr entry_type const &top() const` | minimum key and id; O(1) |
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
Documented only: keys obey a total order. In particular, floating keys must
not be NaN. There is no monotonicity restriction on insertion.

## Measured performance

Numbers pending for the public heap on Hetzner. The
[Dijkstra benchmark](../benchmarks/graph/dijkstra.cpp) includes
`library indexed 4-ary` and `library indexed binary` rows on every input.

## Pitfalls and notes

A popped id may be inserted again. Clear retains the domain; reset changes
it. References from key/top can be invalidated by any mutation. Push ignores increases to an existing priority; a popped id may be reinserted
with a higher key.

## How it works

A vector stores key/id pairs in a d-ary heap; a second vector of 32-bit
positions maps each id to its position or an absent sentinel. Comparisons
inspect keys alone. Every move updates this position map.
Insertion and decrease sift upward. Pop removes the root and sifts the last
entry down through the smallest child. Clear touches only present ids.

## See also

- [Radix heap](radix-heap.md)
- [Shortest paths](shortest-paths.md)
