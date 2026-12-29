# `atl::radix_heap`

A monotone min-priority queue for integral or IEEE binary32/binary64 keys
and movable payloads. Use it when newly inserted keys never precede the last extracted key, as in
[Dijkstra](shortest-paths.md). Use an indexed heap when ids need decrease-key.

```cpp
#include <atl/ds/radix_heap.hpp>
```

\include radix-heap/basic.cpp

## API

`template<detail::radix_key Key, std::movable Value> class radix_heap` lives
in namespace `atl`. Keys are unqualified integral types other than bool, or
unqualified IEEE binary32 and binary64 floating types. Const and volatile key
types are rejected by constraints.
Aliases are `key_type = Key`, `value_type = Value`, and
`entry_type = std::pair<Key, Value>`. Values need no comparison operation.
Signed keys support their entire domain, including negative keys. Floating
keys support infinities and signed zeros, which compare equal; NaNs are forbidden.
All operations are constexpr when the payload operations permit.

| Signature | Meaning / complexity |
|---|---|
| `constexpr radix_heap()` | empty queue, entire key domain accepted; O(b) |
| `constexpr void push(Key key, Value value)` | insert a key and payload; O(1) amortized insertion work, plus up to b future redistributions |
| `constexpr entry_type pop()` | remove and return a minimum; aggregate accounting below |
| `constexpr std::optional<entry_type> pop_valid(Predicate accepts)` | discard rejected entries and extract the next accepted minimum, or nullopt; aggregate accounting below, plus predicate costs |
| `constexpr entry_type const &top() const` | observe a minimum without changing the insertion bound; O(b + k), k the first nonempty bucket's size |
| `constexpr bool empty() const`, `constexpr std::size_t size() const` | emptiness / entry count; O(1) |
| `constexpr void clear()` | empty and restore the entire key domain, retaining capacity; O(b + size()) |
| `constexpr void reset(std::size_t n)` | same as clear; n is unused, for search queue compatibility |

## Complexity

Here b is the unsigned key bit width. Each entry moves to a strictly lower
bucket on redistribution, at most b times. For p pushes since construction,
redistribution work is O(pb), even for a prefix that leaves entries in the
queue. A push can add b units of bucket-index potential; charging all this
work only to removed entries is valid for sequences that drain the queue by
extracting every pushed entry (`clear()` does not count).
The familiar O(1) amortized push / O(b) amortized pop split uses that draining
qualification. Bucket vector growth is amortized separately. For p pushes,
retained bucket capacity is conservatively O((p + 1) b): cleared buckets keep
allocations from their historical peaks. Draining by pop/pop_valid and clear/reset retain those allocations even when
size() is zero. Destroy or replace the heap to release its bucket storage.
Top scans without redistribution, so repeated top calls can cost linear time.

`pop_valid` accepts a predicate invocable with `entry_type const &`. It can
also reject entries during redistribution, before they reach the minimum
bucket. A predicate can be called repeatedly on a retained entry; it must not
mutate the heap or read it: entries are between buckets while it runs. Discarded bucket minima may advance the insertion bound,
even when no entry is returned. Clear/reset restore the entire key domain.

## Preconditions

Asserted under `ATL_ASSERT`: top/pop require a nonempty queue; push requires
`key >= last popped key`. Before the first pop and after clear/reset, any
non-NaN key is accepted. Floating NaNs are rejected under `ATL_ASSERT`.
Emptying by popping does not reset the insertion bound. Equal keys and
duplicate payloads are allowed; their extraction order is unspecified.

With non-throwing payload operations and predicates, allocation failure leaves the
queue valid and usable. Copy assignment constructs a replacement first, so
`std::bad_alloc` leaves the destination unchanged. If allocation fails during
redistribution in `pop` or `pop_valid`, the queue keeps all its entries and its
insertion bound as of the failed redistribution step; `pop_valid` may already have
discarded rejected entries, and earlier steps of the same call may have advanced the bound. Moves (including
self-move) leave the source empty and accepting the entire key domain.

## Measured performance

Numbers pending for the public heap on the benchmark server. The
[Dijkstra benchmark](../benchmarks/graph/dijkstra.cpp) includes a
`library radix heap` row on every input with a supported key type.

## Pitfalls and notes

A top reference can be invalidated by any mutation. Inspecting top does not
advance the insertion bound: a smaller key may still be inserted if it meets
the last-pop bound. Payloads are moved during redistribution and extraction.

## How it works

Keys are mapped to order-preserving unsigned values by flipping the sign bit
for signed integers. IEEE floating keys use their bit representation, reversing
negative encodings and canonicalizing signed zeros. Buckets group entries by
the highest differing bit from the last extracted key. A bitmap selects the
first nonempty bucket and cached bucket minima avoid a second scan before redistribution into lower buckets. Bucket zero holds
keys equal to the last extracted key. Ordinary pop extracts singleton buckets
directly. Filtered extraction also discards rejected entries during redistribution.

## See also

- [Indexed d-ary heap](indexed-d-ary-heap.md)
- [Shortest paths](shortest-paths.md)
