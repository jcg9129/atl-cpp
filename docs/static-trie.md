# `atl::static_trie`

Build a fixed multiset of integral-symbol words with sorted child runs,
lexicographic word intervals and preorder node IDs. Use it for ordered prefix
queries over a known dictionary; interleaved updates require `trie`.

```cpp
#include <atl/strings/static_trie.hpp>
```

\include static-trie/quick.cpp

## API

```cpp
template<std::size_t Alphabet>
requires(Alphabet <= (uint64(1) << 32))
class static_trie;
```

`node_id` is `uint32`. Child spans contain:

```cpp
struct edge {
    uint32 symbol;
    uint32 target;
};
```

The constructor accepts `trie_word_range<R, Proj>`: an input range of input
ranges whose projected symbols are integral. Query words require
`trie_word<R, Proj>`. Projections are invoked as lvalues; captured lambdas and
`std::reference_wrapper` work. Every operation is constexpr.

```cpp
constexpr static_trie();
template<typename R, typename Proj = std::identity>
requires trie_word_range<R, Proj>
constexpr explicit static_trie(R &&words, Proj proj = {});
```

Each whole-word query has this template header:

```cpp
template<typename R, typename Proj = std::identity>
requires trie_word<R, Proj>
```

| Signature | Result |
|---|---|
| `constexpr std::size_t count(R &&word, Proj proj = {}) const` | multiplicity |
| `constexpr bool contains(R &&word, Proj proj = {}) const` | positive multiplicity |
| `constexpr std::optional<node_id> find(R &&word, Proj proj = {}) const` | prefix node, or nullopt for absent path |
| `constexpr std::size_t count_with_prefix(R &&prefix, Proj proj = {}) const` | occurrences carrying prefix |
| `constexpr node_id root() const` | empty prefix, id zero |
| `template<std::integral Sym> constexpr std::optional<node_id> walk(node_id n, Sym sym) const` | child or nullopt |
| `constexpr std::span<edge const> children(node_id n) const` | ascending-symbol edges |
| `constexpr std::size_t word_count(node_id n) const` | occurrences ending at node |
| `constexpr std::size_t prefix_count(node_id n) const` | occurrences carrying node prefix |
| `constexpr index_interval word_interval(node_id n) const` | half-open positions in lexicographic multiset order |
| `constexpr std::span<uint32 const> word_order() const` | input index at each lexicographic position |
| `constexpr node_id subtree_end(node_id n) const` | one past last node in preorder subtree |
| `constexpr std::size_t size() const` / `constexpr bool empty() const` | input word count / zero words |
| `constexpr std::size_t node_count() const` / `constexpr std::size_t edge_count() const` | nodes including root / edges |

Pure queries have `[[nodiscard]]`, except trivial `size` and `empty`. Equal words
have unspecified relative order. The root is always present, so `find` of the
empty word succeeds even in an empty dictionary. Every subtree is exactly
[n, subtree_end(n)). Copying owns independent arrays; moving transfers them.
A moved-from object may only be assigned or destroyed.

## Complexity

For n words and L symbols, build costs O(n + L + sum of slice log slice over
branching nodes), bounded by O(n + L log(1 + n)). Word lookup takes
O(m log(1 + d)) for length m and maximum encountered degree d; child runs of at
most eight edges use a linear scan. Other queries are O(1). Build uses O(n + L)
heap scratch; persistent storage is five uint32 arrays per node (about 20 bytes),
eight bytes per edge and four per word, plus vector capacity. Build and lookup
use loops and heap stacks, with no recursion growing with depth.

## Preconditions

Asserted under `ATL_ASSERT`: projected symbols are in [0, Alphabet), total
symbols are at most 2^32 - 2, word count fits uint32, and node handles are valid.
Materialization checks each bound ahead of narrowing. Reservations and sentinel
arrays must fit `size_t` and vector limits. Queries outside the alphabet miss.

Documented only: use a consistent projection for build and lookup. Character
values are numeric symbols; cast signed `char` to unsigned char when indexing
arbitrary bytes. A symbol is out of alphabet when its value is negative or at
least `Alphabet`, compared at its own width, so narrowing never aliases a
smaller symbol. In-range values of wide integer types are accepted when they
satisfy `std::integral`. All standard character widths and integral alphabets work,
including non-contiguous and single-pass word ranges. Proxies require an
integral-valued projection. The structure owns its materialized symbols.
Returned spans survive const queries; assignment/destruction invalidate them,
and moving transfers their storage. Allocation/projection exceptions propagate.

## Measured performance

[The benchmark](../benchmarks/strings/static_trie.cpp) measures full build
throughput and counting the input words. Library construction gathers integer
keys, skips sorting single-symbol slices and emits chains directly. The
benchmark-local `static_trie_by_slice_comparison` in
`benchmarks/strings/baseline/static_trie.hpp` sorts word IDs by indirect symbol
comparisons at each level. Dynamic hashed insertion supplies a third build.

AMD EPYC-Milan (4 dedicated vCPU), x86-64 Linux,
GCC 15.2.0, RelWithDebInfo, assertions off, 2026-11-25.
Flags: `-O2 -g -DNDEBUG -std=c++23` (plain),
`-march=native -O2 -g -DNDEBUG -std=c++23` (native).
Minimum of the per-run means, milliseconds; 5 runs of 25 samples per row.

| Shape | Operation / contender | -O2 | native |
|---|---|---:|---:|
| U=1e6 1e5x10 | build library | 13.6 | 13 |
| U=1e6 1e5x10 | build by slice comparison | 25.9 | 25.7 |
| U=1e6 1e5x10 | build dynamic trie | 27.9 | 26.4 |
| U=1e6 1e5x10 | count all, library | 17.8 | 17 |
| sigma=26 1e5x(5-15) | build library | 22.7 | 22.2 |
| sigma=26 1e5x(5-15) | build by slice comparison | 27 | 26.9 |
| sigma=26 1e5x(5-15) | build dynamic trie | 22.6 | 21.6 |
| sigma=26 1e5x(5-15) | count all, library | 16 | 16 |
| prefix500 2e4 | build library | 58.6 | 60.5 |
| prefix500 2e4 | build by slice comparison | 201 | 200 |
| prefix500 2e4 | build dynamic trie | 27.5 | 27 |
| prefix500 2e4 | count all, library | 37 | 36.9 |
| identical 1e5x10 | build library | 1.2 | 1.3 |
| identical 1e5x10 | build by slice comparison | 12.3 | 12.3 |
| identical 1e5x10 | build dynamic trie | 1.5 | 1.5 |
| identical 1e5x10 | count all, library | 1.9 | 1.9 |

Spreads range from 1.00x to 1.49x. Integer-key partitioning beats slice
comparison on every shown build. The library loses the shared-prefix
build to dynamic insertion (58.6/60.5 versus 27.5/27 ms), and sigma=26
(22.7/22.2 versus 22.6/21.6 ms); it wins identical words (1.2/1.3 versus
1.5/1.5 ms). The native count-all rows vary between runs (1.49x spread for U=1e6
and 1.31x for sigma=26); no query comparison is inferred from them.
These measurements do not compare dynamic and static queries.

## Pitfalls and notes

Lexicographic order is numeric projected-symbol order. Duplicate words count
with multiplicity, but their input-index order is unspecified. `word_interval`
indexes `word_order`, while `subtree_end` indexes nodes; these are different
coordinate systems. A fixed dictionary does not imply a smaller node payload
than the dynamic trie: select by traversal needs and measured workload.

## How it works

Materialization makes a single pass over projected symbols. An explicit DFS
stack holds slices of a word-ID permutation. Branching slices sort packed
64-bit `(symbol, word ID)` keys; equal-symbol runs become CSR child spans.
A lone word emits its suffix as a chain. Single-symbol slices measure their
shared continuation word by word and emit its chain without sorting. Reverse
preorder propagates each last child's subtree end. Node slices directly give
word intervals and occurrence counts. Queries scan short child spans and
binary-search longer ones.

## See also

[Trie](trie.md), [Sorted dictionary](sorted-dictionary.md),
[Lexicographic order](lexicographic-order.md), [Aho–Corasick](aho-corasick.md).
