# `atl::persistent_array`, `atl::semi_persistent_array`

Immutable fixed-size arrays return a new version for every point update. Use
`persistent_array` to branch from any version; use `semi_persistent_array` for a
single update timeline with readable old versions. Both share allocation across
versions and work well as the backing of a persistent DSU.

```cpp
#include <atl/ds/persistent_array.hpp>
```

\include persistent-array/versions.cpp

## API

```cpp
template<std::semiregular T, std::size_t Radix = 16>
    requires detail::valid_radix<Radix>
class persistent_array;

template<std::semiregular T, std::size_t Radix = 16>
    requires detail::valid_radix<Radix>
class semi_persistent_array;
```

`T` must be copyable and default-initializable. `Radix` is a power of two in
`[2, 65536]`. Below, replace the class name with `semi_persistent_array` for the
partial variant, except for iterators. These APIs use runtime shared ownership.

The internal `detail::persistent_arena<Node>` does not support `bool` as the entire node type; use `uint8` or a small struct instead.

The internal `detail::trie_node_pool` does not support `bool` for `Leaf` or `Branch`; use `uint8` or a small struct instead.

| Signature | Effect |
|---|---|
| `persistent_array()` | Empty array |
| `explicit persistent_array(std::size_t n, T value = T{})` | `n` copies of `value` |
| `std::size_t size() const noexcept` | Number of elements |
| `bool empty() const noexcept` | Whether size is zero |
| `T const &operator[](std::size_t index) const` | Read element; reference into the pool |
| `persistent_array set(std::size_t index, T value) const &` | New version, copying the pool handle |
| `persistent_array set(std::size_t index, T value) &&` | New version, moving the pool handle |
| `void reserve(std::size_t updates)` | Capacity for this many additional point updates |

Both `set` overloads are `[[nodiscard]]`. Both array types and their deduction
guides require sized input ranges, so sized output-only ranges are rejected.
The range constructor is:

```cpp
template<std::ranges::sized_range Range>
    requires std::ranges::input_range<Range>
          && std::convertible_to<detail::forwarded_element_t<Range>, T>
explicit persistent_array(Range &&values);
```

The range must also be readable as an input range. An owning rvalue donates its
elements; lvalues and borrowed ranges such as spans are copied. Deduction guides
`persistent_array(Range &&) -> persistent_array<std::ranges::range_value_t<Range>>`
and `semi_persistent_array(Range &&) -> semi_persistent_array<std::ranges::range_value_t<Range>>`
apply to sized ranges.

Only the full variant supplies `iterator begin() const` and `iterator end() const`.
Its `iterator` provides `iterator_category = std::forward_iterator_tag`,
`value_type = T`, `difference_type = std::ptrdiff_t`, `reference = T const &`,
`pointer = T const *`, `iterator()`, `reference operator*() const`,
`pointer operator->() const`, `iterator &operator++()`, `iterator operator++(int)`
and `bool operator==(iterator const &o) const`.

## Complexity

Allocating operations amortize arena growth, and new-node counts exclude it; see the
[storage and allocation conventions](conventions.md#storage-and-allocation-costs).

Let h = O(1 + log_Radix n). Construction takes O(n + Radix) time and storage;
for fixed Radix it is O(n + 1). Copying a version takes O(1). Reads take O(h).
A full update copies one leaf and h−1 branches, O(Radix · h) work and extra storage.
A partial update does O(Radix · h) structural work and uses amortized O(Radix) extra storage;
for fixed Radix the latter is O(1).

`size`, `empty` and `end` take O(1); `begin` takes O(h). Iteration caches one leaf
but still descends from the root at each leaf boundary: a scan takes
O(n + ceil(n / Radix) · h), with O(h) worst-case increment at a boundary.
Reservation may relocate all existing nodes, taking time linear in their storage;
the number of requested updates determines the extra capacity, not its running time.

## Preconditions

Asserted with `ATL_ASSERT`: the source range size fits `size_t`; `index < size()`;
partial updates use the newest version;
a partial family has at most `INT32_MAX` successful updates; node ids fit `uint32`;
reservation counts fit `size_t` arithmetic and vector `max_size()`.

Documented-only: iterators compared with each other must belong to the same
version (or both be value-initialized); increment/dereference need a valid position.
Iterators do not own the pool, so a family handle must outlive them. References
and iterators may be invalidated by `set` **or `reserve` on any shared version**.
Copy a value out before updating. A version consumed by an `&&` overload is
valid, empty and reusable. Concurrent updates require external synchronization.
Allocation and element-operation failures propagate. For non-throwing element
types, `std::bad_alloc` leaves containers valid and previously existing versions
unchanged. A failed semi-persistent update leaves the last successful version
latest and usable for either a retry or a different update. A consuming (`&&`)
update may leave its source empty on failure; a saved copy of the latest handle
remains usable. Partial updates do not promise transactional recovery after a
throwing element operation. Semiregular types with explicit default constructors
are supported.

## Measured performance

The fully persistent array path-copies trie nodes; semi-persistence uses bounded
modifications. Build models isolate up-front reservation from vector growth;
arena models isolate exact from geometric reservation. Loops measure throughput
of builds, dependent update chains, reads, and allocation policies.

Source: [`benchmarks/ds/persistent_array.cpp`](../benchmarks/ds/persistent_array.cpp).


AMD EPYC-Milan (4 dedicated vCPU), x86-64 Linux,
GCC 15.2.0, RelWithDebInfo, assertions off, 2026-11-25.
Flags: `-O2 -g -DNDEBUG -std=c++23` (plain),
`-march=native -O2 -g -DNDEBUG -std=c++23` (native).
Minimum of the per-run means, milliseconds; 5 runs of 25 samples per row.

| Shape, n=1048576 | library persistent_array | library semi_persistent_array |
|---|---|---|
| build | 1.3 / 0.76 | 1.3 / 0.983 |
| 200000 updates | 70.4 / 80.6 | 33 / 38.5 |
| 1000000 reads | 10 / 12.1 | 34.3 / 39.1 |

AMD EPYC-Milan (4 dedicated vCPU), x86-64 Linux,
GCC 15.2.0, RelWithDebInfo, assertions off, 2026-11-25.
Flags: `-O2 -g -DNDEBUG -std=c++23` (plain),
`-march=native -O2 -g -DNDEBUG -std=c++23` (native).
Minimum of the per-run means, milliseconds; 5 runs of 25 samples per row.

| 200000 updates, n=1048576 | ms |
|---|---|
| by per-update reserve(1) | 143 / 156 |
| by up-front reserve | 70.3 / 76.2 |
| by no reserve | 143 / 166 |

AMD EPYC-Milan (4 dedicated vCPU), x86-64 Linux,
GCC 15.2.0, RelWithDebInfo, assertions off, 2026-11-25.
Flags: `-O2 -g -DNDEBUG -std=c++23` (plain),
`-march=native -O2 -g -DNDEBUG -std=c++23` (native).
Minimum of the per-run means, milliseconds; 5 runs of 25 samples per row.

| Build size | library | by build reservation (reserved model) | by build reservation (geometric model) |
|---|---|---|---|
| 200000 | 0.246 / 0.14 | 0.223 / 0.057 | 0.267 / 0.099 |
| 1048576 | 1.3 / 0.777 | 1.1 / 0.325 | 1.6 / 0.818 |
| 4194304 | 22.3 / 22.1 | 21.3 / 20 | 43.8 / 43.4 |

AMD EPYC-Milan (4 dedicated vCPU), x86-64 Linux,
GCC 15.2.0, RelWithDebInfo, assertions off, 2026-11-25.
Flags: `-O2 -g -DNDEBUG -std=c++23` (plain),
`-march=native -O2 -g -DNDEBUG -std=c++23` (native).
Minimum of the per-run means, milliseconds; 5 runs of 25 samples per row.

| Arena operations, 7 nodes each | by exact growth | by geometric growth |
|---|---|---|
| 2000 | 15.4 / 15.5 | 0.094 / 0.093 |
| 200000 | not measured yet | 115 / 122 |

## External benchmark comparisons

The benchmark includes a separate common workload against immer 0.8.1 (Boost
Software License 1.0). It compares persistent point set/at with `immer::vector`,
without resizing or positional edits. Every produced version stays alive until
the replay ends on both sides; reads address the same old versions. Each point
update forks the same selected old version. Construction, mutations, old-version
reads, checksums and destruction are included. Small independent oracles scan
every retained version, and each external row is checked against the atl
checksum before timing. Peak allocation MB uses the same census as the [map
comparisons](treap-map.md#external-benchmark-comparisons). immer runs with its default memory policy; its free lists keep a bounded number of
nodes, so they barely change the census; all
calls use persistent const handles.

Install `libimmer-dev` (0.8.1), or put its headers under
`<prefix>/include/immer` and configure with `-DATL_BENCH_EXTERNAL=ON
-DATL_BENCH_EXTERNAL_PREFIX=<prefix>`. The headers stay private to the adapter;
missing headers omit the external rows with a configure status message. immer
0.8.1 has no public version macros, so the adapter labels the supported version
explicitly. `ATL_BENCH_EXTERNAL=OFF` disables external rows. `--skip-benchmarks`
checks checksums without timing; `ATL_BENCH_ROW` filters row names for timing
and memory probes. No dependency is downloaded.

## Pitfalls and notes

A version is a shared pool handle plus a root id (and a timestamp in the partial
variant). All family nodes live until its final handle dies; deleting old versions
does not reclaim individual nodes. `a = std::move(a).set(i, value)` avoids copying
the shared handle. Full persistence tolerates forks; partial persistence tolerates
copies for reading but allows only the latest timeline to advance.

## How it works

A bit-partitioned radix trie stores values in leaves and child ids in a separate
branch arena. Construction packs a level bottom-up, reserving known node counts.
A full update copies the root-to-leaf path; unchanged siblings remain shared.
The partial variant gives each node one timestamped modification box. A first
change fills the box; a second materializes it into a copied node and redirects
its parent. Copies propagate upward only when a child id changes. Charging a
copy to the filled box that caused it bounds amortized new nodes geometrically.
The pool grows geometrically, keeping ids stable while vector reallocations can
move node objects. This distinction explains reference invalidation.

## See also

- [DSUs](dsu.md)
- [Persistent queue and deque](persistent-queue-deque.md) — FIFO and fixed-capacity double-ended adapters.
- [Persistent vector](persistent-vector.md) — growable indexed sequences.
- [Persistent list](persistent-list.md) — constant-time front operations.
