# Minimum arborescences

Choose a minimum-weight directed spanning tree rooted at a fixed vertex from an
explicit weighted edge list. Every vertex is reachable from the root along the
chosen edges; every vertex except the root has exactly one incoming edge.
Negative weights and parallel edges are allowed. The input is never reordered.

```cpp
#include <atl/graph/minimum_arborescence.hpp>
```

\include minimum-arborescence/quick.cpp

Expected stdout:

\include minimum-arborescence/quick.out

## Results and accumulation

All names are in `atl::graph`; `vertex_id` and `none` come from the
[graph vocabulary](graph.md). Results are plain aggregates:

```cpp
template<typename Sum = void>
struct arborescence_info { bool is_feasible; Sum total; };
template<typename Sum = void>
struct minimum_arborescence_result {
    bool is_feasible; Sum total; std::vector<vertex_id> parent_edge;
};
```

The `Sum = void` specializations omit `total`, keeping the other members in this
order. As with [Kruskal](minimum-spanning-forests.md), accumulation is opt-in:
`minimum_arborescence(n, edges, root)` returns edge IDs only;
`minimum_arborescence<std::int64_t>(n, edges, root)` also returns the total.
The accumulator starts at `Sum{}` and adds `static_cast<Sum>(weight)` for each
chosen edge, in increasing target-vertex order. A non-void `Sum` must be
default-initializable, movable, and support this conversion and addition.

`is_feasible` is false exactly when some vertex is unreachable from `root` in
the input. On failure, `parent_edge` is empty and an opted-in total is `Sum{}`.
On success, `parent_edge.size() == n`, and `parent_edge[v]` is the input ID of
the edge entering `v`, with **`none` at the root**. A singleton succeeds with
one `none` entry and zero total. The explicit flag follows Kruskal's small info
aggregate/caller-output convention while distinguishing failure from a valid
zero-weight tree.

## API

| signature | result / meaning |
|---|---|
| `minimum_arborescence<Sum = void>(vertex_id n, R const& edges, vertex_id root)` | `minimum_arborescence_result<Sum>`, owning incoming IDs |
| `minimum_arborescence<Sum = void>(vertex_id n, R const& edges, vertex_id root, Out& out)` | `arborescence_info<Sum>`, clears/refills `out`, retains capacity |

```cpp
template<typename Sum = void, typename R>
    requires detail::arborescence_input<R, Sum>
[[nodiscard]] constexpr minimum_arborescence_result<Sum>
minimum_arborescence(vertex_id n, R const& edges, vertex_id root);

template<typename Sum = void, typename R, typename Out = std::vector<vertex_id>>
    requires std::same_as<Out, std::vector<vertex_id>>
          && detail::arborescence_input<R, Sum>
constexpr arborescence_info<Sum>
minimum_arborescence(vertex_id n, R const& edges, vertex_id root, Out& out);
```

`R` is a `weighted_edge_list`: a const forward range supporting `source`,
`target`, and `weight`, including `graph_traits` adaptations. Weights are
standard arithmetic types, integral (including unsigned and `bool`) or floating
point, ordered by `<`. IDs are zero-based positions in the caller's const-range
iteration order, including ignored edges. The algorithm materializes the range
once; it never repeatedly advances a forward iterator to recover an ID.

Caller output must not alias the input. Each call allocates internal scratch;
there is no caller-supplied heap or workspace. If allocation, conversion or
accumulation throws, output contents are unspecified until the next successful
call. The vector remains reusable; no capacity is deliberately discarded.
All algorithm overloads support constant evaluation.

## Complexity

For `n` vertices and `m` input edges, O(n + m log(n + 1)) amortized time and O(n+m)
auxiliary memory, including heap buffers and the contraction forest. All walks,
heap operations and expansion are iterative. Linear preprocessing retains one
minimum edge per ordered endpoint pair; this bounds heap sizes by n squared even
with arbitrarily many parallel edges and preserves the log n bound. Tied copies
may be discarded arbitrarily. Input IDs remain the original IDs.

## Preconditions

Asserted under `ATL_ASSERT`:

- `0 < n < 2^31`, `root < n`, and `m < 2^31`.
- Every endpoint lies in `[0,n)`, including ignored edges.
- Every floating weight is finite, including ignored edges.
- Integer reduced-cost and lazy-tag additions/subtractions are representable;
  floating reduced costs and tags remain finite.

Reduced costs use signed 64-bit keys for integers narrower than 64 bits,
the original type for signed 64-bit weights, and `atl::int128` for unsigned
64-bit weights. Floating weights use the next wider floating type where one
exists: `double` keys for `float`, and `long double` keys for `double` where
`long double` has more digits (not on MSVC, where both have 53). On platforms without native 128-bit integers,
that last case uses the portable implementation. Every intermediate reduced
key, negation and lazy-tag composition must fit that key type. Overflow remains
the caller's responsibility when assertions are disabled. Opted-in total
conversions and sums must be meaningful and representable; they are not checked
for arbitrary accumulator types. Widen the input weight type when necessary.
With integer weights the result is always a minimum arborescence. With
floating weights it is exact only while every reduced cost and composed lazy
shift is exactly representable in the key type. Otherwise the contraction
compares rounded reduced costs, and it can select a tree that is strictly
heavier than the optimum, not only report a total that differs in its last
bits: two candidate entering costs that differ mathematically can round to the
same key. The O(nm) Chu-Liu/Edmonds method has the same property. Widening the
keys makes this rarer (both known `float` reproducers are exact with `double`
keys) but does not remove it for `double` inputs with large magnitude
differences. Scale to integers when the minimum must be exact.

## Measured performance

[`benchmarks/graph/minimum_arborescence.cpp`](../benchmarks/graph/minimum_arborescence.cpp)
compares the library's pairing heap from `meldable_heap_forest` (constant-time
lazy shifts and melds, logarithmic amortized pops) with a rank-leftist heap,
and with O(nm) Chu-Liu/Edmonds at oracle scale. Every total and arborescence is
validated before timing.

Intel Xeon Platinum 8168 (4 dedicated vCPU), x86-64 Linux, GCC 15.2.0,
RelWithDebInfo, assertions off, 2027-01-01. Plain flags are
`-O2 -g -DNDEBUG -std=c++23`; native adds `-march=native`. Minimum of the
per-run means from 3 runs of 25 samples; peak heap during the call.

| shape | library (pairing heap), ms plain / native | by leftist heap, ms plain / native | peak MB, library / leftist |
|---|---:|---:|---:|
| random sparse n=100000 m=1000000 | 164 / 189 | 275 / 299 | 58 / 66 |
| complete random n=3000 m=8997000 | 897 / 886 | 2570 / 2469 | 468 / 540 |
| nested cycles n=100000 m=1000000 | 54.4 / 56.3 | 112 / 114 | 58 / 66 |
| shared cycles n=100000 m=1000000 | 59.3 / 66.9 | 86.9 / 89.3 | 58 / 66 |
| all equal n=100000 m=1000000 | 153 / 156 | 255 / 261 | 58 / 66 |
| heavy star cheap back n=100000 m=1000000 | 55.0 / 58.1 | 79.0 / 78.7 | 58 / 66 |
| negative weights n=100000 m=1000000 | 152 / 169 | 258 / 282 | 58 / 66 |

| oracle-scale shape | library | by leftist heap | by chu liu edmonds |
|---|---:|---:|---:|
| random sparse oracle n=80 | 0.022 | 0.035 | 0.063 |
| complete random oracle n=60 | 0.078 | 0.139 | 0.117 |
| nested cycles oracle n=80 | 0.012 | 0.018 | 0.121 |
| shared cycles oracle n=80 | 0.015 | 0.021 | 0.146 |
| all equal oracle n=80 | 0.017 | 0.028 | 0.005 |
| heavy star cheap back oracle n=80 | 0.013 | 0.020 | 0.149 |
| negative weights oracle n=80 | 0.019 | 0.032 | 0.041 |

The pairing heap is 1.3-2.9x faster than the leftist heap on every shape and
uses about 12% less memory, so it is the default. The adversarial shapes
(nested and shared cycles, cheap back edges) run faster than random sparse
inputs of the same size. Chu-Liu/Edmonds is 1.5-11.5x slower at oracle scale except on
all-equal weights, where its first pass already finds an arborescence.
The experimental rank-leftist heap has logarithmic worst-case meld/pop bounds.

The benchmark covers random sparse digraphs with a guaranteed root path
(n=100000, m=1000000), a complete random digraph (n=3000, m=8997000), deeply nested
cycles, overlapping input cycles, equal weights, heavy root stars with cheap
back edges, and negative weights. Each contender is checked for equal total,
correct incoming heads, absence of cycles and reachability before timing.
`atl_bench::measure` records peak live heap allocation, including results.
Chu-Liu/Edmonds rows are cut at n<=160 and m<=4096 to keep the quadratic oracle
small; every shape also has a small row running all contenders. This bounds
edge-round visits by 655360; it does not assert a machine-independent runtime.
Full row runtimes and sizes should be tuned on the dedicated server.

For a local sanity run, use `ATL_ARBORESCENCE_TINY=1` and Catch2's
`--benchmark-samples 1 --benchmark-resamples 1 --benchmark-warmup-time 0`.
This reduces sparse shapes to n=64, m=512 and the complete shape to n=40.
These are correctness/smoke measurements, not evidence for selecting a heap.
The hidden `[pr]` profile runs only the library on the same large workloads.

## Pitfalls

- The root's entry is `none`, never an input edge ID; check it before indexing.
- Self-loops and edges entering the root cannot help and are ignored.
- Equal-weight choices are unspecified. Compare feasibility, total and tree
  validity across implementations, not tied edge IDs.
- A vertex having an incoming edge does not imply feasibility: an unreachable
  cycle may have an incoming edge at every vertex. Check `is_feasible`.
- Negative weights are valid, but shifted keys may need more range than the
  original weights. Both reduced-cost overflow and total overflow are the
  caller's responsibility.
- This computes one fixed-root spanning arborescence. Disconnected forest and
  best-root modes are not part of this API.

## How it works

Chu-Liu/Edmonds chooses the cheapest incoming edge for each non-root vertex.
If these choices form a cycle, contract it and subtract each selected incoming
cost from the other edges entering its vertex. Solving the contracted instance
then determines which cycle edge to replace. A contracted set without an
external entering edge certifies infeasibility.

The library uses Tarjan's heap-based organization: follow selected incoming
edges, discard edges internal to the current union-find component, shift its
remaining heap by the selected reduced cost, and meld the heaps when a cycle
closes. Union by size and path compression identify current super-vertices;
an immutable contraction forest records their children and chosen edges.
Crucially, each child's heap retains its own reduced-cost offset when melded,
including nested cycles, following the correction to the contraction method.

Expansion assigns contiguous DFS intervals to original vertices, then scans
contraction children from the outside inward. The incoming edge's original
target identifies exactly one child whose cycle edge must be replaced. Each
child is visited once; neither nested cycles nor a long contraction chain
causes recursive or quadratic expansion.

The experimental header
`<atl/experimental/graph/minimum_arborescence_variants.hpp>` contains
`atl::experimental::minimum_arborescence_by_chu_liu_edmonds`, an independent O(nm+n) repeated-scan
oracle with iterative history expansion (O(nm+n) worst-case history storage),
and `atl::experimental::minimum_arborescence_by_leftist_heap`, the same Tarjan/expansion engine
with a rank-leftist heap. Both accept the same n/edges/root arguments and
optional `Sum`, and return the same owning result. They are benchmark
contenders, not installed public API.

References:

- Y. J. Chu and T. H. Liu, “On the shortest arborescence of a directed graph,”
  *Scientia Sinica* 14, 1396–1400 (1965).
- J. Edmonds, “Optimum branchings,” *Journal of Research of the National Bureau
  of Standards*, 71B, 233–240 (1967).
- R. E. Tarjan, “Finding optimum branchings,” *Networks* 7, 25–35 (1977).
- P. M. Camerini, L. Fratta and F. Maffioli, “A note on finding optimum
  branchings,” *Networks* 9, 309–312 (1979).
- H. N. Gabow, Z. Galil, T. Spencer and R. E. Tarjan, “Efficient algorithms for
  finding minimum spanning trees in undirected and directed graphs,”
  *Combinatorica* 6, 109–122 (1986).
