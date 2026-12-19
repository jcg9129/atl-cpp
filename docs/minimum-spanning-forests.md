# Minimum spanning forests

Choose edges of an optimal undirected forest from an explicit list, a dense
pairwise cost function, or a component-cut oracle. Disconnected graphs include
isolated vertices in the component count. `std::greater<>` requests a maximum
spanning forest. The input is never reordered, and no adjacency graph is built.

```cpp
#include <atl/graph/kruskal.hpp>
#include <atl/graph/dense_prim.hpp>
#include <atl/graph/boruvka.hpp>
#include <atl/graph/kruskal_reconstruction_forest.hpp>
```

\include minimum-spanning-forests/quick.cpp

Expected stdout:

\include minimum-spanning-forests/quick.out

## Results and accumulation

All names are in `atl::graph`; `vertex_id` and `none` come from the
[graph vocabulary](graph.md). Results are plain aggregates:

```cpp
template<typename Sum = void>
struct forest_info { vertex_id components; Sum total; };
template<typename Sum = void>
struct kruskal_result {
    vertex_id components; Sum total; std::vector<vertex_id> edge_ids;
};
template<typename Sum = void>
struct dense_prim_result {
    vertex_id components; Sum total; std::vector<vertex_id> parent;
};
struct selected_edge { vertex_id from, to, id = none; };
template<typename Sum = void>
struct boruvka_result {
    vertex_id components; Sum total; std::vector<selected_edge> edges;
};
template<typename W>
struct cut_edge { arc<W> e; vertex_id id = none; };
```

Each `Sum = void` specialization omits `total`, keeping the other fields in
this order. Totals are opt-in: `kruskal(n, edges)` returns IDs only;
`kruskal<std::int64_t>(n, edges)` also sums weights. An accumulator starts at
`Sum{}` and adds `static_cast<Sum>(w)` for each accepted edge, in acceptance
order. Every intermediate conversion and sum must be meaningful and representable.
Signed 64-bit totals suffice for all signed 32-bit weights in this vertex domain.
Floating totals may round differently between algorithms and tied forests.

Caller-output overloads clear and refill the vector while retaining its
capacity. They return `forest_info<Sum>` and allocate internal scratch on each
call; there are no workspace objects. Output must not alias the input. If a
callback, comparison, conversion or allocation throws, output contents are
unspecified until the next successful call.

## Explicit edge lists: Kruskal

```cpp
template<typename Sum = void, typename R, typename Compare = std::less<>>
    requires detail::forest_input<R, Sum, Compare>
constexpr kruskal_result<Sum>
kruskal(vertex_id n, R const &edges, Compare comp = {});

template<typename Sum = void, typename R, typename Compare = std::less<>,
         typename Out = std::vector<vertex_id>>
    requires std::same_as<Out, std::vector<vertex_id>>
          && detail::forest_input<R, Sum, Compare>
constexpr forest_info<Sum>
kruskal(vertex_id n, R const &edges, Out &out, Compare comp = {});
```

`R` is a `weighted_edge_list`: a const forward range whose elements support
`source`, `target` and `weight`, including `graph_traits` adaptations. Weights
are copyable and `Compare const&` strictly weakly orders them. A non-void sum
must be default-initializable, movable, and support the conversion and addition
above. These requirements also apply to the other algorithms.

IDs are zero-based positions in the caller's **const-range iteration order**.
The returned vector follows Kruskal acceptance order: by weight under `comp`,
then by increasing ID among equivalent weights. Self-loops are ignored;
parallel edges remain distinct. There are exactly `n - components` accepted IDs.
No adjacency-graph overload assigns artificial IDs to duplicated directions.

Random-access input sorts a 32-bit ID permutation when the edge count is
representable by its iterator offsets. Other input materializes endpoint/weight
records once with a checked count and then sorts IDs, without advancing
from the beginning to recover an edge. The sort is chosen from the weight type:
integral weights of at most 64 bits (not `bool`) with exactly `std::less<>` or
`std::greater<>`, and at least 256 edges, use stable byte radix passes (one per
varying byte; signed keys flip the sign bit). Everything else, including
extended integers such as `__int128`, floating point, enums, custom weights and
other comparators, uses comparison sorting. Both produce the same order: by
weight, ties by increasing ID. An initial monotonicity check skips radix passes for ordered or reverse-ordered
keys. A histogram pass identifies constant digits before allocating scratch.
A single active digit scatters regenerated input IDs directly into the permutation,
without a second ID array. When multiple digits are needed, large inputs scatter the first active digit
while generating the remaining nonconstant byte planes by original ID. Radix inputs
below 524288 edges move separate contiguous key and ID arrays in lockstep, so
each pass reads keys sequentially. Sized counts are validated before narrowing,
and materialized
sized ranges reserve their exact record count. Unsized random-access ranges
whose difference type cannot represent `none` use the materialization path.
Short lists use comparison sorting to avoid radix setup. Other weight or
comparator types use comparison sorting with the same ID tie rule. A custom
comparator equivalent to `std::less<>` therefore gives identical IDs.

For callbacks, pass a lambda or function object rather than a function name or
pointer, so the compiler can inline the user code inside the algorithm. For
example, use `[](vertex_id a, vertex_id b) { return cost(a, b); }` with
`dense_prim`. The same advice applies to Boruvka oracles and custom sorters;
standard range sorting algorithms are already function objects.

### Caller-supplied sorting

Pass a standard range sorting algorithm directly to replace the built-in sort:

```cpp
auto forest = atl::graph::kruskal<std::int64_t>(n, edges, std::ranges::sort);
auto stable = atl::graph::kruskal<std::int64_t>(n, edges, std::ranges::stable_sort);
std::vector<atl::graph::vertex_id> out;
auto info = atl::graph::kruskal<std::int64_t>(n, edges, out, std::ranges::stable_sort);
auto hierarchy = atl::graph::kruskal_reconstruction_forest(n, edges, std::ranges::stable_sort);
```

```cpp
template<typename Sum = void, typename R, typename Sorter>
    requires detail::forest_sorter_input<R, Sum, Sorter>
constexpr kruskal_result<Sum>
kruskal(vertex_id n, R const &edges, Sorter &&sorter);

template<typename Sum = void, typename R, typename Sorter>
    requires detail::forest_sorter_input<R, Sum, Sorter>
constexpr forest_info<Sum>
kruskal(vertex_id n, R const &edges, std::vector<vertex_id> &out,
        Sorter &&sorter);
```

These overloads require weights ordered by `std::ranges::less`, including its
`std::totally_ordered` requirement. The internal `detail::kruskal_sorter<Sorter, R>`
concept tests lvalue invocation with `std::span<vertex_id>`, `std::ranges::less`,
and the actual weight projection types for in-place and materialized input.
`detail::forest_sorter_input` combines that with the ordinary input and sum
requirements. The sorter need not be copyable or movable; its return value is ignored.

After the usual count checks, debug endpoint validation, and any forward-range
materialization, atl builds the identity permutation `0..m-1` and calls exactly once:

```cpp
std::invoke(sorter, std::span<vertex_id>(ids), std::ranges::less{}, weight_of);
```

The span is passed as a prvalue and `weight_of` as an lvalue. `weight_of(id)`
returns either `W const&` or `W`; which one is unspecified, so sorters should
accept both (the standard range algorithms do). Random-access input is
projected in place: scalar weights (including bit-fields) are returned by
value, other weights by reference when the record is an lvalue. The sorter is
invoked as an lvalue. The span and projection are valid only during the call.
Empty input and `n <= 1` skip the sorter; singleton forward input does not
materialize records and still validates endpoints in debug builds.

Overload resolution tells a sorter from a comparator by trying both call
shapes, so pass sorters and comparators with fixed parameter lists (as the
standard algorithms and ordinary lambdas have). A fully variadic generic lambda
such as `[](auto&&... args) { ... }` can make that probe instantiate its body
and fail to compile; wrap it in a lambda with explicit parameters. Pointer
weights are not supported by the sorter overloads, because a range algorithm
called with two pointers also looks like a comparator.

The sorter must leave IDs as a permutation sorted non-decreasingly by weight
under `std::ranges::less`. Kruskal accepts edges in exactly the order left by
the sorter. Ties follow that order: `std::ranges::stable_sort` gives exactly
the built-in IDs, totals, components, and reconstruction merges because IDs
start increasing. `std::ranges::sort` leaves tie order unspecified while still
producing a minimum forest. Debug `atl_assert` checks validate bounds,
uniqueness, and adjacent `!(weight_of(ids[i+1]) < weight_of(ids[i]))` before
the scan; disabled assertions add no release work.

This can reduce peak memory relative to the built-in radix, use a parallel
sort adapter, or copy a previously computed order into the span. For example:

```cpp
auto parallel_adapter = [](auto ids, auto comp, auto proj) {
    std::sort(ids.begin(), ids.end(), [&](auto a, auto b) {
        return std::invoke(comp, std::invoke(proj, a), std::invoke(proj, b));
    });
};
```

A wrapper that sorts with `std::ranges::greater{}` violates the non-decreasing
weight precondition. Use the comparator overload, such as
`kruskal(n, edges, std::greater<>{})`, to request a maximum forest.

The library takes O(m+n+m alpha(n)) time plus the sorter's cost and O(m+n)
auxiliary memory plus sorter storage. Temporary debug validation storage is
released before DSU construction. The comparator caller-output overload above
requires `Out` to be exactly `std::vector<vertex_id>`; derived vectors do not
satisfy that constraint.

## Dense costs: array Prim

```cpp
template<typename Sum = void, typename F, typename Compare = std::less<>>
    requires detail::dense_forest_cost<F, Sum, Compare>
constexpr dense_prim_result<Sum>
dense_prim(vertex_id n, F &&cost, Compare comp = {});

template<typename Sum = void, typename F, typename Compare = std::less<>>
    requires detail::dense_forest_cost<F, Sum, Compare>
constexpr forest_info<Sum>
dense_prim(vertex_id n, F &&cost,
           std::vector<vertex_id> &parent, Compare comp = {});
```

`cost(i,j)` returns `W` for a complete graph or `std::optional<W>` with an
empty optional for an absent edge. Calls always have `i < j`; every unordered
pair is called at most once. Costs need no infinity value or arithmetic when
no total is requested. Weight payloads must be unqualified copyable types other
than `std::in_place_t` and `std::nullopt_t`, so internal optional and vector
storage is valid. A plain weight always denotes a present edge, even if it
provides a conversion to an empty optional. The implementation uses arrays and linear scans.

`parent[v] == none` marks a root; each tree is rooted at its smallest vertex.
Every other entry identifies the selected edge `{parent[v],v}`. Equivalent
costs are broken by lexicographically increasing normalized endpoint pairs,
both when relaxing a key and when choosing the next edge. The parent array
has vertex order; accumulation follows Prim acceptance order.

## Implicit graphs: Boruvka

```cpp
template<typename W, typename Sum = void, typename Oracle,
         typename Compare = std::less<>>
    requires detail::forest_types<W, Sum, Compare>
          && detail::forest_oracle<Oracle, W, Compare>
constexpr boruvka_result<Sum>
boruvka(vertex_id n, Oracle &&oracle, Compare comp = {});

template<typename W, typename Sum = void, typename Oracle,
         typename Compare = std::less<>>
    requires detail::forest_types<W, Sum, Compare>
          && detail::forest_oracle<Oracle, W, Compare>
constexpr forest_info<Sum>
boruvka(vertex_id n, Oracle &&oracle,
        std::vector<selected_edge> &out, Compare comp = {});
```

The weight type is explicit, for example `boruvka<unsigned, std::uint64_t>`.
The oracle must return `void` from this single batched call per phase:

```cpp
oracle(std::span<vertex_id const> component,
       std::span<std::optional<cut_edge<W>>> best,
       Compare const &comp);
```

`component[v]` gives a frozen component ID. IDs are dense in `[0,best.size())`,
in order of smallest member vertex, and may change between phases. `best`
starts entirely empty. Spans are valid only during the call.

For each component, supply any cheapest outgoing edge under `comp`, or leave
its slot empty if none exists. Exactly one endpoint must belong to that
frozen component; either orientation is valid. IDs are optional, defaulting
to `none`; supply them when parallel implicit edges must be distinguished.
The caller is responsible for optimality and a consistent undirected graph.

Proposals are processed in increasing component ID. A DSU rejects cycles,
including equal-weight A-to-B, B-to-C, C-to-A proposals. Returned endpoints
are normalized to `from < to`, and optional IDs are retained. A deterministic
oracle gives deterministic output. Processing stops at one component or a
phase with no union; disconnected graphs can have a final unsuccessful phase.

This reference oracle illustrates the complete graph with XOR edge weights:

\include minimum-spanning-forests/xor.cpp

Expected stdout:

\include minimum-spanning-forests/xor.out

For an efficient XOR oracle, group vertices by frozen component, build a
binary trie of all vertex values with multiplicities and a recoverable vertex
ID at each occupied leaf, then for each component:

1. Remove all its vertices from the trie.
2. Query a minimum-XOR partner for each removed vertex among the remaining entries.
3. Keep the best crossing pair, or leave the slot empty if the trie is empty.
4. Restore all removed vertices.

The oracle can retain its grouping and trie buffers across phases. Removing
the whole component, rather than only the query vertex, enforces the cut.
Duplicate values require counts and an endpoint ID that is still present.
For a maximum forest the query must honor `comp`, choosing maximum XOR instead.

## Reconstruction forest and bottleneck queries

```cpp
template<typename W>
struct kruskal_merge { vertex_id left, right, id; W weight; };
template<typename W>
struct kruskal_reconstruction_result {
    std::vector<kruskal_merge<W>> merges;
    std::vector<vertex_id> roots;
};
template<typename R, typename Compare = std::less<>>
    requires detail::forest_input<R, void, Compare>
constexpr kruskal_reconstruction_result<detail::list_weight_t<R>>
kruskal_reconstruction_forest(vertex_id n, R const &edges, Compare comp = {});


template<typename R, typename Sorter>
    requires detail::forest_sorter_input<R, void, Sorter>
constexpr kruskal_reconstruction_result<detail::list_weight_t<R>>
kruskal_reconstruction_forest(vertex_id n, R const &edges,
                              Sorter &&sorter);
```

Only an owning overload is provided. Original vertices are leaves `[0,n)`;
merge `i` creates node `n+i`. Its children are existing reconstruction roots,
ordered by node ID. Its ID and weight identify the same acceptance event as
ordinary Kruskal. Final roots are sorted by node ID. With built-in sorting or a stable sorter, equal weights form a
deterministic binary refinement of the connectivity hierarchy.

After sorting, reconstruction gathers source/target pairs into a compact array
and scans them sequentially for DSU merges. Library sorting scratch is released before
this gather and DSU allocation; only accepted edges require another weight read
from the input. This also applies to caller-supplied sorters.

For distinct connected vertices under the default comparator, their LCA's
merge weight equals the least possible maximum edge weight along a path.
An equal-endpoint query has a leaf LCA with no merge weight; disconnected
vertices have no common root. The hierarchy can have linear height, so use
iterative traversal or a suitable [LCA index](lca.md). That index has its own
size preconditions, independent of the reconstruction API.

\include minimum-spanning-forests/bottleneck.cpp

Expected stdout:

\include minimum-spanning-forests/bottleneck.out

## Complexity and preconditions

| Operation | Time | Auxiliary memory |
|---|---|---|
| Kruskal / reconstruction, comparison sort | O(m log(m+1) + n + m alpha(n)) | O(m+n) |
| Kruskal / reconstruction, integral radix | O(sizeof(W) m + n + m alpha(n)) | O(m+n) |
| Dense Prim | O(n^2) plus cost calls | O(n) |
| Boruvka | O(log(n+1)) phases; O(n alpha(n)) library work per phase | O(n), excluding oracle storage |

Kruskal stops its sorted scan after `n-1` unions. Debug endpoint validation
still covers every record, including self-loops and records past that stop.
Assertions add no release work when `ATL_ASSERT` is disabled. Empty edge lists avoid DSU construction. Empty and singleton forests skip
sorting after endpoint validation. Sorting scratch is released before the DSU
is constructed. The DSU uses signed 32-bit sizes when the vertex count fits,
and 32-bit parents with byte ranks over the full vertex domain. Reconstruction
emits its roots in linear time, skips root search when connected, and reserves
`min(m,n-1)` merge records and the exact root count. Dense Prim
combines relaxation and next-edge selection in one scan per step; trivially
copyable non-bool arithmetic weights use compact key storage.

Vertices are `[0,n)`, with `n <= none`. Explicit edge count must satisfy
`m <= none`, so no edge ID equals the sentinel. Every explicit endpoint is
asserted in range. Oracle endpoints and crossing of their **frozen** cut are
also asserted. Reconstruction requires `2*n-components <= none`, checked in
a wider integer type before assigning internal IDs. Accumulator overflow and
ordering laws are documented preconditions, without runtime overflow checks.

For `n==0`, results have zero components, no edges/parents/merges/roots, and
`Sum{}` as the total if requested; no cost or oracle is called. For `n==1`, there is one
component, no chosen edges, and dense parent `none`. Empty edge lists yield
isolated vertices, including any vertices beyond all observed endpoints.
Any forest with no accepted edges retains total `Sum{}`, which is zero for
ordinary arithmetic accumulators. Negative weights are supported. Floating weights must obey a strict weak
order: exclude NaNs for ordinary comparisons. Infinities may be actual edge
weights if ordering and any requested accumulation remain meaningful. Avoid
epsilon comparators whose equivalence is nontransitive.

## Measured performance

`benchmarks/graph/minimum_spanning_forest.cpp` compares whole algorithms with
fresh working storage on each call. Every row reports peak live allocations
through the common benchmark memory census. Input generation, file loading,
external native graph construction, and one total-weight verification per
contender happen outside timing. The memory column covers allocations made by
the algorithm, excluding prepared input/native graphs; it is not process RSS.
Returned results and total extraction are included. The hand-written Kruskal,
array Prim, and XOR references return totals; atl also constructs its required
edge-ID, parent, or selected-edge output. Assertions are disabled.

Explicit-list inputs store `std::int64_t` weights, including the bounded-weight
distributions. Rows compare `kruskal<std::int64_t>` with a hand-written ACL-style
Kruskal that copies records, sorts by weight, and uses an int DSU with path
compression and union by size. Optional external rows use Boost Graph
`kruskal_minimum_spanning_tree` and `prim_minimum_spanning_tree`, LEMON `kruskal`,
and OR-Tools `BuildKruskalMinimumSpanningTree` and
`BuildPrimMinimumSpanningTree`. LEMON 1.3.1 has no native Prim API. External
Prim adapters join disconnected components through a virtual root, discarding
its edges from the total. Signed keys preserve the original weight order;
full-range signed inputs use exact wide totals to avoid accumulator overflow.

Inputs cover random sparse lists with large and small weights, a dense-ish
list, a square grid, a shuffled chain, sorted and reverse-sorted weights,
full-range int64 weights, and mostly isolated vertices. Real rows load
`USA-road-t.NY.gr` and SNAP `web-NotreDame.txt` through `ATL_BENCH_DATA`. Road
arcs are treated as undirected edges, retaining reverse and parallel records;
SNAP edges receive deterministic random weights.
Files must be unpacked; missing files skip only their own test cases.
The expensive sorted/reverse and isolated-heavy external comparisons are
opt-in with `[.large]`; the default run keeps the other workloads.

Dense Prim uses complete graphs with cheap computed costs, compared with a
hand-written array Prim. The smaller complete graph also compares external
Prim on a materialized graph and LEMON Kruskal. The larger graph keeps only
array implementations to bound materialization memory. Boruvka compares a
binary-trie cut oracle on random 30-bit XOR costs with a hand-written
sort/divide-and-conquer trie XOR-MST. Oracle construction and all phase work are
timed. A plain sparse-list cut oracle is also compared with library Kruskal.
Reconstruction compares the library forest with sorting, an int DSU, and a
parent-array reconstruction tree. Their output representations differ, so
memory comparisons include that difference.

Intel Xeon Platinum 8280 (4 vCPU), x86-64 Linux, GCC 15.2.0, RelWithDebInfo,
assertions off, 2026-12-19. Flags: `-O2 -g -DNDEBUG -std=c++23` (plain).
Minimum of the per-run means; 3 runs of 5 samples per row. Peak MB is the
algorithm's peak live allocation (prepared input and native graphs excluded).

| Kruskal input, ms / peak MB | library | by ACL-style Kruskal | Boost Kruskal | Boost Prim | LEMON | OR-Tools Kruskal | OR-Tools Prim |
|---|---:|---:|---:|---:|---:|---:|---:|
| random n=100000 m=4n w<100 | 11.6 / 2.000 | 19.2 / 6.800 | 277 / 20.474 | 109 / 4.798 | 35.1 / 12.633 | 40.4 / 3.200 | 100 / 5.544 |
| random n=100000 m=4n w<1000000000 | 18.6 / 6.400 | 32.5 / 6.800 | 454 / 20.474 | 108 / 4.798 | 49.1 / 12.633 | 60.4 / 3.200 | 109 / 5.544 |
| random n=1000000 m=4n w<100 | 224 / 20.000 | 267 / 68.004 | 5348 / 167.003 | 2067 / 44.833 | 874 / 101.167 | 923 / 32.000 | 2789 / 45.999 |
| random n=1000000 m=4n w<1000000000 | 348 / 44.000 | 412 / 68.000 | 11941 / 167.003 | 2113 / 44.833 | 1525 / 101.171 | 1587 / 32.000 | 3014 / 45.999 |
| dense-ish n=20000 m=2000000 | 78.3 / 22.000 | 171 / 32.080 | 4047 / 75.818 | 169 / 1.038 | 368 / 50.582 | 356 / 8.320 | 394 / 1.345 |
| full-range int64 n=100000 m=400000 | 28.0 / 9.600 | 32.9 / 6.800 | 446 / 20.474 | 107 / 4.798 | 49.6 / 12.633 | 61.0 / 3.200 | 108 / 5.544 |
| grid 1000x1000 | 168 / 21.978 | 214 / 35.968 | 4661 / 104.084 | 829 / 44.833 | 683 / 50.581 | 693 / 23.992 | 487 / 45.999 |
| shuffled chain n=1000000 | 75.5 / 11.000 | 98.3 / 20.000 | 1956 / 78.915 | 271 / 44.833 | 288 / 27.194 | 303 / 20.000 | 219 / 45.999 |
| USA-road-t.NY | 35.6 / 7.338 | 51.5 / 12.799 | 900 / 48.270 | 162 / 14.817 | 91.4 / 25.258 | 105 / 7.165 | 74.2 / 21.055 |
| SNAP web-NotreDame random weights | 106 / 16.469 | 135 / 25.257 | 2844 / 80.709 | 299 / 16.796 | 325 / 50.519 | 352 / 11.200 | 217 / 21.562 |

| Other rows, ms / peak MB | library | hand-written reference |
|---|---:|---:|
| complete computed n=2000 | 14.1 / 0.026 | 15.9 / 0.018 (array Prim) |
| complete computed n=5000 | 127 / 0.065 | 129 / 0.045 (array Prim) |
| reconstruction n=1000000 m=4000000 | 376 / 80.001 | 575 / 88.004 (sort DSU parent array) |
| XOR complete n=200000 | 1089 / 67.535 | 340 / 27.795 (divide-and-conquer trie) |
| plain list oracle n=100000 m=400000 | 39.2 / 6.359 | 18.6 / 6.400 (library Kruskal) |

The `std::ranges::sort` sorter overload on random n=1000000 m=4n w<1000000000: 1024 / 20.000.

Kruskal and the reconstruction forest are the fastest contenders on every row.
OR-Tools Kruskal keeps lower peak memory on the large random, full-range, road
and SNAP rows while taking two to four times as long; the sorter overload is the
low-memory option. Boost Prim on the dense-ish row works on a prebuilt adjacency
graph whose storage is excluded. The XOR row is bounded by the generic cut
oracle: the dedicated divide-and-conquer algorithm exploits the bit structure of
XOR costs. The plain list oracle row shows why explicit lists belong to `kruskal`.
