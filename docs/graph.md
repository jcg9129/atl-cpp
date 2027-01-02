# `atl::graph`

Dense vertex ids, named edge fields and constrained algorithms let the same graph
code consume adjacency containers, compressed sparse rows or generated neighbors.
Use traversal views for BFS and DFS, including full traversals, early exit
and range composition. DFS also offers event visitors and subtree folds. This page covers vocabulary, representations,
traversal and the common partition result; algorithm guides are linked below.

```cpp
#include <atl/types/vertex.hpp>
#include <atl/graph/concepts.hpp>
#include <atl/graph/csr.hpp>
#include <atl/graph/traversal.hpp>
#include <atl/graph/partition.hpp>
```

\include graph/quick.cpp

## Vocabulary and API

`vertex_id` is `atl::uint32`. Vertices are `[0, vertex_count(g))`; `none` is
`2^32 - 1`, reserved for no vertex, no edge or unreached. The vertex count may
be at most `none`, so `none` never names a vertex. The lightweight
`<atl/types/vertex.hpp>` provides these names and `vertex_range<R>` for graph
and dynamic-forest data structures without including the graph algorithms.
`vertex_range` checks convertibility, including proxy ranges; values still
must fit the receiving operation's domain.

| Canonical element | Fields | Use |
|---|---|---|
| `edge<Weight = void>` | `to`, `weight` (omitted for `void`) | adjacency |
| `arc<Weight = void>` | `from`, `to`, optional `weight` | edge list |
| `flow_arc<Capacity, Cost = void>` | `from`, `to`, `capacity`, optional `cost` | capacity vocabulary |
| `bounded_flow_arc<Capacity, Cost = void>` | `from`, `to`, `lower`, `capacity`, optional `cost` | bounded-capacity vocabulary |

For each `Edge`, `target(Edge const &e)` returns `vertex_id`: a non-character,
non-boolean integral value itself, `graph_traits<Edge>::target(e)`, or `e.to`,
in that priority order. `source(Edge const &e)` uses traits then `e.from`.
The `decltype(auto)` accessors `weight`, `capacity`, `lower` and `cost` use
traits then their matching named field and preserve references. Each is
available only when its expression is valid. `lower` has no fallback accessor
for an absent field. Cost and path weight are separate fields.

A `graph_traits<Edge>` specialization supplies static accessors for types
whose fields cannot follow these names. Do not specialize `graph_traits` for
plain integral vertex types recognized by `detail::vertex_integral` (non-character,
non-boolean integers). `target`, `source`, `weight` and `adjacency_edge` reject
those combinations. Character types may still be adapted with traits. Positional
pairs are not edges unless adapted explicitly. Boolean, character and floating endpoints are rejected by
the integral/member tiers; strong wrappers implicitly converting to `vertex_id`
are accepted as members. Traits explicitly control their own endpoint types.

`vertex_count(Graph const &g)` returns `std::size_t` and
`out_edges(Graph const &g, vertex_id u)` returns `decltype(auto)`.
Both prefer the member pair `g.vertex_count()` / `g.out_edges(u)`; otherwise a
const sized random-access range of edge ranges uses its size and the iterator's
indexed result, preserving its value category: reference, proxy or value.

| Concepts | Checked requirement |
|---|---|
| `adjacency_edge<Edge>`, `weighted_adjacency_edge<Edge>` | extractable target, optionally weight |
| `list_edge<Edge>`, `weighted_list_edge<Edge>` | extractable source and target, optionally weight |
| `adjacency_graph<Graph>`, `weighted_adjacency_graph<Graph>` | const shape access and input edge ranges with usable values and references, optionally weighted values and references |
| `edge_list<EdgeList>`, `weighted_edge_list<EdgeList>` | const forward range of usable list-edge values and references, optionally weighted values and references |
| `vertex_pair_range<R>` | sized forward range of two-element tuple-like values convertible to ids |
| `capacitated_edge<Edge>`, `bounded_capacitated_edge<Edge>`, `cost_capacitated_edge<Edge>` | list edge with capacity, optionally lower bound or cost |
| `capacitated_edge_list<EdgeList>`, `cost_capacitated_edge_list<EdgeList>` | edge list with capacity, optionally cost |
| `flow_value<Flow>`, `signed_flow_value<Flow>` | ordered additive value constructible from zero; signedness follows `numeric_limits`, and signed values support unary negation |

Type aliases `edge_weight_t<Edge>`, `edge_capacity_t<Edge>`, `edge_cost_t<Edge>`
strip cv/ref from accessor results. `out_edges_t<Graph>` strips cv/ref from
the row type; `edge_t<Graph>` is its value type; `weight_t<Graph>` is the edge
weight type. `capacity_t<EdgeList>` and `cost_t<EdgeList>` are the edge-list
field types. These aliases require the corresponding accessor to exist.

### Complexity and preconditions

Accessors add O(1) work to the underlying member/trait operation. Integral
endpoints outside `[0, 2^32)` violate an asserted precondition, including
integral trait results; strong-wrapper conversions must preserve the id.
`out_edges(g, u)` requires `u < vertex_count(g)`. Every actual adjacency target
is below the vertex count. Adjacency order must be deterministic across calls,
and returned references must remain valid while an algorithm scans the graph.
These graph laws are documented preconditions; concepts cannot inspect values.

## Representations

| Representation | Concept and contract |
|---|---|
| `vector<vector<int>>` | unweighted `adjacency_graph`, without wrapping |
| `vector<vector<edge<W>>>` | `weighted_adjacency_graph` |
| `csr<Edge>` | contiguous rows built by stable counting sort |
| `implicit_graph<Neighbors>` | rows generated by a const-callable neighbor function |
| `vector<arc<W>>` | const multipass `edge_list`; a consumer may count then fill |

`vector<string>` and `vector<vector<bool>>` are not adjacency graphs. A
vector of sets or lists can be an adjacency graph. Traversal's resumable scans
require const forward rows when returned by reference; by-value rows must be
const sized random-access ranges, default-initializable and assignable because
the scan owns them. This admits CSR spans and generated `static_vector`s while
avoiding iterators that would dangle when a frame moves.

DFS (`dfs_view`, `dfs_visit`, `dfs_fold`, SCC, biconnected components and
2-edge-connected components, including `bridges`) regenerates trivially copyable,
sized random-access generated rows on parent resumption, jumping directly to the
saved index. Other movable, non-borrowed generated rows are retained in a pool
until their vertices leave the current DFS path and are generated once per
discovered vertex; SCC's terminal-singleton scan may also generate a row once
before the search. For retained rows, with O(1 + row size) generation,
total row generation is O(n + m), or O(r + e) for a reached subgraph. Arbitrary
generator costs are additional. Stable row owners and index continuations keep
inline-storage rows valid through stack growth. Slot storage is proportional
to the greatest path depth seen by the pool times the row object size, plus
dynamic row storage on the current path. For vector rows the latter can be
O(m), beyond the engines' usual frame and marker storage. Views retain pooled
slot capacity across restarts. Slots grow in geometric blocks, taking
O(log depth) pool allocations on the first run and none on a warmed run. Row
contents may still allocate as part of generation. Finished row resources are released
immediately, including when switching source trees; trivial slot contents may
be overwritten on reuse. Stored rows and
borrowed views over stable storage keep their existing iterator/index scans.

A non-move-constructible generated row also uses the regeneration fallback: each
parent resumption generates its row again. With linear row construction this
can generate O(sum(degree(u)^2)) entries, including quadratic work on a star.
Resuming a paused view can also regenerate its active fallback row. Cloning a
DFS view regenerates every retained row on the current path rather than copying
it: copy traits can accept move-only storage, and copied elements may still
point into the original row. Moving a view transfers its row owners without
regenerating them.

### CSR API

For `csr<Edge>`, `value_type` is `Edge`. Storage requires an unqualified object
type satisfying `adjacency_edge`, other than `bool`.
Constructors additionally require a default-initializable movable stored
edge and a compatible conversion from the list element. Ordinary integral storage
without graph-traits accessor customizations uses the target alone. Compact integral
storage, such as `unsigned short`, must represent every target; this conversion is
checked in assert builds only and can truncate when assertions are disabled.
Ordinary aggregates with named fields use designated initialization of `.to` and
optional `.from`/`.weight`. Other class or union types use non-narrowing list initialization:
`Edge{vertex_id(to)}` or `Edge{vertex_id(to), weight}`, and the corresponding
list-edge forms with `vertex_id(from)`. Endpoints are prvalues; implicit construction
must produce self-contained endpoint storage. Borrowing representations require
an explicit projection with a suitable lifetime. The input weight is read once
per constructed stored edge (twice per undirected input arc) and used as a const
lvalue in both the constraint and construction.
Constructed targets and sources must round-trip through their accessors (checked
in assert builds only, including member and bit-field storage). Weight comparisons
are restricted to scalar types (arithmetic, enum or pointer) on both sides, when
equality is available. Assert builds snapshot the input scalar weight before
construction, so later accessor calls cannot change the expected value. Non-bool
integral comparisons use `std::cmp_equal`; other scalar comparisons use ordinary
C++ equality, which can round integers in mixed integer/floating comparisons.
Non-scalar weights are not compared, even if they declare equality. Equality is
not an admission requirement. Boolean CSR storage is excluded because
`std::vector<bool>` cannot back contiguous spans. Use an explicit
projection for a different field layout or an intentional narrowing conversion.

| Signature | Result / semantics | Complexity |
|---|---|---|
| `constexpr csr(std::size_t n, R const &arcs)` | directed graph from `edge_list R`; CTAD selects `vertex_id` or `edge<edge_weight_t<A>>` | O(n + m) time and storage |
| `constexpr csr(std::size_t n, R const &arcs, Proj proj)` | `edge_list R`; const-invocable projection converts each list element to `Edge` | O(n + m), plus projection costs |
| `static constexpr csr undirected(std::size_t n, R const &arcs)` | each element contributes forward and reverse adjacency | O(n + m) |
| `constexpr auto undirected_csr(std::size_t n, R const &arcs)` | deduced undirected build | O(n + m) |
| `static constexpr csr adopt(std::vector<uint32> offsets, std::vector<Edge> edges)` | owns the supplied arrays | O(1), O(n + m) with assertions |
| `constexpr std::size_t vertex_count() const noexcept` | number of rows | O(1) |
| `constexpr std::size_t edge_count() const noexcept` | directed stored elements | O(1) |
| `constexpr std::span<Edge const> out_edges(vertex_id u) const` | read-only row | O(1) |
| `constexpr std::size_t out_degree(vertex_id u) const` | row length | O(1) |

Ordinary integral storage uses the target alone. Member-convention aggregates initialize
`.to` and optional `.from`/`.weight` by name. Other types use `Edge{target}` or
`Edge{target, weight}`; list-edge storage uses `Edge{source, target}` or
`Edge{source, target, weight}`. The reverse direction uses `source(a)` directly,
including trait-adapted arcs.
The input order within each source row is stable. In an undirected build, each
arc contributes its forward entry then reverse entry; a self-loop contributes
two consecutive entries. Parallel edges remain present.

Asserted: endpoints are below `n`, `n <= none`, `n + 1` fits `size_t`, and the
stored edge count fits `uint32` (twice the input count for undirected graphs).
The count is checked while counting, ahead of offset overflow. A narrower
integral stored type must represent every target. Projections must produce
valid targets; they are responsible for fields beyond the standard conversion.
`adopt` asserts a nonempty, sorted offsets array starting at zero, ending at
`edges.size()`, with a representable vertex count and valid targets.
An invalid precondition aborts only when `ATL_ASSERT` is active. Standard
allocation failures propagate. Spans last until their storage owner is destroyed
or assigned over; moving the owning vectors transfers the storage.

The moved-from valid-and-empty guarantee applies to invariant-maintaining types:
graphs, partitions, indices and views. The public algorithm result structs
`bipartite_matching_result`,
`bipartite_vertex_set`, `path_cover`, `chain_cover`,
`functional_graph_decomposition`, `functional_graph_walk_result`,
`topological_order_result`, `block_decomposition`, `virtual_tree`,
`assignment_result`, `max_flow_result` and `min_cost_flow_result` are plain records
with memberwise copy and move. After a move or a failed assignment, each field is
a valid object but the fields may disagree. Assign a fresh result before using
such a record as an algorithm result.

Moved-from CSR graphs are valid empty graphs. Copy assignment preserves the original
graph if copying throws. Moved-from vertex groups and partitions are also valid
and empty; their counts are zero, and empty groups have equal begin/end iterators.
Their copy assignments reuse storage and provide the basic exception guarantee:
a failure clears every destination array and count.

### Generated graph API

`constexpr implicit_graph(std::size_t n, Neighbors neighbors)` owns its callable;
`constexpr std::size_t vertex_count() const noexcept` returns `n`, and
`constexpr decltype(auto) out_edges(vertex_id u) const` calls `neighbors(u)`.
The callable type must be an unqualified object type, constructible from its rvalue, be const-callable with a `vertex_id` value and return an input
range whose value and reference types model adjacency edges. Construction and vertex count add O(1) work;
row cost and lifetime follow the callable. Copy assignment copies the callable
before replacing anything, so a throwing copy leaves the graph unchanged. A callable
whose move constructor can throw is held in an `std::optional`: if moving it throws,
both graphs are left valid and empty. Moving leaves an empty source domain. Asserted: `n <= none` and `u < n`.
Repeated generation must preserve adjacency order during a traversal. For a
grid, generating four moves can avoid loading a materialized edge array.

### Reversing a graph: `reversed_csr`

```cpp
template<detail::scannable_graph Graph>
    requires (!weighted_adjacency_edge<edge_t<Graph>>
              || std::copy_constructible<edge_weight_t<edge_t<Graph>>>)
constexpr auto reversed_csr(Graph const &g);
```

From `<atl/graph/csr.hpp>`, reverses each arc u→v to v→u in O(n + m)
time and storage. It accepts the same scannable graphs as `scc`, including stable
forward rows and generated sized random-access rows. It returns `csr<vertex_id>`
for unweighted adjacency and `csr<edge<W>>` for weighted adjacency, preserving
weights, self-loops and every parallel arc. Weights must be copy-constructible;
default construction and assignment are not required.

Each reversed row is ordered by ascending original source vertex; multiple arcs
from the same original source preserve their original row order. Reversing twice
preserves the arc multiset and weights, but can change row order. The asserted
limits match CSR construction: `n <= none`, `n + 1` fits `size_t`, total arcs fit
`uint32`, and every target is below n. Shared scanner row limits also apply.
Documented only: stable adjacency order and reference-row lifetimes throughout
the call. Graph access and weight copies add their own costs; allocations may
throw. Two graph scans count target degrees and scatter reversed edges.
Default-constructible, move-assignable stored edges fill the final edge array
directly; other edges use optional slots followed by a transfer into the final
array, adding O(m) staging storage and a transfer pass.

See the [topological positions recipe](topological-order.md) for a reversal use.
No timings recorded for reversal.

## Traversal views and visitors

`visit{vertex, parent, depth}` describes a discovery. A root has itself as
parent and depth zero. Traversals use heap queues or explicit heap stacks;
DFS never recurses per vertex, including on a million-vertex path.

| Entry point | Behavior |
|---|---|
| `constexpr auto bfs(Graph const &g, vertex_id source)` | `bfs_view<Graph>` in nondecreasing depth |
| `constexpr auto bfs(Graph const &g, Sources const &sources)` | one depth-zero frontier; nearest-source distances |
| `constexpr auto bfs(Graph const &g, vertex_id source, Marker &marker)` | persistent visited state |
| `constexpr auto bfs(Graph const &g, Sources const &sources, Marker &marker)` | multiple sources and persistent marks |
| `constexpr auto dfs(Graph const &g, vertex_id source)` | `dfs_view<Graph>` in recursive preorder, children in adjacency order |
| `constexpr auto dfs(Graph const &g, vertex_id source, Marker &marker)` | preorder with persistent visited state |
| `constexpr auto dfs(Graph const &g, Sources const &sources)` | successive preorder trees in source order |
| `constexpr auto dfs(Graph const &g, Sources const &sources, Marker &marker)` | successive trees with persistent marks |

All graph parameters satisfy the resumable-scan constraints described above;
`Sources const` satisfies `vertex_range`; `Marker` satisfies `visit_marker`.
The views may also be constructed directly with these source/marker combinations.
`begin()` starts over from the view's sources using retained storage;
`end() const` returns `std::default_sentinel_t`. With owned marks, two full
iterations yield the same sequence. `restart(source)` and `restart(sources)`
replace the sources in the same storage; DFS roots successive trees in source
order. Both views also accept multiple sources at construction.

Keep an iterator to continue after `break`, or use `view.rest()`: it returns
a `std::ranges::subrange` of the current iterator and `std::default_sentinel`,
including the current yield. Increment a kept iterator to move past that yield.
Before the first begin, `rest()` starts from the sources. `finish() &` consumes
the remaining traversal and returns `*this`; `finish() &&` finishes a temporary
and returns it by move. `reachable(v)` reports discovery from the marker,
including caller-supplied marks (for custom markers this query requires
`visited(v) const`). Dijkstra instead reports settlement.

BFS and DFS iterators follow the STL single-pass input-iterator convention.
Copying an iterator shares its position; moving transfers it. An unshared
iterator keeps its working cursor locally and writes it back on destruction, so
`break` saves the current yield. Before calling `rest()`, `finish()`,
`begin()`, `restart()`, or cloning, moving or assigning the view, destroy that
iterator or copy it to enable shared iteration (asserted). Thus nested
resumption requires an iterator copy first. `begin()` and `restart()`
invalidate all existing iterators; destroying an invalidated iterator is
harmless. The views are move-only. `clone()` explicitly copies the published position,
sources, frontier and owned marks; external markers remain borrowed. Cloning
costs linear time and storage in the retained state, plus generating the
retained DFS rows on the current path. Moving or assigning
it invalidates affected cursors. The view must outlive its iterators.
`reachable()` is valid during iteration.

Moved-from views are valid and empty (`begin() == end()`); `restart(...)`
makes them usable again with the same graph and marker. Moved-from owned
markers are valid and empty. A moved-from view borrowing a caller marker still
reports that marker's marks through `reachable()`. Range adaptor pipelines must move a named view
(`std::move(view) | std::views::take(k)`) or explicitly clone it
(`view.clone() | std::views::take(k)`). Use `std::ranges::ref_view(view)` to
adapt the original traversal while retaining access to its queries.

Growth, `begin()` and `restart(...)` provide the basic exception guarantee: after a
marker, row, allocation or graph scan exception the view stays valid and can be
destroyed, moved, begun again or restarted. Continuing the interrupted traversal
(incrementing, copying its iterators, `rest()`) and its queries are unspecified
until a successful `begin()` or `restart(...)`.
If collecting replacement sources throws (including allocation failure), the view
has no sources or owned marks, and every subsequent `begin()` is empty until a
successful `restart(...)`. Collection does not change caller-owned marks.
After other failures, a subsequent successful `begin()` or `restart(...)` clears
all owned marks from the failed run and behaves like a fresh traversal.
Caller-owned marks remain persistent, including marks set before an exception; clear them or advance their epoch before retrying
when a fresh external-marker run is needed.
A replacement source range passed to `restart(sources)` must not read the view
being restarted. Materialize sources derived from that view before calling
`restart`. This precondition also applies to Dijkstra searches.

BFS resets marks using the previous run's queue for sparse runs, or clears all
marker words when the queue contains more than n/64 IDs. With owned marks, DFS logs
one touched id per discovery while the run is sparse, capping capacity at
n/1024 IDs without an upfront reserve. After exceeding that bound it stops
recording; the next reset clears the n/64 marker words and empties the stack.
That clear is bounded by a constant times the preceding run's discoveries.
The next run starts sparse again. DFS with external marks keeps no touched log.
Capacity is reused; repeating a run needs no allocation
after the first run. The first begin pays no reset. Caller-supplied marks are
never cleared, preserving component labels. With `epoch_marker`, the caller
uses `marker.next_run()` before `view.restart(source)` for the strict O(1)
marker reset path (apart from epoch wrap); replacing K sources still costs
O(K). Owned-marker reset costs O(previous discoveries + 1); a run below the sparse bound
never requires a whole-graph clear.
Their iterators have `value_type = visit`, `difference_type = std::ptrdiff_t`,
`iterator_concept = std::input_iterator_tag`, read-only dereference, prefix
increment, void postfix increment and sentinel equality. An unbound cursor
equals the sentinel. Cursors borrow the view and share its position; copying
a cursor does not create independent traversal state.

### DFS events and folds

\include graph/callbacks.cpp

`skip` accepts any arguments and does nothing. Callback concepts are
`dfs_enter_event<F>` for `enter(v, parent, parent_edge, depth)`,
`dfs_seen_edge_event<F>` for `seen_edge(u, k, v)` and `dfs_exit_event<F>` for
`exit(v, parent)`. Their coordinates are `vertex_id` / `uint32`.
A root enters with `parent_edge == none`; every tree edge causes an enter and
every non-tree edge causes a seen-edge event. `k` is the iteration position in
u's row, including for forward-only adjacency. The reverse of an undirected
tree edge is a seen edge. A completed subtree causes one exit.

`dfs_visit` returns `void` with four explicit-callback forms:

```cpp
constexpr void dfs_visit(Graph const &g, vertex_id source, Enter enter, SeenEdge seen_edge, Exit exit);
constexpr void dfs_visit(Graph const &g, vertex_id source, Marker &marker, Enter enter, SeenEdge seen_edge, Exit exit);
constexpr void dfs_visit(Graph const &g, Enter enter, SeenEdge seen_edge, Exit exit);
constexpr void dfs_visit(Graph const &g, Marker &marker, Enter enter, SeenEdge seen_edge, Exit exit);
```

The same four forms accept `event_set<Enter, SeenEdge, Exit> bundle` in place
of the three callbacks. The public bundle members are `enter`, `seen_edge`,
`exit`. `constexpr auto events(Events &&...event)` infers roles for one to three callables,
using signature arity rather than argument position, and fills missing roles
with `skip`. It rejects a callable matching no role, multiple roles, or a role
already occupied. Capturing lambdas, const and mutable callables and
`std::reference_wrapper` are supported. Overloads forwarding callbacks into another overload require construction from
rvalues; the direct caller-marker overloads also accept immovable callback
prvalues without forwarding. Whole-graph DFS roots each unvisited
vertex in ascending id order.

```cpp
constexpr auto dfs_fold(Graph const &g, vertex_id root, Init init, Fold fold, Finalize finalize)
    -> std::invoke_result_t<Init &, visit>;
constexpr auto dfs_fold(Graph const &g, vertex_id root, Init init, Fold fold);
```

`dfs_fold_callbacks<Graph, Init, Fold, Finalize>` requires a movable accumulator
`Acc` returned by `init(visit)`, `fold(Acc &, Acc, visit parent, visit child,
Edge const &)`, and `finalize(Acc &, visit)`. The edge value is copyable,
default-initializable and constructible from a scanned edge reference. The
root's finalized accumulator is returned; non-tree edges are ignored. Without
`finalize`, sealing a node does nothing. Structural facts arrive through
`visit`, mutable computed state through `Acc`, and external per-node data can
be indexed by vertex id. The connecting edge is an element, so weighted or
forward-only adjacency works without retrieving an edge by index.

### Complexity, preconditions and lifetimes

With O(1) row access and O(1) callbacks/marker operations, a complete single-root
traversal scans O(r + e) reached vertices and their outgoing edges. An owned
marker adds O(n / 64 + 1) initialization; whole-graph DFS is O(n + m).
For K supplied sources, duplicates included, multi-source BFS takes
O(K + r + e) traversal time. Its view stores O(K + r) copied source ids,
pending seeds and queue ids. With an owned marker, the view reserves O(n)
queue capacity; with an external marker it grows with the reached set.
Single-source BFS stores vertex ids; depths follow from level boundaries,
and the scanning vertex supplies the parent. Multi-source DFS takes
O(K + r + e) time, including duplicate sources. DFS holds O(K + depth) source
and pending ids and frames, plus O(min(r, n/1024)) touched ids with owned marks;
parents and depths follow from the stack. `dfs_fold` also has O(depth) live
accumulators **plus** its O(n / 64 + 1) dense marker. Retained generated rows add
the path storage described above and are generated once per reached vertex;
trivial indexable and non-movable rows use regeneration. Callbacks add their own
cost.
`operator++` scans only until the next discovery, so a view permits early
exit without expanding an entire adjacency row at each yield. One increment
can still scan many edges; O(1) worst-case increment is not promised.
An immediate break after visit k performs no further increment. Fully consuming
`bfs(g, s) | std::views::take(k)` increments after the k-th yielded visit,
scanning until one additional vertex is discovered and marked, or the search
is exhausted. With k = 0, `begin()` still initializes the search and may mark
a source. The same increment caveat applies to DFS views.

Asserted: sources/roots are valid ids, vertex count is at most `none`, and
indexed row lengths fit `uint32`. Every row must have at most `none` edges,
including forward-only rows. Targets and source-range values must already fit
the graph's domain; source-range conversion narrows. Markers must cover every
vertex they may see. Graphs, their adjacency storage and external markers must
outlive iteration; callbacks must not mutate adjacency order or invalidate rows.
Dereferencing either view returns a `visit` value. Use `auto` or `auto const &`
in range-for loops; `auto &` cannot bind to the returned value. Retaining a
visit value (including one bound to a local const reference) is safe across increments.
The view must outlive all its cursors, which also borrow the graph and any external marker.

## Markers

`visit_marker<M>` checks `m.try_visit(vertex_id) -> convertible_to<bool>`.
The operation marks a vertex and returns true exactly on its first visit in
the current run. Already-marked sources and targets are skipped; an external
marker is used as-is and retains all marks. Unmarked vertices behind an
already-marked vertex are not explored through it. Nearest-source distances
refer to the resulting search when marks are prepopulated.

| API | Storage and cost |
|---|---|
| `constexpr explicit dense_marker(std::size_t n)` | one bit per vertex; O(n / 64 + 1) initialization |
| `constexpr bool try_visit(vertex_id v)` / `constexpr bool visited(vertex_id v) const` | O(1), asserted `v < n` |
| `constexpr void reset()` | clear dense bits, O(n / 64 + 1) |
| `constexpr void reset(vertex_id v)` | clear one dense mark, O(1), asserted `v < n` |
| `constexpr explicit epoch_marker(std::size_t n)` | one `uint32` stamp per vertex; O(n) initialization |
| epoch `try_visit` / `visited` | O(1), asserted `v < n` |
| `constexpr void next_run()` | O(1), with an O(n) clear on epoch wrap |
| `hash_marker` with `bool try_visit(vertex_id v)`, `bool visited(vertex_id v) const`, `void clear()` | O(marked vertices) storage; expected O(1) probes, amortized for insertion, worst-case O(marked vertices); clear O(capacity) |

The default marker stores one bit per vertex; a caller-supplied byte marker costs n bytes instead of n/8 and is usually faster on large graphs.

Dense and epoch marker operations constant-evaluate. Hash marks use a runtime
hash table and are not constexpr. An epoch marker is useful for many short searches over a large graph; a hash
marker can explore a tiny reachable region of an implicit domain with up to
`none` states. Two lockstep BFS cursors with independent epoch markers can
stop when the smaller component exhausts, scanning only that side's reachable
vertices and the edges required by the interleaving.

`bridges(g)` in `two_edge_connected_components.hpp` returns each bridge once as
`arc<>` in DFS parent-to-child orientation and child-completion order. It shares
the 2ECC search directly. `bridges(g, out)` reuses the output vector capacity.
Both take O(n + m) time and O(n) auxiliary storage for stored rows; generated
rows add the path storage and generation costs described above. See
[connectivity](graph-components.md) for preconditions and order details.

## Vertex groups and partitions

`vertex_partition` owns public `std::vector<uint32> component`, with component
ids in `[0, count())`. The returning algorithm defines whether ids carry an
order beyond density. Hand-built partitions may leave component ids unused. The default constructor
creates an empty partition with zero components. Connectivity algorithms accept
a caller-owned output as the last argument, retaining its vector capacities.

| Signature | Result | Complexity |
|---|---|---|
| `constexpr vertex_partition(std::vector<uint32> component_ids, std::size_t component_count)` | owns ids and stores the count | O(1), O(n) with assertions |
| `constexpr std::size_t count() const noexcept` | component count | O(1) |
| `constexpr bool same(vertex_id u, vertex_id v) const` | equal component ids | O(1) |
| `constexpr vertex_groups groups() const` | flat groups in ascending component order | O(n + count()) time/storage |

Groups list vertices ascending within each group. `vertex_groups` owns
public `std::vector<uint32> offsets{0}` and `std::vector<vertex_id> members`;
`constexpr std::size_t count() const noexcept` gives the number of slices and
`constexpr std::span<vertex_id const> operator[](std::size_t g) const` reads a
slice in O(1). Flat groups use at most two allocations, independent of group
count. It is a constexpr random-access sized range of read-only spans, with
`begin()`, `end()`, `size()`, `empty()` and indexing.

Asserted for partitions: vertex/component counts fit `uint32`, `count() + 1`
fits `size_t`, and each id is below `count()`. `same` asserts valid vertices;
flat indexing asserts a valid group. Public array mutations must preserve the
invariants: nonempty nondecreasing offsets start at zero, and
`offsets.back() == members.size()` when offsets is nonempty. Empty offsets are
allowed only with empty members, including copies of moved-from groups. Component
ids remain valid. Spans into `members` are invalidated by copy assignment, by
storage destruction or reallocation, and by any mutation that destroys or replaces
their elements, even when the allocation is reused. Results of `groups()` own
independent storage.

Historical benchmark tables below retain the former names: `groups()` meant
nested vectors and `grouped()` meant the flat storage now returned by `groups()`.

## Measured performance

The tables use method names matching the contenders. Timing columns give
milliseconds, plain `-O2` / `-O2 -march=native`;
minimum of five run means, 25 samples per row. Spread is the slowest
run divided by the fastest run for the corresponding flag set. Benchmarks are compiled in CI
and measured separately.

### CSR construction

[benchmarks/graph/csr.cpp](../benchmarks/graph/csr.cpp) times construction from
an unsorted edge list already in memory. Every callable returns the constructed
graph; generation, adapter-independent input preparation and correctness checks
are untimed. Each family is passed to one shared row runner so additional input
families can be added independently of the contenders.

The reproducible random families retain the existing `mt19937` seed: unweighted
and signed 64-bit weighted inputs with n=1e6, m=2e6, and an unweighted input with
n=1e7, m=1e7. Endpoints are independent uniform draws modulo n; self-loops and
parallel arcs remain. Unweighted inputs use `vector<pair<uint32_t,uint32_t>>`;
weighted inputs store endpoints and weights together. R-MAT and SNAP inputs are
reserved for a follow-up comparison.

Rows compare `csr` and `undirected_csr` with the in-house cursor-copy,
bucket-gather and nested-vector builders (nested vectors on the smaller
families). Optional external rows are:

- Boost `compressed_sparse_row_graph<directedS>` with
  `edges_are_unsorted_multi_pass`, and `adjacency_list<vecS,vecS,directedS>`
  and `bidirectionalS` populated by `add_edge` (the optional bidirectional
  row, like nested vectors, is limited to smaller families).
- LEMON `StaticDigraph` with **copy + sort + build timed together**,
  `SmartDigraph` and `ListDigraph` populated by `addNode`/`addArc`.
- OR-Tools `StaticGraph` and `ReverseArcStaticGraph` with `AddArc` + `Build`,
  and `ListGraph` with `AddArc`.

Directed rows store one arc per input; undirected rows store both directions,
including two entries for self-loops. External builders add reverse arcs during
construction; Boost CSR's temporary expansion and LEMON's expansion/sort are
included. Reverse-arc OR-Tools rows count forward outgoing arcs; their implicit
reverse indices are additional representation storage. Weighted rows include
property storage and any permutation required by construction. Version suffixes
identify each external dependency; LEMON adapters compile separately as C++17
and never link atl. Existing external CMake options also control the CSR rows.

Before timing, each result is checked against atl for stored edge count and
order-independent target/weight checksums over several source rows. Small edge
cases check every source, including empty rows, isolated vertices, parallel arcs
and loops. In-house flat builders additionally check stable order over all rows.

Each row uses the shared [memory probe](../benchmarks/memory.hpp). The recorder
adds `peak MB`: peak extra live `operator new` bytes (allocator block sizes, so
malloc rounding counts) during one additional untimed construction, including
the returned graph and construction scratch, excluding prebuilt input.
Allocation counts are emitted alongside bytes in the machine-readable output.
MB means decimal megabytes. The recorder takes the maximum peak across runs;
rows without a probe show `-`. Counting is off during timed passes, which
allocate through plain `malloc`/`free`. Allocator metadata and direct
`malloc`/`mmap` storage do not count. OR-Tools `ReverseArcStaticGraph` uses
`malloc` for its symmetric vector, so its labels explicitly mark peaks as lower
bounds. Optional `ATL_BENCH_RSS=1` cross-checks external rows using isolated
`getrusage` peak RSS; RSS also includes allocator/page overhead and can differ
from requested heap bytes.

Dedicated-server timings and memory tables will be added after measurement.

### Traversal throughput

Restart rows retain one view and reseed it for each invocation, beside the
existing fresh-view rows. The largest random input also runs batches of 1000
searches from different sources, stopping after 64 visits: fresh view, restart,
and caller `epoch_marker::next_run()` plus restart. These rows have no
published timing table yet.

[benchmarks/graph/bfs.cpp](../benchmarks/graph/bfs.cpp) and
[benchmarks/graph/dfs.cpp](../benchmarks/graph/dfs.cpp) compare
complete traversal loops, lazy yields, DFS event delivery, allocated seed
lists and byte/bit markers. Setup builds graphs
outside timing.

Fixed-seed Graph500-style R-MAT inputs use a skewed quadrant distribution, a fixed edge
factor, shuffled arcs and permuted vertex labels; the exact generator parameters are in
[inputs.hpp](../benchmarks/graph/inputs.hpp). Unpacked [SNAP edge
lists](https://snap.stanford.edu/data/) and the [DIMACS New York road
graph](http://www.dis.uniroma1.it/challenge9/download.shtml) are read from
`ATL_BENCH_DATA`, with missing files reported as skipped rows (Leskovec and Krevl, SNAP
Datasets, 2014; the 9th DIMACS Challenge); SNAP identifiers are compacted in order of
first appearance, preserving duplicate lines. Traversals on these graphs start at
whichever of the first compacted vertex, the largest out-degree vertex and the largest
in-degree vertex reaches the most vertices, and consume the complete reachable component.

Optional Boost Graph and LEMON rows accompany each explicit CSR input in the
traversal matrix, using directed arcs, source zero, full traversal and the same
early target as atl. The implicit grid has no external row. Adapters use a
C++17 boundary without atl or vendor headers; version suffixes identify the
libraries. Existing external graph CMake options control these rows.

Boost uses `compressed_sparse_row_graph`, `breadth_first_search` and
`depth_first_visit` with vector-backed color maps. Discovery visitors consume
vertex ids and throw to stop at the target. LEMON uses `StaticDigraph` with
`Bfs::run(s)` and `Dfs::run(s)` for full traversal; a distance-map wrapper
consumes vertex ids when the algorithm records a discovery. Rows labelled `step API`
initialize a fresh search, add the source and call `processNextNode()` or
`processNextArc()` until the target is discovered. LEMON BFS steps expand an
entire row, so the last step can discover additional vertices after the target;
the checksum consumes only the prefix through the target.

Graph construction is excluded; per-call color maps, queues, stacks and other
search maps are included. Each row uses the shared allocation probe, with
optional isolated RSS checks for external rows. Boost's exception-runtime
storage bypasses `operator new` and is absent from the early-row allocation
census. Before timing, checks compare reached counts, BFS depth sums, DFS id
sums and target reachability with atl. Both adapters retain atl's outgoing arc
order, so checks also compare exact full and early visit sequences, including
small cases with loops, duplicate arcs, disconnected components and isolated
vertices.

Historical measurements before the current BFS cursor and generated-row changes.
`bfs_visit` denotes the removed callback API in these tables, not a current entry point.
AMD EPYC-Milan (4 dedicated vCPU), GCC 15.2.0, `-O2 -DNDEBUG`, 2026-12-09; Boost
1.83.0, LEMON 1.3.1 (C++17). Directed CSR inputs, source 0, owned bit marker
for atl; minimum of 3 runs of 25 samples, milliseconds. "early" stops at
vertex n/2. LEMON early rows use its step API (`processNextNode` /
`processNextArc`); Boost stops by throwing from its visitor.

| Input | Search | atl view | atl eager loop | `bfs_visit` | Boost Graph | LEMON |
|---|---|---:|---:|---:|---:|---:|
| random n=4e6 m=1.6e7 | BFS full / early | 390 / 26.8 | 391 / 26.8 | 344 / 22.2 | 414 / 38.7 | 581 / 58.1 |
| same | DFS full / early | 947 / 322 | 918 / 322 | | 1266 / 437 | 1270 / 425 |
| n=1e6 m=4e6 | BFS full / early | 41.9 / 14.9 | 39.7 / 15.0 | 35.2 / 12.8 | 45.4 / 16.8 | 76.4 / 28.5 |
| same | DFS full / early | 85.8 / 49.8 | 77.7 / 50.8 | | 131 / 92.8 | 157 / 88.8 |
| n=1e5 m=4e5 | BFS full / early | 2.8 / 1.6 | 2.9 / 1.6 | 2.5 / 1.4 | 2.8 / 1.7 | 3.8 / 2.2 |
| same | DFS full / early | 4.4 / 2.5 | 4.3 / 2.3 | | 4.6 / 2.6 | 5.8 / 3.0 |
| 2000x2000 grid, CSR | BFS full / early | 41.2 / 3.4 | 47.0 / 3.4 | 40.6 / 3.0 | 51.8 / 4.6 | 66.2 / 10.5 |
| same | DFS full / early | 55.9 / 15.1 | 54.9 / 14.6 | | 163 / 67.7 | 95.8 / 44.4 |
| path n=1e6 | BFS full / early | 4.2 / 2.1 | 3.4 / 1.7 | 3.1 / 1.6 | 3.1 / 1.6 | 7.6 / 4.3 |
| same | DFS full / early | 7.6 / 3.5 | 7.2 / 3.4 | | 25.6 / 3.7 | 8.5 / 4.4 |

Peak memory of one full search beyond the stored graph, MB (same server type
and date, same benchmark code; atl view with the owned bit marker):

| Input | BFS: atl / Boost Graph / LEMON | DFS: atl / Boost Graph / LEMON |
|---|---:|---:|
| random n=4e6 m=1.6e7 | 16.5 / 23.3 / 49.3 | 50.9 / 217 / 65.3 |
| n=1e6 m=4e6 | 4.1 / 5.8 / 12.3 | 12.7 / 54.3 / 16.3 |
| n=1e5 m=4e5 | 0.41 / 0.59 / 1.34 | 0.80 / 3.5 / 1.7 |
| 2000x2000 grid, CSR | 16.5 / 16.0 / 49.3 | 50.9 / 217 / 65.3 |
| path n=1e6 | 4.1 / 4.0 / 12.3 | 12.7 / 54.3 / 16.3 |

Both libraries allocate and initialize per-vertex maps on every call, so a
search confined to a small component costs O(n) there: on the tiny-components
input (n=1e6, components of 1-4 vertices) one search takes 0.05-0.09 ms with
Boost Graph and about 0.9 ms with LEMON, against microseconds for atl.

`dfs_visit` is measured against hand-written iterative DFS loops that deliver
the same events with the same arguments (checked event by event outside
timing): enter only; enter and exit; enter, seen_edge and exit. Each loop saves
its row position in a stack frame, as `dfs_by_saved_positions` does. Same
server type, GCC 15.2.0, `-O2 -DNDEBUG`, 2026-12-09, owned bit marker, full
traversal from vertex 0, minimum of 2 runs of 15 samples, milliseconds, hand
loop / `dfs_visit`. Frames hold only the vertex and its row position, so peak
memory equals the hand loops'.

| Input | enter | enter + exit | enter + seen_edge + exit |
|---|---:|---:|---:|
| random n=4e6 m=1.6e7 | 917 / 922 | 875 / 891 | 957 / 884 |
| n=1e5 m=4e5 | 4.3 / 3.8 | 4.3 / 3.7 | 4.3 / 3.8 |
| n=1e6 m=4e6, `vector<vector>` | 242 / 235 | 219 / 225 | 223 / 217 |
| 2000x2000 grid, CSR | 58.6 / 45.1 | 58.8 / 44.9 | 60.2 / 48.3 |
| 2000x2000 grid, generated rows | 125 / 117 | 126 / 117 | 126 / 114 |
| path n=1e6 | 7.8 / 4.4 | 8.1 / 4.4 | 7.9 / 4.4 |

On stored rows `dfs_visit` keeps the active row's scan in registers and builds a
child's scan from the position it has just computed, instead of reloading the
row from the frame after every push and pop; that is where the grid and path
gains come from.

The BFS view's iterator keeps its scan cursor and queue end in locals and
writes them back when it is destroyed or copied. Generated contiguous rows
with trivial copies and nothrow default construction are constructed directly
in retained storage after the initial source row; other row types keep
assignment. Scan indices remain local to the iterator.

The DFS view keeps its active scan and path bounds in the iterator, retaining
parent continuations for resumption. AMD EPYC-Milan (4 dedicated vCPU), GCC 15.2.0,
`-O2 -DNDEBUG`, 2026-12-10, owned bit marker, full traversal from vertex 0
except the early-stop row, minimum of 3 runs of 15 samples, milliseconds;
`dfs eager retained` is the candidate build's retained-scan baseline:

| Input | view before | view after | `dfs eager retained` |
|---|---:|---:|---:|
| random n=4e6 m=1.6e7 | 1000 | 959 | 914 |
| n=4e6 m=1.6e7 | 993 | 948 | 939 |
| main CSR, n=1e6 m=4e6 | 90.0 | 88.3 | 90.6 |
| n=1e5 m=4e5 | 4.4 | 4.1 | 3.9 |
| path n=1e6 | 9.7 | 5.7 | 5.2 |
| 2000x2000 implicit grid | 130 | 115 | 107 |
| path n=1e6, early target=n/2 | 4.8 | 2.4 | 1.8 |

The materialized grid is omitted because its unchanged retained-scan baseline
swung from 53.8 to 33.0 ms between builds on that server, a code-placement effect.

BFS uses `for (auto node : bfs(graph, source))` for both full traversal and
early exit. The benchmark retains a hand-written eager loop with a vertex-id
queue and level boundaries as its throughput reference.

Older historical measurements (including the removed `bfs_visit` API):
AMD EPYC-Milan (4 dedicated vCPU), x86-64 Linux,
GCC 15.2.0, RelWithDebInfo, assertions off, 2026-11-25.
Flags: `-O2 -g -DNDEBUG -std=c++23` (plain),
`-march=native -O2 -g -DNDEBUG -std=c++23` (native).
Minimum of the per-run means, milliseconds; 5 runs of 25 samples per row.

| Shape | Contender | ms plain / native | spread plain / native |
|---|---|---|---|
| n=1e6 m=4e6 | BFS by raw arrays | 56.3 / 48 | 1.45 / 1.15 |
| same | BFS library view, CSR | 53.7 / 43.7 | 1.54 / 1.14 |
| same | BFS by allocated seeds, CSR | 64 / 47.3 | 1.41 / 1.09 |
| same | bfs_visit library | 50 / 36.7 | 1.54 / 1.03 |
| same | bfs_visit library, caller marker, no reserve | 52.6 / 35.9 | 1.41 / 1.03 |
| same | bfs_visit by record queue | 54.8 / 39.9 | 1.38 / 1.07 |
| same | BFS library view, nested vectors | 125 / 106 | 1.04 / 1.16 |
| same | DFS by raw arrays | 96.2 / 71.7 | 1.90 / 1.08 |
| same | DFS library view | 115 / 74.8 | 1.82 / 1.05 |
| same | dfs_visit Euler intervals | 162 / 95.4 | 1.53 / 1.12 |
| 2000x2000 grid | BFS implicit | 79.8 / 91 | 1.03 / 1.00 |
| same | BFS materialized CSR | 77.5 / 136 | 1.02 / 1.02 |
| path n=1e6 | BFS by raw arrays | 3.6 / 3.3 | 1.03 / 1.01 |
| same | bfs_visit library | 3.1 / 3.2 | 1.03 / 1.04 |
| same | bfs_visit library, caller marker, no reserve | 3.3 / 3.2 | 1.06 / 1.01 |
| same | bfs_visit by record queue | 8.6 / 6.4 | 1.03 / 1.01 |
| same | BFS library view | 7.9 / 9.2 | 1.05 / 1.04 |
| random n=4e6 m=1.6e7 | BFS by raw arrays | 313 / 314 | 1.08 / 1.03 |
| same | bfs_visit library | 404 / 321 | 1.11 / 1.05 |
| same | bfs_visit library, caller marker, no reserve | 385 / 307 | 1.13 / 1.07 |
| same | bfs_visit by record queue | 418 / 347 | 1.14 / 1.11 |
| same | BFS library view | 459 / 379 | 1.07 / 1.13 |
| 1e6 runs, components of 1-4 | BFS library view | 38.1 / 46.2 | 1.06 / 1.02 |
| same | BFS by allocated seeds | 52.6 / 68 | 1.04 / 1.03 |
| same | bfs_visit library | 34.9 / 46.1 | 1.03 / 1.03 |
| same | bfs_visit by record queue | 38.6 / 46.8 | 1.09 / 1.09 |
| same | BFS by reused queue | 12.7 / 16.8 | 1.04 / 1.02 |
| n=1e5 m=4e5 | bfs_visit library bit marker | 2.6 / 2.5 | 1.05 / 1.01 |
| same | bfs_visit by byte marker | 2.5 / 2.5 | 1.06 / 1.01 |
| same | DFS library bit marker | 4.2 / 4.3 | 1.09 / 1.02 |
| same | DFS by byte marker | 4.3 / 4.3 | 1.09 / 1.06 |
| n=1e6 m=4e6 | bfs_visit library bit marker | 50.5 / 35.9 | 1.39 / 1.14 |
| same | bfs_visit by byte marker | 46 / 34.1 | 1.23 / 1.08 |
| same | DFS library bit marker | 119 / 77.2 | 1.84 / 1.16 |
| same | DFS by byte marker | 129 / 77.9 | 1.67 / 1.18 |
| n=4e6 m=1.6e7 | bfs_visit library bit marker | 405 / 311 | 1.06 / 1.11 |
| same | bfs_visit by byte marker | 287 / 268 | 1.05 / 1.14 |
| same | DFS library bit marker | 1200 / 840 | 1.10 / 1.16 |
| same | DFS by byte marker | 1180 / 837 | 1.15 / 1.16 |

Eager BFS holds bare vertex ids and tracks level boundaries, reducing queue
traffic. It reserves the queue for an owned marker; caller-owned markers avoid
an O(n) reserve when exploring tiny components. A single-source library view
holds its seed inline. Use lazy views for early exit and lockstep searches;
use a full range-for when consuming the entire BFS traversal. In the historical
measurements above, bit markers reduce the working set; their timings have no consistent
advantage. At n=4e6 the library bit-marker BFS loses to byte markers
(405/311 versus 287/268 ms); eager BFS also loses to raw arrays
(404/321 versus 313/314 ms). Reused queues beat eager BFS on tiny
components (12.7/16.8 versus 34.9/46.1 ms). The DFS view loses to raw
arrays at n=1e6 (115/74.8 versus 96.2/71.7 ms), but these plain random
rows vary between runs. Generated grid neighbors avoid explicit edges;
they lose to materialized CSR plain (79.8 versus 77.5 ms), while winning
native (91 versus 136 ms).
### Partition materialization

[benchmarks/graph/partition.cpp](../benchmarks/graph/partition.cpp) builds and
scans every group; nested vectors trade allocations against flat offsets and
members.

AMD EPYC-Milan (4 dedicated vCPU), x86-64 Linux,
GCC 15.2.0, RelWithDebInfo, assertions off, 2026-11-25.
Flags: `-O2 -g -DNDEBUG -std=c++23` (plain),
`-march=native -O2 -g -DNDEBUG -std=c++23` (native).
Minimum of the per-run means, milliseconds; 5 runs of 25 samples per row.

| n=1e6 shape | `groups()` ms plain / native | `grouped()` ms plain / native | nested spread plain / native | flat spread plain / native |
|---|---|---|---|---|
| all singletons | 65 / 61.9 | 3.2 / 3.6 | 1.01 / 1.03 | 1.11 / 1.10 |
| components of 2-4 | 15.4 / 19.3 | 4.4 / 4.4 | 1.25 / 1.06 | 1.16 / 1.08 |
| one giant component | 1.3 / 1.5 | 1 / 0.785 | 1.04 / 1.01 | 1.03 / 1.06 |
| sqrt(n) components of sqrt(n) | 1.9 / 1.6 | 1.3 / 0.98 | 1.20 / 1.17 | 1.01 / 1.06 |

Flat groups have smaller minima on every shape, with the largest advantage
on singletons (3.2/3.6 versus 65/61.9 ms). For one giant component the
times are 1/0.785 versus 1.3/1.5 ms. The plain nested groups-of-2–4 row
varies between runs (1.25x spread).
## Pitfalls and notes

A view refers to its graph, including a temporary graph. The rvalue-graph
`bfs(g, s)` and `dfs(g, s)` calls are supported: in C++23, a range-for
over such a call extends the temporary graph's lifetime through the loop.
Storing the returned view beyond that full-expression leaves a dangling
graph reference. Keep a named graph alive for stored views and their cursors.
External markers preserve state; use `reset`, `next_run` or `clear` when
starting an independent traversal. Previsited vertices cut off exploration
through those vertices. Traversal visits are independent values. CSR uses
32-bit offsets even on 64-bit systems, and a doubled input must fit that
stored-edge limit. On 32-bit systems the terminal row offset also requires a representable `n + 1`. Forward-only adjacency retains stable
iterators; generated rows are owned and resumed by index.

## Graph pages

- [Euler trails](euler-trail.md): directed and undirected edge walks with explicit IDs.
- [Minimum spanning forests](minimum-spanning-forests.md): explicit edge IDs, dense parents, batched cut oracles and reconstruction bottlenecks.
- [Minimum arborescences](minimum-arborescence.md): fixed-root directed spanning trees, original incoming edge IDs and opt-in totals.
- [Shortest paths](shortest-paths.md): lazy Dijkstra, early stop and exact settled paths.
- [K shortest paths](k-shortest-paths.md): Yen simple paths and Eppstein walks, lengths and reconstructed input edge IDs.

- [Graph components](graph-components.md): strongly connected, two-edge-connected and biconnected components.
- [Maximum flow](max-flow.md): capacity flow, cut certificates and lower-bound reductions.
- [Min-cost flow](min-cost-flow.md): costs, supplies, lower bounds and dual certificates.
- [Dense assignment](assignment.md): rectangular matching with exact dual potentials.
- [Bipartite matching](bipartite-matching.md): matching, vertex sets, edge roles and DAG covers.
- [Matrices and matrix-tree counts](matrix.md): spanning trees and directed arborescences.
- [Lowest common ancestors](lca.md).
- [Heavy-light decomposition](heavy-light.md).
- [Long-path decomposition](long-path-decomposition.md).
- [Functional graphs](functional-graphs.md).
- [Virtual trees](virtual-tree.md).
- [Centroid decomposition](centroid-decomposition.md).
- [Offline connectivity](time-divide-and-conquer.md).

## How it works

Shape access prefers a graph's member functions, then const range indexing;
edge access prefers integral targets, explicit traits, then named members.
CSR counts each source degree, prefix-sums the offsets and scatters in input
order. During scatter the offsets serve as write cursors; shifting them right
restores row starts without allocating a separate cursor array.

BFS queues discoveries and resumes a paused edge scan at each yield. All seeds
are delivered at depth zero prior to expansion. Eager BFS queues ids and gets
depth from level boundaries. DFS retains a bounded touched-id list with owned
marks, in addition to frames holding a vertex and resume position. Stored rows
are reloaded as a span or reference when a frame resumes; retained generated
rows remain owned in the pool for the current path.
A fold adds an accumulator and its incoming edge to each frame, merging the
child into the parent as it completes. Dense bits or generation stamps control
discovery without recursive calls. Partition grouping counts component sizes,
prefix-sums starts and fills members in ascending vertex order.

## See also

- [Maximum flow](max-flow.md) for capacitated networks and lower bounds.
- [Min-cost flow](min-cost-flow.md) for costed capacitated networks.
- [Assignment](assignment.md) for dense weighted matching.
- [Bipartite matching](bipartite-matching.md) for unweighted matching and DAG covers.
- [Persistent heaps](persistent-heap.md) for experimental k shortest walks.
- [Matrices](matrix.md) for matrix-tree counting.

- [Functional graphs](functional-graphs.md) for repeated successors and ordered edge folds.

- [Disjoint sets](dsu.md) for incremental component merging.
- [Time divide and conquer](time-divide-and-conquer.md) for offline add/remove schedules.
- [128-bit integers](int128.md) for portable wide numeric fields.
