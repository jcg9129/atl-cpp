# `atl::geometry::monotone_hull`

A semi-online strict convex hull for points arriving in nondecreasing x order.
Use it when each new point must immediately support containment, tangent or
support queries. Equal-x points may arrive in any y order. For an unordered
batch, use [convex_hull](convex-hull.md).

```cpp
#include <atl/geometry/monotone_hull.hpp>
```

Integer-only programs can include `<atl/geometry/monotone_hull_core.hpp>`;
it omits adaptive floating implementations.

\include monotone-hull/quick.cpp

Output:

\verbinclude monotone-hull/quick.out

## API and complexity

`template<coordinate T, sign_policy<T> Policy = exact> class monotone_hull`
uses the coordinate types and predicate policies in the [geometry overview](geometry.md).
All operations are `constexpr`; queries are `[[nodiscard]]`.

| Signature | Meaning | Time |
|---|---|---|
| `monotone_hull()` | Empty hull using the default policy | O(1) |
| `explicit monotone_hull(Policy p)` | Empty hull using p | O(1) |
| `template<vertex_range R> explicit monotone_hull(R &&points, Policy p = {})` | Push a range with coordinate type T in order | O(n) |
| `void push(point<T> q)` | Insert q and give it the next insertion number | Amortized O(1), O(h) worst case |
| `void reserve(std::size_t n)` | Reserve n vertices in each chain and id array | O(h + n) at most |
| `std::size_t points_pushed() const` | Count every insertion, including interior and duplicate points | O(1) |
| `std::size_t size() const`, `bool empty() const` | Strict hull vertex count and emptiness | O(1) |
| `std::span<point<T> const> upper() const`, `lower() const` | Left-to-right chains with shared endpoints | O(1) |
| `std::span<uint32 const> upper_ids() const`, `lower_ids() const` | Insertion ids parallel to the chains | O(1) |
| `auto polygon() const noexcept` | Sized random-access view of points by value | O(1) |
| `auto polygon_ids() const noexcept` | Sized random-access view of insertion ids by value | O(1) |
| `std::size_t extreme(point<T> direction) const` | Polygon position maximizing dot(point, direction) | O(log h) |
| `convex_tangents tangents(point<T> q) const` | `tangents_from(polygon(), q, policy)` | O(log h) |
| `containment contains(point<T> q) const` | `contains_convex(polygon(), q, policy)` | O(log h) |

The views have unspecified concrete types modeling `std::ranges::view`; creating
and copying them never allocates. `polygon()` models `vertex_range` and works
with `contains_convex`, `tangents_from` and `antipodal_view`. Traversal is CCW
from the lexicographically smallest point, exactly as for `convex_hull`.
`polygon_ids()` yields `vertex_index` values, but their **meaning is insertion
numbers**, not polygon positions. Use it to map a query's polygon indices.

Collinear boundary points are discarded. Duplicate positions keep the earliest
insertion id, matching `convex_hull_indices`. With no points the polygon is
empty, with one distinct point it has one vertex; a collinear or vertical set
has its two lexicographic endpoints. Both chains include both endpoints (or
the sole point).

`extreme` chooses the lexicographically smallest maximizer on every edge tie,
including vertical end edges for horizontal directions. Containment and tangent
degeneracies and boundary ties follow [convex polygon queries](convex-polygon-queries.md).
In checked builds those wrappers include the existing O(h) strictness validation.

Live entries occupy O(h) storage; capacity follows the largest hull seen,
O(max h), unless `reserve` explicitly requests more. No interior-point history
is stored. All four arrays secure capacity before an insertion mutates their
entries, so allocation failure leaves points, ids and insertion count unchanged.
Copy construction costs O(h); move construction costs O(1). Assignment replaces
the owned hull, taking O(h) for copying or releasing destination entries.

## Preconditions

Asserted with `ATL_ASSERT`: each x is at least the preceding insertion's x;
total pushes remain fewer than 2^32; `extreme` requires a nonempty hull and a
nonzero direction. For int64, absolute coordinate values (including queries
and directions) must be below 2^62. Narrower integers admit their full range.
Floating points and directions must satisfy the finite, normal product bounds
in the geometry overview. Magnitude checks and exact-predicate checks are asserted.

Under `exact`, all hull and support decisions are exact on the original input,
including floating coordinates. `fast` and `approx` are accepted policies, but
may break strict convexity and search monotonicity; query correctness is
supported under `exact`. The same precision bounds apply to query points.

## Measured performance

`benchmarks/geometry/monotone_hull.cpp` compares sorted insertion with batch
hulling, support queries with a scan and a Li Chao upper envelope on dual lines,
and the tangent wrapper with the direct algorithm on the view. Rebuilding a
million-point hull after each insertion is infeasible and is not timed.
No measurements are published yet.

## Pitfalls and notes

`push`, `reserve`, assignment, moving and destruction invalidate polygon views,
their iterators, and chain spans, even when a push is a duplicate or reserve does
not grow. Generation counters are stored in every build to keep object layouts
independent of `ATL_ASSERT`; only checked builds update them and diagnose view
and iterator use after push/reserve/assignment/move. They cannot detect use after owner destruction;
spans have no generation checks. Failed push/reserve calls also invalidate.
Copying a hull leaves source views valid. Keep the owner alive while using its
views. Const members hold no mutable state; concurrent const queries are safe.

There is no keep-collinear mode, decreasing-x insertion, deletion or undo.

## How it works

Andrew's lower and upper stacks discard non-strict turns. The active x column
retains only its minimum and maximum y: a new minimum replaces the lower
column, a new maximum replaces the upper endpoint and the lower vertical end.
The first column updates both shared left endpoints explicitly. Each push
appends at most two entries per stack. Each appended entry can be removed once,
so total stack work over n pushes is O(n), giving amortized constant insertion
time.

The polygon view indexes the lower chain followed by the reversed interior of
the upper chain. Support search chooses the upper chain for positive direction
y, the lower for negative y, and endpoints for zero y. It binary searches the
first non-increasing support edge, so ties choose the smaller point. Comparisons
use `cross_sign` on original points and two direction anchors representing a
perpendicular; no rounded coordinate differences or overflowing narrow integer
negations are formed. Tangents and containment delegate to the existing searches.

Reference: Andrew (1979), *Another Efficient Algorithm for Convex Hulls in Two
Dimensions*. Independent implementation.

## See also

[Geometry overview](geometry.md), [Convex hulls](convex-hull.md),
[Convex polygon queries](convex-polygon-queries.md), [Rotating calipers](calipers.md),
[Li Chao trees](li-chao-tree.md).
