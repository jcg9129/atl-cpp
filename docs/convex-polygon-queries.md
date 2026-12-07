# `atl::geometry::contains_convex` and `tangents_from`

Locate a point and find its two tangent vertices in O(log n) on a strictly
convex counterclockwise polygon. Use these queries when many points share one
convex boundary; use the general [polygon](polygon.md) `contains` for a simple
polygon that can be concave. Coordinate types and exactness follow the
[geometry overview](geometry.md).

```cpp
#include <atl/geometry/convex_polygon_contains.hpp>
#include <atl/geometry/convex_polygon_tangents.hpp> // also includes containment
```

Integer-only programs can use `<atl/geometry/convex_polygon_contains_core.hpp>`
and `<atl/geometry/convex_polygon_tangents_core.hpp>` to omit adaptive floating
implementations. Include the corresponding full header before instantiating
exact floating queries.

\include convex-polygon-queries/quick.cpp

Output:

\verbinclude convex-polygon-queries/quick.out

## API

All entities are in `atl::geometry`. Both functions are `constexpr` and
`[[nodiscard]]`; `R` is a `vertex_range`, a sized random-access range of
`point<T>` values (convertible indexed proxies also work). `T` is
`vertex_coordinate_t<R>` and `Policy` is a `sign_policy<T>`, defaulting to
`exact`.

```cpp
struct convex_tangents {
    containment where;
    std::size_t first;
    std::size_t last;
};

template<vertex_range R, sign_policy<vertex_coordinate_t<R>> Policy = exact>
constexpr containment contains_convex(R &&poly, point<vertex_coordinate_t<R>> q, Policy p = {});

template<vertex_range R, sign_policy<vertex_coordinate_t<R>> Policy = exact>
constexpr convex_tangents tangents_from(R &&poly, point<vertex_coordinate_t<R>> q, Policy p = {});
```

`poly` lists vertices in CCW order with the closing edge implicit; indices
refer to that supplied order. `q` takes its coordinate type from `poly`, so
braced queries work. Each function also has a lossless integer-widening
overload accepting `point<Query>` when both coordinates are signed integral,
the types differ, and `sizeof(Query) <= sizeof(T)`:

```cpp
template<vertex_range R, coordinate Query, sign_policy<vertex_coordinate_t<R>> Policy = exact>
    requires std::signed_integral<Query> && std::signed_integral<vertex_coordinate_t<R>>
          && (!std::same_as<Query, vertex_coordinate_t<R>>)
          && (sizeof(Query) <= sizeof(vertex_coordinate_t<R>))
constexpr containment contains_convex(R &&poly, point<Query> q, Policy p = {});

template<vertex_range R, coordinate Query, sign_policy<vertex_coordinate_t<R>> Policy = exact>
    requires std::signed_integral<Query> && std::signed_integral<vertex_coordinate_t<R>>
          && (!std::same_as<Query, vertex_coordinate_t<R>>)
          && (sizeof(Query) <= sizeof(vertex_coordinate_t<R>))
constexpr convex_tangents tangents_from(R &&poly, point<Query> q, Policy p = {});
```

For example, `contains_convex(poly64, point{1, 2})` widens before testing.
A wider integer query against narrower vertices is rejected.

`contains_convex` returns `containment::outside`, `boundary` or `inside`, with
vertices and edge interiors both boundary. `tangents_from` returns that same
classification plus the following indices:

| Query | `first`, `last` |
|---|---|
| Strictly outside, n >= 3 | Endpoints of the contiguous CCW chain of edges `(v[i], v[i+1])` with `p.orientation(v[i], v[i+1], q) < 0` |
| On an edge interior | That edge's endpoints in CCW order (the closing edge gives n-1, 0) |
| On a vertex | That vertex index twice |
| Strictly inside | Unspecified; currently 0, 0 |
| Empty polygon | Outside, 0, 0 |
| One point | Boundary iff equal to the point, otherwise outside; 0, 0 |
| Segment, on an endpoint | Boundary, that endpoint's index twice |
| Segment, on its interior | Boundary, 0, 1 |
| Segment, outside its line | Outside, 0, 1 |
| Segment, collinear outside it | Outside, nearer endpoint's index twice |

A collinear tangent edge is excluded from the visible chain. Its **nearer**
endpoint is therefore reported; this applies at either end, including a query
collinear with tangent edges on both sides. No distance calculation or floating
construction is needed. An outside chain may wrap through vertex 0, so
`first > last` is valid.

## Complexity

Both functions take O(log n) time and O(1) extra memory, with constant time for
n < 3. Under `ATL_ASSERT`, structural validation costs O(n) per call; that
validation is never evaluated in release builds without `ATL_ASSERT`.

## Preconditions

For n >= 3, the polygon must be strictly convex and counterclockwise, without
repeated or collinear straight vertices: **run normalized_polygon first** on a
convex polygon, or use the strict output of `convex_hull`. Normalization does
not turn a concave polygon into a convex one. Under `ATL_ASSERT`, `convexity_of`
checks this form (including simplicity); its size bound `n < 2^32` applies to
the check.

Coordinates of vertices and query follow the `orientation` bounds: `int64`
requires absolute values below 2^62; narrower integers allow their full range.
Floating coordinates follow the finite, normal-product preconditions in the
geometry overview. Predicate bounds are asserted when evaluated. All geometric
side decisions use `p.orientation`; `exact` is exact for integers within these
bounds and adaptive-exact for floating input data. Equality and collinear
segment membership use the existing point/segment policy comparisons.
A custom policy must preserve the strict convex fan and contiguous visibility
invariants; a dead zone that changes them invalidates binary search.

## Measured performance

`benchmarks/geometry/convex_polygon_queries.cpp` compares containment against
linear `contains` and tangents against a linear edge scan on integer circle
hulls with 1e3, 1e4, 1e5 and 1e6 vertices. Every row answers the same 16 mixed
inside/outside queries; benchmarks are built without `ATL_ASSERT` by default.

AMD EPYC-Milan (Hetzner ccx23, 4 dedicated vCPU), x86-64 Linux,
GCC 15.2.0, RelWithDebInfo, assertions off, 2026-12-07.
Flags: `-O2 -g -DNDEBUG -std=c++23` (plain),
`-march=native -O2 -g -DNDEBUG -std=c++23` (native).
Minimum of the per-run means, milliseconds for all 16 queries; 3 runs of 25
samples per row. The O(log n) rows are near the timer resolution (0.001 ms).

| Operation | n | -O2 | native |
|---|---:|---:|---:|
| `contains_convex` | 1e3 | 0.001 | 0.001 |
| linear `contains` | 1e3 | 0.062 | 0.063 |
| `tangents_from` | 1e3 | 0.002 | 0.002 |
| linear tangent scan | 1e3 | 0.104 | 0.105 |
| `contains_convex` | 1e4 | 0.001 | 0.001 |
| linear `contains` | 1e4 | 0.622 | 0.623 |
| `tangents_from` | 1e4 | 0.003 | 0.003 |
| linear tangent scan | 1e4 | 1.0 | 1.0 |
| `contains_convex` | 1e5 | 0.002 | 0.002 |
| linear `contains` | 1e5 | 6.2 | 6.3 |
| `tangents_from` | 1e5 | 0.005 | 0.005 |
| linear tangent scan | 1e5 | 10.4 | 10.4 |
| `contains_convex` | 1e6 | 0.002 | 0.002 |
| linear `contains` | 1e6 | 62.5 | 62.7 |
| `tangents_from` | 1e6 | 0.006 | 0.007 |
| linear tangent scan | 1e6 | 104 | 104 |

At 1e6 vertices one containment query takes about 0.1 µs and one tangent query
about 0.4 µs, against 3.9 ms and 6.5 ms for the linear scans. `-march=native`
makes no measurable difference.

## Pitfalls and notes

- The O(n) assertion check intentionally trades debug speed for validation.
- `convex_contains` in the hull header is an existing containment API requiring
  a nonempty hull. `contains_convex` additionally accepts empty inputs and
  provides the shared search used by tangent queries.
- Returning the farther end of a collinear tangent edge would include an edge
  whose orientation is zero, contradicting strict visibility.

## How it works

A triangle fan from vertex 0 locates the query by binary search. For outside
queries it retains one strictly visible edge and one nonvisible edge; if both
edges incident to vertex 0 are visible, a binary search locates the fan sector
opposite the query to obtain a nonvisible edge without constructing a point.
The two cyclic arcs between these seeds each have exactly one visibility
transition. Binary search on each arc finds the endpoints, with orientation
zero treated as nonvisible throughout.

## See also

[Polygons](polygon.md), [Convex hulls and layers](convex-hull.md),
[Convex polygon operations](convex-polygon-operations.md),
[Geometry overview](geometry.md).
