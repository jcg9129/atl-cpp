# `atl::geometry::circle` and `atl::geometry::ray`

Closed disks, circle boundaries and directed half-infinite rays. Use integral
coordinates for exact circle classifications; use a tolerance for constructed
centers, tangent lines and crossings. Rays are documented on this page.

```cpp
#include <atl/geometry/circle.hpp>
#include <atl/geometry/ray.hpp>
```

Use `<atl/geometry/circle.hpp>` as the normal entry point. For reduced
integer-coordinate solutions, `<atl/geometry/circle_core.hpp>` shares the
same definitions while omitting adaptive floating predicates. Exact floating
predicates, floating `circumcircle` and floating `intersection_area` require the
full header before their first instantiation; missing extensions produce a compile-time include diagnostic. The `_core` suffix
matches the existing shared policy layers (`segment_core.hpp` and
`angular_sort_core.hpp`).

`minimum_enclosing_circle` uses exact predicates on the input points converted
to double and needs the full umbrella for integer inputs too.

For rays, use `<atl/geometry/ray.hpp>` normally and
`<atl/geometry/ray_core.hpp>` for the reduced shared implementation.

\include circle/quick.cpp

Expected stdout:

\verbinclude circle/quick.out

## API

All entities are in `atl::geometry`. `T` models `coordinate` (non-character
signed integers up to 64 bits, `float`, `double`); `Policy` models
`sign_policy<Policy, T>` and defaults to `exact`. `R` models `vertex_range`.
Functions whose only effect is their result are `[[nodiscard]]`.
The following signatures use `T`, `Policy`, `R` for those constrained template
parameters; `intersection_area` additionally requires
`std::same_as<vertex_coordinate_t<R>, T>`.

```cpp
template<coordinate T> struct circle {
    using coordinate_type = T;
    point<T> center{};
    T radius{};
    friend constexpr bool operator==(circle const &, circle const &) = default;
};
template<coordinate T> struct ray {
    using coordinate_type = T;
    point<T> origin{}, through{};
    friend constexpr bool operator==(ray const &, ray const &) = default;
};
template<coordinate T> struct ray_intersection {
    intersection_kind kind{intersection_kind::empty};
    point<float64> at{};
    segment<T> along{};
    ray<T> beam{};
    friend constexpr bool operator==(ray_intersection const &, ray_intersection const &) = default;
};
```

Equality compares representation. In `ray_intersection`, only `kind` and its
selected field are meaningful: `at_point` selects rounded `at`,
`along_segment` selects exact lexicographically ordered endpoints in `along`,
`along_ray` selects the exact overlap ray `beam`. `empty` selects no field.
Same-direction collinear rays return the later origin's ray; facing rays
return the segment between their origins, a point, or nothing.

| Circle signature | Result |
|---|---|
| `constexpr containment contains(circle<T> const c, point<T> const q, Policy const p = {})` | `outside`, `boundary`, `inside` for the closed disk |
| `constexpr circle_relation relation(circle<T> const a, circle<T> const b, Policy const p = {})` | `disjoint`, `externally_tangent`, `overlapping`, `internally_tangent`, `nested`, `coincident` |
| `constexpr tangency relation(circle<T> const c, line<T> const l, Policy const p = {})` | `disjoint`, `tangent`, `secant`; reverse argument order also provided |
| `circle<float64> diametral_circle(point<T> const a, point<T> const b)` | Circle with diameter `a,b` |
| `circle<float64> circumcircle(point<T> const a, point<T> const b, point<T> const c)` | Circle through a noncollinear triple |
| `static_vector<point<float64>, 2> intersection(circle<T> const c, line<T> const l)` | Boundary crossings, increasing parameter along the directed line; reverse order also provided |
| `static_vector<point<float64>, 2> intersection(circle<T> const c, segment<T> const s)` | Boundary crossings in segment order; reverse order also provided |
| `static_vector<point<float64>, 2> intersection(circle<T> const a, circle<T> const b)` | Boundary crossings, left of `a.center -> b.center` first; coincident circles give empty |
| `static_vector<point<float64>, 2> tangent_points(circle<T> const c, point<T> const q, Policy const p = {})` | None inside, `q` on the boundary, two outside, left first; a point circle can give repeated touch points |
| `static_vector<line<float64>, 4> common_tangents(circle<T> const a, circle<T> const b)` | Outer tangents then inner: 4/3/2/1/0 for disjoint/external touch/overlap/internal touch/nested; coincident gives empty |
| `float64 intersection_area(circle<T> const c, R &&poly)` | Disk intersected with a simple polygon, either winding; reverse order also provided |
| `circle<float64> minimum_enclosing_circle(R &&points)` | Enclosing disk of a nonempty set; rounded center and radius |

Point-circle common tangents suppress duplicate sign choices: two distinct
point circles give their single connecting line. An infinite tangent family
is represented by an empty result, so classify coincident circles first.

| Ray signature | Result |
|---|---|
| `constexpr point<T> direction(ray<T> const r)` | `through - origin` in `T` |
| `constexpr side side_of(ray<T> const r, point<T> const q, Policy const p = {})` | Side of the spanning directed line |
| `constexpr bool contains(ray<T> const r, point<T> const q, Policy const p = {})` | On the ray, including the origin |
| `constexpr bool intersects(ray<T> const r, line<T> const l, Policy const p = {})` | Nonempty intersection; reverse order also provided |
| `constexpr bool intersects(ray<T> const r, segment<T> const s, Policy const p = {})` | Closed segment contact; reverse order also provided |
| `constexpr bool intersects(ray<T> const a, ray<T> const b, Policy const p = {})` | Ray contact |
| `constexpr ray_intersection<T> intersection(ray<T> const r, line<T> const l, Policy const p = {})` | Empty / point / ray; reverse order also provided |
| `constexpr ray_intersection<T> intersection(ray<T> const r, segment<T> const s, Policy const p = {})` | Empty / point / exact clipped segment; reverse order also provided |
| `constexpr ray_intersection<T> intersection(ray<T> const a, ray<T> const b, Policy const p = {})` | Empty / point / exact segment / exact ray |
| `static_vector<point<float64>, 2> intersection(circle<T> const c, ray<T> const r)` | Boundary crossings in ray order; reverse order also provided |
| `float64 distance(ray<T> const r, point<T> const q)` | Clamped projection distance |
| `float64 distance(ray<T> const r, line<T> const l)` | Minimum distance; reverse order also provided |
| `float64 distance(ray<T> const r, segment<T> const s)` | Minimum distance; reverse order also provided |
| `float64 distance(ray<T> const a, ray<T> const b)` | Minimum distance |

## Complexity

Constant time and space except disk-polygon area, O(n) time/O(1) space, and
minimum enclosing circle, expected O(n) for every input with a random
permutation, O(n^3) worst-case time over permutations and O(n) heap storage.
Its three nested loops never recurse. Exact support predicates preserve the
randomized incremental invariant independently of rounded constructions:
a prefix disk has at most three boundary witnesses, so a randomly last point
violates it with probability at most 3/i (at most two/one in the constrained
inner problems). Backwards analysis gives expected linear total work.
Duplicates and cocircular points count as covered, including every support.
A final coverage pass adds O(n) work.
Ray queries use O(1) stack. Predicate and ray classification functions are
`constexpr`; runtime constructions use square roots, trigonometry or seeded
random state and are not `constexpr`.

## Preconditions

Asserted: radii nonnegative, lines and rays nondegenerate for geometric
queries, circumcircle triples noncollinear, enclosing-circle input nonempty.
Integral circle containment, circle-circle relations and common tangents
accept the full `int16`/`int32` range; `int64` coordinates and radii must have
magnitude below `2^62`. `circumcircle` and `intersection_area` accept the same
coordinate bounds (asserted), with no restriction on smaller integral types. Its squared differences
are below `2^127` in int128, and its degree-three numerators are below `2^191`,
fitting int256 without tightening the integral bound.
Circle-line relations and circle-line/segment/ray crossings tighten to
`|x|, |y|, radius < 2^30` for **both int32 and int64**, and `< 2^14` for int16.
The degree-four discriminant subtracts two nonnegative terms: with bound B,
`cross^2 < 16 B^4`, `r^2 |direction|^2 < 8 B^4`; these fit int128 or int64
respectively. A degenerate segment uses only containment's quadratic bound.
Ray predicates without circles accept full int16/int32 and int64 `< 2^62`.
`direction` is point arithmetic: its difference must fit `T` (documented only).

Documented only: polygons simple; all floating intermediates finite, nonzero
products normal, round-to-nearest and no unsafe reassociation. Cheap radius,
coordinate and orientation magnitude checks are asserted. Constructions require
representable divisions and finite centers. Circumcircle expansions additionally require finite sums and normal nonzero products through
the cubic center numerators. Its exact determinant cannot spuriously become zero
for a noncollinear triple. Other constructions still have no universal accuracy
bound near tangency or coordinates whose conversion loses a small displacement.

Precision tiers: integral classifications and crossing **counts** are exact
within these bounds. Floating circle expressions generally round even with
`exact`; disk-polygon clipping decisions and adaptive-exact ray orientations
are exceptions. `fast` also rounds, and `approx{eps}` applies its dead zone in squared-distance or discriminant units.
Constructed outputs require an application tolerance for geometric accuracy. The
enclosing circle contains every input converted to double under the default
`contains` policy, robustly to FMA contraction. Rebuild decisions instead use
exact diameter-dot and circumdisk-incircle predicates of the supports.
`circumcircle` is defined in `circle_core.hpp`: integral calls work with that
header alone, without adaptive floating kernels. Floating calls use an expansion
hook installed by `circle.hpp`; calling with floating coordinates through the
core alone gives a compile-time diagnostic naming `<atl/geometry/circle.hpp>`.
A vertex of the shortest edge is the origin. Integral differences are evaluated
in widened integers, squared lengths in int128, and the determinant and both
center numerators in int256. Each exact integer is correctly rounded to double
once (nearest, ties to even), before division and addition of the origin.
Floating differences (including subtraction tails), determinant and numerators
use exact expansions under the shared
[floating expansion bounds](geometry.md#floating-expansion-bounds), estimated from
their most significant component before division; the origin is then added back.
Both paths use the same definition
regardless of include order. The center has a few ulps of error on the scale of
the true circumradius plus origin magnitude, even for near-collinear supports,
under the magnitude preconditions.
Division, adding the origin, distances and the returned circle remain rounded.

Diametral circles and standalone circumcircles cover the rounded distances from
the rounded center to every converted support; circumcircles also preserve the
geometric radius from the center offset. The enclosing circle preserves exact
rebuild decisions and support coverage, then expands its radius after one final
scan of the squared distances to every converted input. Covering radii are within
a few ulps of the smallest radius that `contains` accepts, subject to the geometric
and support radius floors. Coverage is robust to FMA contraction in both squared
distances and radius gaps: for a rounded squared distance `d2`, the radius satisfies
`std::fma(r, r, -t) >= 0` with `t = d2 * (1 + 0x1p-50)`. The margin and any
`std::nextafter` steps are applied outside the per-point scans.
This covers nonsupport points moved outside by center rounding. Three-support
centers now have the circumcircle accuracy above. Relative radius accuracy can
still be limited when the center's magnitude dominates the radius; conversion of
large integers can also lose small offsets. For example, a small integral triangle
near `2^60` can have distinct exact supports that all convert to the same double.
`set_hash_seed` pins the shuffle; a seed does not promise identical permutations
across standard libraries.

Disk-polygon `intersection_area` makes exact crossing and endpoint decisions for
both integral and floating coordinates. Integral coordinates through 32 bits
have no extra magnitude bound; for int64, every polygon/center coordinate must
satisfy `|x|, |y| < 2^62` and `0 <= radius < 2^62` (asserted). This is separate
from the stricter bound on circle-line relations. Differences fit the widened
`product_t`, degree-two dot products and determinants fit int128, and the
perpendicular discriminant `radius^2 * |d|^2 - cross(a,d)^2` fits signed int256:
differences are below `2^63`, degree-two values below `2^127`, and quartic
terms below `2^254`. Floating inputs use exact expansions including subtraction
tails; the [floating expansion bounds](geometry.md#floating-expansion-bounds)
apply, including the lower bound protecting residuals in degree-four products.
Normal principal products alone are insufficient, and sums must stay finite.
The floating kernel is installed by `circle.hpp`; the integral kernel also works
with `circle_core.hpp` alone, regardless of include order.

Crossings are constructed in coordinates relative to the disk center around
the perpendicular foot, using numerators rounded from exact values, within a
few ulps, before division for floating inputs. These expansion estimates are
not guaranteed correctly rounded; integral numerators are correctly rounded
before division.
They avoid the cancellation in `a + t*d`, even for edges much longer than the
radius. For example, the rectangle `(+-2^30, +-1)` clipped by the radius-2 disk
has area `2*sqrt(3) + 8*asin(1/2)`, approximately `7.652891819924146`.
Fan pieces use compensated summation. The returned area remains a rounded
binary64 construction: with usual libm rounding, its absolute error is on the scale of `n * epsilon * radius^2`.
Cancellation of signed fan pieces prevents a uniform relative error bound for
very small overlap areas. Exactly representable common translations introduce
no error proportional to the absolute center coordinates; translations that
round the input coordinates can change the input geometry itself.

## Measured performance

`benchmarks/geometry/circle.cpp` measures complete-call throughput, with no
contender: enclosing a uniform int64 cloud, classifications on circle pairs
and circle-point pairs.

AMD EPYC-Milan (4 dedicated vCPU), x86-64 Linux,
GCC 15.2.0, RelWithDebInfo, assertions off, 2026-11-25.
Flags: `-O2 -g -DNDEBUG -std=c++23` (plain),
`-march=native -O2 -g -DNDEBUG -std=c++23` (native).
Minimum of the per-run means, milliseconds; 5 runs of 25 samples per row.

| Operation | -O2 ms | native ms | Largest spread |
|---|---:|---:|---:|
| minimum enclosing circle, 1e6 | 8.6 | 9.7 | 2.07x |
| relation, 1e6 pairs | 11.2 | 10.8 | 1.02x |
| contains, 1e6 pairs | 2.2 | 3.3 | 1.03x |

Ray operations are not measured yet. Enclosing-circle timing is unstable.

## Pitfalls and notes

Circle intersections concern the boundary, not the disk. `contains` is the
disk query. Endpoints returned in `double` are exact only when their input
coordinates are exactly representable (integers through `2^53`). Never use
approximate equality as a sorting relation.

## How it works

Radii are stored unsquared so the integral circle relation can compare
squared center distance to `(r1 + r2)^2` and `(r1 - r2)^2` exactly. Circle-line
classification uses a degree-four discriminant. Segment and ray crossings
count quadratic roots with exact signs, then select rounded line crossings.
Common tangents enumerate center-side sign pairs and suppress the vacuous
sign of a point circle. Disk-polygon area splits each chord into straight
triangle pieces and circular sectors. The enclosing-circle loops rebuild
with one, two or three support points in randomized order (Welzl, 1991,
Smallest enclosing disks).

Ray intersection parameters need only determinant signs; dot signs reduce
to cross signs by a perpendicular. Collinear cases select input endpoints
and origins. Distances test exact contact first, then minimize over endpoint
or origin projections: an interior minimum between nonparallel supports
would be a crossing.

## See also

[Primitives](geometry-primitives.md), [Delaunay and Voronoi](delaunay.md),
[Radial sweep](radial-sweep.md), [Geometry overview](geometry.md).
