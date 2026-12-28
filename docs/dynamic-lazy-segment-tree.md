# `atl::dynamic_lazy_segment_tree`

Range actions and monoid folds over a large implicit `[0, n)`, with nodes
created along mutation paths. Use it when range boundaries arrive online and
the untouched aggregate can be computed cheaply. Compress boundaries and use
a dense lazy tree when an offline workload permits that.

```cpp
#include <atl/ds/dynamic_lazy_segment_tree.hpp>
```

\include dynamic-lazy-segment-tree/quick-start.cpp

Expected stdout:

\verbinclude dynamic-lazy-segment-tree/quick-start.out

## API and complexity

`dynamic_lazy_segment_tree<Value, Tag, Op, Mapping, Compose, Fill>` requires
copyable values and tags, `binary_operation<Op, Value>`,
`action<Mapping, Tag, Value>`, `binary_operation<Compose, Tag>` and
`fill_function<Fill, Value>`. Callables are checked on const objects.
Aliases are `value_type = Value`, `tag_type = Tag`, `size_type = std::size_t`.
Costs assume constant-time algebra and fill calls.

| signature | behavior | cost |
|---|---|---|
| `constexpr dynamic_lazy_segment_tree()` | empty, value-initialized identities and callables; every type must be default-initializable | O(1) |
| `constexpr dynamic_lazy_segment_tree(std::size_t n, Value identity, Tag tag_identity, Op op = Op{}, Mapping mapping = Mapping{}, Compose compose = Compose{}, Fill fill = Fill{})` | initialize implicit defaults with `fill` | O(1) |
| `constexpr void apply(std::size_t l, std::size_t r, Tag f)` | tag every element in `[l, r)` | amortized O(log n) time; O(log n) new nodes worst case |
| `constexpr void apply(std::size_t i, Tag f)` | tag one element | amortized O(log n) time; O(log n) new nodes worst case |
| `constexpr void set(std::size_t i, Value x)` | assign one element | amortized O(log n) time; O(log n) new nodes worst case |
| `constexpr Value fold(std::size_t l, std::size_t r) const` | ordered fold, identity if empty | O(log n), creates no nodes |
| `constexpr Value const& fold() const` | whole-domain fold | O(1) |
| `constexpr Value at(std::size_t i) const` | value under all pending tags | O(log n), creates no nodes |
| `template<typename Pred> requires std::predicate<Pred&, Value const&> constexpr std::size_t max_right(std::size_t l, Pred pred) const` | largest accepted right endpoint | O(log n), creates no nodes |
| `constexpr std::size_t size() const noexcept`, `constexpr bool empty() const noexcept` | domain size and emptiness | O(1) |
| `constexpr std::size_t node_count() const noexcept` | pool entries including the null sentinel | O(1) |
| `constexpr void reserve(std::size_t ops)` | conservative node-capacity hint for more mutations | O(current entries) if reallocated |
| `constexpr void reserve_nodes(std::size_t count)` | reserve total capacity in pool entries | O(current entries) if reallocated |

Mutation bounds amortize pool growth; a growing call also relocates O(P)
constructed entries. Reads keep their worst-case bounds. See the
[storage and allocation conventions](conventions.md#storage-and-allocation-costs).

Memory is O(q log n) after q mutations. Child ids are 32-bit. `fold()` returns
a pool reference that may become invalid after mutation or assignment. All
operations are constexpr when their value, tag and callable types support
constant evaluation.

`apply` takes its tag by value before propagation, allocation, or mutation, so
a tag may refer to the aggregate returned by `fold()`. Leaves apply tags directly
to their values and never retain pending tags; assigning a leaf cannot leave
obsolete tag compositions behind.

## Preconditions

Asserted with `ATL_ASSERT`: `i < size()`, `l <= r <= size()`, valid search
endpoints, `pred(identity)`, available 32-bit ids, and reserve arithmetic that fits `size_t`.

Documented only: the element and tag operations are monoids;
`compose(f, g)` applies `g` first, then `f`. Mapping respects
composition and distributes over element folds, and
`mapping(tag_identity, x) == x`. Carry width in the aggregate
when a tag needs it, as in the example. Mapping need not preserve element
identity: tags apply only to nonempty domain intervals, and empty query pieces
return the identity before mapping.

If `fill(lo, hi)` is invocable it wins, and its result must convert to `Value`;
an invalid position result rejects the callable even if `fill(width)` works.
The width form is selected only when the position form is not invocable.
For the selected form, empty intervals equal identity and splitting an
interval must agree with combining its fills. Width-only fill obeys
`fill(a+b) == op(fill(a), fill(b))`; position fill obeys
`fill(lo, hi) == op(fill(lo, mid), fill(mid, hi))`.

The domain fits `size_t`, and user arithmetic and reserve estimates must not
overflow. Allocation failure propagates an exception; mutations are not
transactional when an allocation or callable throws.

If mapping, composition or fold throws (including value-copy allocation) during an update or a read that pushes tags, only clear, assignment or destruction is valid.

Node ids are 32-bit, allowing at most 2^32 - 2 nodes (plus the null sentinel); reads create no nodes, but returned values can allocate.
Copy assignment builds a complete copy before replacing the destination, so a failed pool copy leaves it unchanged.

## Measured performance

`benchmarks/ds/dynamic_lazy_segment_tree.cpp` replays 100,000 affine/sum steps
over a 10^9 domain, including construction. Materialized push creates both
children at every push; offline compression uses width-carrying dense cells.
Point reads compare one tag-composing descent with a singleton range fold.

AMD EPYC-Milan (4 dedicated vCPU), x86-64 Linux,
GCC 15.2.0, RelWithDebInfo, assertions off, 2026-11-25.
Flags: `-O2 -g -DNDEBUG -std=c++23` (plain),
`-march=native -O2 -g -DNDEBUG -std=c++23` (native).
Minimum of the per-run means, milliseconds; 5 runs of 25 samples per row.

| mixed workload | time |
|---|---:|
| library | 362 / 197 |
| by materialized push | 361 / 192 |
| by offline compression | 192 / 84.2 |

AMD EPYC-Milan (4 dedicated vCPU), x86-64 Linux,
GCC 15.2.0, RelWithDebInfo, assertions off, 2026-11-25.
Flags: `-O2 -g -DNDEBUG -std=c++23` (plain),
`-march=native -O2 -g -DNDEBUG -std=c++23` (native).
Minimum of the per-run means, milliseconds; 5 runs of 25 samples per row.

| 1,000,000 point reads after 50,000 applies | time |
|---|---:|
| library | 528 / 365 |
| by singleton fold | 729 / 484 |

## Pitfalls and notes

Equality-comparable tags allow identity pushes to skip both mapping and child
materialization. Identity equality also avoids path copies in
[persistent sequences](persistent-sequence.md). A const fill may
maintain a pure cache, but results must depend only on its arguments. A `mutable` lambda itself is not const-callable.
For periodic implicit data, position fill can use a wrap-aware static RMQ.

## How it works

Each materialized node stores its current aggregate and a pending tag owed to
its children. Missing children are answered by fill. Mutation settles a live
tag onto both children, creates only the needed descent side when no tag is
pending, then pulls using child aggregates or fills. Reads carry composed
ancestor tags and never settle them. Canonical interval decomposition visits
O(log n) nodes, and a point read follows one root-to-leaf path.

## See also

- [Dynamic segment tree](dynamic-segment-tree.md)
- [Lazy segment tree](lazy-segment-tree.md)
- [Range minimum queries](rmq.md)
