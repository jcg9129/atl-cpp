# `atl::treap_sequence`

A sequence ordered by position with expected amortized O(log n) insertion, splitting,
concatenation, range folds and optional lazy tags and reversal. Use it when
positions move; a fixed sequence can use a flat segment tree.

```cpp
#include <atl/ds/treap_sequence.hpp>
```

\include treap-sequence/quick-start.cpp

Expected stdout:

\verbinclude treap-sequence/quick-start.out

## API

```cpp
template<std::semiregular T, typename Op = void, typename F = void,
         typename Mapping = void, typename Compose = void,
         bool IsReversible = false>
class treap_sequence;
```

`reversible_treap_sequence<T, Op, F, Mapping, Compose>` enables reversal.
`value_type` is `T`; `size_type` is `std::size_t`. With `Op`,
`atl::binary_operation<Op, T>` checks the fold. Tags require non-void `Op`,
semiregular `F`, `atl::action<Mapping, F, T>` and
`atl::binary_operation<Compose, F>`; `F`, `Mapping` and `Compose` are either all
void or all present. Algebra callables accept const operands through a const
callable; reference wrappers can refer to non-const callables.

| signature | behavior |
|---|---|
| `treap_sequence()` | empty plain tier |
| `treap_sequence(std::size_t n, T fill)` | n copies, plain tier |
| `explicit treap_sequence(R&& values)` | sized input range, plain tier |
| `treap_sequence(std::size_t n, T s_identity, std::type_identity_t<OpArg> op)` | n identity elements, fold tier |
| `treap_sequence(R&& values, std::type_identity_t<T> s_identity, std::type_identity_t<OpArg> op)` | sized input range, fold tier |
| `treap_sequence(std::size_t n, T s_identity, std::type_identity_t<FArg> f_identity, std::type_identity_t<OpArg> op, std::type_identity_t<MapArg> mapping, std::type_identity_t<CompArg> compose)` | n element identities, tagged tier |
| `treap_sequence(R&& values, std::type_identity_t<T> s_identity, std::type_identity_t<FArg> f_identity, std::type_identity_t<OpArg> op, std::type_identity_t<MapArg> mapping, std::type_identity_t<CompArg> compose)` | sized input range, tagged tier |
| `void insert(std::size_t i, T x)` / `void set(std::size_t i, T x)` | insert at a gap / replace an element |
| `void erase(std::size_t i)` / `void erase(std::size_t l, std::size_t r)` | remove one element / `[l, r)` |
| `void push_back(T x)` / `void push_front(T x)` | append / prepend |
| `void pop_back()` / `void pop_front()` | remove an end |
| `void emplace(std::size_t i, Args&&... args)` / `emplace_back(Args&&... args)` / `emplace_front(Args&&... args)` | construct `T(args...)` then move it into the node |
| `T const& at(std::size_t i) const` | untagged tier, reference to value |
| `T at(std::size_t i) const` | tagged tier, current value |
| `T fold(std::size_t l, std::size_t r) const` / `T fold() const` | ordered range / whole fold; identity for an empty range |
| `void apply(std::size_t l, std::size_t r, std::type_identity_t<FArg> f)` | apply one tag to `[l, r)` |
| `void reverse(std::size_t l, std::size_t r)` | reversible tier; reverse `[l, r)` |
| `std::size_t max_right(std::size_t l, Pred pred)` | largest r with `pred(fold(l, r))` |
| `treap_sequence split(std::size_t i)` | retain `[0, i)`, return the suffix on the same pool |
| `treap_sequence sibling() const` | empty handle on the same pool |
| `void concat(treap_sequence&& other)` | append a distinct same-pool handle, emptying it |
| `void for_each(Visit visit) const` | visit current values in sequence order |
| `std::size_t size() const noexcept` / `bool empty() const noexcept` | element count / emptiness |
| `void clear()` | recycle this handle's nodes |

Constructor `OpArg`, `FArg`, `MapArg`, `CompArg` default to the corresponding
class parameters and must equal them. Constructor arguments use
`std::type_identity_t` so those parameters are non-deduced and accept
const-qualified callable types; `apply` uses `FArg = F` under the same
rule.
Ranges must satisfy both `std::ranges::sized_range` and `std::ranges::input_range`.
Range constraints check the actual forwarded element's `static_cast<T>`;
only owning rvalues and prvalues move. Views, borrowed ranges and lvalues
copy. `emplace` requires `std::constructible_from<T, Args...>`. Searches require
`std::predicate<Pred&, T const&>`; visits require
`std::invocable<Visit&, T const&>`.

The six deduction guides cover range, count/fill, range/identity/fold,
count/identity/fold, and the two full tag forms. Range guides with an identity
reject narrowing from the range value type to that identity type. Deduction
enables the non-reversible tier; spell the reversible alias explicitly.

Copies rebuild logical values in the source pool with independent random priorities
and a linear-time Cartesian build, using O(n) temporary storage; moves transfer the handle. Copy assignment
builds a temporary before replacing the destination. Move assignment and
destruction recycle the destination nodes. The containers are runtime-only because they use `std::shared_ptr`.

A range with an implicit conversion to `std::size_t` can also match a count
constructor or count deduction guide. If range deduction rejects narrowing,
count deduction can still select the specialization, after which construction
can use the range constructor and its explicit element conversions. If the
range constructor is inapplicable, the count constructor can use the size
conversion instead. The narrowing guard therefore applies only when count
conversion is unavailable. For an lvalue range, use
`std::ranges::ref_view{values}` to remove the count conversion and require range
deduction, or spell the class arguments when element conversion is intended.
`std::views::all(values)` is not sufficient: it can preserve a view's implicit
count conversion. Count parameters remain
`std::size_t` to preserve ordinary counts and braced counts such as
`Tree({4}, 0)`; replacing them with deduced constrained parameters changes
which existing calls compile.

## Complexity

Single-element changes, indexed reads, range operations, split, concat and
prefix search take expected amortized O(log n); range erasure additionally takes
O(r-l) to recycle nodes. Construction and copies take amortized O(n); full
visitation and clear take O(n). Whole-tree fold, size, emptiness and sibling take
O(1). Moves take O(1), with assignment additionally recycling the destination.
Destroying a handle takes O(n), plus O(P) when releasing the last owner of a pool,
where P is the number of pool slots ever constructed (including recycled slots
and the sentinel). Assignment that releases the last owner has the same extra
cost. Memory is O(P), including related handles' nodes.

Allocation bounds are amortized across the shared pool: growing its vector can
relocate every constructed slot, even when the current handle is small. A single
allocation can therefore cost O(P). Constructing the new element in `emplace*`
uses one construction and one move into its slot; pool growth may additionally
move or copy existing elements. Costs assume constant-time payload operations.
Reversal stores a flag and, with folds, one additional aggregate per node. Tags
add one `F` per node. Recycling releases resource-owning values, aggregates and
tags, while retaining the slots for reuse. If an optional reset throws, its
exception is suppressed and that object remains in its slot until reuse or pool destruction.

Logarithmic bounds assume independent random priorities and inputs independent of the seed. Worst-case depth is linear; structural recursion can consume linear stack space.

`apply` takes one tag snapshot by value before splitting or modifying its range.

See the [storage and allocation conventions](conventions.md#storage-and-allocation-costs)
for retained capacity and last-owner cleanup, including through assignment.

## Preconditions

Asserted with `ATL_ASSERT`: `i < size()` for an element, `i <= size()` for an
insertion gap or split, `l <= r <= size()` for ranges, `pred(s_identity)` for
search, a distinct same-pool source for concat, and fewer than 2^32 pool slots
when allocating. Pool-dependent methods require an active handle. Empty end
removal is invalid. Counts and capacity arithmetic must fit `size_t`.

Documented only: `(T, op, s_identity)` is a monoid; tags form a monoid with
`f_identity`; `compose(f, g)` means g acts first, then f. Mapping respects
composition, `mapping(f_identity, x) == x`, and distribution over folds. Store widths in `T` if an action
needs segment length. A search predicate accepts a prefix of the growing
folds. Callback arithmetic must remain representable; callbacks must not
mutate related handles during traversal. Returned references are invalidated
by erasing their node or reallocating their pool, including via a sibling.
Node allocation includes `insert`, `push_front`, `push_back`, every `emplace*`,
construction, copying and copy assignment into a handle using that pool.
Callable/allocation exceptions propagate from non-noexcept operations.
Callbacks must not change a handle or its pool through another reference.

## Exceptions

If an allocating fold or tag operation (such as string concatenation) throws during a mutation, the affected sequence permits only clear, assignment or destruction; its nodes remain owned and bystanders are unchanged.

The basic guarantee means all handles remain usable, node ownership and sizes
are consistent, and destruction is safe. The strong guarantee additionally
preserves the handle's contents. Some mutations provide only the restricted
guarantee: the affected handle may only be destroyed, cleared or assigned;
aggregates, pending tags and contents may be unspecified. All its nodes remain
owned, and bystander handles sharing the pool are unaffected. Clear or assignment from an active, valid source
restores ordinary use. Cleanup does not invoke algebra callables.

| operation / failure | guarantee |
|---|---|
| constructors | failed construction releases its nodes; existing handles are unchanged |
| copy construction, copy assignment | strong for the source and destination on copy/allocation/algebra failure while building the copy |
| `at`, either `fold`, `for_each`, `max_right` | strong, including a throwing predicate or algebra callable; reads do not restructure |
| `insert`, `push_*`, `emplace*`: constructing the new node | strong; construction precedes any split |
| `insert`, `push_*`, `emplace*`: splitting or joining | restricted on algebra/payload/tag failure; the constructed node may be retained in the affected handle |
| `set` | basic without aggregates/tags (the selected value may change); otherwise restricted on payload/aggregate/tag failure |
| `erase`, `pop_*` | restricted on algebra/payload/tag failure during splitting or merging; recycling follows the final merge |
| `apply`, `reverse`, `split` | restricted on algebra/payload/tag failure |
| `concat` | restricted for the destination on algebra/payload/tag failure; the source is emptied even on failure, with all its nodes owned by the destination |
| `clear` | nonthrowing; optional payload/tag resets cannot prevent recycling |
| moves, destruction, `size`, `empty`, `sibling` | nonthrowing |

Recycling attempts to reset nontrivial payloads and tags using default construction
and assignment. Reset exceptions are suppressed; a failed reset may retain its
resources until slot reuse or pool destruction. This cleanup never calls algebra
and adds no throwing requirement to payload/tag construction or assignment.
Callable side effects outside the containers are never rolled back.

## Measured performance

Measurements from `benchmarks/ds/treap_sequence.cpp`
(2026-11-22, AMD EPYC-Milan (4 dedicated vCPU),
GCC 15.2.0, RelWithDebInfo, assertions off; plain `-O2` /
`-O2 -march=native`, five runs of 25 samples). It compares
shared-engine and direct-field treaps on inserts and folds, and treap versus
lazy segment tree on fixed-size affine updates and sums. Setup is timed. The shared-engine library wins insert/fold
(423/269 versus 494/346 ms), but loses fixed-size apply/fold to the
lazy segment tree (886/710 versus 283/282 ms).

## Pitfalls and notes

`apply` accepts a tag value; mapping and composition can run many times while
pushing and pulling. There is no once-per-call mapping guarantee. Use an
equality-comparable tag to skip identity pushes when possible. Non-commutative
folds are supported through both forward and reverse aggregates. Split and
copies share allocation capacity without sharing live tree nodes.

Indexed and fold reads are const: they carry pending tags and reversal parity instead of settling nodes. Prefix search also carries tags and reversal parity without restructuring.

## How it works

Subtree sizes turn an in-order rank into a split boundary. Each mutation
composes priority-ordered merge and positional split, pulling sizes and
aggregates on return. Null id zero supplies the fold identity. Reversal swaps
forward/reverse aggregates immediately and postpones child swapping. Lazy tags
update a node's value and aggregates immediately and compose for its children.
Bulk construction uses a right-spine Cartesian build, pulling each node once.

The [persistent variant](persistent-sequence.md) shares the same structural
engine through a path-copying store. Version copies cost O(1); edits return a
new version, and untouched subtrees remain shared. Equality-comparable tags
allow identity updates to skip otherwise necessary child copies.

## See also

 [Splay engine](splay-engine.md),
[Splay sequence](splay-sequence.md),
[Lazy segment tree](lazy-segment-tree.md).

- [Persistent sequence](persistent-sequence.md) — branching versions and cross-version surgery.

Optional external benchmark rows, common-operation fairness notes and dependency
setup are described in [external benchmark comparisons](treap-map.md#external-benchmark-comparisons).
