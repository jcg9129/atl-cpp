# `atl::persistent_sequence`

A fully persistent sequence with insertion, erasure, split, concat and optional
folds and lazy tags. It uses deterministic AVL balancing. Any version can be
the starting point for another edit.

```cpp
#include <atl/ds/persistent_sequence.hpp>
```

\include persistent-sequence/basic.cpp

## API

`template<std::semiregular T, typename Op = void, typename F = void,
typename Mapping = void, typename Compose = void> class persistent_sequence`.
`Op` is void or `binary_operation<Op,T>`; tags require a semiregular F,
`action<Mapping,F,T>` and `binary_operation<Compose,F>`. Folds require an
associative Op and identity; tags form a monoid, compose(newer,older) applies
older first, and mapping respects composition and distributes over Op.
Aliases: value_type=T, tag_type=F, size_type=std::size_t.

Construction is `persistent_sequence()` for the plain tier, or from a
sized range: `(R&& values)`, `(R&& values, T s_identity, OpArg op)`, and
`(R&& values, T s_identity, FArg f_identity, OpArg op, MapArg mapping, CompArg compose)`.
Explicit class arguments put T in a non-deduced context; deduction rejects
narrowing from the range value type. Owning rvalues and yielded prvalues may
move. Lvalues and views copy. Construction reads the size before starting
iteration, so a sized single-pass input range works too.

| operation | result / cost |
|---|---|
| `insert(std::size_t i, T x)`, `erase(std::size_t i)`, `erase(std::size_t l, std::size_t r)`, `set(std::size_t i, T x)` | new version in O(log n) |
| `push_back(T x)`, `push_front(T x)` | new version in O(log n), valid at saturated sizes |
| `apply(std::size_t l, std::size_t r, FArg f)` | new tagged version in O(log n) |
| `split(std::size_t i)` | prefix and suffix versions in O(log n) |
| `split_first()`, `split_last()` | singleton and rest, in sequence order, in O(log n) even at saturated sizes |
| `concat(persistent_sequence const& other)` | new version in the same arena in O(log n) |
| `T at(std::size_t i) const`, `T fold(std::size_t l, std::size_t r) const` | O(log n), creating no arena nodes (returning or combining strings can allocate), with `fold` available on the fold and tagged tiers |
| `T fold() const` | whole fold in O(1) |
| `for_each(Visit visit) const` | visit every logical value in O(n), invocable on T const& |
| `compacted() const` | balanced copy in a new pool in O(n), requires `std::copy_constructible` active callables |
| `size() const noexcept`, `empty() const noexcept` | O(1), size saturates at 2^32-1 |
| `arena_size() const noexcept`, `reserve(std::size_t ops)` | shared node count, capacity hint in mutations |

Move construction and assignment leave the source empty while sharing its pool,
so its configured identities and callables are kept, including on self-move.

Versions use shared pool ownership and are runtime-only (`std::shared_ptr`).
Copying a version costs O(1). Version-returning members have `const &` and `&&`
overloads: the latter consumes the handle; the consumed object may only be
destroyed or assigned to. Allocation, element and callable exceptions propagate; see the guarantees below.

## Exceptions

Published versions keep their contents when allocation, payload, tag or algebra
operations throw. This includes the source of a consuming (`&&`) edit: ownership
transfers only after its new root has been built successfully.

| operation / failure | guarantee |
|---|---|
| constructors | failed construction releases its arena; existing versions are unchanged |
| `insert`, either `erase`, `set`, `push_*`, `apply`, `split`, `split_first`, `split_last`, `concat` | strong for every existing version's contents even if shared arena usage grows |
| `at`, either `fold`, `for_each` | strong, including visitor or algebra failure; no arena nodes are allocated |
| `compacted` | strong for the source; failed construction releases the new arena |
| `reserve` | strong for version contents; capacity and reference validity may change |
| copy/move handle operations, destruction, `size`, `empty`, `arena_size` | nonthrowing |

A failed edit leaves existing versions unchanged but may retain nodes it already created, so `arena_size()` can grow.
This is intentional for the append-only arena: it already retains paths from
discarded versions and releases all nodes when its last owner is destroyed.
Consequently the arena as a resource has the basic guarantee, not the strong
guarantee: `arena_size()` can grow on failure and retained payload resources
remain until arena destruction. Repeated failures can keep consuming memory;
`compacted()` copies the live version into a fresh arena. Rolling back arena
appends would add bookkeeping to every edit for storage that otherwise never
frees individual nodes. Callable side effects are not rolled back.

## Complexity

Allocating operations amortize arena growth, and new-node counts exclude it; see the
[storage and allocation conventions](conventions.md#storage-and-allocation-costs).

The bounds use the **logical** length n, including every occurrence of a
shared subtree. For concat, n is the sum of the two input lengths. Every edit,
split and concat does **O(log n) structural work and creates O(log n) nodes**
for any version history; time amortizes arena growth. Construction and `compacted()` each take O(n) time and nodes.
These bounds count each element, tag, algebra operation and arena append as
constant time. The arena uses a vector, so an append that grows capacity can
also relocate existing nodes. Use `reserve` to provide headroom.

Structural edits use O(log n) temporary storage. They publish only nodes
reachable from their returned results: a successful edit does not leave
intermediate rotation, join or erased-range nodes in the arena. Nodes from
discarded versions and failed publications remain until arena destruction.

Constructor callable parameters use `std::type_identity_t<OpArg>` (and
`FArg`, `MapArg`, `CompArg` on the tagged tier), with defaulted template
arguments equal to the class parameters. They are non-deduced, so const-qualified
callable types accept ordinary callable arguments.

`compacted()` requires `(!has_op || std::copy_constructible<Op>) &&
(!has_tags || (std::copy_constructible<Mapping> && std::copy_constructible<Compose>))`.
An operation with a deleted copy constructor, or with an explicitly deleted
move constructor that prevents `std::copy_constructible`, cannot be compacted.

Both `apply` overloads take one tag snapshot by value before allocating nodes.

## Preconditions

With `ATL_ASSERT` enabled, the library checks positions and ranges, nonempty
inputs for end splits, a common arena for concat of non-empty operands and unsaturated sizes for
positional operations and `compacted()`. Range construction requires a size
at most 2^32 − 1. Reserve products must fit `std::size_t` and pool ids must fit
`uint32`. The caller is responsible for the
algebraic laws and representable arithmetic. `at` and `fold` return values.
Callbacks must not mutate the shared pool while traversal holds node references.

## Measured performance

The sequence benchmark compares a chain of persistent versions with an
in-place treap on the same insert/fold stream, including construction. The
mutable contender does not retain versions.

## External benchmark comparisons

The benchmark includes a separate common workload against immer 0.8.1 (Boost
Software License 1.0). It compares positional insert/erase, split (immer
take/drop), concat and at with `immer::flex_vector`, without aggregates, tags or
reversal. Every produced version stays alive until the replay ends on both
sides; reads address the same old versions. Edits advance the latest version;
both split halves and the concatenated rotation stay alive. Construction,
mutations, old-version reads, checksums and destruction are included. Small
independent oracles scan every retained version, and each external row is
checked against the atl checksum before timing. Peak allocation MB uses the same
census as the [map comparisons](treap-map.md#external-benchmark-comparisons).
immer runs with its default memory policy; its free lists keep a bounded number of
nodes, so they barely change the census; all calls use persistent const handles.

Install `libimmer-dev` (0.8.1), or put its headers under
`<prefix>/include/immer` and configure with `-DATL_BENCH_EXTERNAL=ON
-DATL_BENCH_EXTERNAL_PREFIX=<prefix>`. The headers stay private to the adapter;
missing headers omit the external rows with a configure status message. immer
0.8.1 has no public version macros, so the adapter labels the supported version
explicitly. `ATL_BENCH_EXTERNAL=OFF` disables external rows. `--skip-benchmarks`
checks checksums without timing; `ATL_BENCH_ROW` filters row names for timing
and memory probes. No dependency is downloaded.

## Pitfalls and notes

Sizes saturate at 2^32 − 1. A reported size equal to that cap disables
positional operations (`at`, `insert`, `erase`, `set`, `split(i)`, `apply`
and range `fold`) and `compacted()`. End pushes and splits, concat, whole
fold and traversal still work. Traversal visits every logical occurrence,
which may be enormous. End splits restore exact positional access as soon
as the remaining length falls below the cap.

A compacted result has a fresh arena and cannot be concatenated with a
version of its source pool.

## How it works

Each node stores one element, two `uint32` child IDs, a `uint32` subtree size
and an `int32` height. The fold tier adds one `T` aggregate; the tagged tier
adds one tag. Object size includes padding and depends on payload alignment.
Empty trees have height zero. The heights of a node's children differ by at most one.
This AVL invariant bounds depth by O(log n) even when a caller repeatedly
selects whichever earlier version has the deepest path. Heights are checked
before narrowing and stay independent of the capped size.

The internal `join(left, middle, right)` descends the inner edge of the taller
tree until the two heights differ by at most one. It puts the middle element
between them and uses single or double rotations on the way back up. It costs
O(|h_left − h_right| + 1) time and new nodes. Concat extracts an end element
from the shorter tree for the middle, so the whole operation costs O(log n).
A positional split follows subtree sizes down one path and joins the pieces
on the way up. For each result the height differences paid by successive joins
telescope, giving O(log n) total work. End splits follow left or right links
directly and rebalance on return. Construction and compaction choose the
midpoint recursively.

Insert, set and single-element erase descend directly to the target. Erase
with two children continues to the successor; both end pushes follow links
directly, including at saturated sizes. Insert, erase and pushes rebalance
on return. Range erase prunes covered subtrees and joins the surviving pieces.

A structural edit first copies the affected nodes into a temporary forest,
sharing untouched arena subtrees. Rotations and joins relink temporary nodes
in place. Once the results are final, publication visits only their reachable
temporary nodes, writing children before parents into the arena. This also
works for `s.concat(s)` and overlapping versions. Published nodes are immutable
and always point to earlier arena nodes, so sharing cannot create a cycle.

On the tagged tier a node's value and fold already include its pending tag.
Before an edit, join, split or rotation changes the node's children, it pushes
that tag into temporary copies of the original children. It then recomputes
the fold in left, element, right order. Temporary copies are reused during
the operation, so pushing a tag onto a descent child does not require a
separate arena node before editing that child. Equality-comparable tags let
an identity update skip the child copies. `apply` descends directly, composing
ancestor tags into the path copies without changing the tree shape. Reads
carry ancestor tags and allocate no arena nodes.

## See also

- [Treap sequence](treap-sequence.md) — mutable surgery.
- [Persistent lazy segment tree](persistent-lazy-segment-tree.md) — fixed positions.
