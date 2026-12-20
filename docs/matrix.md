# `atl::matrix`, elimination and matrix-tree counting

Dense matrices compose linear maps and semiring walks; elimination finds ranks,
determinants, inverses and affine solution spaces. Use packed `bit_matrix` for
XOR systems. Dense cubic algorithms suit dimensions of a few hundred; packed
systems can be much wider. Matrix-tree determinants count spanning trees and
rooted directed arborescences modulo a chosen modulus.

```cpp
#include <atl/nt/matrix.hpp>
#include <atl/nt/gaussian_elimination.hpp>
#include <atl/nt/bit_matrix.hpp>
#include <atl/graph/spanning_tree_count.hpp>
```

\include matrix/quick.cpp

Expected stdout:
\include matrix/quick.out

## API

### Matrices and policies

`template<typename T, semiring Semiring = plus_times_semiring<T>> requires
std::same_as<typename Semiring::value_type, T> && (!std::same_as<T, bool>) class matrix` stores entries
row-major. `value_type` aliases T; `semiring_type` aliases Semiring.

`semiring<Semiring>` requires a semiregular `value_type` and static
`zero()`, `one()`, `add(a,b)` and `multiply(a,b)` with results convertible to it.
The complete policy is required at matrix construction, so every arithmetic
operation has both identities and both operations available. Element arithmetic
operators are unnecessary with a custom policy. Equality additionally requires
that `x == x` is convertible to `bool` for const element references.

Each policy has `using value_type = T` and static constexpr functions
`T zero()`, `T one()`, `T add(T const &a, T const &b)` and
`T multiply(T const &a, T const &b)`:

| policy template | constraint | add / multiply | zero / one |
|---|---|---|---|
| `template<typename T> struct plus_times_semiring` | `a+a`, `a*a` convertible to T; `T(0)`, `T(1)` valid | + / * | 0 / 1 |
| `template<typename T> struct min_plus_semiring` | `atl::integral<T> \|\| std::floating_point<T>` | min / sum preserving the sentinel | largest finite value / 0 |
| `template<typename T> struct max_plus_semiring` | `atl::signed_integral<T> \|\| std::floating_point<T>` | max / sum preserving the sentinel | lowest value / 0 |
| `template<typename T> struct max_min_semiring` | `atl::integral<T> \|\| std::floating_point<T>` | max / min | lowest value / largest value |

The numeric policies accept native and software `atl::int128` / `atl::uint128`
through atl's integral concepts and reject bool. Max-plus rejects unsigned
integers: their lowest value is 0, so `zero() == one()` and multiplication by
`one()` would fail to preserve ordinary values.

All following members and free functions are constexpr. Moves leave the source
0×0, and copy assignment preserves shape/storage consistency if allocation fails.
Shapes use `std::size_t` on construction and `uint32` for stored dimensions and
indexed access.

| signature | result / meaning |
|---|---|
| `matrix()` | empty 0×0 |
| `matrix(std::size_t rows, std::size_t columns)` | every entry is policy zero |
| `matrix(std::size_t rows, std::size_t columns, T const &fill)` | every entry is fill |
| `matrix(std::initializer_list<std::initializer_list<T>> rows)` | copies rectangular rows |
| `static matrix identity(std::size_t n)` | policy one on diagonal, zero elsewhere |
| `uint32 rows() const`, `uint32 columns() const` | shape |
| `T &operator()(uint32 i, uint32 j)`, `T const &operator()(uint32 i, uint32 j) const` | indexed reference |
| `std::span<T> row(uint32 i)`, `std::span<T const> row(uint32 i) const` | borrowed contiguous row |
| `std::span<T> entries()`, `std::span<T const> entries() const` | borrowed row-major storage |
| `matrix &operator+=(matrix const &rhs)`; `matrix operator+(matrix lhs, matrix const &rhs)` | entrywise policy addition |
| `matrix operator*(matrix const &lhs, matrix const &rhs)`; `matrix &operator*=(matrix const &rhs)` | policy product |
| `std::vector<T> operator*(matrix const &lhs, std::span<T const> v)` | matrix-vector product |
| `matrix transpose() const` | swapped dimensions |
| `bool operator==(matrix const &, matrix const &) requires std::equality_comparable<T>` | shape and entries equal |

`template<typename T, semiring Semiring, unsigned_integral Exponent> constexpr
matrix<T, Semiring> power(matrix<T, Semiring> base, Exponent exp)` seeds binary
exponentiation with the dimension's identity. For min-plus, exponent k means
shortest walks of exactly k edges; for max-min it means widest such walks.

### Gaussian elimination

`exact_field<T>` checks regularity, `+ - * /` convertible to T and construction
from 0 and 1, excluding integral and floating types. The field laws, including
invertibility of every nonzero element, remain preconditions. Modular types need
a prime modulus for field elimination. Floating overloads use partial pivoting.

```cpp
template<typename T> requires(exact_field<T> || std::floating_point<T>)
struct linear_system_solution {
    bool is_solvable = false;
    std::vector<T> particular;
    matrix<T> null_space;
    constexpr bool is_unique() const;
};
```

The null-space basis has `columns(A)-rank(A)` rows of `columns(A)` entries,
including when the system is inconsistent. For floating-point systems, `rank(A)`
in this formula means the solver's numerical pivot count: forward `rank()` and
reduced solving can classify pivots within rounding of the tolerance differently.
A solvable system has solutions
`particular + span(null_space rows)`; free variables of particular are zero.
An inconsistent system has an empty particular vector. `is_unique()` means
solvable with no null-space basis rows.

| exact-field signature (`template<exact_field T>`, constexpr) | floating signature (`template<std::floating_point T>`, constexpr) |
|---|---|
| `uint32 rank(matrix<T> a)` | `uint32 rank(matrix<T> a, T tolerance)` |
| `T determinant(matrix<T> a)` | `T determinant(matrix<T> a)` |
| `std::optional<matrix<T>> inverse(matrix<T> const &a)` | `std::optional<matrix<T>> inverse(matrix<T> const &a, T tolerance)` |
| `linear_system_solution<T> solve_linear_system(matrix<T> const &a, std::vector<T> const &b)` | `linear_system_solution<T> solve_linear_system(matrix<T> const &a, std::vector<T> const &b, T tolerance)` |

Rank counts pivots. Determinant returns T(1) for 0×0. Inverse returns nullopt
when no pivot can be found; the empty matrix has an empty inverse. Floating
pivots and consistency residuals of magnitude at most tolerance count as zero;
determinant uses zero tolerance. Underflow can also produce a zero determinant.

`template<modular_integer Z> constexpr Z determinant_any_modulus(matrix<Z> a)`
uses division-free modular row operations with integer Euclidean quotients.
It accepts composite moduli, prime powers and modulus 1. Modulus 1 returns its
only residue, including for 0×0. Field elimination on a composite modulus can
fail at a non-unit pivot; use this entry for that case.

### Packed binary matrices

`bit_matrix` stores explicit `uint64` words: bit `j%64` in word `j/64`.
Unused bits of the last word must remain zero when modifying a borrowed span.

| constexpr signature | meaning |
|---|---|
| `bit_matrix()`; `bit_matrix(std::size_t rows, std::size_t columns)` | empty / zero-filled |
| `uint32 rows() const`; `uint32 columns() const` | shape |
| `bool test(uint32 i, uint32 j) const` | read one bit |
| `void set(uint32 i, uint32 j, bool is_one = true)`; `void flip(uint32 i, uint32 j)` | modify one bit |
| `std::span<uint64> row_words(uint32 i)`; `std::span<uint64 const> row_words(uint32 i) const` | borrowed row words |
| `bool operator==(bit_matrix const &, bit_matrix const &)` | shape and packed words equal |
| `uint32 rank(bit_matrix a)` | GF(2) rank |
| `bit_linear_system_solution solve_linear_system(bit_matrix const &a, std::vector<bool> const &b)` | XOR solutions |

`bit_linear_system_solution` has `bool is_solvable = false`,
`std::vector<bool> particular`, `bit_matrix null_space` and
`constexpr bool is_unique() const`. It follows the field result's conventions;
solutions combine the basis rows by XOR.

### Matrix-tree counts

All three functions are in `atl::graph` and use
`template<modular_integer Z, edge_list EdgeList>`:

| constexpr declaration | meaning |
|---|---|
| `Z count_spanning_trees(std::size_t vertex_count, EdgeList const &edges)` | undirected spanning trees |
| `Z count_out_arborescences(std::size_t vertex_count, EdgeList const &edges, vertex_id root)` | directed trees reaching every vertex from root |
| `Z count_in_arborescences(std::size_t vertex_count, EdgeList const &edges, vertex_id root)` | directed trees in which every vertex reaches root |

Each list element represents one edge or arc; parallel edges are distinct and
self-loops do not contribute. The count is reduced modulo Z::mod(). A singleton
has one empty tree; a disconnected undirected graph has zero. Const forward
ranges, including proxies with usable endpoints, are accepted. No input storage
is retained or modified. Prime moduli use field elimination; composite moduli
and modulus one use Euclidean determinant reduction. These entry points accept
modular integers rather than arbitrary field types.

## Complexity

For r×c matrices, dimension construction and addition cost O(rc) time;
initializer-list construction, transpose and matrix-vector product cost O(r+rc),
including zero-column shapes. Access costs O(1). A product r×k times k×c costs
O(rkc+rk+kc+rc) time including conversion and output initialization, O(rc+rk+kc+c) auxiliary storage in the modular lazy kernel and O(rc)
in the generic kernel. Power costs O(n² + n³ log(exp+1)) time and O(n²) storage.
Matrix spans survive entry writes, but assignment, destruction and `*=` can
invalidate them. Allocation failures propagate.

Elimination costs O(rc(rank+1)) time including the copied work matrix.
Determinant and inverse cost O(n³+n²); Euclidean determinant costs
O(n³+n² log(mod+1)). Solve additionally constructs a c×(c-rank) basis,
so costs O(r(c+1)(rank+1)+c(c-rank)) time and
O(r(c+1)+c(c-rank)) storage. Inverse uses O(n²), rank/determinant O(rc).

Packed storage costs O(r ceil(c/64)) words. Bit access is O(1).
Binary rank costs O(rc+r rank ceil(c/64)) time including pivot scans;
solve costs O(r(c+1)+r rank ceil((c+1)/64)+c²) time and
O(r ceil((c+1)/64)+c ceil(c/64)) words plus O(r+c) bookkeeping.
These bounds include empty and rank-zero shapes.

Matrix-tree counting takes O(n³+m) time with prime modulus and
O(n³+n² log(mod+1)+m) otherwise, using O(n²) heap storage and O(1) call stack.
There is no recursion per vertex.

## Preconditions

Asserted with `ATL_ASSERT`: dimensions below 2^32, storage products fitting the
respective vector's max_size, rectangular initializer rows, valid indices, equal
addition shapes, matching product inner dimensions, square powers/determinants/
inverses, and `b.size()==a.rows()`. Output product storage must also fit. Inverse
augmentation requires n <= UINT32_MAX/2; solve requires columns < UINT32_MAX.
All augmented and result allocations, including the full null-space basis,
obey the same storage limits.

Documented-only: semiring laws (associative operations, commutative addition,
distributivity, additive zero annihilating multiplication), field laws, and valid
borrowed spans. Ordinary numeric-policy values and results must avoid the value
reserved for additive zero: they stay below `numeric_limits<T>::max()` for
min-plus and above `numeric_limits<T>::lowest()` for max-plus and max-min.
Max-min values are at most `numeric_limits<T>::max()`. Sentinel identities may
be used explicitly; max-min's maximum value is its multiplicative identity.
Min/max-plus sums must fit T without signed overflow and avoid their sentinel;
sentinel propagation does not clamp other sums. Floating policy values must not
be NaN. These domain restrictions are preconditions, not checked. Floating
elimination values and tolerance must be finite, with tolerance nonnegative.
Packed padding bits must stay zero.

Matrix-tree assertions require 1 <= n <= UINT32_MAX, root < n, endpoints
in [0,n), a positive modulus at most UINT64_MAX, and reduced storage
(n-1)² <= vector<Z>::max_size(). Modular arithmetic laws and a modulus valid
for Z are documented preconditions; exact modular arithmetic does not overflow
a host integer tree count, even when the unreduced count is enormous.

`matrix<bool>` is rejected: `vector<bool>` cannot provide the element references,
contiguous row spans and pointers promised by the matrix API. Use `bit_matrix`
for GF(2) (XOR/AND) arithmetic, or `matrix<uint8>` with a user-defined Boolean
OR/AND semiring for Boolean reachability.

## Measured performance

The race compares lazy reduction, Montgomery arithmetic, transposing the right
factor, 256-column tiles and conditional subtraction. Each sample measures one
operation including result allocation. Shapes and agreement checks live in
`benchmarks/nt/matrix.cpp`.

AMD EPYC-Milan (4 dedicated vCPU), x86-64 Linux,
GCC 15.2.0, RelWithDebInfo, assertions off, 2026-11-25.
Flags: `-O2 -g -DNDEBUG -std=c++23` (plain),
`-march=native -O2 -g -DNDEBUG -std=c++23` (native).
Minimum of the per-run means, milliseconds; 5 runs of 25 samples per row.

| contender | n=200 -O2 | n=300 -O2 | n=500 -O2 | n=200 native | n=300 native | n=500 native |
|---|---|---|---|---|---|---|
| library | 3.6 | 11.7 | 53.2 | 1.1 | 3.4 | 14.9 |
| by montgomery ikj | 9.9 | 33.5 | 153 | 9.7 | 31.8 | 146 |
| by montgomery transpose | 10.4 | 34.8 | 159 | 9.8 | 34 | 155 |
| by lazy transpose | 3.9 | 12.6 | 55.8 | 1.8 | 6 | 27.7 |
| by lazy tiles 256 | 3.7 | 12.6 | 57.3 | 0.91 | 3.3 | 15.2 |
| by lazy subtract | 5.4 | 17.9 | 81.6 | 1.3 | 4.4 | 20.4 |

Tiles lose n=500 in both modes (57.3/15.2 versus 53.2/14.9 ms), but
beat the library native at n=200 (0.91 versus 1.1 ms) and n=300
(3.3 versus 3.4 ms). Plain the library wins all three sizes; these
measurements do not establish a uniform winner.
The readable certifying oracle uses Montgomery arithmetic in i-k-j order.
The experimental implementations live in
`experimental/atl/experimental/nt/matrix_variants.hpp`.

Other operations (plain -O2 / -march=native):

AMD EPYC-Milan (4 dedicated vCPU), x86-64 Linux,
GCC 15.2.0, RelWithDebInfo, assertions off, 2026-11-25.
Flags: `-O2 -g -DNDEBUG -std=c++23` (plain),
`-march=native -O2 -g -DNDEBUG -std=c++23` (native).
Minimum of the per-run means, milliseconds; 5 runs of 25 samples per row.

| operation | -O2 | native |
|---|---|---|
| `power`, n=100, exp=1e18 | 40.4 | 10.4 |
| min-plus product, n=200 (`int64`) | 7.1 | 7 |
| `determinant` n=200 / n=500 | 3.2 / 49 | 3.2 / 47.4 |
| `determinant_any_modulus` n=200 / n=500 | 6.2 / 87.9 | 6 / 87.4 |
| `inverse` n=200 / n=500 | 13.5 / 220 | 13.9 / 216 |
| `bit_matrix` `solve_linear_system`, n=2000 | 24.7 | 24 |
| `count_spanning_trees`, n=500, m=10000 | 42.2 | 40.6 |

The matrix-tree row measures reduced-Laplacian construction and its modular
determinant on 10000 generated undirected edges at n=500. It uses the same
benchmark source and measurement setup; there is no alternate counting contender.

## Pitfalls and notes

Tolerance is absolute, so choose it for the scale of the input; floating rank
is numerical, and ill-conditioned inverses need independent residual checks.
A subnormal pivot's reciprocal can overflow even in a well-conditioned system
whose answer is finite. Floating determinant accumulation and other intermediate
operations can overflow or underflow even when the final determinant is representable.
Packed words have 64 bits even where size_t has 32. Modular products and
Euclidean determinants support 64-bit moduli using portable wide arithmetic.

## How it works

A generic i-k-j product calls the policy. Static modular values with modulus
above 1 and at most UINT32_MAX use plain residues and uint64 accumulators.
A batch contains at most `(UINT64_MAX-(p-1))/(p-1)²` products, keeping the
accumulator in range at each reduction boundary. Batches are capped by the
remaining inner dimension, including tiny moduli with very large safe batches.

Field elimination tracks pivot columns and swap parity. Unscaled forward
elimination preserves a diagonal product for determinants; Gauss-Jordan scales
pivots and clears their columns for inverses and solutions. Euclidean row
subtraction and swaps avoid modular inverses for arbitrary moduli. An initial
zero-quotient swap can increase a pivot. After a lower row is fully eliminated, a positive
pivot becomes the gcd of the incoming pair; every strict decrease at those
boundaries at least halves it, giving the logarithmic term in the bound.
Binary elimination replaces scaled row subtraction with whole-word XORs;
nonpivot columns generate the null-space basis.

Matrix-tree counting builds D-A with the root row and column omitted.
The undirected Laplacian counts both endpoint degrees and both adjacency
entries; directed out-arborescences use in-degrees and in-arborescences use
out-degrees. Loops cancel and are skipped. Kirchhoff's matrix-tree theorem
identifies the cofactor determinant with the desired count. The implementation
dispatches on primality to field elimination or Euclidean row reduction.

## See also

- [Graphs](graph.md)
- [Maximum flow](max-flow.md)
- [Power](power.md)
- [Modular arithmetic](modular-arithmetic.md)
- [Linear recurrences](linear-recurrence.md)
