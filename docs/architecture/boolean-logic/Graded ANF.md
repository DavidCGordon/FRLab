# Graded ANF

`FRLab.BooleanLogic.GradedANF.GradedANF` holds a polynomial over GF(2) in
algebraic normal form as two numpy arrays, built for the operations Gröbner
bases and linearization repeat millions of times: sums, products, products
with one monomial, finding the leading monomial, and testing whether one
monomial divides another. `BooleanANF` holds the same polynomial as a
frozenset of frozensets, so every operation there hashes every monomial and
finding the leading monomial sorts. This page states the layout and the
invariants every kernel relies on, what each kernel computes, how
`GroebnerEqStore` uses it, and the measurements.

```python
from FRLab.BooleanLogic.GradedANF import GradedANF, Variables

f = GradedANF([[0, 1], [2], []])        # x0 x1 + x2 + 1
g = GradedANF.from_anf(anf)             # from a BooleanANF whose variables are ints
f + g, f * g, ~f, f.degree(), f.lead    # arithmetic; the lead is the last row
[0, 1] in f, f([1, 1, 0])               # membership, evaluation

names = Variables()                     # any hashable variables, numbered 0, 1, 2, ...
h = GradedANF.from_anf(BooleanANF([["k", 7], [("s", 3)]]), names)
h.to_anf(names)                         # back to the original variables
```

Source: `src/FRLab/BooleanLogic/GradedANF.py`; the store in
`src/FRLab/Cryptanalysis/Components/EquationStores/GrobnerEqStore.py`. Tests:
`test/spec_tests/BooleanLogic/test_graded_anf.py`, and the store's tests under
`test/spec_tests/Cryptanalysis/`.

## 1. The layout

**Monomials are bitsets.** In the Boolean ring $`x^2 = x`$, so a monomial is
exactly the set of its variables. With `words` 64-bit words, variable $`i`$ is
bit $`i \bmod 64`$ of word $`\lfloor i / 64 \rfloor`$. Then:

- the product of monomials $`m`$ and $`m'`$ is the bitwise OR $`m \vee m'`$;
- $`m`$ divides $`m'`$ exactly when $`m \wedge \lnot m' = 0`$, and the
  quotient is $`m' \wedge \lnot m`$;
- the degree of $`m`$ is the number of bits set, one `POPCNT` per word.

Variables must be contiguous indices for the bitsets to be short. A
`Variables` map gives the variables of a system, whatever they are, the indices
0, 1, 2, ... in the order they are first seen, so a system over `("k", 1000)`
and `("s", 3)` needs one word, not sixteen. Without a map, int variables are
used as the indices themselves.

**The order.** The monomials are the rows of `terms`, of shape
`(count, words)`, in increasing order of the key

```math
m \mapsto \bigl(\deg m,\ \textstyle\sum_w m_w \, 2^{64 w}\bigr),
```

the degree first and then the bitset read as one integer, word `words - 1`
most significant. For two monomials of the same degree, the larger integer is
the one containing the highest variable of their symmetric difference. This
is the order `GrobnerEqStore.monomial_compare` defines on sets: sort each
set's variables in decreasing order and compare the sequences
lexicographically. The first position where those sequences differ holds the
highest variable in exactly one of the sets, and that set is the larger. So
the **leading monomial is the last row**, read in constant time.

**The grading.** `starts` has length $`\deg f + 2`$, and the monomials of
degree $`d`$ are rows `starts[d]` to `starts[d + 1] - 1`: the graded arrays of
the design, one per degree, laid out one after another in one allocation. The
zero polynomial has no rows and `starts == [0]`; the constant 1 has one row of
zeros and `starts == [0, 1]`.

**Invariants.** Every kernel takes and returns arrays with:

1. rows strictly increasing in the order above, so no monomial repeats;
2. `starts` exactly the degree boundaries of the rows, with the top degree
   nonempty (a sum that cancels its highest degrees trims them);
3. every array C-contiguous, `terms` of dtype `uint64`, `starts` of `int64`.

Two arrays of different widths can hold the same polynomial, with zero words
on top. `==` and `hash` ignore the extra words, and the arithmetic operators
widen the narrower operand first; the numba kernels themselves take operands
of equal width.

A `GradedANF` never changes its arrays after it is built, so `copy` and
`deepcopy` return the polynomial itself.

## 2. The kernels

Each is a `numba.njit` function on the arrays, cached to disk, so it can be
called from a user's own `@njit` function as well as through the class. That
is how an attack's inner loop can be written in numba on top of them; the
test `test_the_kernels_run_inside_a_users_numba_function` does it.

| Kernel | Computes | Cost |
|---|---|---|
| `normalize(rows)` | The polynomial a list of monomials sums to: a counting sort by degree, a merge sort within each degree, then each run of equal rows kept once if its length is odd | $`O(n \log n)`$ row comparisons |
| `add(a, a_starts, b, b_starts)` | The sum: each degree's rows merged, equal rows cancelling | $`O(\lvert a \rvert + \lvert b \rvert)`$ |
| `multiply(a, b)` | The product: every pair ORed, then `normalize` | $`O(\lvert a \rvert \lvert b \rvert \log)`$ |
| `multiply_monomial(terms, m)` | The product with one monomial: each row ORed with $`m`$, then `normalize` (rows can collide, as $`x_0 \cdot (x_0 + x_1 x_0)`$ shows) | $`O(n \log n)`$ |
| `find(terms, starts, m)` | The row of $`m`$, or $`-1`$: a binary search inside degree $`\deg m`$ only | $`O(\log n)`$ |
| `evaluate(terms, point)` | The value where the variables in the bitset `point` are 1: the parity of the rows with no bit outside `point` | $`O(n)`$ |
| `assign(terms, zeros, ones)` | The polynomial with the variables in `zeros` set to 0 and those in `ones` set to 1: rows meeting `zeros` dropped, `ones` cleared from the rest, then `normalize` | $`O(n \log n)`$ |
| `assign_each(rows, offsets, zeros, ones)` | `assign` on each polynomial of a list held as one array (below) | one call for the list |
| `reduce_by(terms, starts, rows, offsets, leads)` | Top reduction by a list of polynomials (below) | one call for the whole reduction |

The searches are binary searches on sorted arrays rather than a tree laid out
in an array: a sorted array is the in-order layout of a balanced binary search
tree, and it is the layout `add` merges and `normalize` produces, so no
conversion is needed between them. Within one degree the search has
$`\lceil \log_2 n \rceil`$ steps of `words` comparisons each, and no hash.

**A list of polynomials as one array.** `reduce_by` and `assign_each` take a
list of polynomials as `rows`, their `terms` concatenated, and `offsets`, with
polynomial $`i`$ the rows `offsets[i]` to `offsets[i + 1] - 1`. A basis of any
size is then three arrays, and one compiled call can walk all of it.

**Top reduction.** `reduce_by` repeats, while the polynomial's leading monomial
$`m`$ has degree at least 1: take the first $`i`$ whose leading monomial
$`l_i`$ (row $`i`$ of `leads`) divides $`m`$, and add
$`q \cdot g_i`$, where $`q = m \wedge \lnot l_i`$. Since $`q \vee l_i = m`$, the
product contains $`m`$ and the sum cancels it. Every other monomial of the
product is $`q \vee t`$ for a monomial $`t < l_i`$ of $`g_i`$, and lies below
$`m`$:

- if $`\deg t < \deg l_i`$, or $`q`$ meets $`t`$, then
  $`\deg(q \vee t) < \deg q + \deg l_i = \deg m`$ ($`q`$ and $`l_i`$ are
  disjoint);
- otherwise $`q \vee t`$ and $`m`$ have the same degree, and since $`q`$ meets
  neither $`t`$ nor $`l_i`$, their symmetric difference is that of $`t`$ and
  $`l_i`$, so they compare as $`t`$ and $`l_i`$ do.

So the leading monomial strictly decreases, and the loop ends: when no
$`l_i`$ divides $`m`$, or when the polynomial is 0 or 1.
A constant is not reduced: the store reads a remainder of 1 as an
inconsistency.

## 3. The Gröbner store on graded polynomials

`GroebnerEqStore` holds its basis as `GradedANF`s, its variables (state bit
indices) as the bitset indices, and its leading monomials as Python ints
holding the same bitsets, so the order on them is `(m.bit_count(), m)`. Its
public surface did not change: `equations` reads the basis as `BooleanANF`s,
`lead_terms` as frozensets, `reduce` and `syzygy` take and return `BooleanANF`s
(and `reduce` also takes a `GradedANF`), and the adapters and solvers in
`Components_Architecture.md` see the same store.

**The same basis as before, in the same order.** The store inserts each new
basis element with `bisect.bisect` on its list of leading monomials, and when
those were frozensets, `<` was proper inclusion, not the monomial order: the
list is not sorted for that comparison, and the binary search lands where its
probes happen to lead. Which basis element reduces a monomial first depends
on that position, so the store repeats the search exactly, on ints, with
$`a < b`$ read as $`a \wedge b = a`$ and $`a \neq b`$ (`_bisect`). The queue's
order is likewise the old one: smaller degree first, then the smaller
integer, with ties popping as before. A probe comparing the store against the
`BooleanANF` version on random overdetermined quadratic systems of 6 to 66
variables found the same basis, leading monomials, solved variables and
errors in every trial.

**The mirror.** For `reduce_by` the basis is also held as one array
(`_mirror`): the rows, offsets and leading monomials above. A new basis element
is spliced into it; a simplification or a widening discards it, and the next
reduction rebuilds it.

**Width.** Every polynomial in the store has the width of the highest
variable it has seen, solved or not; a new variable beyond it widens the whole
store.

**Unit propagation.** After a basis element of degree at most 1 joins, the
store reduces each unknown variable $`x_v`$ and records those that reduce to a
constant. Reduction leaves $`x_v`$ unchanged unless some leading monomial
divides it, and the only nonconstant monomial dividing $`x_v`$ is $`x_v`$
itself, so only variables that are some element's leading monomial are tried.

**Simplification.** When variables are solved, `_simplify` substitutes their
values into the whole basis with one `assign_each` call, drops zeros and
repeats, and puts $`x_v + c`$ for each solved variable first, as before.

## 4. Measurements

Median times, `python -m benchmarks run ... --budget 3`, against the
`BooleanANF` versions at commit `f491e97` (the same benchmarks, the same
machine: AMD Zen 5, Windows, Python 3.15).

| Benchmark | `BooleanANF` | `GradedANF` | Change |
|---|---|---|---|
| `boolean.anf_arithmetic` / `graded_anf_arithmetic` (5 products, 8 sums) | 39.4 ms | 3.4 ms | 11.6× |
| `equations.reduce_nonlinear[groebner]` (8-bit CMPR) | 3.52 s | 338 ms | −90% |
| `equations.insert_equations[groebner_cmpr_8]` | 3.52 s | 336 ms | −90% |
| `attacks.raa[groebner]` | 1.30 s | 367 ms | −72% |
| `attacks.raa[split_groebner]` | 3.66 s | 413 ms | −89% |
| `attacks.faa[groebner]` | 75.3 ms | 70.2 ms | −7% |
| `attacks.faa[split_groebner]` | 80.2 ms | 70.9 ms | −12% |
| `attacks.cube_linear[groebner]` | 58.6 ms | 58.1 ms | ≈ |
| `equations.insert_equations[groebner_linear_32]` | 3.4 ms | 4.4 ms | +27% |
| `equations.solve_linear[groebner]` | 6.1 ms | 7.0 ms | +15% |

On the operations alone, over random polynomials of up to 130 variables, a
product is 7 to 10 times faster, a product with one monomial 2 to 4 times, the
leading monomial 60 to 500 times, and a sum about the same.

Two costs remain:

- **Small linear systems.** Each compiled call costs about a microsecond to
  dispatch from Python. A linear system of 32 variables reduces in a few
  dozen steps, each of which the `BooleanANF` version did in about the same
  time in Python, so the dispatch is not repaid there: about 1 ms in all.
- **The first call in a process** loads each kernel's machine code from
  numba's cache: about 25 ms once, seen in the benchmarks' first-call column.
