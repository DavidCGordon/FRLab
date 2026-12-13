# Graded ANF

`BooleanANF` holds a polynomial over GF(2) in algebraic normal form as
**bitsets**: each monomial is the set of its variables, written as the bits of
one or more 64-bit words, so the product of two monomials is their OR and
divisibility is one AND. Small polynomials are a frozenset of Python ints;
large ones are `GradedANF`s, two numpy arrays in graded order, whose arithmetic
runs in compiled numba kernels, the same kernels a `BooleanANF` uses when it
is passed into a user's `numba.njit` function. None of this changes what a
`BooleanANF` reads as: `terms` is still a frozenset of frozensets of
variables, built when first read. This page states the layout and the
invariants every kernel relies on (§1–2), how `BooleanANF` sits on top of it
(§3), how `GroebnerEqStore` uses it (§4), and the measurements (§5).

```python
from FRLab.BooleanLogic import BooleanANF

f = BooleanANF([[0, 1], [2], []])       # x0 x1 + x2 + 1, as always
f + g, f * g, ~f, f.degree()            # bitset arithmetic, in Python or compiled

from numba import njit

@njit
def square(p):                          # a BooleanANF inside a compiled function
    return p * p
```

The arrays and kernels are usable directly, for code that wants the arrays:

```python
from FRLab.BooleanLogic.GradedANF import GradedANF, Variables

f = GradedANF([[0, 1], [2], []])        # x0 x1 + x2 + 1
f.terms, f.starts                       # the arrays below
names = Variables()                     # any hashable variables, numbered 0, 1, 2, ...
h = GradedANF.from_anf(BooleanANF([["k", 7], [("s", 3)]]), names)
```

Source: `src/FRLab/BooleanLogic/GradedANF.py` (arrays and kernels),
`src/FRLab/BooleanLogic/BooleanANF.py` (the tiers and variable forms),
`src/FRLab/BooleanLogic/NumbaANF.py` (the numba type), and the store in
`src/FRLab/Cryptanalysis/Components/EquationStores/GrobnerEqStore.py`. Tests:
`test/spec_tests/BooleanLogic/test_graded_anf.py`, `test_boolean_anf.py`,
`test_numba_anf.py`, and the store's tests under `test/spec_tests/Cryptanalysis/`.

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
| `normalize(rows)` | The polynomial a list of monomials sums to: a counting sort by degree, a sort within each degree (below), then each run of equal rows kept once if its length is odd | $`O(n \log n)`$ row comparisons |
| `add(a, a_starts, b, b_starts)` | The sum: each degree's rows merged, equal rows cancelling | $`O(\lvert a \rvert + \lvert b \rvert)`$ |
| `multiply(a, b)` | The product, by whichever of four methods it estimates cheapest (below): each pair's OR inserted into a sorted array; every OR `normalize`d; over the $`v`$ variables the operands use, one bit per monomial flipped by each pair; or the Möbius transform | the least of $`O(\lvert a \rvert \lvert b \rvert \log)`$, $`O(\lvert a \rvert \lvert b \rvert + 2^v)`$ and $`O(v \, 2^v)`$ |
| `mobius(bits, v)` | In place, the Möbius transform over GF(2) of a vector of $`2^v`$ bits: coefficients to truth table, and back (below) | $`O(v \, 2^v / 64)`$ |
| `multiply_monomial(terms, m)` | The product with one monomial: the rows disjoint from $`m`$ ORed with it in place, the rest ORed, `normalize`d and added (below) | $`O(n + k \log k)`$, $`k`$ rows meeting $`m`$ |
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

**Sorting within a degree.** `normalize` sorts in one of two ways, by
measurement (Zen 5; random monomials of degree 1 to 6, a third of them
repeated, as a product has):

| Rows | 1 word: merge sort of an index | 1 word: `np.sort` of the words | 3 words: merge sort of an index | 3 words: LSD, `argsort` per word |
|---|---|---|---|---|
| 133 | 2.6 µs | 3.3 µs | 2.9 µs | 6.1 µs |
| 1,333 | 23 µs | 14 µs | 28 µs | 88 µs |
| 13,333 | 767 µs | 407 µs | 964 µs | 1,471 µs |
| 133,333 | 11.2 ms | 5.4 ms | 14.9 ms | 22.2 ms |

So one-word rows (variables 0 to 63), from `SORT_WORDS_FROM` = 512 rows, are
moved into their degrees and sorted as plain words; everything else
merge-sorts an index of the rows, which moves no row until the end. Moving
wider rows during a merge sort, rather than an index, was slower still at
every size measured (21 ms at 133,333 rows of 3 words).

**Products: insertion or sort.** A product of $`p`$ pairs of monomials can
be built two ways: OR every pair into a list and `normalize` it, or keep the
product sorted as it grows, finding each OR's place by binary search (the
grading decides the degree; within it, $`\lceil \log_2 n \rceil`$ row
comparisons) and there either cancelling an equal row or inserting the OR.
The search is cheap; the cost of insertion is moving every row after the
place by one, which is $`O(p^2)`$ row moves in all. `move_rows` and
`move_items` do each move as one `llvm.memmove` of the block, the copy the
processor does fastest; written as a loop over the rows, the same insertion
was 8 to 17 times slower, because numba does not turn that loop into a
`memmove`. With `memmove`, insertion wins on small products and sorting on
large ones (Zen 5; random monomials of degree 1 to 3, times in µs):

| Pairs | 1 word: insert | 1 word: sort | 3 words: insert | 3 words: sort |
|---|---|---|---|---|
| 16 | 0.82 | 1.13 | 0.87 | 1.23 |
| 144 | 1.99 | 3.14 | 2.48 | 3.63 |
| 256 / 224 | 3.72 | 5.18 | 4.11 | 5.10 |
| 324 / 360 | 4.91 | 6.56 | 7.99 | 7.88 |
| 528 | 9.54 | 7.35 | 14.53 | 11.67 |
| 2,016 / 2,208 | 92.8 | 22.4 | 190 | 53.7 |

The crossover is near 450 pairs at one or two words and near 350 at three.

So `multiply` inserts while $`p \cdot (\text{words} + 1) \le`$
`INSERT_PAIR_WORDS` = 768, that is up to 384, 256 and 192 pairs at one, two
and three words, below the crossover at every width, and sorts above it. A tree of sorted blocks was slower than sorting at every size
measured.

**A sorted product is built in blocks.** Sorting all $`p`$ ORs at once
holds all of them, $`8 \cdot \text{words}`$ bytes each and about 24 more for
`normalize`'s index, however few survive: a product of 48 million pairs over
26 variables needed 1.15 GB for a result of 8 million monomials.
`_multiply_by_sorting` sorts the ORs of a block of $`f`$'s rows at a time,
`SORT_BLOCK_PAIRS` $`= 2^{20}`$ pairs or as many as the product so far has
monomials if that is more, and `add`s each block into the product. A block
holds at least as many ORs as the product it is added to has rows, so each
addition copies at most twice as many rows as its block has ORs; memory stays
within a few times the larger of a block and the result. On the products of
§5 the peak fell by 19% to 54% where most pairs survive and by 82% where few
do; one-word products took 3% to 9% longer, two-word ones 17% to 23% less.

**Building the product as it is formed.** A product is a stream of
single-monomial additions into the result, so the result can be a structure
that takes them one at a time, with a sort only of what survives. Two were
measured against sorting every OR (Zen 5; ns per pair; monomials of degree up
to 6):

- a mutable treap per degree, iterative, with 32-bit links and a free list
  that reuses the nodes of cancelled monomials, so it leaves nothing behind;
- an open-addressing hash table holding each distinct OR once with a parity
  bit, at most half full, whose odd entries are sorted at the end.

| Variables | Pairs | Rows in the result | Treap | Hash table | Sort every OR |
|---|---|---|---|---|---|
| 8 | 3,360 | 128 | 20.4 | 3.2 | 8.6 |
| 12 | 34,944 | 2,054 | 55.7 | 8.8 | 27.9 |
| 16 | 41,664 | 15,680 | 80.5 | 29.4 | 32.6 |
| 16 | 349,160 | 31,420 | 93.1 | 12.3 | 37.8 |
| 64 | 54,208 | 51,358 | 96.3 | 63.2 | 30.0 |
| 64 | 541,680 | 509,150 | 138.6 | 73.8 | 38.9 |
| 192 | 64,008 | 63,416 | 115.7 | 129.0 | 49.0 |

The treap is the slowest at every size, even with 128 rows that stay in L1:
each insertion descends about $`\log_2 r`$ levels of a result of $`r`$ rows,
each level a load that depends on the comparison before it and a branch the
processor cannot predict, and none of it vectorizes, where the OR loop of the
sort does. Its layout is also larger than the rows themselves: for one word,
20 bytes a monomial against 8. The hash table takes one probe a pair, and is
about 3 times faster than sorting when the result is under a tenth of the
pairs, as products over few variables are (an 8-bit register's equations are
over 8 state bits); sorting is up to 2.6 times faster when most pairs
survive. Neither is used: over the scenarios below, a dense method beat the
hash table wherever the hash table beat sorting, and the treap never won.

**Ordered structures, measured on one stream.** A product, and a sum read
only at the end, both toggle a stream of monomials into an accumulator that
is read back in graded order. On such streams (one word; ns per monomial),
every structure that keeps its contents in order as they arrive was slower
than collecting them and sorting:

| Stream | Length | Rows at the end | Sort | Hash table | Treap | AVL | B+, leaves of 128 | B+, leaves of 16, scanned |
|---|---|---|---|---|---|---|---|---|
| product, 8 variables | 1,728 | 126 | 7.9 | 2.8 | 17.6 | 18.1 | 31.9 | 34.0 |
| product, 16 variables | 134,680 | 26,706 | 37.7 | 18.2 | 75.6 | 69.7 | 63.3 | 55.4 |
| product, 64 variables | 302,356 | 282,126 | 37.3 | 76.3 | 113.6 | 103.1 | 75.4 | 113.8 |
| sum, 64 variables | 200,000 | 66,220 | 40.5 | 46.8 | 94.2 | 82.0 | 72.1 | 65.3 |

All are mutable, reuse freed space, and run as one loop with no calls taking
arrays. The trees are one per degree, as is the treap (a search tree whose
hashed priorities only balance it); the AVL tree is the shallower of the two
and no faster. The B+ variants hold sorted leaves of up to $`B`$ monomials,
shifted by `memmove` (plain loops were slower), under a sorted directory of
each leaf's first monomial; "scanned" counts a leaf's monomials before the
new one with a branch-free loop instead of a binary search. Each insertion in
every one of them is a chain of comparisons whose outcomes the processor
cannot predict, about 20 to 100 ns, where a sort streams. They pay only where
the order is needed between insertions.

**Over few variables, dense vectors.** If $`f`$ and $`g`$ use $`v`$ variables
in all, with mask $`\mu`$, the BMI2 instruction `pext` maps each monomial
to a $`v`$-bit index ($`m \mapsto \mathrm{pext}(m, \mu)`$) and `pdep` maps
it back, so a polynomial is a vector of $`2^v`$ coefficient bits and a sum is
an XOR of vectors. A product can toggle one parity byte per pair at that
index, with no search, in 0.4 to 2.1 ns a pair on the streams above. Or it
can use the Möbius transform $`M`$ over GF(2), which maps the coefficient
vector to the truth table and is its own inverse: the truth table of a
product is the AND of the truth tables, so $`fg = M(M(f) \wedge M(g))`$, at
$`O(v \, 2^v / 64)`$ word operations whatever the number of terms. Against
`multiply` (µs; random monomials of degree up to 6; the per-pair column
leaves out reading the rows back):

| Variables | Pairs | Rows in the result | `multiply` | Parity byte per pair | Möbius |
|---|---|---|---|---|---|
| 8 | 2,728 | 136 | 23.9 | 0.9 | 1.0 |
| 12 | 34,608 | 1,994 | 971.9 | 8.9 | 3.8 |
| 16 | 5,460 | 3,438 | 54.6 | 2.8 | 13.8 |
| 16 | 347,904 | 31,174 | 13,049 | 82.8 | 47.5 |
| 20 | 2,738,584 | 361,474 | 115,634 | 1,097.5 | 1,079.6 |
| 24 | 7,207,856 | 1,970,554 | 326,671 | 11,298 | 9,929 |

The table holds $`2^v`$ bits or bytes whatever the polynomial, so this fits
polynomials over a few dozen variables at most; the equations of a register
attack are over its state bits, 8 for the 8-bit CMPR. The transform and the
proof that it is its own inverse are in
[Algebraic Normal Form](../../theory/boolean-functions/Algebraic%20Normal%20Form.md).

In the kernels, the vector holds bits, not bytes: `_variable_masks` finds the
variables (one mask per word, so the indices work at any width),
`_multiply_dense` flips the bit at `ka | kb` for each pair, since `pext` of an
OR is the OR of the `pext`s, and `_multiply_mobius` runs `mobius` three times.
Both read the result back by walking the set bits in increasing index, which
is increasing order within each degree, and `pdep` each index to its
monomial. `pext` and `pdep` are the BMI2 instructions where the processor has
them, and loops over the mask's bits elsewhere (older x86, ARM); they run once
per monomial in and out, never per pair.

**How `multiply` chooses.** It estimates each method's time and runs the
cheapest, in nanoseconds: sorting 10 a pair below 8,192 pairs and 35 above
(insertion stands in for sorting below `INSERT_PAIR_WORDS`); the dense
product 400 to set up, 1 a pair, and 1.5 for each word of its vector of
$`2^v`$ bits; the Möbius product 500 to set up, 0.25 for each word in each of
its $`3v`$ passes, and the same 1.5 a word. The dense methods are considered
only up to `DENSE_VARIABLES` = 24 variables, a vector of 2 MB. Every method was
raced over 44 products (µs a product; Zen 5; best in bold):

| Scenario | Words | $`v`$ | Pairs | Rows in the result | Insert | Sort | Hash | Dense | Möbius | Best tree | `multiply` |
|---|---|---|---|---|---|---|---|---|---|---|---|
| few vars, deg<=v/2 | 1 | 6 | 16 | 12 | **0.9** | 1.2 | 1.6 | 1.1 | 1.1 | 1.5 | 1.0 |
| few vars, deg<=v/2 | 1 | 8 | 1,088 | 122 | 12.9 | 10.7 | 6.8 | 2.0 | **1.4** | 23.6 | 1.4 |
| few vars, deg<=v/2 | 1 | 12 | 81,224 | 2,068 | 10,563 | 2,258 | 2,870 | 35.7 | **6.3** | 3,895 | 5.2 |
| few vars, deg<=v/2 | 1 | 16 | 3,248 | 2,016 | 266 | 32.5 | 45.0 | **6.0** | 14.0 | 114 | 5.3 |
| few vars, deg<=v/2 | 1 | 16 | 5,574,296 | 32,772 | – | 199,681 | 312,478 | 1,893 | **81.0** | 309,877 | 64.4 |
| few vars, deg<=v/2 | 1 | 20 | 3,248 | 2,638 | 289 | 33.9 | 53.7 | **13.5** | 206 | 130 | 13.0 |
| few vars, deg<=v/2 | 1 | 20 | 8,761,344 | 511,574 | – | 386,035 | 317,306 | 4,001 | **1,741** | 664,103 | 1,481 |
| few vars, deg<=v/2 | 1 | 24 | 196,248 | 136,384 | – | 7,821 | 11,761 | **2,164** | 6,188 | 14,624 | 2,072 |
| few vars, deg<=v/2 | 1 | 24 | 10,594,496 | 3,470,644 | – | 522,894 | 659,957 | 17,181 | **15,320** | 1,001,500 | 13,060 |
| many vars, deg 1-4 | 1 | 40 | 154,980 | 130,672 | – | **5,767** | 12,613 | – | – | 11,156 | 5,821 |
| many vars, deg 1-4 | 1 | 64 | 2,085,132 | 1,852,780 | – | **84,640** | 183,636 | – | – | 172,883 | 85,154 |
| many vars, deg 1-4 | 3 | 130 | 2,474,320 | 2,389,534 | – | **219,526** | 987,186 | – | – | – | 221,662 |
| lopsided | 1 | 16 | 1,038 | 910 | 16.5 | 12.0 | 16.0 | **4.6** | 13.5 | 38.3 | 4.1 |
| lopsided | 1 | 16 | 4,016 | 2,006 | 281 | 40.4 | 66.2 | **7.5** | 15.4 | 136 | 6.5 |
| lopsided | 1 | 64 | 5,608 | 5,452 | 522 | **68.1** | 296 | – | – | 255 | 68.6 |
| linear x linear | 1 | 38 | 480 | 450 | **8.3** | 10.4 | 15.2 | – | – | 21.5 | 10.5 |
| linear x linear | 3 | 76 | 2,208 | 1,902 | 241 | **63.0** | 212 | – | – | – | 63.8 |
| dense random | 1 | 12 | 729,172 | 2,068 | – | 18,363 | 6,121 | 338 | **7.9** | 27,521 | 6.5 |
| few vars, 3 words | 3 | 12 | 25,564 | 1,984 | 5,279 | 1,671 | 1,813 | 15.6 | **7.4** | – | 7.6 |
| few vars, 3 words | 3 | 20 | 434,232 | 165,044 | – | 40,730 | 36,366 | **1,066** | 1,147 | – | 1,101 |

"Few vars" products have monomials of degree up to $`v/2`$, "many vars" of
degree 1 to 4, "lopsided" a factor of 1 to 28 terms against thousands, and
"dense random" about half of all $`2^v`$ monomials in each factor; the
variables of "3 words" products are spread over three words. "Best tree" is
the fastest of the treap, the AVL tree and the two B+ trees, one word only.
Insertion runs only where its moves stay affordable, the dense methods up to
28 variables; a dash marks the rest. Over all 44 products, `multiply` was at
most 1.27 times the fastest method and 1.03 times it on geometric average;
the tree and the hash table were fastest in none.

**A product with one monomial keeps most of the order.** Let $`m`$ be the
monomial. For rows $`t`$ and $`t'`$ disjoint from $`m`$,
$`\deg(t \vee m) = \deg t + \deg m`$, and the symmetric difference of
$`t \vee m`$ and $`t' \vee m`$ is that of $`t`$ and $`t'`$, since $`m`$ meets
neither. So the map $`t \mapsto t \vee m`$ keeps the graded order on the rows
disjoint from $`m`$, and keeps them distinct: those rows stay sorted with no
comparison, and `starts` shifts by $`\deg m`$. Only the rows that meet $`m`$
can collide with each other or with the rest; they are sorted on their own and
added to the first part with `add`. Against ORing every row and sorting them
all (times in µs):

| Rows | Words | Few rows meet $`m`$ | Sort all | Most rows meet $`m`$ | Sort all |
|---|---|---|---|---|---|
| 20 | 1 | 0.79 | 1.23 | 1.50 | 1.35 |
| 92 | 1 | 1.12 | 2.50 | 2.68 | 2.54 |
| 2,444 | 1 | 5.66 | 24.0 | 27.4 | 30.2 |
| 3,278 | 3 | 11.2 | 74.8 | 79.8 | 88.7 |

When few rows meet $`m`$ it is 1.5 to 6.7 times faster; when most do, it
costs up to a quarter more below 100 rows, for the extra `add`, and is about a
tenth faster from a few thousand rows.

**Rows are copied word by word.** Assigning a row as a slice
(`terms[k] = rows[i]`) makes numba build two array views and a general copy
between them; the inline `copy_row` is a loop over the row's words, plain
loads and stores. In `add`, the loop made a sum of two polynomials of 1,000
one-word rows 2.3 times faster (7.2 µs to 3.1 µs), and of 10,000 three-word
rows 1.9 times faster (74 µs to 40 µs). Every row copy in the kernels uses it.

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

**A reduction allocates once.** The polynomials a reduction works on are
small: in the 8-bit CMPR's Gröbner benchmark, 286,671 steps over 5,684 calls,
the remainder has a median of 38 rows and at most 107, and the product added
at a step a median of 5. Merging 38 rows takes tens of nanoseconds, so a step
was spent on fixed costs: the three to four arrays that `multiply_monomial`
and `add` allocate. `reduce_by` therefore keeps the remainder in one of two
buffers, its rows in graded order with each row's degree beside them, forms
each step's product in scratch buffers (the rows disjoint from $`q`$ in place,
the rest sorted, as in `multiply_monomial`), and merges product and remainder
into the other buffer. A step allocates only when the remainder outgrows the
buffers, which then double. On those calls the reduction took 101 ms, where
allocating each step took 218 ms. Finding the divisor is a scan of the leading
monomials, about 100 of them there, and costs 1.5 ms of the 101, so the scan
has no index.

The merges compare degree and row in the loop itself. Written as a helper
inlined into the merge, the same comparison made it 14 times slower
(1,510 ns against 110 ns to merge 40 rows with 12), though `compare_rows`
inlined into `add` costs nothing extra; the cause was not found.

## 3. `BooleanANF` on bitsets

**Two tiers, chosen by size.** A compiled kernel costs about 0.9 µs to call
from Python, whatever it does; a sum of two frozensets of a few ints costs
0.1 µs. So a `BooleanANF` of at most `SMALL_TERMS` = 32 monomials is a
frozenset of Python ints, one bitset per monomial, and a larger one is a
`GradedANF`. A sum of two small ANFs is a set symmetric difference, in C; a
product of two small ANFs forming at most `SMALL_PAIRS` = 128 pairs ORs each
pair in Python, cancelling repeats; anything larger converts its small operand
and runs the kernel. Every result goes into the tier its size chooses. The
thresholds are where the two meet (Zen 5, Python 3.15):

| Sum, terms each | Frozenset of ints | Graded kernel |
|---|---|---|
| 8 | 0.4 µs | 1.3 µs |
| 32 | 2.0 µs | 1.7 µs |
| 128 | 8.5 µs | 2.2 µs |

| Product, pairs | Python | Graded kernel |
|---|---|---|
| 16 | 0.9 µs | 1.6 µs |
| 64 | 4.0 µs | 2.4 µs |
| 1,024 | 64 µs | 17 µs |

The product limit sits above the crossover because small operands must first
be converted to arrays (about 2 µs each).

**Two forms of variable.** A bitset needs each variable to be an index. An
ANF whose variables are all ints from 0 to `INDEX_LIMIT - 1` (4,096, so a
bitset is at most 64 words) uses them as the indices themselves; any other ANF
indexes its variables in `_NAMES`, one `Variables` map shared by the whole
process, so any two such ANFs are over the same indices and combine directly.
The limit is what keeps a large int from costing its value in bits: as its
own index, the variable $`2^{40}`$ needed a bitset of $`2^{40}`$ bits, and
`BooleanANF([[2**40]])` ran out of memory after 32 s; named, it is one bit.
An operation between the two forms moves the int-form operand into `_NAMES`
first; a result whose remaining variables are all ints below the limit moves
back. `GradedANF` itself takes any non-negative int as an index, so
`GradedANF.from_anf` with no map still accepts large ints, and `to_anf`
names any index at or above the limit. So each polynomial has exactly one form,
and one tier (the size decides it): two ANFs are equal exactly when their
forms, tiers and bitsets are, and `==` and `hash` compare bitsets with no
conversion.

**What reads the same, and what does not.** `terms`, `len`, `in`, `str`,
`degree`, the JSON written for an ANF, and every result are as they were.
`terms` is built from the bitsets the first time it is read, and cached.
`to_BooleanFunction` now lists monomials in graded order (it listed them in
the frozensets' hash order). `from_BooleanFunction` evaluates the function
over ANFs directly, mapping its constants 0 and 1 as it reaches them, where it
used to copy the whole function to remap them first. An ANF is immutable, so
`copy` and `deepcopy` return it; it pickles as its `terms`, since `_NAMES`'
indices belong to one process.

**Inside `numba.njit`.** `NumbaANF.py` registers a numba type for
`BooleanANF`: its graded arrays and its form. A small ANF is converted to
arrays as it enters a compiled function, and a returned ANF takes its tier as
it leaves. Inside, `+` and `^`, `*` and `&`, `~`, `==`, `len` and `degree()`
call the kernels directly; a typed `List` of ANFs passes in like any other.
The map `_NAMES` lives in Python, so two ANFs of different forms that both
have variables cannot be combined inside a compiled function (a
`ValueError`); a constant has no variables and combines with either. Boxing
hands each array's reference to the returned ANF, and unboxing takes one; a
probe of 4,000 calls with numba's allocation statistics on left the count of
live allocations unchanged.

## 4. The Gröbner store on graded polynomials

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

## 5. Measurements

Median times, `python -m benchmarks run ... --budget 2` or `3`, on AMD Zen 5,
Windows, Python 3.15. Two baselines: the frozenset-of-frozensets `BooleanANF`
and Gröbner store at commit `f491e97`, and the graded store with that same
`BooleanANF` at commit `25a59a6`.

**The Gröbner store** (§4), against `f491e97`:

| Benchmark | Before | After | Change |
|---|---|---|---|
| `equations.reduce_nonlinear[groebner]` (8-bit CMPR) | 3.52 s | 338 ms | −90% |
| `equations.insert_equations[groebner_cmpr_8]` | 3.52 s | 336 ms | −90% |
| `attacks.raa[groebner]` | 1.30 s | 367 ms | −72% |
| `attacks.raa[split_groebner]` | 3.66 s | 413 ms | −89% |
| `attacks.faa[groebner]` | 75.3 ms | 70.2 ms | −7% |
| `attacks.faa[split_groebner]` | 80.2 ms | 70.9 ms | −12% |
| `attacks.cube_linear[groebner]` | 58.6 ms | 58.1 ms | ≈ |

**`BooleanANF` on bitsets** (§3), against `25a59a6`:

| Benchmark | Before | After | Change |
|---|---|---|---|
| `boolean.anf_arithmetic` (5 products, 8 sums) | 39.2 ms | 3.5 ms | −91% |
| `boolean.translate_anf[majority_11]` | 151 ms | 70.4 ms | −53% |
| `boolean.translate_anf[wide]` | 5.0 ms | 3.7 ms | −26% |
| `boolean.anf_equations[fibonacci_32]` | 142.5 ms | 92.8 ms | −35% |
| `boolean.anf_equations[tfunction_16]` | 14.1 ms | 6.7 ms | −52% |
| `boolean.annihilator_pairs[majority_7_gaussian]` | 124.6 ms | 54.0 ms | −57% |
| `boolean.annihilator_pairs[random_8_gaussian]` | 46.5 ms | 26.7 ms | −43% |
| `equations.generate_equations[substitution_cmpr_8]` | 128.1 ms | 74.9 ms | −42% |
| `equations.insert_equations[symbolic_cmpr_8]` | 71.3 ms | 47.2 ms | −34% |
| `equations.insert_equations[groebner_linear_32]` | 4.3 ms | 3.3 ms | −24% |
| `attacks.raa[lu]` | 147.9 ms | 104.0 ms | −30% |
| `attacks.faa[lu]` | 62.7 ms | 45.7 ms | −27% |
| `boolean.annihilator_pairs[random_8_sparse]` | 695.8 ms | 167.7 ms | −76% |
| `boolean.annihilator_pairs[majority_7_sparse]` | 26.3 ms | 11.2 ms | −57% |
| `serialization.anf_round_trip` | 54.3 ms | 34.2 ms | −37% |

The sparse annihilator and the Gröbner stores find leading monomials
(`lead_term`), which for an ANF over ints is now a read of the bitsets rather
than a `max` under a comparison function; JSON for an ANF over ints is written
and read from the bitsets directly. Of the 34 benchmarks compared, none was
slower.

On the operations alone, over random polynomials of up to 130 variables, the
graded kernels make a product 7 to 10 times faster than frozensets of
frozensets, a product with one monomial 2 to 4 times, the leading monomial 60
to 500 times, and a sum about the same.

**Insertion products, order-keeping monomial products and word-by-word row
copies** (§2), against `f8926d7`, the commit before them: the Gröbner store
gained most, as its reduction multiplies a basis element by a monomial at
every step. No benchmark of the 29 compared was slower.

| Benchmark | Before | After | Change |
|---|---|---|---|
| `equations.insert_equations[groebner_cmpr_8]` | 338.0 ms | 287.4 ms | −15% |
| `equations.reduce_nonlinear[groebner]` | 334.4 ms | 289.8 ms | −13% |
| `attacks.raa[groebner]` | 316.1 ms | 299.9 ms | −5% |
| `attacks.raa[split_groebner]` | 361.0 ms | 344.9 ms | −4% |
| `boolean.anf_arithmetic` | 2.7 ms | 2.5 ms | −6% |
| `boolean.annihilator_pairs[majority_7_gaussian]` | 53.8 ms | 50.6 ms | −6% |

**A reduction in reused buffers** (§2), against `257fcdb`, the commit before
it. No other benchmark of the 14 compared moved by more than 2%.

| Benchmark | Before | After | Change |
|---|---|---|---|
| `equations.insert_equations[groebner_cmpr_8]` | 284.5 ms | 166.5 ms | −41% |
| `equations.reduce_nonlinear[groebner]` | 285.3 ms | 166.2 ms | −42% |
| `attacks.raa[groebner]` | 302.6 ms | 283.9 ms | −6% |
| `attacks.raa[split_groebner]` | 345.9 ms | 325.4 ms | −6% |

**Growing sums.** A sum $`s = p_1 + \dots + p_K`$ formed one term at a time
re-merges all of $`s`$ at every step with `add`. Four ways of holding $`s`$
were compared, each computing the whole sum in one compiled call and reading
it back as sorted arrays (one word, monomials of degree 1 to 4, times in ms):

- *arrays*: `add` at every step, as now: each sum copies all of $`s`$;
- *persistent treap*: a treap per degree, with priorities a hash of the
  monomial; inserting or cancelling a monomial copies the nodes on its path
  and shares the rest with the previous version, so every version stays
  valid;
- *mutable treap*: the same, changed in place, which no value type can do,
  as a bound;
- *runs*: $`s`$ held as a short stack of immutable sorted arrays, largest at
  the bottom; a sum pushes the new term as an array, then merges the top two
  arrays while the top one is at least half the size of the one below. A row
  is copied each time its array is merged, about $`\log_2`$ of the number of
  rows times in all, and a new version shares every array it did not merge.

Both treaps descend and climb the path in one loop. An earlier recursive
version was 3 to 12 times slower, from the arrays each recursive call
passes.

| Sums | Rows each | Rows in $`s`$ | Arrays | Persistent treap | Mutable treap | Runs |
|---|---|---|---|---|---|---|
| 2,000 | 1 | 1,404 | 2.32 | 0.29 | 0.13 | 2.44 |
| 20,000 | 1 | 10,534 | 142.7 | 4.38 | 2.04 | 28.5 |
| 5,000 | 8 | 18,580 | 78.2 | 5.96 | 3.18 | 8.60 |
| 2,000 | 32 | 27,932 | 52.8 | 9.41 | 5.22 | 5.63 |
| 60 | 1,000 | 26,268 | 1.86 | 7.08 | 3.02 | 1.38 |
| 2 | 50,000 | 39,674 | 0.24 | 6.43 | 2.38 | 0.30 |

A treap's cost is per monomial added, whatever the size of the terms:
115 to 220 ns persistent, 40 to 100 ns mutable, a dependent memory read at
each of its $`O(\log n)`$ levels. Arrays cost a copy of $`s`$ per sum, about
1.4 ns a row, so they gain on the treap as terms grow larger and fewer: once a
term is about as large as $`s`$, copying both once is cheaper than inserting
one at a time. Of the three that keep every version valid, the persistent
treap is fastest up to 8 rows a term, runs from 32 rows, and with a few very
large terms arrays and runs. None of these is the representation yet.

**Dense products in `multiply`** (§2), against `875056d`, the commit before
them. Of the 54 benchmarks compared, three moved by more than 2%:

| Benchmark | Before | After | Change |
|---|---|---|---|
| `boolean.anf_arithmetic` | 2.5 ms | 561 µs | −78% |
| `boolean.graded_anf_arithmetic` | 2.5 ms | 487 µs | −80% |
| `boolean.translate_anf[majority_11]` | 66.4 ms | 60.9 ms | −8% |

The other 51 moved by 2% or less.

**Products sorted in blocks** (§2), against `de8308d`, the commit before
them: `multiply` on random monomials of degree 1 to the given bound over $`v`$
variables (more than 24, so every product is sorted), best of three, with
the growth of the process's peak working set during the calls. The results
were identical.

| Pairs | $`v`$ (words), degree | Result | Before | After | Peak before | Peak after |
|---|---|---|---|---|---|---|
| 3.5 million | 100 (2), ≤ 3 | 3.1 million | 318 ms | 246 ms | 187 MB | 151 MB |
| 9.8 million | 100 (2), ≤ 3 | 8.4 million | 1,053 ms | 873 ms | 516 MB | 406 MB |
| 23.8 million | 28 (1), ≤ 10 | 13.7 million | 1,189 ms | 1,259 ms | 710 MB | 330 MB |
| 32.2 million | 60 (1), ≤ 20 | 29.8 million | 1,599 ms | 1,741 ms | 1,232 MB | 717 MB |
| 48.0 million | 26 (1), ≤ 6 | 8.0 million | 2,242 ms | 2,309 ms | 1,153 MB | 213 MB |

**Inside `numba.njit`** (§3), the same loop run as Python and compiled, over
random ANFs:

| Loop | ANFs | Python | Compiled |
|---|---|---|---|
| $`\sum_i p_i^2`$ | 200 of 4 terms | 1.09 ms | 0.34 ms |
| $`\sum_i p_i^2`$ | 100 of 30 terms | 3.62 ms | 2.14 ms |
| $`\sum_i p_i^2`$ | 30 of 200 terms | 20.5 ms | 20.4 ms |

Compiling removes the per-operation dispatch, so it pays where operations are
many and small; on large polynomials the kernels dominate either way. A loop
that adds into one ever-growing sum, $`\sum_{i<j} p_i p_j`$, re-merges the
whole sum at every step in both, and takes the same time compiled.

**The first call in a process** loads each kernel's machine code from numba's
cache: about 25 ms once, seen in the benchmarks' first-call column.
