# Graded ANF

`BooleanANF` holds a polynomial over GF(2) in algebraic normal form as
**bitsets**: each monomial is the set of its variables, written as the bits of
one or more 64-bit words, so the product of two monomials is their OR and
divisibility is one AND. Small polynomials are a frozenset of Python ints
(or, over variables that are not small ints, of frozensets); large ones are
the arrays of a `GradedANF`, two numpy arrays in graded order, over a space of
the polynomial's own variables, whose arithmetic runs in compiled numba kernels,
the same kernels a `BooleanANF` uses when it is passed into a user's
`numba.njit` function. The kernels release the GIL, and
`FRLab.set_num_threads(n)` lets one large product run on `n` threads (§2,
§3). None of this shows in what a
`BooleanANF` reads as: `terms`, `monomials()` and a loop over the polynomial
give the monomials as tuples of variables in graded order, and `frozensets()`
gives them as a frozenset of frozensets, all keeping nothing;
`materialize()` keeps a form to look monomials up in, a table of bitsets or
that frozenset of frozensets (§3). This page states the layout and the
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
`src/FRLab/BooleanLogic/NumbaANF.py` (the numba type),
`src/FRLab/Threads.py` (the number of threads), and the store in
`src/FRLab/Cryptanalysis/Components/EquationStores/GrobnerEqStore.py`. Tests:
`test/spec_tests/BooleanLogic/test_graded_anf.py`, `test_boolean_anf.py`,
`test_numba_anf.py`, `test/spec_tests/test_threads.py`, and the store's tests
under `test/spec_tests/Cryptanalysis/`.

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

**A space of its own.** Arrays may instead be read over a *space*: a sorted
array of keys, bit $`i`$ of a row standing for the variable with key
`space[i]`. A space is *compact* when every key is used by some row; a
`BooleanANF` keeps every large polynomial over its compact space (§3), so its
width is the number of variables it uses. Two polynomials over different
spaces are combined over the union of the two (`aligned`), each renumbered by
`remap`, which moves bit $`i`$ to the position of `space[i]` in the union.
That renumbering keeps the order. It is increasing, so it keeps the degree of
every row, and for two rows of one degree it maps the highest variable of
their symmetric difference to the highest variable of their images'
symmetric difference, which decides the comparison on both sides. So the
rows of a polynomial stay sorted, and its `starts` stay as they are, when its
space grows to a union or shrinks to what it uses (`compact`).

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
| `multiply(a, b)` | The product, by whichever of four methods it estimates cheapest (below): each pair's OR inserted into a sorted array; every OR `normalize`d; over the $`v`$ variables the operands use, one bit per monomial flipped by each pair; or the Möbius transform. Over too many variables for a vector, possibly by parts: a dense core in a vector and the rest sorted (below) | the least of $`O(\lvert a \rvert \lvert b \rvert \log)`$, $`O(\lvert a \rvert \lvert b \rvert + 2^v)`$ and $`O(v \, 2^v)`$ |
| `mobius(bits, v)` | In place, the Möbius transform over GF(2) of a vector of $`2^v`$ bits: coefficients to truth table, and back (below) | $`O(v \, 2^v / 64)`$ |
| `multiply_monomial(terms, m)` | The product with one monomial: the rows disjoint from $`m`$ ORed with it in place, the rest ORed, `normalize`d and added (below) | $`O(n + k \log k)`$, $`k`$ rows meeting $`m`$ |
| `by_highest(terms)` | The rows grouped by highest variable, the lowest first, each group in the order it had, and where each group starts: a counting sort | $`O(n)`$ |
| `pieces_by_highest(a_offsets, b_offsets, pairs_each)` | The sub-products a product is cut into for threads (below): for each, a range of each operand's grouped rows, and the chunk of the product it belongs to | $`O(\text{variables} + \text{pieces})`$ |
| `place(terms, part, part_starts, at)` | A chunk's rows copied into the product's array, those of degree $`d`$ from row `at[d]` on; returns the OR of the rows | $`O(n)`$ |
| `multiply_on_threads(a, b, pool, threads)`, `spaced_multiply_on_threads` | The product, its sub-products multiplied, added and placed on a pool's threads (below). These two are Python functions that call the kernels; over `DENSE_VARIABLES` variables or fewer the second calls `multiply` on one thread | `multiply` on each piece, about $`\log_2`$ of a chunk's pieces merges of its rows, and one copy, on the threads; each chunk's last merge is one thread's |
| `find(terms, starts, m)` | The row of $`m`$, or $`-1`$: a binary search inside degree $`\deg m`$ only | $`O(\log n)`$ |
| `evaluate(terms, point)` | The value where the variables in the bitset `point` are 1: the parity of the rows with no bit outside `point` | $`O(n)`$ |
| `assign(terms, zeros, ones)` | The polynomial with the variables in `zeros` set to 0 and those in `ones` set to 1: rows meeting `zeros` dropped, `ones` cleared from the rest, then `normalize` | $`O(n \log n)`$ |
| `assign_each(rows, offsets, zeros, ones)` | `assign` on each polynomial of a list held as one array (below) | one call for the list |
| `reduce_by(terms, starts, rows, offsets, leads)` | Top reduction by a list of polynomials (below) | one call for the whole reduction |
| `remap(terms, positions, words)` | Each row with bit $`i`$ moved to bit `positions[i]`; increasing positions keep the order (§1) | $`O(n \deg)`$ |
| `union_space(a, b)` | The sorted union of two spaces, and where each key of either lands in it | $`O(\lvert a \rvert + \lvert b \rvert)`$ |
| `compact(terms, space)` | The rows over only the variables they use, and those keys; the rows as they are if every key is used | $`O(n \cdot \text{words})`$ |
| `aligned(a, a_space, b, b_space)` | Both polynomials over the union of their spaces; one whose space is the union, at the union's width, is not copied | $`O((\lvert a \rvert + \lvert b \rvert) \deg)`$, none if the spaces are equal |
| `spaced_add`, `spaced_multiply` | `aligned`, then `add` or `multiply` (`multiply_monomial` for a one-row operand), then `compact`: the sum or product over its compact space, in one call. A sum in which nothing cancelled uses every variable of the union, and is not scanned | as `add`, `multiply` |
| `spaced_add_rows`, `spaced_multiply_rows` (`terms, starts, space, rows`) | The sum or product of a polynomial over its space with a few monomials given as rows whose bit $`i`$ is key $`i`$, in any order. Only the rows are renumbered, each key found in `space` by binary search; if one is missing, the rows become a polynomial and the kernels above take over | as `add`, `multiply`, plus $`O(k \deg \log \lvert \text{space} \rvert)`$ for $`k`$ rows |
| `spaced_from_keys(keys, lengths)` | The polynomial of monomials given as runs of keys: the space found (below), rows built, `normalize`d, `compact`ed | $`O(k + n \log n)`$, $`k`$ keys |
| `spaced_from_rows(rows)` | Rows whose bit $`i`$ is key $`i`$, in any order, as a polynomial over its compact space | as `normalize` |
| `spaced_find(terms, starts, space, keys)` | Whether the monomial whose variables have the keys `keys` is a row: each key found in `space` by binary search, then `find` | $`O(\deg \log \lvert \text{space} \rvert + \log n)`$ |
| `keys_of(terms, space)` | Every row's keys, increasing, one row after another, with the offsets of each row | $`O(n \deg)`$ |

The searches are binary searches on sorted arrays rather than a tree laid out
in an array: a sorted array is the in-order layout of a balanced binary search
tree, and it is the layout `add` merges and `normalize` produces, so no
conversion is needed between them. Within one degree the search has
$`\lceil \log_2 n \rceil`$ steps of `words` comparisons each, and no hash.

**Sorting within a degree.** `normalize` sorts in one of three ways, by
measurement (Zen 5; random monomials of degree 1 to 6, a third of them
repeated, as a product has):

| Rows | 1 word: merge sort of an index | 1 word: `np.sort` of the words | 3 words: merge sort of an index | 3 words: LSD, `argsort` per word |
|---|---|---|---|---|
| 133 | 2.6 µs | 3.3 µs | 2.9 µs | 6.1 µs |
| 1,333 | 23 µs | 14 µs | 28 µs | 88 µs |
| 13,333 | 767 µs | 407 µs | 964 µs | 1,471 µs |
| 133,333 | 11.2 ms | 5.4 ms | 14.9 ms | 22.2 ms |

So one-word rows (variables 0 to 63), from `SORT_WORDS_FROM` = 512 rows, are
moved into their degrees and sorted as plain words. Moving wider rows during
a merge sort, rather than an index, was slower still at every size measured
(21 ms at 133,333 rows of 3 words).

Wider rows of low degree are sorted as one word each. A row of degree $`d`$
over `words` words has $`d`$ variables at positions below $`64 \cdot
\text{words}`$, each written in $`b = \lceil \log_2 (64 \cdot \text{words})
\rceil`$ bits; `_packed` lays them side by side in one word, the highest
position in the most significant bits. Two rows of one degree compare as
these words do: the words first differ, from the top, at the highest
variable that only one of the rows has, which is the comparison of §1. So
when $`d \, b \le 64`$ and the degree has `PACK_ROWS_FROM` = 128 rows or
more, the words are sorted with `np.sort`, a word occurring an odd number of
times is kept, and each kept word is unpacked into its row; no index is
carried, since the word is the row. Over 128 variables that covers degrees
up to 9, over 4,096 up to 5. The other degrees, and those with fewer rows,
merge-sort an index of the rows, which moves no row until the end. On the
workload above:

| Rows | 3 words: merge sort of an index | 3 words: packed | 5 words: merge sort of an index | 5 words: packed |
|---|---|---|---|---|
| 133 | 3.6 µs | 3.6 µs | 2.7 µs | 2.8 µs |
| 1,333 | 34 µs | 23 µs | 26 µs | 16 µs |
| 13,333 | 1,100 µs | 573 µs | 1,245 µs | 689 µs |
| 133,333 | 14.1 ms | 6.5 ms | 16.2 ms | 9.3 ms |

**One numba sort.** The kernels call a single sort of numba's, `np.sort` of
`uint64` words, in `normalize`; they call neither `np.argsort` nor
`np.unique` (which sorts), and whatever else is sorted is sorted by code in
this module (`_sorted_distinct`, the merge sort of `normalize`). The reason
is a fault that was seen, not a preference. Numba compiles a sort from
closures made for the call, and the symbol name of each compiled closure
carries a counter of the process that compiled it, beside the closure's name
and argument types; `run_quicksort` for an `int64` array was `...B3v77...` in
one cached kernel and `...B4v160...` in another. Each cached kernel is a
library of its own, compiled by whichever process first needed it, so two
libraries can define one symbol differently, and a process that loaded two
such libraries ran the first one's definition from both. `spaced_from_keys` called `np.unique` on `int64` keys
(a value sort), and `_core`, inside `multiply`, called `np.argsort` on
`int64` counts (an index sort): two different closures with one name and
one argument type. With the caches as they then stood, a process that
loaded `spaced_multiply` first ran its index sort inside `np.unique`:
`spaced_from_keys` returned the space `[2, 2, 5000]` for keys whose
distinct values were `[0, 1, 2, 5000]`, where the same kernel in a process
that had loaded nothing else, and the same source compiled afresh, both
returned the latter. Whether two libraries collide depends on the counters
of the processes that compiled them, so a test run can pass with one cache
and fail with the next. Two call sites of one sort on one element type name
the same closure and the same code, so they cannot differ; that is the
state the kernels are kept in, and
`test_the_kernels_call_one_numba_sort` checks it.

**The space of a list of keys.** `spaced_from_keys` needs each key's
position among the distinct keys. When the keys lie in a range not much
longer than their number (`span <= 4 * count + 4096`: int variables, or
names first seen together), a table over the range marks the keys present
and a running count turns the marks into positions (`_ranked_in_range`).
Otherwise (ints and names mixed, or a few very large ints) the distinct
keys are few among many occurrences, and sorting every occurrence would
cost most of the call. `_ranked_far_apart` keeps a table of $`2^{12}`$
slots holding the key last seen at each, a key's slot being the top 12 bits
of its product with an odd constant. A first pass keeps each
key not found at its slot; what is kept holds every distinct key, a few more
than once, and is sorted and stripped of repeats by `_sorted_distinct`. A
second pass finds each key's position by binary search the first time it is
met at its slot and reads it from the slot after that. The product spreads
keys that share their low bits: with the low 12 bits as the slot, the int
$`i`$ and the name with index $`i + 1`$ (key $`2^{61} + i`$) shared one and
kept replacing each other, and the step took 4.5 ms for 50,000 lists over
128 ints and 128 tuples, where it now takes 0.1 ms.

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
monomials if that is more, and `add`s each block into the product. A block is
a whole number of $`f`$'s rows, so to within one row of $`f`$ it holds at least
as many ORs as the product it is added to has rows, and each addition copies
about twice as many rows as its block has ORs at most; memory stays within a
few times the larger of a block and the result. On the products of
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
raced over 44 products, 20 of which are listed here (µs a product; Zen 5; best
in bold):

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

**Products by parts.** Over more than `DENSE_VARIABLES` variables no vector
holds the product, but many of its pairs may lie among a few variables: the
equations of a register attack are dense in its state bits and sparse in the
rest. Write $`f = f_1 + f_2`$ and $`g = g_1 + g_2`$, with $`f_1, g_1`$ the
monomials inside a core $`C`$ of at most `CORE_VARIABLES` (= 24) variables;
then by distributivity
$`fg = f_1 g_1 + f_1 g_2 + f_2 g_1 + f_2 g_2`$, and $`f_1 g_1`$ is a product
over at most 24 variables, which a vector can take. `multiply` takes $`C`$ to
be the variables in the most monomials of $`f`$ and $`g`$ (`_core`: the
variable in the most, 24 times over), splits the rows, and computes each of
the four products by whichever method is cheapest for it (`_multiply_whole`),
adding them with `add`. It decides whether to split by estimating the vector
product plus sorting the other $`\lvert f \rvert \lvert g \rvert - \lvert f_1 \rvert \lvert g_1 \rvert`$
pairs plus 3 ns a row to add the four parts, and splits when that is less
than sorting every pair, from `SPLIT_FROM_PAIRS` $`= 2^{14}`$ pairs. Against
the whole product (each factor random monomials drawn over the core
variables, degree up to 6 or 8, and a tail of degree 1 to 3 over 128 to 300
other variables; monomials drawn per factor, before repeats cancel; ms):

| Core variables | Core monomials | Tail monomials | Whole | `multiply` |
|---|---|---|---|---|
| 12 | 600 | 400 | 29.0 | 21.9 |
| 16 | 2,000 | 300 | 237.3 | 55.7 |
| 20 | 3,000 | 200 | 481.8 | 67.1 |
| 24 | 3,000 | 300 | 483.2 | 113.7 |
| 12 | 200 | 2,000 | 201.4 | 199.8 |
| none | 0 | 1,000 | 28.7 | 29.4 |
| 30 | 2,000 | 0 | 57.5 | 50.9 |

Where the core holds most of the pairs the product is 4 to 7 times faster;
where it holds few, or there is no core, the estimate keeps the whole
product.

**A hash table, where pairs cancel.** Toggling each OR into an open-addressing
table, with only the survivors sorted, wins over sorting when most pairs
cancel. Over more than 24 variables, though, most pairs survive even at high
degree, and the table lost to `multiply` in every product measured: over 26
to 40 variables with factors of degree 3 to 16, 4 to 15 million pairs of which
53% to 99% survived, it took 1.4 to 1.8 times as long. Where most pairs do
cancel, the operands use few variables, and the vector methods are 10 to 100
times faster than either. So no product uses a table.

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

**Products on threads.** Every kernel is compiled with `nogil=True`, so
kernels called from different Python threads run at the same time.
`multiply_on_threads` puts one product on several threads, cutting it by
distributivity into *chunks*, defined below, whose results are never added
to each other.

Let the *slot* of a monomial be one more than the index of its highest
variable, and 0 for the constant monomial. Write $`f_{[u,v)}`$ for the sum of
the monomials of $`f`$ whose slot is in $`[u, v)`$, and $`f_{<v}`$ for
$`f_{[0,v)}`$. The product of two monomials is their union, whose slot is the
larger of their two slots. So the product of a pair $`(s, t)`$ has its slot in
$`[u, v)`$ exactly when the larger slot is in $`[u, v)`$: either $`s`$ is in
$`[u, v)`$ and $`t`$ is below $`v`$, or $`s`$ is below $`u`$ and $`t`$ is in
$`[u, v)`$, and no pair is in both cases. Summing the pairs of each case,

```math
(fg)_{[u,v)} = f_{[u,v)}\, g_{<v} + f_{<u}\, g_{[u,v)} .
```

The slots are cut into consecutive runs $`[u, v)`$, and the right-hand side
for one run is a *chunk* of the product. Two facts make the chunks
independent of each other:

- Equal monomials have equal slots, so no monomial of one chunk cancels a
  monomial of another: the chunks are never added to each other.
- Within one degree the order of §1 compares rows as integers, the highest
  word first, so of two rows the one with the higher highest variable is the
  later. Each degree of $`fg`$ is therefore that degree's rows of the first
  chunk, then of the second, and so on. Once every chunk's `starts` is known,
  so is the row at which each degree of each chunk begins, and `place` copies
  a chunk there with no comparison; the chunks' places are disjoint, so the
  copies run on separate threads.

`by_highest` groups each operand's rows by slot, so that $`f_{[u,v)}`$ and
$`f_{<v}`$ are slices of one array and each of a chunk's two products is a
rectangle of pairs. `pieces_by_highest` extends each run until it holds
`pairs_each` pairs (a single slot may hold more, and is not divided), and
cuts a rectangle of more pairs than that into slices of about `pairs_each`,
along the operand with more rows. These are the *pieces*. `pairs_each` is the
number of pairs divided by `PIECES_PER_THREAD` (= 4) times the number of
threads, so that a thread that finishes early has more to take, and at least
`PIECE_PAIRS` ($`2^{14}`$), since handing a piece to a thread costs about
what 1,000 pairs do. Each piece is one call of `multiply`, which chooses its
method for that piece. `multiply` does not need its operands' rows in graded
order, which the grouped rows are not: each method's result depends only on
which rows each operand holds. Insertion and sorting form the ORs of the
pairs and put them in order themselves; the dense vector has a bit flipped
at each pair's OR; the Möbius method starts from a vector of each operand
with a bit flipped for each of its rows; and the split by parts counts the
rows each variable is in and tests each row on its own
(`test_a_product_does_not_depend_on_the_order_of_its_operands_rows` runs
each on shuffled rows). The
pieces of one chunk are added with `add`, in pairs, then the sums in pairs,
until the chunk has one; each round of sums runs on the pool, all chunks'
together.

Cutting one operand into slices and adding the slices' products, without
regard to slots, was measured first: 3,000 by 3,000 monomials took 260 ms on
one thread and 89 ms at best on 8 to 16, although the sub-products alone
took 25 ms on 16. There every monomial of the product passes through every
round of sums, and the last round is one thread merging the whole product.
By slots, the same product takes 53 ms on 16 threads and 42 ms on 32 (§5).

The worst case is two operands whose monomials mostly share a highest
variable: most pairs then fall in one chunk, whose pieces are added as in the
first scheme. With every monomial of both operands containing the highest
variable, a product of 1,954,304 pairs takes 109 ms on one thread and 49 to
55 ms on 8 to 32. The chunk sums and the assembled product are both held
while the rows are placed, twice the product's size. The peak measured on
threads was about 1% above that on one thread at most, where it was three
times the product's size (§5).

Only products are cut. A sum is one merging pass (measured: 1.0 ms for two
polynomials of 100,000 monomials, §5), and a product with a single monomial already keeps most
of the order (above); both stay on one thread.

**Rows are copied word by word.** Assigning a row as a slice
(`terms[k] = rows[i]`) makes numba build two array views and a general copy
between them; the inline `copy_row` is a loop over the row's words, plain
loads and stores. In `add`, the loop made a sum of two polynomials of 1,000
one-word rows 2.3 times faster (7.2 µs to 3.1 µs), and of 10,000 three-word
rows 1.9 times faster (74 µs to 40 µs). The kernels copy single rows with it,
or with the same loop over the words written out (`place`).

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

**A reduction reuses its buffers.** The polynomials a reduction works on are
small: in the 8-bit CMPR's Gröbner benchmark, 286,671 steps over 5,684 calls,
the remainder has a median of 38 rows and at most 107, and the product added
at a step a median of 5. Merging 38 rows takes tens of nanoseconds, so a step
was spent on fixed costs: the three to four arrays that `multiply_monomial`
and `add` allocate. `reduce_by` therefore keeps the remainder in one of two
buffers, its rows in graded order with each row's degree beside them, forms
each step's product in scratch buffers (the rows disjoint from $`q`$ in place,
the rest sorted, as in `multiply_monomial`: by insertion up to 32 rows, by
`normalize` above), and merges product and remainder into the other buffer. A
step allocates only when the remainder outgrows the buffers, which then
double, or when more than 32 rows meet $`q`$ and `normalize` sorts them. On
those calls the reduction took 101 ms, where
allocating each step took 218 ms. Finding the divisor is a scan of the leading
monomials, about 100 of them there, and costs 1.5 ms of the 101, so the scan
has no index.

The merges compare degree and row in the loop itself. Written as a helper
inlined into the merge, the same comparison made it 14 times slower
(1,510 ns against 110 ns to merge 40 rows with 12), though `compare_rows`
inlined into `add` costs nothing extra; the cause was not found.

## 3. `BooleanANF` on bitsets

**Two tiers, chosen by size.** A compiled kernel measured about 0.9 µs to
call from Python, whatever it did, and a sum of two frozensets of a few ints
0.1 µs (Zen 5, Python 3.15, as in the tables below). So a `BooleanANF` of at most `SMALL_TERMS` = 32 monomials is a
frozenset, and a larger one is graded arrays. A sum of two small ANFs is a set
symmetric difference, in C; a product of two small ANFs forming at most
`SMALL_PAIRS` = 128 pairs joins each pair in Python, cancelling repeats;
anything larger runs a kernel. Every result goes into the tier its size
chooses. The thresholds are where the two meet (Zen 5, Python 3.15):

| Sum, terms each | Frozenset of ints | Graded kernel |
|---|---|---|
| 8 | 0.4 µs | 1.6 µs |
| 32 | 1.9 µs | 1.7 µs |
| 128 | 8.4 µs | 1.8 µs |

| Product, pairs | Python | Graded kernel |
|---|---|---|
| 16 | 0.8 µs | 1.8 µs |
| 64 | 3.5 µs | 2.2 µs |
| 1,024 | 83 µs | 14 µs |

The product limit sits above the crossover because small operands must first
be converted to arrays (about 2 µs each).

**Three forms.** Each polynomial is held in exactly one of:

- *small, over small ints*: at most 32 monomials, every variable an int from
  0 to `INDEX_LIMIT - 1` (4,096): a frozenset of Python ints, variable $`v`$
  at bit $`v`$ (`_small`);
- *small, over other variables*: at most 32 monomials, some variable not such
  an int: the frozenset of frozensets of variables that `frozensets()`
  returns (`_terms`), with sums and products exactly those of sets;
- *large*: more than 32 monomials: its graded arrays and its compact space
  (§1), held as the tuple `(terms, starts, space)` that the kernels take and
  return (`_large`), so an operation passes the tuple in and keeps what comes
  back, with no object made in between.

The keys of a space come from the variables: a variable equal to an int from
0 to `NAMED_KEYS - 1` has that int as its key, so keys of ints sort as the
ints do; any other variable's key is `NAMED_KEYS` plus its index in
`_NAMES`, one `Variables` map for the whole process, given in the order
variables are first seen. `_KEYS` remembers the key of every variable seen,
so a list of variables becomes keys at C speed. Being a dict, it finds a
variable by equality, as a frozenset does: `True` is the variable 1, `3.0`
the variable 3.

Equal variables must have one key whatever their types, because a list of
ints is turned into keys as an array, without `_KEYS`: if `Fraction(5000)`
were given a name, the polynomial built from it and the one built from the
int 5000 would be over two keys for one variable, unequal, and would not
cancel. `NAMED_KEYS` is therefore the modulus of Python's numeric hash,
$`2^{61} - 1`$ (`sys.hash_info.modulus`): an int below it is its own hash,
and Python gives equal numbers equal hashes, so `_key` finds the int a
variable equals, if there is one, as `hash(v)`, and checks `v == hash(v)`.
`5000`, `5000.0`, `Fraction(5000)`, `complex(5000)` and `np.int64(5000)`
all have the key 5000 and read back as the int. An int from $`2^{61} - 1`$
up is named like any other variable.

Two polynomials are combined over the union of their spaces in the same
compiled call (`spaced_add`, `spaced_multiply`), and the result is compacted.
A polynomial's width is therefore the number of variables it uses, whatever
they are: a product of two polynomials over 256 variables first seen after
100,000 others took 1,772 ms at 1,571 words a row when every polynomial was
over one shared map, and is now over 4 words. A variable of any size costs one
bit: as its own index, $`2^{40}`$ needed a bitset of $`2^{40}`$ bits, and
`BooleanANF([[2**40]])` ran out of memory after 32 s.

**A large polynomial meets a small one in one call.** Most sums in the
library add a monomial or a few to a growing polynomial: an XOR gate's ANF is
its arguments' ANFs added one at a time, and the reduced algebraic attack on
the 10-bit CMPR makes 43,000 sums of a polynomial of 33 to about 120
monomials with a single monomial. The small operand's bitsets go into the kernel as they
are, one row each (`spaced_add_rows`, `spaced_multiply_rows`), and the
kernel renumbers those few rows into the large polynomial's space. Making
the small operand a polynomial over a space of its own first, to combine the
two with `spaced_add`, took a second compiled call and a union of two
spaces; a sum of a 64-monomial polynomial with one monomial took 3.9 µs that
way and 2.1 µs this way, of which 0.7 µs was the call into compiled code and
0.5 µs the array made of the small operand's rows. A kernel taking a single
monomial as an int, with no
array made for it, saved a further 0.1 µs and was not kept: every kernel
called from Python is a library of 0.4 to 0.7 MB, which took 6 to 29 ms to
load the first time a process used it (§5).

Which form a polynomial has depends only on its monomials, so two ANFs are
equal exactly when their forms are: `==` compares the frozensets, or the
spaces' and rows' bytes, and `hash` hashes the same, with no conversion. Every
operation puts its result in its form (`_of_ints`, `_of_terms`,
`_of_spaced`); a result of at most 32 monomials whose remaining variables are
all small ints moves to the first form, as when $`x_0 k + x_1`$ is added to
$`x_0 k`$.

**Building from lists.** The constructor takes the monomials as given. Up to
32 of them, each a list, tuple or set over small ints, it ORs each
monomial's bits in Python, from `_BIT`, and toggles it in a set; a variable
it does not find there sends it to the general path, which makes frozensets
as before, and so does a monomial of any other type, before it is read: an
iterator read on the fast path would be empty when the general path came to
it. Above 32, it flattens the lists and builds the polynomial in one call
(`spaced_from_keys`) from the variables' keys: the variables themselves,
read into an int64 array, when every one is an `int` and nothing else, from 0
to `NAMED_KEYS - 1`, and `_KEYS`' answers otherwise. An instance of a subclass of `int` goes through
`_KEYS`, because an array would read it as its int value, and a subclass may
define `==` so that it is not that int. Checking every variable's type
measured 2.1 ms for 250,000 variables, and reading ints known to be ints
(`np.fromiter`) 1.9 ms, where `np.array`, which works the type out itself,
took 4.3 ms. A
polynomial of more than 32 monomials holds only its arrays, whichever
constructor built it: `fast_init` reads the frozensets it is given and does
not keep them. The 379,214 monomials that a million random lists over 128
variables sum to take 6.1 MB (two words a row); as frozensets they take
103 MB.

**Reading.** `monomials()` lists the monomials in graded order, each the
tuple of its variables in increasing order, so the constant is `()`. It
decodes them at every call and keeps nothing: a large polynomial's rows are in
that order already (`keys_of`, then one tuple per row cut from one flat
list), and a small polynomial's monomials are sorted into it. `terms` is the
same list, a loop over the polynomial runs over it, and `str` and the JSON
written for an ANF list the monomials in its order. Code that reads the list
more than once keeps it in a variable.

`frozensets()` returns the monomials as a frozenset of frozensets of
variables, the constant as the empty frozenset: the form for set algebra on
the monomials, such as intersecting two polynomials' monomials or removing a
set of variables from each. It too decodes at every call and keeps nothing,
unless `materialize("frozensets")` has kept the set (below), which it then
returns. A small polynomial over other variables is that set already.

`in` on a large polynomial searches the rows and keeps nothing: the term's
variables are turned into keys, and one compiled call (`spaced_find`) finds
each key in the space, sets its bit in a row and looks the row up by binary
search within its degree. A variable that has no key yet is in no monomial,
and is not given a key by the test. A term that is a list, tuple or set is
looked up directly, since it cannot be one of the constant shortcuts.

**Forms to look up in.** `materialize(form)` builds one of two forms of the
monomials and keeps it for as long as the polynomial lives. Nothing else
builds either, so the memory a polynomial holds beyond its bitsets is what its
user asked for.

| `form` | What is kept | `term in p` |
|---|---|---|
| none: `materialize` not called | nothing | a compiled search of the rows, about a microsecond |
| `"bitsets"`, the default | each row as one Python int over the polynomial's space, in a frozenset, and a dict from each variable to its bit (`_members`) | ORs the term's bits and looks the int up: about a fifth of the search |
| `"frozensets"` | the frozenset of frozensets of variables (`_terms`), which `frozensets()` then returns | looks up `frozenset(term)`: a little faster than the bitsets |

`materialize` returns nothing, whichever form it is asked for. The bitsets
are the default because they take about a third of the frozensets' memory.
The frozensets are worth keeping for code that reads `frozensets()` on the
same polynomial many times. Once they are kept the table of bitsets is dropped
and not built again, since `in` reads the frozensets. A small polynomial is
held as a frozenset of one kind or the other already: `materialize()` builds
nothing for it, and `materialize("frozensets")` builds the frozensets of one
over small ints. The operations that need the frozensets (`compose`, pickling,
and a sum or product with a small polynomial over other variables) read
`frozensets()`, so they use the kept ones when there are any and decode
otherwise.

**A sum is merged when it is read.** `s = s + t` in a loop merged all of
`s` at every step, so building a polynomial one term at a time was quadratic:
100,000 sums of one monomial took 25 s, where a Python set took 6 ms. Once
the larger operand has `UNMERGED_FROM` = 1,024 monomials, a sum is now held
unmerged, as the *runs* of the growing-sums measurements in §5: a stack of
settled polynomials, largest at the bottom, and the small polynomials added
since. A larger operand is pushed onto the stack, and the top two runs merge
while the top is at least half the size of the one below, so a row is merged
about $`\log_2 n`$ times in all. A small term is only noted: the new sum
holds the pair `(term, the terms noted before)`, the head of a linked list,
so noting one costs the same however many there are. Once `LOOSE_TERMS` =
1,024 are noted, all their monomials go to the kernels in one call
(`spaced_from_rows`, or `spaced_from_keys` when some term is over other
variables than small ints; either one's sort cancels the monomials that occur
an even number of times), and the result is pushed as a run. The first read of anything
else (`len`, `==`, `terms`, a product, a compiled function) merges
everything into the polynomial's one form, once. A sum not yet merged lacks
the attributes that hold that form, so reading one falls through to
`__getattr__`, which merges and answers; a merged ANF pays nothing for the
mechanism. Neither the runs nor the list ever change, so a sum and every sum
built on it share them, and an ANF stays a value.

Two earlier forms of the small terms cost more. Held as one small polynomial
that each term was added into, pushed once it passed 32 monomials, a sum of
one monomial took 2.0 µs: nine Python calls, and a kernel call for every 32
monomials. Held as a tuple, copied with one more term at each sum, it took
1.0 µs when 64 terms were noted before they were summed and 1.4 µs when 512
were, the copy growing as the calls grew fewer. With the list it takes
0.69 µs at 64, 0.49 µs at 1,024 and 0.49 µs at 4,096.

Noting a small term measured 0.18 µs, and merging the sum when it is read 1
to 2 µs more than merging at once (the Python calls of `__getattr__` and
`_settle`), which is the cost of merging some 1,000 rows (about 1.4 ns a
row). So below `UNMERGED_FROM` a sum of two merged ANFs merges at once. The
threshold is a trade between two kinds of code, measured on two benchmarks'
workloads at other values of it: the reduced algebraic attack on the 10-bit
CMPR, which builds sums of 33 to 1,023 monomials and reads them at the end,
and the sparse annihilator of `random_8`, which reads each such sum as soon
as it is made.

| `UNMERGED_FROM` | RAA, 10-bit CMPR | Sparse annihilator, `random_8` |
|---|---|---|
| 33 | 402 ms | 59.9 ms |
| 64 | 453 ms | 54.8 ms |
| 128 | 477 ms | 51.2 ms |
| 1,024 | 485 ms | 51.1 ms |

**A lead term is found once.** `_lead_term` keeps what it finds: an ANF
never changes, and the sparse annihilator algorithm asks the same
polynomials for their lead term again at every step, 120,579 times on
`random_8`, where it took three quarters of the time. Over int variables the
lead is the last row; over named ones, whose order is their own, it is the
largest of the top degree's monomials under that order.

**Threads.** `FRLab.set_num_threads(n)` (`Threads.py`) sets the number of
threads one operation may use. The default is 1, with which FRLab starts no
thread: how many cores a computation takes is the caller's decision, and a
caller that already runs one computation on each core has none to give. With
$`n > 1`$, `__and__` gives a product of at least `THREADED_FROM_PAIRS`
($`2^{16}`$) pairs of monomials, each operand having more than one, to
`spaced_multiply_on_threads` (§2), on a pool of $`n`$ threads that is kept
from one product to the next and replaced when $`n`$ changes. Three kinds of
product stay on one thread:

- Fewer pairs than the threshold, which is set where two threads save a
  quarter of the time. In ms on 1, 2 and 4 threads: 65,536 pairs take 2.68,
  1.98 and 1.35; 32,400 pairs 1.17, 0.97 and 0.66, a gain, but a smaller one
  for the cores taken; 16,384 pairs 0.71, 0.64 and 0.64; and 10,000 pairs
  0.32, 0.44 and 0.39, a loss.
- A product with a single monomial, which keeps most of the order as it is
  (§2): 283,697 monomials times one take 3.9 ms on one thread, and took 5.1
  ms cut for 16.
- A product over `DENSE_VARIABLES` variables or fewer, which is one vector.

The product is the same polynomial, in the same form, for every $`n`$. Over
a given space and width a polynomial has one pair of arrays: its rows in
strictly increasing order, and the `starts` those rows determine (§1). Both
ways end over the product's compact space. The one-thread kernels end in
`compact`; `spaced_multiply_on_threads` skips `compact` only when every
variable of the operands' union is in some monomial of the product, which is
when `compact` returns the rows as they are (§2). So the two results are
equal array for array, and `test_a_product_on_threads_is_the_product_on_one`
compares them.

Because the kernels release the GIL, operations on different polynomials
also run at once on threads the caller starts, with $`n = 1`$: 64 products of
two polynomials of about 270 monomials take 199 ms one after another and 31
ms on 16 of the caller's threads (§5). Threads may share a polynomial as an operand. It
never changes; what it works out at first use (the merge of a sum not yet
merged, a form `materialize` keeps, the lead term) is the same whichever thread works it out,
and a merged sum is given its form by one thread, under a lock. A new
named variable, one equal to no int below `NAMED_KEYS`, is given its key
under a lock too, so that two threads meeting it give it one key. A `Variables` map of the
caller's is not locked. A pool's threads do not survive a `fork`; the child
process keeps $`n`$ and starts a pool of its own at its first large product.

**The order of what is read.** `terms`, `monomials()`, a loop over the
polynomial, `str`, the JSON written for an ANF and `to_BooleanFunction` all
list the monomials in graded order.
`from_BooleanFunction` evaluates the function over
ANFs directly, mapping its constants 0 and 1 as it reaches them. An ANF is
immutable, so `copy`
and `deepcopy` return it; it pickles as its monomials' frozensets of
variables, since `_NAMES`' indices
belong to one process. `GradedANF.from_anf` with no map moves a large ANF's
rows from its space to the ints themselves (`remap` with the space as
positions), and `to_anf` compacts them back; a small ANF's bitsets are over
the ints already and are only sorted, which is what the Gröbner store's
linear equations need (compacting them and moving them back cost
`insert_equations[groebner_linear_32]` 3%).

**Substitution, listing and reading a sum.** `compose(inputs)` puts a
polynomial in for each variable. A monomial's image is the product of its
variables' images, so the monomials are taken in lexicographic order of their
variables' keys: consecutive monomials then share a prefix of variables, and
the product of a prefix is formed once. A product of two sets of bitsets
forming at most `SMALL_PAIRS` pairs is formed in Python, as above, and kept as
a set of ints; such products are summed into one set, each monomial toggled
in or out, and only the products past that size are `BooleanANF`s, summed
through `^`. Against forming every product and sum as a `BooleanANF`, this
took the substitution generator's per-bit steps on the 10-bit attack target
(570 composes, warm) from 19.4 to 21.3 ms down to 14.0 to 16.5 ms.
`monomials()` lists the monomials in the graded order, each a tuple of
variables in increasing key order, and `to_BooleanFunction` writes them in
that order. `from_BooleanFunction` reads a function that is already a sum of
products of variables and the constants 0 and 1, as `to_BooleanFunction` and
`translate_ANF` write one, monomial by monomial into one constructor call,
which cancels repeated monomials in pairs; any other function is evaluated
over ANFs gate by gate.

**Inside `numba.njit`.** `NumbaANF.py` registers a numba type for
`BooleanANF`: its graded arrays and its space. A small ANF is converted to
arrays as it enters a compiled function, and a returned ANF takes its form as
it leaves. Inside, `+` and `^`, `*` and `&`, and `~` call the spaced kernels
directly, and `==`, `len` and `degree()` read the arrays, so ANFs over
different variables, ints or others, combine as in Python; a typed `List` of ANFs passes in like any
other. Boxing hands each array's reference to the returned ANF, and unboxing
takes one; a probe of 4,000 calls with numba's allocation statistics on left
the count of live allocations unchanged.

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
large terms arrays and runs. `BooleanANF` holds a large sum as runs until
it is read (§3); the treaps are not used.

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

**Sums merged when read** (§3), against `341550c`, the commit before them:
`s = s + t` over `BooleanANF`s, from 0, for random monomials of degree 1 to 4
(times in ms), and a Python set changed in place with `^=` for comparison.

| Sums | Monomials each | Variables | Result | Before | After | Python set |
|---|---|---|---|---|---|---|
| 20,000 | 1 | 128 | 12,734 | 301 | 11.8 | 1.1 |
| 100,000 | 1 | 256 | 62,594 | 25,502 | 47.3 | 5.6 |
| 20,000 | 10 | 256 | 114,462 | 10,515 | 43.0 | 15.5 |
| 2,000 | 100 | 256 | 114,462 | 1,020 | 32.5 | 14.8 |
| 200 | 1,000 | 256 | 114,462 | 111 | 13.4 | 11.3 |

What remains against the set is, for one-monomial terms, the cost of a Python
operation that makes a new value: 0.18 µs to note a term, and 0.5 µs a sum
with the merging, against 60 ns for a set changed in place. For larger terms
it is, for each monomial, 0.21 µs in terms of ten, 0.16 µs in terms of 100
and 0.07 µs in terms of 1,000, most of it turning Python ints into rows and
sorting them, against 0.08, 0.07 and 0.06 µs.

Of 56 benchmarks of ANFs, equations and attacks, against `341550c` (sums
merged when read, a space for each polynomial, the fused kernels and the
compiled constructor together): the sparse annihilator benchmarks took 40%
to 71% less time, `anf_arithmetic` 31% less, `anf_round_trip` 26% less,
`raa[lu_10_bit]` 14% less, the LU, symbolic and substitution benchmarks on
the 8-bit CMPR's equations 11% to 15% less, three `translate_anf` and
`anf_equations` benchmarks 12% to 14% less, and none more than 2% more,
which is within the spread of repeated runs.

**Against the frozenset `BooleanANF`.** The same code through the public
API, run on the frozenset-of-frozensets `BooleanANF` of `1da3f47` and on the
current one, each workload in a fresh process after a warm-up on a tiny copy
of it: median time, and the memory the process held after the first run beyond
what it held before (the result, where the workload keeps one). Random
monomials of degree 1 to 4 over 128 variables unless stated.

| Workload | Frozensets | Now | Faster | Memory kept, frozensets → now |
|---|---|---|---|---|
| 20,000 ANFs of 3 monomials from lists | 23.8 ms | 11.3 ms | 2.1× | 15.8 → 6.3 MB |
| one ANF from 100,000 lists | 29.0 ms | 16.2 ms | 1.8× | 12.6 → 3.7 MB |
| one ANF from 1,000,000 lists | 340 ms | 181 ms | 1.9× | 103.7 → 6.1 MB |
| one ANF from 50,000 lists of string variables | 15.7 ms | 12.3 ms | 1.3× | 7.4 → 2.3 MB |
| 20,000 sums of two 5-monomial ANFs | 28.1 ms | 16.9 ms | 1.7× | |
| a sum of two 100,000-monomial ANFs | 3.9 ms | 1.0 ms | 4.1× | 4.2 → 1.6 MB |
| `s = s + p` over 20,000 one-monomial `p` | 3,753 ms | 14.4 ms | 260× | |
| `s = s + p` over 20,000 ten-monomial `p` | 51,037 ms | 43.9 ms | 1,160× | |
| `s = s + p` over 2,000 hundred-monomial `p` | 5,087 ms | 31.5 ms | 161× | |
| `s = s + p` over 200 thousand-monomial `p` | 512 ms | 13.1 ms | 39× | |
| 20,000 products of 3 by 4 monomials | 172 ms | 26.3 ms | 6.5× | 46.2 → 14.7 MB |
| 500 products of 40 by 40 monomials | 761 ms | 15.8 ms | 48× | 145 → 8.6 MB |
| $`(1 + \sum_{i<64} x_i)(1 + \sum_{i<64} x_{64+i})`$ | 0.57 ms | 0.07 ms | 8.6× | |
| 1,000 by 1,000 monomials, degree 1 to 3 | 870 ms | 26.1 ms | 33× | 212 → 16.7 MB |
| 2,000 by 2,000 over 16 variables, degree up to 8 | 651 ms | 0.08 ms | 8,500× | 22.1 → 6.6 MB |
| a dense core of 12 variables and a tail of 200, squared | 460 ms | 19.8 ms | 23× | 160 → 19.1 MB |
| a dense core of 16 variables and a tail of 200, squared | 1,661 ms | 51.5 ms | 32× | 477 → 33.3 MB |
| five 2-monomial ANFs times one of 100,000 | 955 ms | 24.2 ms | 39× | 242 → 8.2 MB |
| 2,000 by 300 monomials over 256 tuple variables | 400 ms | 20.5 ms | 20× | 143 → 20.8 MB |
| `p = p * f + f` over 12 six-monomial `f`, 20 variables | 776 ms | 2.3 ms | 330× | |
| `==` and a set of 10,000 ANFs of 20 monomials | 16.3 ms | 5.7 ms | 2.9× | |
| `degree()` of a 100,000-monomial ANF | 1.8 ms | 0.1 µs | 18,000× | |
| `to_JSON` of a 100,000-monomial ANF | 89.1 ms | 36.2 ms | 2.5× | |
| `from_JSON` of a 100,000-monomial ANF | 22.0 ms | 14.0 ms | 1.6× | |
| ANFs of a 28-bit CMPR's update | 0.19 ms | 0.17 ms | 1.1× | |
| ANFs of an 8-bit CMPR's update over five clocks | 0.38 ms | 0.34 ms | 1.1× | |
| ANFs of a 28-bit CMPR's update over five clocks | 20.7 ms | 5.5 ms | 3.8× | |
| the ANF of a random circuit of 300 gates over 24 variables | 4,873 ms | 3.1 ms | 1,600× | |
| `to_BooleanFunction` of a 20,000-monomial ANF | 300 ms | 295 ms | 1.0× | |

Nothing is slower. The workloads at about 1.0× spend their time in code the
two share: walking a `BooleanFunction` in the CMPR updates and building
`BooleanFunction` nodes. (The
28-bit CMPR's update takes either of two times in each version, from one
process to the next: 0.13 or 0.19 ms on frozensets, 0.12 or 0.17 ms now.)
A
polynomial holds its arrays and not the frozensets: 6.1 MB for the sum of a
million lists, against 104 MB. The frozensets are kept only where
`materialize("frozensets")` is called: 55 MB for the 160,000 monomials of a
400 by 400 product.

**Products on threads** (§2, §3), on 16 cores (32 hardware threads): the
median time of one product through `BooleanANF`, for each
`FRLab.set_num_threads(n)`. Factors are random monomials of degree 1 to 3
(1 to 4 over 40 variables and in the factors of 20,000 and 70,000); the
sizes are the monomials drawn for each factor, before repeats are dropped,
and Pairs counts those that remain. Times in ms, with the ratio to one
thread.

| Product | Pairs | Monomials of the product | $`n = 1`$ | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|---|---|
| 300 by 300, 128 variables | 70,731 | 67,397 | 3.0 | 2.2 (1.4×) | 1.5 (1.9×) | 1.0 (3.0×) | 1.1 (2.8×) | 1.1 (2.6×) |
| 1,000 by 1,000, 128 variables | 580,544 | 530,150 | 28.9 | 18.7 (1.5×) | 10.3 (2.8×) | 7.3 (3.9×) | 6.5 (4.4×) | 7.5 (3.8×) |
| 3,000 by 3,000, 128 variables | 4,320,120 | 3,906,238 | 267.5 | 152.3 (1.8×) | 82.1 (3.3×) | 54.0 (5.0×) | 53.1 (5.0×) | 42.3 (6.3×) |
| 20,000 by 500, 256 variables | 6,853,540 | 6,612,290 | 520.8 | 317.9 (1.6×) | 176.5 (3.0×) | 132.7 (3.9×) | 92.6 (5.6×) | 87.0 (6.0×) |
| 3,000 by 3,000, 40 variables | 3,916,117 | 2,284,109 | 179.7 | 102.6 (1.8×) | 51.7 (3.5×) | 30.1 (6.0×) | 21.8 (8.3×) | 20.6 (8.7×) |
| 2,000 by 300, 256 tuple variables | 440,610 | 427,872 | 25.5 | 16.6 (1.5×) | 8.8 (2.9×) | 5.7 (4.4×) | 4.8 (5.4×) | 5.7 (4.5×) |
| 100,000 by 5 two-variable monomials | 284,880 | 272,088 | 17.8 | 8.7 (2.1×) | 6.7 (2.7×) | 3.8 (4.7×) | 3.6 (5.0×) | 3.9 (4.5×) |
| 70,000 by 2 | 83,834 | 81,066 | 3.0 | 2.2 (1.3×) | 1.8 (1.7×) | 1.5 (2.0×) | 1.3 (2.4×) | 1.2 (2.5×) |
| a dense core of 16 variables and a tail of 200, squared | 2,521,744 | 1,588 | 26.1 | 19.6 (1.3×) | 10.6 (2.5×) | 6.3 (4.1×) | 5.6 (4.7×) | 7.5 (3.5×) |
| 2,000 by 2,000, every monomial with the highest variable | 1,954,304 | 1,715,754 | 108.7 | 87.4 (1.2×) | 59.9 (1.8×) | 49.4 (2.2×) | 54.6 (2.0×) | 49.0 (2.2×) |

Four threads give 1.7 to 3.5 times, and 16 give 2.0 to 8.3 times; the last
row is the worst case of §2, one chunk holding every pair. Every product was
compared with the one-thread product and was equal to it, `starts` included.
The benchmark `boolean.anf_product` (1,500 by 1,500 monomials over 128
variables; `[1_thread]` and `[4_threads]`) took 66.1 ms on one thread and
22.8 ms on four. Memory at the
peak, beyond what the process held before the product (1 MB here is
$`2^{20}`$ bytes), for another draw of
3,000 by 3,000 monomials over 128 variables (a product of 3,834,590
monomials, arrays of 58.5 MB): 176 MB on one thread, 178 MB on 4, 139 MB on
16; for 6,000 by 6,000 over 256 variables (16,553,090 monomials, 505 MB),
1,520 MB on one thread and 1,103 MB on 16.

**Releasing the GIL** (§2) adds about 40 ns to a call of a compiled
function: an empty one takes 58 ns holding it and 100 ns releasing it. Of
the 56 benchmarks of ANFs, equations and attacks, the run after releasing it
differed from the last run that held it by −4% to +5%, and by −0.2% on
average, which is the spread of two runs of one version; set against
`341550c`, the commit those benchmarks are compared with above, no benchmark
was more than 1% slower with the GIL released. What it buys, with one thread
for each operation: 64 independent operations given to a
`ThreadPoolExecutor` of the caller's, in ms.

| 64 operations | One after another | 2 threads | 4 | 8 | 16 |
|---|---|---|---|---|---|
| products of two polynomials of about 270 monomials | 199.4 | 128.1 | 66.0 | 40.0 | 31.2 |
| sums of two polynomials of about 40,000 monomials | 43.2 | 25.7 | 15.4 | 11.1 | 9.5 |

With the GIL held, the 64 products took 199 ms on 16 threads, as long as one
after another.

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
whole sum at every step when compiled: the kernels are called directly there,
and only Python's `+` leaves a sum unmerged (§3).

**The first call in a process** of each kernel that Python calls loads its
machine code from numba's cache, a library of 0.4 to 0.7 MB each: 17 ms for
the constructor's, 13 ms and 6 ms for the two sums', 29 ms and 25 ms for the
two products', about 90 ms and 20 MB in a process that uses all five. It is
seen in the benchmarks' first-call column, and is the one cost the frozenset
version did not have: a process that does a single small computation on
large polynomials and exits is slower by it.
