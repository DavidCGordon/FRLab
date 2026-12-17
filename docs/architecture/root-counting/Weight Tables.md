# Weight Tables

`MonomialProfile` and `RootExpression` each hold their terms as one
two-dimensional `int64` array, a **table**, and add and multiply in the numba
kernels of [WeightTables.py](../../../src/FRLab/Tools/RootCounting/WeightTables.py).
The same kernels run when a profile or an expression is used inside a user's
`numba.njit` function
([NumbaProfiles.py](../../../src/FRLab/Tools/RootCounting/NumbaProfiles.py)).
This page states the two layouts (§1), the one form every table is kept in and
why it makes equality of objects equality of arrays (§2), what the kernels
compute (§3–5), what stays in Python (§6), and the measurements behind the
layout (§7).

```python
from numba import njit

from FRLab.Tools.RootCounting.MonomialProfile import MonomialProfile, TermSet

x = MonomialProfile([TermSet({0: 7}, {0: 1})])      # one variable of a 7-bit block
y = MonomialProfile([TermSet({1: 5}, {1: 1})])
(x * y + x).upper()                                 # arithmetic on tables; exact count in Python

@njit
def product_of_all(profiles):                       # the same kernels, in compiled code
    total = profiles[0]
    for profile in profiles[1:]:
        total = total * profile
    return total
```

The mathematics is that of
[Monomial Profile Theory](../../theory/linear-complexity/Monomial%20Profile%20Theory.md),
[Root Expressions and LC Estimation](../../theory/linear-complexity/Root%20Expressions%20and%20LC%20Estimation.md)
and
[Root Multiplicities and Jordan Decomposition](../../theory/linear-complexity/Root%20Multiplicities%20and%20Jordan%20Decomposition.md);
this page adds none, and cites the proposition each kernel implements.

## 1. Terms as Rows

A term of either kind is a product of pairs $`\langle e \cdot w \rangle`$, one
for each **key** the term involves. For a monomial profile a key is the index
of a block of the register, $`e`$ is the block's size and $`w`$ is the number
of the block's variables a monomial may use. For a root expression a key is
the degree $`e`$ of a field $`\mathbb{F}_{2^e}`$ and $`w`$ is the largest
binary weight of an exponent. In both, $`e`$ is the **cap** of the key:
$`w \le e`$. The set of keys a term involves is its **support**.

A table has one column per key, in increasing order of the keys, and one row
per term. The entry of a row at a key outside its support is `ABSENT`
($`-1`$).

**Monomial profile.** Row 0 holds the blocks, row 1 their sizes, and each
later row a term. The profile
$`1 + \langle 7 \cdot 2 \rangle_0 + \langle 7 \cdot 1 \rangle_0 \langle 3 \cdot 3 \rangle_2 + \langle 7 \cdot 4 \rangle_0 \langle 3 \cdot 1 \rangle_2`$,
the subscript being the block, is

```text
[[ 0  2]      blocks
 [ 7  3]      sizes
 [ 4  1]      <7.4> <3.1>
 [ 1  3]      <7.1> <3.3>
 [ 2 -1]      <7.2>
 [-1 -1]]     the constant monomial: a term with no block
```

The profile with no term has shape `(2, 0)`; `MonomialProfile.logical_one()`,
the constant monomial alone, has shape `(3, 0)`.

**Root expression.** A term of a root expression also carries a set of Jordan
lengths, positive integers
([What `JordanSet` Stores](../../theory/linear-complexity/Root%20Multiplicities%20and%20Jordan%20Decomposition.md#what-jordanset-stores)).
Row 0 holds the field degrees; the cap of a field is its degree, so there is no
row of caps. After the key columns come one or more columns of lengths, marked
`LENGTHS` ($`-1`$) in row 0, which a degree, being at least 1, never equals.
A term's lengths are the set bits of its entries in those columns read as
unsigned 64-bit words: bit $`m \bmod 64`$ of word $`\lfloor m / 64 \rfloor`$
is set exactly when the term records length $`m`$. The expression with terms
$`\langle 3 \cdot 1 \rangle \langle 5 \cdot 2 \rangle`$ at lengths
$`\{1, 3\}`$, $`\langle 3 \cdot 2 \rangle`$ at $`\{1\}`$ and
$`\langle 3 \cdot 1 \rangle`$ at $`\{2\}`$ is

```text
[[ 3  5 -1]      degrees, then one column of lengths
 [ 1  2 10]      <3.1> <5.2>, lengths {1, 3}: 2^1 + 2^3 = 10
 [ 2 -1  2]      <3.2>,       length  {1}:    2^1 = 2
 [ 1 -1  4]]     <3.1>,       length  {2}:    2^2 = 4
```

The expression with no term is `[[-1]]`, and `RootExpression.logical_one()`,
the root 1 with length 1, is `[[-1], [2]]`.

## 2. One Form

Term $`s`$ is **dominated** by term $`t`$ when they have the same support and
every weight of $`s`$ is at most the weight of $`t`$ at the same key. The
monomials (roots) of $`s`$ are then among those of $`t`$, because
$`\langle e \cdot w \rangle \subseteq \langle e \cdot w' \rangle`$ for
$`w \le w'`$, the pair being the elements of weight from 1 to its second
entry. Terms of different supports are never compared. For monomial profiles
nothing is lost: two such terms share no monomial
([Proposition 5](../../theory/linear-complexity/Monomial%20Profile%20Theory.md)).
For root expressions something is: the class $`\langle 7 \cdot 7 \rangle`$
holds the root 1, so $`\langle 7 \cdot 7 \rangle \langle 5 \cdot 3 \rangle`$
contains every root of $`\langle 5 \cdot 3 \rangle`$, and neither term
dominates the other
([The Nested Power Model](mesh-optimization/The%20Nested%20Power%20Model.md)).
Both terms stay in the table, so an expression's table is determined by its
terms and not by its set of roots: $`\langle 7 \cdot 7 \rangle \langle 5 \cdot 3 \rangle`$
alone and together with $`\langle 5 \cdot 3 \rangle`$ have the same roots and
different tables. With every term at Jordan length 1, `upper()` is 3175 for
both: when the degrees are pairwise coprime it splits each full class into
the root 1 and the rest, and counts every root once for each Jordan length up
to the largest that a term containing it records
([Counting a Root Expression](../../theory/linear-complexity/root-expressions-and-lc-estimation/Estimating%20Linear%20Complexity.md#counting-a-root-expression)).

Every table a kernel or a constructor returns satisfies four conditions.

1. **Maximal terms only.** In a profile no term is dominated by another. In an
   expression, for each Jordan length $`m`$, no term recording $`m`$ is
   dominated by another term recording $`m`$; no two rows have equal weights;
   and every row records at least one length.
2. **Rows in order.** Rows are sorted by support first and, within a support,
   by weights from the largest down, the first column deciding first
   (`_order`). This is a total order on rows with distinct weights: two rows
   that compare equal have the same support and the same weight in every
   column.
3. **No unused key.** Every key column is in the support of some row.
4. **Fewest length columns.** An expression has $`\lfloor M / 64 \rfloor + 1`$
   columns of lengths, where $`M`$ is the largest length any term records, and
   one column if it has no term.

**Claim.** Two profiles with the same set of maximal terms have equal tables,
and two expressions with, for every length $`m`$, the same set of maximal
terms recording $`m`$ have equal tables.

*Proof.* For a profile, condition 1 makes the rows the maximal terms, each
once. Condition 3 makes the key columns the union of their supports, and the
columns are in increasing order of the keys, so row 0 is determined; row 1 is
the sizes of those blocks. Condition 2 arranges the rows, which are pairwise
distinct, in the one order `_order` allows. For an expression, let $`A_m`$ be
the set of maximal terms recording $`m`$. By condition 1 a weight vector
appears as a row exactly when it lies in some $`A_m`$, and then the lengths of
that row are $`\{m : \text{the vector lies in } A_m\}`$, so the set of rows
with their lengths is determined by the family $`(A_m)`$. Conditions 2 and 3
fix the order of rows and the key columns as before, and condition 4 fixes the
number of length columns. $`\blacksquare`$

So `==` on the classes is `numpy.array_equal` on the tables, and `hash` hashes
the table's shape and bytes. In particular `x + y == y + x` and
`x * y == y * x` as objects: the two sides are built from the same list of
terms (the union; the products of a term of each, weights and the Jordan
lengths of $`J_s \otimes J_t`$ being symmetric in the two operands), and by the
claims of this section and of §4 the table depends only on that list.

When every weight is at least 1, the set of maximal terms is itself determined
by the set of monomials the profile allows. Over one support the monomials of a
term with weights $`w`$ are those whose vector of per-block degrees $`d`$
satisfies $`1 \le d_b \le w_b`$ at every block $`b`$, so the degree vectors of
a profile over that support form a set closed under lowering any coordinate
(while it stays at least 1), and such a set is the set of vectors below its
maximal elements, which are the maximal terms. A term with a weight of 0
allows no monomial and is still a row; the constructors accept it, and no
operation of the library produces one from terms of positive weight, since
sums keep weights and products add them.

## 3. Sums and Products of Profiles

`profile_add(a, b)` merges the key rows of the two tables (`_join_keys`),
copies both tables' terms into the merged columns, and keeps the maximal rows
(`maximal_rows`). A sum of profiles stands for the union of their sets of
monomials, by the definition of a profile
([What is a Monomial Profile?](../../theory/linear-complexity/Monomial%20Profile%20Theory.md#what-is-a-monomial-profile)),
so its terms are those of both, and the maximal terms of that list are the
maximal rows of the two tables together.

`profile_multiply(a, b)` forms, for every term of `a` and every term of `b`,
the row whose weight at each key is the sum of the two weights, or the one
weight present, capped at the block's size, and keeps the maximal rows.
Within a block this is Proposition 2 of
[Monomial Profile Theory](../../theory/linear-complexity/Monomial%20Profile%20Theory.md):
the product of $`\langle e \cdot w \rangle`$ and $`\langle e \cdot w' \rangle`$
is $`\langle e \cdot \min(e, w + w') \rangle`$. Pairs of different blocks
stay side by side, which is what a product of pairs from different blocks
means in the definition of a profile. A product with the zero profile is the
zero profile.

Both raise `ValueError` when the two tables give one block two different
sizes.

`maximal_rows` sorts the rows in the order of condition 2 and scans them once.
In that order a row's dominators come before it: a dominator has the same
support, and either equal weights or a larger weight at the first column where
the two differ. So each row is compared only with the rows already kept from
its own support, and it is kept when none of them is at least as large in
every column. With $`n`$ rows, and at most $`k`$ rows kept from any one
support, this is $`O(n \log n + n k)`$ comparisons of rows, against the
$`n^2`$ of comparing every pair.

## 4. Filing by Jordan Length

A root expression is, for each Jordan length $`m`$, a set of terms. Its sum and
product act on each length separately, and the table stores the result with one
row per distinct term.

`_file` adds one term $`t`$ with a set of lengths $`L`$ to the rows built so
far:

1. every row that strictly dominates $`t`$ removes its own lengths from $`L`$;
2. if $`L`$ is now empty, nothing else happens;
3. every row that $`t`$ strictly dominates loses the lengths in $`L`$;
4. $`L`$ is added to the row with the weights of $`t`$, or $`t`$ becomes a new
   row with lengths $`L`$.

**Claim.** After any sequence of terms has been filed, the rows recording a
length $`m`$ are exactly the maximal elements, under dominance, of the terms
filed with $`m`$. In particular the result does not depend on the order of
filing.

*Proof.* By induction on the number of terms filed; with none filed there are
no rows. Let $`t`$ be filed with $`m \in L`$, and suppose the claim holds
before. If some earlier term $`u`$ filed with $`m`$ strictly dominates $`t`$,
then $`u`$ is dominated by a maximal such term $`v`$, which is a row recording
$`m`$ by the hypothesis and strictly dominates $`t`$ because dominance is
transitive; step 1 removes $`m`$ from $`L`$, the rows recording $`m`$ are
unchanged, and they are still the maximal elements, since $`t`$ is not one.
Otherwise $`t`$ is maximal among the terms filed with $`m`$ so far, step 1
leaves $`m`$ in $`L`$, step 3 removes $`m`$ from the rows $`t`$ strictly
dominates, which are no longer maximal, and step 4 records $`m`$ at $`t`$;
every other row recording $`m`$ is not dominated by $`t`$ and stays maximal.
$`\blacksquare`$

`_finished` then drops the rows left with no length, sorts the rest, and
writes the table with the fewest length columns, which gives the form of §2.

`expression_add(a, b)` takes the rows of `a` as they are, a table being
already in that form, and files every term of `b`.
`expression_multiply(a, b)` files, for every term of `a` and every term of
`b`, the term whose weights are added key by key and capped at the field's
degree
([Proposition 2](../../theory/linear-complexity/root-expressions-and-lc-estimation/The%20Five%20Root-Expression%20Propositions.md)),
with the lengths `jordan_lengths` gives for every pair of a length $`s`$ of
one and a length $`t`$ of the other: the sizes of the Jordan blocks of
$`J_s \otimes J_t`$ in characteristic 2, computed by the same recursion as
`JP_solve(s, t, 2)`
([Jordan Decomposition and Products](../../theory/linear-complexity/Root%20Multiplicities%20and%20Jordan%20Decomposition.md)).
No such size exceeds $`s + t - 1`$. Write $`J_s = I + N_s`$ with
$`N_s^s = 0`$; then $`J_s \otimes J_t - I = A + B + AB`$ with
$`A = N_s \otimes I`$ and $`B = I \otimes N_t`$, which commute, and every term
of $`(A + B + AB)^{s + t - 1}`$ is $`A^a B^b`$ with $`a + b \ge s + t - 1`$, so
$`a \ge s`$ or $`b \ge t`$ and the term is 0. A Jordan block $`J_k`$ has
$`(J_k - I)^{k-1} \ne 0`$, so $`J_s \otimes J_t`$ has no block of size above
$`s + t - 1`$. The product's scratch array is
therefore given $`\lfloor (S + T) / 64 \rfloor + 1`$ columns of lengths, $`S`$
and $`T`$ being the largest lengths in the two tables, which hold bit
$`S + T - 1`$.

## 5. Extending an Expression

`RootExpression.extend(term)` adds a block's own class to the expression of
its chaining input
([How Root Expressions Are Propagated](../../theory/linear-complexity/root-expressions-and-lc-estimation/How%20Root%20Expressions%20Are%20Propagated.md)).
`covering_length` finds the largest Jordan length recorded by a row that
passes the test `is_embedded_subset` makes on `JordanSet`s: the row involves
every field of the new term with at least its weight, and on every other field
the row involves, its weight equals the degree. A row that passes contains
every root of the new term: a full class $`\langle e \cdot e \rangle`$ is
every nonzero element of $`\mathbb{F}_{2^e}`$ and so holds the root 1, and a
product over more fields contains the products in which those fields
contribute 1. `expression_extend` files the new term with the single length
one more than that largest length, or with length 1 when no row passes.

The test compares a field only with the same field, so it is sufficient for
containment and not necessary. It does not see a containment between fields
one of whose degrees divides the other: with $`\alpha`$ primitive in
$`\mathbb{F}_{16}`$, the class $`\langle 4 \cdot 2 \rangle`$ holds
$`\alpha^5`$ and $`\alpha^{10}`$ (exponents $`0101_2`$ and $`1010_2`$, of
weight 2), which are the two elements of $`\langle 2 \cdot 1 \rangle`$, yet a
row over degree 4 does not pass for a new term over degree 2. Nor does it
identify the class $`\langle 1 \cdot 1 \rangle`$ with the term with no field,
though both are the root 1; `CMPR` gives a one-bit block's own roots as the
term with no field
([Output Construction and Eligibility](mesh-optimization/Output%20Construction%20and%20Eligibility.md)).
The kernel reproduces `is_embedded_subset` exactly, these cases included.

In the example of §1, extending by $`\langle 3 \cdot 1 \rangle`$: the rows
$`\langle 3 \cdot 2 \rangle`$ (length 1) and $`\langle 3 \cdot 1 \rangle`$
(length 2) contain its roots; the row
$`\langle 3 \cdot 1 \rangle \langle 5 \cdot 2 \rangle`$ does not, because
$`2 \ne 5`$. The largest length is 2, so $`\langle 3 \cdot 1 \rangle`$ is
filed with length 3, and its row becomes `[1 -1 12]`, lengths $`\{2, 3\}`$.

## 6. What Stays in Python

The classes are immutable: every operation returns a new object, and
`__copy__` shares the table. The parts that are not table arithmetic stay in
Python.

- **Counting.** `upper()`, `lower()`, `get_cube_candidates()` and
  `get_monomials()` read the table's rows and compute with Python integers.
  The counts are exact and exceed 64 bits on ordinary registers: the full
  class of a 127-bit block has $`2^{127} - 1`$ elements. `binsum` and `choose`
  ([Combinatorics.py](../../../src/FRLab/Tools/RootCounting/Combinatorics.py))
  use `math.comb`, which is exact at every size. For the same reason a
  compiled function does arithmetic on profiles and returns the profile, and
  the caller counts it.
- **Views.** `MonomialProfile.terms` is a frozenset of `TermSet`s and
  `RootExpression.root_table` a dict from tuples of field degrees to sets of
  `JordanSet`s, as before the tables, but both are built from the table on
  each read: changing one changes nothing in the object.
- **Construction.** `MonomialProfile(terms)` and `RootExpression(root_table)`
  take the same arguments as the views give back, in any order and with
  dominated terms, and bring them to the form of §2 (`profile_of`,
  `expression_of`). They cap a weight above its key's cap at the cap, and raise
  `ValueError` for a block given two sizes, a negative weight, a field degree
  below 1 or a Jordan length below 1. `MonomialProfile.from_arrays(blocks,
  sizes, counts)` builds a profile from the rows directly. A `JordanSet` whose
  lengths are a `range` with step 1 is read as bits without listing it, which
  is what `TFunction.root_expressions` passes for its lengths
  $`1, \ldots, 2^i + 1`$.

Inside a `numba.njit` function both types support `+` and `^` (sum), `*` and
`&` (product), `~` (sum with the constant), `==` and `len`. A profile or an
expression arrives there as its table and returns as an object of its class;
typed lists of them pass in.

## 7. Why One Array

A profile could be three arrays (keys, caps, weights) and an expression three
(degrees, weights, lengths). On the registers the library analyses most
tables have under ten rows, and at that size much of the cost of an operation
is the crossing from Python into the kernel and back, which grew with the
number of arrays passed and returned in the one comparison made: on one
machine (Windows, Python 3.15, numba 0.68), a kernel taking two arrays and
returning one cost about 0.3 µs to call, and one taking six and returning
three about 1.4 µs, more than the arithmetic of a small sum. The same machine
gave these times for one operation from Python:

| Operation | Sets of term objects | Tables |
|---|---|---|
| profile, 1 term + 1 term | 0.51 µs | 0.84 µs |
| profile, 1 term × 1 term | 0.83 µs | 0.91 µs |
| profile, 3 terms + 4 terms | 1.90 µs | 0.89 µs |
| profile, 3 terms × 4 terms | 8.22 µs | 1.03 µs |
| expression, 1 term × 1 term | 1.17 µs | 1.10 µs |
| expression, 3 terms × 4 terms | 11.42 µs | 1.94 µs |
| expression, `extend` | 2.08 µs | 1.97 µs |
| profile from 1 term | 0.19 µs | 1.17 µs |

The first column is the implementation the tables replaced, which held a
Python set of `TermSet` or `JordanSet` objects. A sum of two one-term
profiles costs more than it did, the crossing being a price the set version
did not pay, and so does building a one-term profile, which calls no kernel
and spends its time making the array (`MonomialProfile(...)` with one
`TermSet` was timed). `MonomialProfile.from_merged`, which the profile and
root-expression paths of `CMPR` call, therefore builds each block's one-term
profile once and shares it among the block's bits, which immutability makes
safe. Inside a compiled function
there is no crossing, and an operation on small profiles took about 0.4 µs.
