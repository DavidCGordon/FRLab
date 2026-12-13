# Bijective Register Synthesis

The synthesis routines in `Tools/RegisterSynthesis` take an observed binary
sequence and return a short feedback shift register that generates it. By
default nothing in the search requires that register's update map to be
invertible. This document describes the `bijective=True` option, which restricts
the search to registers whose update map is a bijection: what the restriction
means, why the condition it imposes on the feedback function is the right one,
and how the same condition is applied on the linear and nonlinear paths.

For Berlekamp-Massey itself — which polynomial it returns, and in which
coefficient convention — see [Polynomial Conventions](../../theory/conventions/Polynomial%20Conventions.md).

## Two maps, kept apart

A Fibonacci-configured register of length $`m`$ carries two functions, and the
index arithmetic below is unreadable unless they are held apart:

- the **feedback function** $`f : \mathbb{F}_2^m \to \mathbb{F}_2`$, which
  produces one bit;
- the **update map** $`F : \mathbb{F}_2^m \to \mathbb{F}_2^m`$, which produces the
  next state, $`F(s) = (s_1, \ldots, s_{m-1}, f(s))`$.

Synthesis searches for $`f`$. Invertibility is a property of $`F`$. The whole point
of this option is that the second can be imposed as a condition on the first.

Seed the register with the first $`m`$ bits of a sequence and the state at time
$`t`$ is the length-$`m`$ **frame** $`s_t = (\text{seq}[t], \ldots, \text{seq}[t+m-1])`$.
Under that identification $`F(s_t) = s_{t+1}`$ holds automatically in the shifted
coordinates — both sides carry $`\text{seq}[t+1..t+m-1]`$ — and only the last
coordinate is a real constraint:

```math
\text{the register generates seq} \iff f(\text{seq}[t], \ldots, \text{seq}[t+m-1]) = \text{seq}[t+m] \quad\text{for every } t.
```

## When is the update map a bijection?

$`F`$ discards $`s_0`$ and shifts the rest, so $`s_1, \ldots, s_{m-1}`$ survive into
$`F(s)`$ unchanged. Inverting $`F`$ is therefore free in every coordinate but one:
the question is whether $`s_0`$ can be recovered from $`F(s)`$.

Since $`x^2 = x`$ over $`\mathbb{F}_2`$, every Boolean function has a unique
multilinear representative — its ANF (see
[Algebraic Normal Form](../../theory/boolean-functions/Algebraic%20Normal%20Form.md)) — so $`f`$ splits
uniquely on whether a monomial contains $`s_0`$:

```math
f(s) = s_0 \cdot A(s_1, \ldots, s_{m-1}) \;\oplus\; B(s_1, \ldots, s_{m-1}).
```

> **Proposition.** $`F`$ is a bijection if and only if $`A \equiv 1`$.
>
> *Proof.* Fix $`u = (s_1, \ldots, s_{m-1})`$. The two states $`(0, u)`$ and $`(1, u)`$
> have the same image under the shift, so they collide under $`F`$ exactly when
> $`f(0,u) = f(1,u)`$, i.e. when $`B(u) = A(u) \oplus B(u)`$, i.e. when $`A(u) = 0`$.
>
> If $`A \equiv 1`$ no such collision exists, and distinct states differing
> anywhere else already differ in the shifted coordinates, so $`F`$ is injective —
> hence bijective, the domain being finite. If $`A(u) = 0`$ for some $`u`$, then
> $`(0,u)`$ and $`(1,u)`$ collide and $`F`$ is not injective. $`\square`$

So bijectivity is exactly the requirement that the discarded bit enter the
feedback **linearly and alone**:

```math
f(s) = s_0 \oplus B(s_1, \ldots, s_{m-1}).
```

A linear register satisfies this whenever bit $`0`$ is a tap, since all its
monomials are singletons and $`A`$ is then the constant $`1`$.

## The reduction: search over the internal window

Substituting the constrained shape into the generation condition gives

```math
\text{seq}[t+m] = \text{seq}[t] \;\oplus\; B(\text{seq}[t+1], \ldots, \text{seq}[t+m-1]).
```

Both occurrences of $`\text{seq}`$ outside $`B`$ are observed values, so move them
together:

```math
B(\underbrace{\text{seq}[t+1], \ldots, \text{seq}[t+m-1]}_{\textstyle w_t,\ m-1 \text{ bits}}) \;=\; \underbrace{\text{seq}[t+m] \oplus \text{seq}[t]}_{\textstyle d_t}.
```

Two things changed, and one did not.

- The argument is the **internal window** $`w_t`$, of $`m-1`$ bits: the frame with
  the discarded bit removed, that bit having moved to the other side.
- The target $`d_t`$ is a lag-$`m`$ difference rather than a single observed bit;
  the pair $`(w_t, d_t)`$ spans $`\text{seq}[t..t+m]`$, one position wider than a
  state.
- $`B`$ is **unconstrained**. The bijectivity requirement is now carried entirely
  by the *shape* of the equation, not by any restriction on $`B`$.

That is the whole change. The search no longer ranges over feedback functions on
the full frame subject to an invertibility side-condition; it ranges over $`B`$ on
the internal window, with no side-condition at all. Every $`B`$ yields a bijective
register, and every bijective register arises this way.

## The consistency condition on each path

What remains is a consistency question, and it is the same question each
synthesis path answers in the unconstrained search — asked about $`(w_t, d_t)`$
instead of about frames and next bits. A fit exists at length $`m`$ exactly when the pairs are consistent; the two
paths differ only in what $`B`$ is allowed to be.

**Nonlinear** (`BM_NL`). $`B`$ may be any Boolean function, so the pairs are
consistent iff no two agree on the window and disagree on the target:

```math
w_{t_1} = w_{t_2} \implies d_{t_1} = d_{t_2}.
```

This is a lookup table. When it is consistent, $`B`$ is read off it directly as
the XOR of the minterms selecting the windows where $`d_t = 1`$, and $`f`$ is
assembled as $`s_0 \oplus B`$. Note this is the same obstruction the unconstrained
`BM_NL` grows its frame to avoid — a repeated argument demanding two different
outputs — applied to the internal window and the lag-$`m`$ difference.

**Linear** (`berlekamp_massey`). $`B`$ must itself be linear, so
$`B(w_t) = d_t`$ is not a table but a system of $`\mathbb{F}_2`$-linear equations in
the $`m-1`$ unknown tap coefficients. Consistency is solvability, which
elimination decides; a free variable is a genuine choice among fits.

In both cases the search takes the least $`m`$ for which the condition holds, so
the result is the shortest bijective register generating the sequence. Because
the bijective feedbacks are a subset of those the unconstrained search ranges
over, that length is at least the unconstrained one, and typically equal or one
greater.

## The precondition: the sequence must be purely periodic

A bijection on a finite set puts every element on a cycle, so a bijective
register emits a **purely periodic** sequence from any seed — one with no
transient. This is a condition on the input, not merely a property of the
output, and it is the one way to use the flag wrongly.

If the sequence has a genuine transient, no bijective register reproduces it,
and the search does not fail cleanly — it degenerates. Write $`N`$ for the number of
observed bits, $`\rho`$ for the least period and $`\tau`$ for the minimal preperiod. Positions $`t_1 = \tau - 1`$ and
$`t_2 = \tau - 1 + \rho`$ have equal windows, since every index in them is at least
$`\tau`$ and so lies in the periodic part; and their targets differ, because
$`d_{t_1} \oplus d_{t_2} = \text{seq}[\tau-1] \oplus \text{seq}[\tau-1+\rho] = 1`$
by minimality of $`\tau`$. Both positions are in range whenever
$`m \leq N - \tau - \rho`$, so every such length is inconsistent and the returned
length is at least $`N - \tau - \rho + 1`$ — growing with the length of the
observation rather than reporting a property of the source.

The symptom is therefore a returned length that tracks $`N`$. Fitting two prefixes
of different lengths distinguishes the cases: a genuine fit is stable, a
degenerate one grows with slope $`1`$.

## How one sequence is fitted

Each search runs compiled, on a layout chosen for its inner step.
`test/spec_tests/Tools/test_synthesis_kernels.py` checks the two linear fits
against a search over every candidate length and every choice of taps, on all
sequences of up to 8 bits (plain) and 9 bits (bijective), and checks the
nonlinear fits by evaluating the feedback returned on every frame of four
sequences. At the sizes the fits are used at, it checks that the polynomial
convolves the sequence to zero (up to 300,000 bits, and a complexity of about
70,000), that the packed fit equals the bit-sliced one, and that the
registers `Fibonacci.from_seq`, `Galois.from_seq` and `FCSR.from_seq` build
from a fit reproduce the sequence (complexities in the thousands), the
bijective ones also backwards after `invert()`.

In the first paragraph below, and in [Several sequences at once](#several-sequences-at-once),
$`B`$ and $`m`$ are the Berlekamp–Massey algorithm's: a polynomial and the
step of the last change of length. Elsewhere on this page they are the
feedback's remainder and the register's length.

**The plain linear fit, on packed words** (`_bm_words` in
`src/FRLab/Tools/RegisterSynthesis/lfsrSynthesis.py`). At step $`n`$ the
Berlekamp–Massey algorithm holds the length $`L`$, the connection polynomial
$`C`$, and the polynomial $`B`$ and length $`L'`$ from before the last change of
length, which was at step $`m`$. It computes the discrepancy
$`d = \sum_{i=0}^{L} c_i s_{n-i}`$; if $`d = 1`$ it replaces $`C`$ by
$`C + x^{n-m} B`$, and if also $`2L \le n`$ the length becomes $`n + 1 - L`$,
$`B`$ the old $`C`$, $`L'`$ the old $`L`$ and $`m = n`$. The kernel holds $`C`$,
$`B`$ and the sequence 64 coefficients to a word, coefficient $`i`$ of a
polynomial as bit $`i`$. The discrepancy pairs $`C`$ read upward with the
sequence read downward, so the sequence is stored reversed: with $`T`$ the
index of the last term the array can hold, term $`s_n`$ is bit $`T - n`$. Then
$`s_{n-i}`$ is bit $`(T - n) + i`$, the terms a step needs are the $`L + 1`$ bits
from bit $`T - n`$ upward in the order of the coefficients of $`C`$, and $`d`$ is
the parity of the AND of $`C`$ with that run of bits, shifted into place a word
at a time. The update is an XOR with $`B`$ shifted by $`n - m`$ bits. Since
$`\deg C \le L`$ and $`\deg B \le L'`$, a discrepancy reads
$`\lfloor L/64 \rfloor + 1`$ words of $`C`$ and as many of the sequence, or one
more when the run does not start at a word; an update writes
$`\lfloor L'/64 \rfloor + 1`$ words, or one more when $`n - m`$ is not a multiple
of 64, and copies the words of $`C`$ when the length grows. A layout of one
coefficient to a byte reads $`L + 1`$ bytes of each for the discrepancy.

The algorithm starts from $`C = B = 1`$, $`L = 0`$ and $`m = -1`$. At the first
nonzero term, at step $`n`$, the update therefore
gives $`C = 1 + x^{n+1}`$ and $`L = n + 1`$. All $`L + 1`$ coefficients are
returned, including when that term is the last of the sequence and $`L`$ is the
sequence's whole length.

`berlekamp_massey_iterator` runs the same kernel a chunk at a time, so each
yield is the fit `berlekamp_massey` gives for the bits read so far. Its array
of the sequence doubles when it fills: with capacity $`c`$ bits, $`T = c - 1`$,
and doubling moves term $`n`$ from bit $`c - 1 - n`$ to bit $`2c - 1 - n`$, up by
$`c`$ bits, which is a move of whole words.

**The bijective linear fit, by elimination on packed rows** (`_bijective_fit`).
For each length $`m`$ in turn the equation of position $`t`$ has the $`m - 1`$
coefficients $`w_t = (s_{t+1}, \ldots, s_{t+m-1})`$ and the target
$`d_t = s_{t+m} \oplus s_t`$. With the sequence packed forward, term $`n`$ as bit
$`n`$, the bits $`t + 1`$ to $`t + m`$ are the coefficients followed by
$`s_{t+m}`$: the row is that run of $`m`$ bits with $`s_t`$ added to its last
bit. Rows are reduced as they are read against an echelon basis, each basis
row kept under the lowest column in which it has a 1. A row is reduced by
adding the basis row kept under its own lowest 1, until one of three things
happens: that column has no basis row, and the row joins the basis there; the
row becomes zero, a combination of the rows before it; or only its target bit
is left, which is the equation $`0 = 1`$. In the last case the system is
inconsistent and the length is given up at once, without reading the rows
that remain.

At the first length where every row is filed, the basis is solved from the
highest pivot column down with every free coefficient set to 0. This is the
solution reduced row echelon form gives when it takes the columns in
increasing index. The pivot columns do not depend on how the system is eliminated: column
$`c`$ is a pivot exactly when some combination of the rows has its lowest 1 in
column $`c`$, a property of the row space. And once the free coefficients are
0, each pivot coefficient is determined by the equation of its basis row, from
the highest pivot column down. So the polynomial returned is the same one
whatever order the rows are reduced in.

On 10,000 bits of the 12-bit benchmark CMPR's output the search ends at
$`m = 33`$ in 0.8 ms, and on 2,000 bits of the 23-bit CMPR's output at
$`m = 1001`$ in 0.55 s (`synthesis.berlekamp_massey_bijective` and
`synthesis.berlekamp_massey_bijective_long`; one machine, an AMD Zen 5). The
cost grows with the length the search ends at, since every shorter length is
eliminated until it fails.

**The nonlinear fit, from its corrections** (`_nl_steps` in
`src/FRLab/Tools/RegisterSynthesis/nlfsrSynthesis.py`). The feedback `BM_NL`
builds is the first bit of the sequence, as a constant, XOR a list of
minterms. The minterm added at position $`p`$ while the frame length is
$`\ell`$ is 1 exactly on the frames whose most recent $`\ell`$ bits are
$`s_{p-\ell}, \ldots, s_{p-1}`$. So the value the feedback predicts for
position $`n`$ is $`s_0`$ plus the number of corrections $`(p, \ell)`$ with
$`s_{n-i} = s_{p-i}`$ for $`i = 1, \ldots, \ell`$, modulo 2. The kernel keeps
the corrections as the pairs $`(p, \ell)`$ and predicts by that count, and the
`BooleanFunction` is built from the pairs, in order, when the search ends;
`BM_NL_iterator` adds to it, at each yield, the minterms of the corrections
made since the yield before. The length of the longest suffix that occurs
earlier, which together with the counter $`k`$ decides when the frame grows
(the `BM_NL` docstring), is computed by the same prefix-function recurrence
as `KMP_table` on the reversed prefix (`_repeated_suffix`).

**The bijective nonlinear fit, with a hash table** (`_bijective_table`). For
each $`m`$ the windows $`w_t`$ are entered in a hash table under the position
where each first occurs. A later window that lands on an occupied slot is
compared with the window kept there bit by bit before its target is compared,
and moves on to the next slot when the two differ, so the hash decides only
where to look and never whether two windows are equal. Equal windows have
equal hashes and so try the same slots in the same order, and nothing is ever
removed from the table, so a window that occurred before is reached before an
empty slot is. $`B`$ is then the XOR of the minterms of the windows whose target is 1,
in the order the windows first occur.

## Several sequences at once

`berlekamp_massey(sequences)`, given a two-dimensional array with one sequence
per row, returns their joint relation: the shortest relation that every row
satisfies (`joint_relation` in `src/FRLab/Tools/RegisterSynthesis/lfsrSynthesis.py`).
It fits each row with the plain algorithm, then combines the fits.

**The fits, bit-sliced.** The rows are put in the bit-sliced layout of
`Compilation.Sliced`: in groups of $`64 W`$ rows, $`W`$ the 64-bit words of the
processor's widest vector, term $`s_n`$ of every row of a group is one block of
$`W`$ words, row $`j`$ at bit $`j \bmod 64`$ of word $`\lfloor j / 64 \rfloor`$.
The connection polynomial $`C`$ of every row is held the same way, coefficient
$`i`$ of all of them in one block. Each step of the plain algorithm on one row
computes the discrepancy $`d = \sum_{i \le L} c_i s_{n-i}`$ and, if it is 1, adds
$`x^{n-m} B`$ to $`C`$, where $`B`$ is the polynomial before the last change of
length, at step $`m`$; if also $`2L \le n`$, the length becomes $`n + 1 - L`$ and
$`B`$ the old $`C`$. On blocks, the discrepancy of every row is one AND and one
XOR per coefficient, and the addition is `C ^= d & B'` with
$`B' = x^{n-m} B`$, a word operation for 64 rows. The rows differ only in
whether their length changes, which is a mask of the lanes, `grows`; where it
is set, $`B'`$ takes the old $`C`$ instead of keeping its own value. Both choices
are then multiplied by $`x`$ for the next step, in every lane, so $`B'`$ is kept
at an offset that moves by one per step and is never copied. The lengths are
kept per lane, outside the blocks, to form the mask. The loop over coefficients
stops at the largest degree any lane can have: $`\deg C \le L`$ and
$`\deg B' \le n + 1 - L`$ in each lane, both invariants of the plain algorithm.
So each lane computes exactly what the plain algorithm computes on its row, and
`test_rows_fitted_together_match_each_fitted_alone` checks it on 702 rows of
random, LFSR, pre-periodic and zero sequences.

**What it costs.** One step is a few operations on a block of $`W`$ words for
each coefficient up to the largest length in the group, for $`64 W`$ rows, so
its work per row grows as that length divided by 64, in word operations. A
step of one row alone on packed words grows the same way in the row's own
length ([above](#how-one-sequence-is-fitted)): slicing packs 64 rows into a
word, and the single fit packs 64 coefficients into one. The joint fit gains
the width of the vector and saves a call for every row; it pays for running
every lane to the group's largest length and for building the mask of lanes
at each step with a discrepancy. Measured on an AMD
Zen 5 with $`W = 8`$: the fits of 512 random sequences of 8,000 bits take 73 ms
together (`_berlekamp_massey_rows`), against 0.23 ms for one of them alone and
150 ms for all 512 one at a time; on bit 0 of the 23-bit CMPR from 512 random
states, 4,000 bits each, the joint relation takes 11.8 ms against 31 ms for
the 512 fits one at a time (`synthesis.berlekamp_massey_joint` and
`synthesis.berlekamp_massey_rows_alone`).

**The joint relation.** A relation of length $`L`$ with connection polynomial
$`C`$ says $`P(E)\,s = 0`$ for the shift $`E`$, with
$`P(x) = x^L C(1/x) = x^{L - \deg C} C^*(x)`$ and $`C^*`$ the reverse of $`C`$.
The relations every row satisfies are the multiples of the least common
multiple of the rows' $`P`$, which is
$`x^{\max_k (L_k - \deg C_k)} \operatorname{lcm}_k(C_k)^*`$: the connection
polynomial $`\operatorname{lcm}_k C_k`$ with $`\max_k (L_k - \deg C_k)`$ more
steps of length, the extra steps covering the longest pre-period. The
polynomials are multiplied and divided as Python integers, coefficient $`i`$ in
bit $`i`$, and a row's polynomial that already divides the multiple so far
costs one remainder. The fast algebraic attack uses this to fit its linear
relation to 512 states at once ([Algebraic Attacks](../../theory/attacks/Algebraic%20Attacks.md),
"Checking the relation").

## API

`bijective` is accepted uniformly across the batch fits, their iterators, and
both register constructors. It defaults to `False` everywhere, and with `False`
each function runs its unconstrained search.

```python
berlekamp_massey(seq, bijective=False)                          # -> (L, polynomial)
BM_NL(seq, bijective=False)                                     # -> (m, f)

berlekamp_massey_iterator(seq, yield_rate, bijective=False)     # -> yields (L, polynomial)
BM_NL_iterator(seq, yield_rate, yield_corrected, bijective=False)  # -> yields (m, f)

Fibonacci.from_seq(seq, nonlinear=False, bijective=False)        # -> (state, register)
Galois.from_seq(seq, bijective=False)                            # -> (state, register)
```

Each iterator agrees with its batch counterpart on the full sequence, and
each yield of `berlekamp_massey_iterator` is the batch fit of the bits read so
far. With
`bijective=True` the fit is a rescan over $`m`$ rather than an incremental update,
so the iterators do not stream in that mode: each yield reports the batch fit
for the prefix consumed so far, at the batch cost.

`Galois.from_seq` delegates to the same constrained search. Bijectivity is a
property of the polynomial, not of the realization — the Galois and Fibonacci
registers built from one polynomial have update matrices that are transposes of
each other, so one is invertible exactly when the other is.

A register returned under `bijective=True` reproduces the sequence, is accepted
by `invert()`, and has preperiod $`0`$ from every seed. When no bijective register
shorter than the sequence generates it, the search raises `ValueError` rather
than returning a register that does not.

The nonlinear fit's feedback is $`s_0 \oplus B(s_1, \ldots, s_{m-1})`$ with $`B`$ a
XOR of minterms, and `invert()` reads that form from the gates: the inverse's
feedback is $`s'_{m-1} \oplus B(s'_0, \ldots, s'_{m-2})`$, built on the same
minterms, so inverting costs time linear in the number of gates and the inverse
compiles and clocks at the forward register's cost. The ANF of $`B`$ is no
substitute: a minterm with $`k`$ negated literals expands to $`2^k`$ monomials,
and the bijective fit of 1,600 random bits drawn after `random.seed(1600)` ($`m = 20`$) has a feedback of
23,484 gates whose ANF has 239,539 monomials.

## Source

| | |
|---|---|
| `Tools/RegisterSynthesis/lfsrSynthesis.py` | `berlekamp_massey`, `berlekamp_massey_iterator`; the kernels `_bm_words`, `_bijective_fit`, `_sliced_bm` |
| `Tools/RegisterSynthesis/nlfsrSynthesis.py` | `BM_NL`, `BM_NL_iterator`, `KMP_table`; the kernels `_nl_steps`, `_bijective_table` |
| `FeedbackFunctions/Fibonacci.py` | `from_seq`, `invert`, `_inverse_feedback` |
| `FeedbackFunctions/Galois.py` | `from_seq`, `invert` |
