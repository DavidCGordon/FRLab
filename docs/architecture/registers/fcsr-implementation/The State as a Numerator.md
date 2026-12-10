# The State as a Numerator

The cell layout and the closed and open loop regimes are those of
[Register Structure](Register%20Structure.md), which holds the sections cited
below as §What each cell computes and §Closed and open loop.

Each (value, carry) pair contributes $`\text{value} + 2\cdot\text{carry}`$: by
§What each cell computes the carry cell holds the carry-out of the adder whose
sum bit is the value cell beside it, and a carry-out is worth twice its sum bit.
That remark says where the factor $`2`$ comes from; what establishes the
weighting is the integer identity in step 1 below, which is the same statement
written arithmetically. Write $`v_i`$ for the value bits and $`c_i`$ for the carry bits, and
collect them into the two words

```math
a = \sum_{i=0}^{d-1} v_i 2^i, \qquad c = \sum_{i=0}^{d-2} c_i 2^i
```

— the ranges differ because the top value cell has no carry beside it, and a
subscripted $`c_i`$ is a single bit while a bare $`c`$ is the whole word. A state is
then read as the integer

```math
r = a + 2c,
```

and the register emits the 2-adic expansion of $`p/q`$ with

```math
\boxed{\;p = -r.\;}
```

The numerator is the **negation** of the reading — not a rescaling of it, and
not the reading itself. The formula $`r = a + 2c`$ is the closed-loop reading; the
open loop flips one weight inside it, and the derivation below is what forces
the flip rather than a separate convention imposed on top.

## One clock as an integer identity

Both claims — that the numerator is $`-r`$, and that the open loop weights its top
value cell negatively — come out of a single computation: track what one clock
does to $`r`$ as an integer, and compare it with the numerator map
$`\sigma(p) = (p - s_0 q)/2`$ of
[Expansions and Rationality](../../../theory/2-adic-sequences/Expansions%20and%20Rationality.md#reading-off-the-expansion).

Write $`T = (q+1)/2 = \sum_{i=0}^{d-1} t_i 2^i`$ for the tap word (no set bit sits
above index $`d-1`$, by the bound $`q \leq 2^{d+1}-3`$), $`s = \text{out} = v_0`$ for
the output bit, and $`x_i = t_i s`$ for what the feedback injects at position $`i`$.
Primes mark the next state.

1. For $`i \leq d-2`$ the cell pair is a full adder on $`v_{i+1}`$, $`c_i`$ and
   $`x_i`$, so **as integers**
   ```math
   v_{i+1} + c_i + x_i = v_i' + 2c_i'.
   ```
   This is the $`\oplus`$ / $`\mathrm{maj}`$ table of §What each cell computes read
   arithmetically: the tapped row is the full adder on the three inputs, and the
   untapped row is the same identity at $`x_i = 0`$, where XOR is the sum bit and
   AND is the carry.

2. Weight each identity by $`2^i`$ and sum over $`i = 0, \ldots, d-2`$:
   ```math
   \sum_{i=0}^{d-2} 2^i (v_i' + 2c_i') = \frac{a - v_0}{2} + c + s\,(T - t_{d-1}2^{d-1}),
   ```
   using $`\sum_{i=0}^{d-2} 2^i v_{i+1} = \sum_{j=1}^{d-1} 2^{j-1} v_j = (a - v_0)/2`$.

3. **Closed loop** ($`t_{d-1} = 1`$, so $`v_{d-1}' = s`$). The new reading is
   $`r' = \sum_{i=0}^{d-2} 2^i(v_i' + 2c_i') + v_{d-1}' 2^{d-1}`$, so with
   $`r = a + 2c`$ and $`(a - v_0)/2 + c = (r - s)/2`$,
   ```math
   r' = \frac{a - v_0}{2} + c + s(T - 2^{d-1}) + s\,2^{d-1}
        = \frac{r - s}{2} + s\,\frac{q+1}{2} = \frac{r + sq}{2}.
   ```

4. **Open loop** ($`t_{d-1} = 0`$, so $`v_{d-1}' = v_{d-1}`$), reading the state
   with the top weight flipped from $`+2^{d-1}`$ to $`-2^{d-1}`$, i.e.
   $`r = a + 2c - 2^{d} v_{d-1}`$. Now
   $`(a - v_0)/2 + c = (r - s)/2 + 2^{d-1} v_{d-1}`$, and
   ```math
   r' = \left[\frac{a - v_0}{2} + c + sT + v_{d-1}2^{d-1}\right] - 2^{d} v_{d-1}
        = \frac{r - s}{2} + sT = \frac{r + sq}{2},
   ```
   the three $`v_{d-1}`$ terms cancelling as $`2^{d-1} + 2^{d-1} - 2^d = 0`$.

5. Both regimes satisfy $`r' = (r + sq)/2`$, and in both $`s = v_0 = r \bmod 2`$,
   since $`2c`$ and $`2^d v_{d-1}`$ are even. Setting $`p = -r`$ turns the first into
   $`p' = (p - sq)/2`$, which is $`\sigma`$, and the second into $`s = p \bmod 2`$
   (negation preserves parity), which is $`\sigma`$'s bit rule.

6. So one clock carries $`-r`$ exactly as $`\sigma`$ carries a numerator, and the
   bit the register puts out is the bit $`\sigma`$ emits. By induction the output
   sequence is the expansion of $`p/q`$ with $`p`$ the initial $`-r`$. A 2-adic
   integer is determined by its expansion and $`q`$ is fixed, so the numerator is
   determined too: $`p = -r`$. $`\square`$

Step 4 is where the negative weight is forced rather than chosen. The unsigned
reading does not survive the open loop: carrying $`\hat{r} = a + 2c`$ through
step 2 and the same assembly gives
$`\hat{r}' = (\hat{r} + sq)/2 + 2^{d-1} v_{d-1}`$, which is
$`\sigma`$'s recurrence only when $`v_{d-1} = 0`$. And the correction is unique
among weight changes: reading $`r = a + 2c + \lambda v_{d-1}`$ for a constant
$`\lambda`$ gives $`r' = (r-s)/2 - \lambda v_{d-1}/2 + sT + 2^{d-1}v_{d-1} + \lambda v_{d-1}`$, so $`r' = (r + sq)/2`$ demands
$`\lambda/2 + 2^{d-1} = 0`$, that is $`\lambda = -2^{d}`$.

## The top cell is a sign bit when the loop is open

The two regimes differ in exactly one weight: the top value cell $`v_{d-1}`$.

| | weight of $`v_{d-1}`$ in $`r`$ | range of $`p`$ |
|---|---|---|
| closed loop | $`+2^{d-1}`$ | non-positive |
| open loop | $`-2^{d-1}`$ | either sign |

Step 4 above is where that weight comes from: with the top cell holding its own
value, the clock reproduces $`\sigma`$ only under the flipped weight, and no other
constant weight works. The closed loop has no such term because its top cell is
overwritten by the output bit each clock instead of held.

There is a picture that agrees with the computation, and it is worth recording
with the step that makes it legitimate. Extend the register upward with value
cells $`v_j = 1`$ and carry cells $`c_j = 0`$ for every $`j \geq d-1`$, all untapped —
admissible, because an open loop has no taps at or above index $`d-1`$. The
extension starts at the register's own top cell, so this is the picture for a
state with $`v_{d-1} = 1`$; when that cell is $`0`$ there is no tail and the weight
contributes nothing either way. Each
extension position is then a half adder with
$`v_j' = v_{j+1} \oplus c_j = 1 \oplus 0 = 1`$ and
$`c_j' = v_{j+1} \wedge c_j = 0`$, so the extension is **invariant**, and it hands
a $`1`$ down to position $`d-2`$ at every clock — which is exactly what the
self-loop does when the top cell is set. The extension's value is

```math
\sum_{j \geq d-1} 2^j = 2^{d-1}(1 + 2 + 4 + \cdots) = 2^{d-1}\cdot(-1) = -2^{d-1}
```

in $`\mathbb{Z}_2`$, using $`\ldots 1111_2 = -1`$ — the same weight step 4 forces.
This is the resemblance to two's complement, and that is all it is: a
fixed-width register standing in for an infinite tail of $`1`$s above it. The
invariance of the extension is what licenses the substitution; the integer
identity is what proves the weight.

This is why the open loop is where positive numerators live: $`p = -r`$, so a
negative reading is a positive numerator, and only the sign bit can make $`r`$
negative.

For `FCSR(2, 1)`, which is open ($`q = 1 < 3`$), the whole state space is eight
states — three cells, $`\texttt{[}v_0, c_0, v_1\texttt{]}`$ — and at $`d = 2`$ the
reading $`r = a + 2c - 2^dv_{d-1}`$ is $`r = v_0 + 2c_0 - 2v_1`$:

| state | $`r`$ | $`p = -r`$ | emits |
|---|---|---|---|
| `[0,0,0]` | $`0`$ | $`0`$ | $`0,0,0,\ldots`$ |
| `[1,0,0]` | $`1`$ | $`-1`$ | $`1,1,1,\ldots`$ |
| `[0,1,0]` | $`2`$ | $`-2`$ | $`0,1,1,1,\ldots`$ |
| `[1,1,0]` | $`3`$ | $`-3`$ | $`1,0,1,1,1,\ldots`$ |
| `[0,0,1]` | $`-2`$ | $`+2`$ | $`0,1,0,0,\ldots`$ |
| `[1,0,1]` | $`-1`$ | $`+1`$ | $`1,0,0,0,\ldots`$ |
| `[0,1,1]` | $`0`$ | $`0`$ | $`0,0,0,\ldots`$ |
| `[1,1,1]` | $`1`$ | $`-1`$ | $`1,1,1,\ldots`$ |

Two things are visible in the eight rows that the prose elsewhere states
abstractly. The map state $`\mapsto r`$ is many-to-one — `[0,0,0]` and `[0,1,1]`
both read $`0`$, `[1,0,0]` and `[1,1,1]` both read $`1`$ — which §The representable
range below turns into the reason a core numerator does not imply a cyclic
state. And the six attained numerators are exactly the integers of $`[-3, +2]`$,
each once or twice, which is the open-loop range that section computes at
$`d = 2`$.

By contrast `FCSR(3, 7)`, closed since $`q = 7 = 2^3 - 1`$, reads every cell
positively: state `[1,0,0,0,0]` has $`r = 1`$, so $`p = -1`$ and the output is the
expansion of $`-1/7`$, namely $`1,0,0,1,0,0,\ldots`$; state `[1,0,1,1,0]` has
$`a = 3`$, $`c = 2`$, so $`r = 7`$, $`p = -7`$, and the output is the expansion of
$`-7/7 = -1`$, all ones.

## The representable range

In the closed loop every weight is positive, so the bound follows from the
weighting by setting every cell:

```math
\max r = (2^d - 1) + 2(2^{d-1} - 1) = 2^{d+1} - 3,
```

and the representable numerators are exactly

```math
p \in [-(2^{d+1}-3),\; 0],
```

which is $`2^{d+1}-2`$ values, and does not depend on $`q`$. Every intermediate
value is attained: the value bits alone cover $`[0, 2^d-1]`$ in steps of one, and
the carries extend the run without gaps.

Against the periodic core $`[-q, 0]`$, of size $`q+1`$: the representable range is
wider whenever $`q < 2^{d+1}-3`$, and never narrower, since $`q \leq 2^{d+1}-3`$ is
the constructibility bound of §Closed and open loop. The numerators lying
between the two — those in $`[-(2^{d+1}-3),\, -q-1]`$ — are exactly the
representable numerators whose sequences are not purely periodic. That is the
pure-periodicity proposition of
[Purely Periodic Sequences](../../../theory/2-adic-sequences/Purely%20Periodic%20Sequences.md)
(purely periodic iff $`-q \leq p \leq 0`$) restricted to the representable range.

It is a statement about numerators, and it transfers to *states* in one
direction only. A state whose numerator lies outside the core emits a sequence
with a transient, so that state cannot be on a cycle of the register: a state on
a cycle repeats, and so does everything read off it. The converse fails, because
state $`\mapsto r`$ is many-to-one. In `FCSR(2, 3)` — closed, since
$`q = 3 = 2^2 - 1`$ — the states `[0,1,0]` and `[0,0,1]` both read $`r = 2`$, the
first as $`2c`$ with $`c = 1`$, the second as $`a = 2`$ with $`c = 0`$. Both therefore
emit the expansion of $`-2/3`$, which is purely periodic. But both clock to
`[1,0,0]`: position $`0`$ is untapped, so $`v_0' = v_1 \oplus c_0 = 1`$ and
$`c_0' = v_1 \wedge c_0 = 0`$ in each case, and the closed top cell takes
$`v_1' = v_0 = 0`$. The clock map restricted to the states lying on cycles is a
bijection of that set — each cyclic state has its successor and its predecessor
inside its own cycle — so two distinct states with the same successor cannot
both be cyclic. At least one of `[0,1,0]`, `[0,0,1]` is therefore on a
transient while carrying a core numerator.

In the open loop the same count of states covers a range shifted by the sign
bit, running from $`-(2^{d-1}-1) - 2\cdot(2^{d-1}-1)`$ up to $`+2^{d-1}`$ — the
positive end being what a terminating expansion needs.
