# Encoding a Fraction: `state_from_frac`

A state is read as an integer $`r`$ with numerator $`p = -r`$ in
[The State as a Numerator](The%20State%20as%20a%20Numerator.md), which also
holds the section cited below as §The top cell is a sign bit when the loop is
open; §Closed and open loop is in
[Register Structure](Register%20Structure.md#closed-and-open-loop).

Going the other way — given $`p/q`$, produce a state — inverts the weighting. The
two branches of `state_from_frac` split on the sign of $`p`$, which is not the
same division as the two regimes: the non-positive branch is regime-independent,
producing a state that reads identically whether the loop is open or closed,
while the positive branch is pinned to the open loop.

**Non-positive $`p`$.** The magnitude $`|p|`$ is split as $`a + 2c`$, distributed by
thirds: $`\lfloor |p|/3 \rfloor`$ to each of $`a`$ and $`c`$, with the remainder going
to $`a`$ (remainder 1) or $`c`$ (remainder 2). The size is

```math
d = \max\big(\lceil \log_2(|p|/3 + 1)\rceil + 1,\ \lceil \log_2 q \rceil\big).
```

The second term is what makes the register exist at all. §Closed and open loop
requires $`q \leq 2^{d+1} - 3`$, and $`d \geq \lceil \log_2 q \rceil`$ gives
$`q \leq 2^d`$, which clears that bound: for $`d \geq 2`$, $`2^d \leq 2^{d+1} - 3`$
since $`2^d \geq 3`$; and $`d = 1`$ forces $`q \leq 2`$, hence $`q = 1 = 2^{d+1} - 3`$
for odd $`q`$. The first term is what makes the split fit, which is the next
paragraph.

The split is a *choice*, and what it has to satisfy is $`a < 2^{d-1}`$ and
$`c < 2^{d-1}`$: the value word must fit the $`d`$ value cells with the top one
clear, and the carry word must fit the $`d-1`$ carry cells. Not every split with
$`a + 2c = |p|`$ satisfies it. At $`|p| = 3`$, $`q = 1`$, $`d = 2`$ the thirds split
$`a = c = 1`$ gives `[1,1,0]`, which emits the expansion of $`-3`$; the alternative
$`a = 3`$, $`c = 0`$ gives `[1,0,1]`, which sets the top value bit — the sign bit of
§The top cell is a sign bit when the loop is open — and emits $`1,0,0,0,\ldots`$,
the expansion of $`+1`$ instead.

The thirds split does satisfy it, by residue. The sizing gives
$`2^{d-1} \geq |p|/3 + 1`$, and $`2^{d-1}`$ is an integer:

- $`|p| = 3k`$: $`a = c = k`$, and $`2^{d-1} \geq k + 1 > k`$.
- $`|p| = 3k+1`$: $`a = k+1`$, $`c = k`$, and $`2^{d-1} \geq k + 4/3`$; since
  $`2^{d-1}`$ is an integer and $`k + 4/3`$ is not, $`2^{d-1} \geq k + 2 > k+1`$.
- $`|p| = 3k+2`$: $`a = k`$, $`c = k+1`$, and $`2^{d-1} \geq k + 5/3`$, again a
  non-integer bound, so $`2^{d-1} \geq k + 2 > k+1`$.

Keeping both components small is a secondary benefit — it is what keeps $`d`$
itself small — but it is $`a, c < 2^{d-1}`$ that makes the state correct.

That bound is also what makes the branch regime-independent. With
$`a < 2^{d-1}`$ the top value bit $`v_{d-1}`$ is $`0`$, and at $`v_{d-1} = 0`$ the open
reading $`a + 2c - 2^dv_{d-1}`$ and the closed reading $`a + 2c`$ agree; either way
$`r = a + 2c = |p|`$, so $`p = -r`$ as required. The branch needs that
independence, because it lands in both regimes — the two fractions of the next
paragraph are one
of each: $`-1/3`$ sits on `FCSR(2, 3)`, closed at $`q = 3 = 2^2 - 1`$, and $`-3/9`$ on
`FCSR(4, 9)`, open at $`q = 9 < 15`$.

The fraction is deliberately **not** reduced first, and the reason is that
reducing it would silently change which register is meant.

A fraction and its reduction generate the *same sequence* — $`-3/9`$ and $`-1/3`$
both expand to $`1,0,1,0,\ldots`$ — but they name different registers. The
denominator is the connection integer, so reducing changes the tap word
$`(q+1)/2`$ and therefore the whole machine: $`-3/9`$ lives on `FCSR(4, 9)` in state
`[1,1,0,0,0,0,0]`, while $`-1/3`$ lives on `FCSR(2, 3)` in state `[1,0,0]`. The
unreduced fraction has the larger $`q`$, the larger numerator and the larger
register, and the same output.

Keeping the fraction as given is what preserves that distinction. A caller who
asks for $`p/q`$ gets a state for the register on $`q`$, not for whichever smaller
register happens to emit the same bits — which matters because `from_seq` passes
the recovered denominator straight to the constructor, so the register and the
state have to agree on which $`q`$ they are built for.

**Positive $`p`$.** Here the encoding sets $`a = 2^{d} - p`$ with $`c = 0`$, and sizes

```math
d = 1 + \lceil \log_2 \max(p, q) \rceil,
```

so that $`2^{d} \geq 2\max(p,q)`$ and hence $`q < 2^{d} - 1`$ — the open loop, which
is where a terminating expansion is possible.

The same sizing gives $`2^{d-1} \geq p`$, hence $`2^{d-1} \leq a = 2^d - p < 2^d`$:
the top value bit is set, and the open-loop reading returns
$`r = a - 2^d = -p`$, so the numerator is $`-r = +p`$. What is stored is the two's
complement pattern of $`-p`$ at width $`d`$, not the bits of $`p`$: for $`p = 3`$,
$`q = 1`$ the state is $`a = 5 = 101_2`$, i.e. `[1,0,0,0,1]`, whose value bits
low-first are $`1,0,1`$ while $`p = 3`$ is $`11_2`$.

What comes out is the expansion of $`p/q`$ — not of $`p`$. A terminating expansion
is a finite sum $`\sum_{i < N} s_i 2^i`$, and the values of those sums are exactly
the non-negative integers, so the output terminates if and only if $`p/q`$ is a
non-negative integer. Within this branch, where $`p > 0`$, that is the condition
$`q \mid p`$, and in particular it holds whenever $`q = 1`$. The hypothesis $`p > 0`$
is doing work: $`-3/3 = -1`$ also has $`q \mid p`$, and its expansion
$`1,1,1,\ldots`$ does not terminate. For $`p = 3`$,
$`q = 1`$ the output is $`1,1,0,0,\ldots`$, the binary digits of $`3`$ low bit first
— reconstructed by the carry chain, not the stored pattern shifting out, as the
stored value bits are $`1,0,1`$. For $`p = 1`$, $`q = 3`$ the state is `[1,0,1,0,1]`
and the output is $`1,1,0,1,0,1,\ldots`$, which never terminates: under $`\sigma`$
the numerators run $`1 \mapsto -1 \mapsto -2 \mapsto -1`$, and the last two
repeat.

**The two special cases.** Both are $`q = 1`$, and both are there because the
sizing above is tight at the very bottom of its range.

- $`0/1`$ returns a single cell holding $`0`$: the one fraction needing no register
  at all, emitting zeros forever.
- $`1/1`$ returns two value cells in state `[1,0,1]`. The sizing would give
  $`d = 1`$, where $`q = 2^{d} - 1`$ exactly — closed, and so emitting the expansion
  of $`-1/1`$, all ones, rather than of $`1/1`$. Two cells open the loop, and
  `[1,0,1]` is the state whose sign bit supplies the $`-2`$ making $`r = -1`$ and
  therefore $`p = +1`$. It emits the leading $`1`$ and then falls into `[0,1,1]`,
  which is absorbing and emits zeros.

$`p = q = 1`$ is the only input where the logarithmic sizing fails to clear
$`q < 2^d - 1`$; every other positive numerator has $`\max(p,q) \geq 2`$ and clears
it with room.
