# Two Measures of Size

[Expansions and Rationality](Expansions%20and%20Rationality.md) showed that an
eventually periodic sequence is the expansion of a fraction $`p/q`$, with $`q > 0`$
odd. Many fractions give the same sequence, and synthesis has to pick one. This
page fixes how a fraction is measured, shows that the fraction in lowest terms
is the one to pick, and counts how many observed bits single it out.

There are two measures. The **2-adic complexity** of a sequence is, in this
repository, the number of value cells in the smallest FCSR generating it, the
$`d`$ of
[FCSR Implementation](../../architecture/registers/FCSR%20Implementation.md).
It is the FCSR counterpart of linear complexity, the length of the smallest LFSR
generating a sequence. The quantity synthesis compares is instead the **size of
the fraction**,

```math
\Phi(p, q) = \max(|p|, |q|),
```

which is `phi` in `fcsrSynthesis.py`. At each discrepancy `BM_FCSR` tests
`phi(num_curr, den_curr) < scale * phi(num_prev, den_prev)`.

The literature uses these names differently, which matters when figures are
compared. In the survey of [Li 2024](../Bibliography.md#li2024), which attributes
the notion to Goresky and Klapper, the 2-adic complexity of a periodic sequence
is $`\log_2 q`$, for $`p/q`$ in lowest terms, and the $`n`$-th 2-adic complexity is
$`\log_2`$ of the least $`\Phi(f, q)`$ over pairs with $`q`$ odd whose expansion
agrees with the sequence on its first $`n`$ bits: both on the $`\log_2 \Phi`$ scale.
Klapper and Goresky's **2-adic span** is the size of the smallest FCSR generating
the sequence, with register size counted as they count it
([Klapper and Goresky 1993](../Bibliography.md#klappergoresky1993),
[Klapper and Goresky 1997](../Bibliography.md#klappergoresky1997)); this page
does not assume it equals $`d`$. In this repository 2-adic complexity always
means the cell count $`d`$, and a figure quoted from a paper has to be labelled
with its scale. `fcsrSynthesis.py` cites
[Hu and Sha 2019](../Bibliography.md#husha2019) as a point of comparison, which
is meaningful only with both sides measured the same way.

## Fractions that generate one sequence

> **Lemma.** Let $`p_0/q_0`$ be in lowest terms with $`q_0 > 0`$ odd. The pairs
> $`(p, q)`$ with $`q > 0`$ odd whose expansion is that of $`p_0/q_0`$ are exactly
> $`(mp_0, mq_0)`$ for odd $`m \geq 1`$.
>
> *Proof.* Two fractions with odd denominators have the same expansion exactly
> when they name the same $`x \in \mathbb{Z}_2`$: $`qx = p`$ and $`q_0x = p_0`$. Then
> $`pq_0 = qq_0x = p_0q`$, an equation between integers. Since $`q_0`$ divides
> $`p_0q`$ and shares no factor with $`p_0`$, it divides $`q`$; writing $`q = mq_0`$
> gives $`p = mp_0`$, with $`m > 0`$ because $`q, q_0 > 0`$ and $`m`$ odd because $`q`$
> is. Conversely $`mp_0/(mq_0)`$ names the same $`x`$. $`\square`$

For example, $`-1/3`$, $`-3/9`$ and $`-5/15`$ all expand to $`1, 0, 1, 0, \ldots`$.
Along such a family $`\Phi(mp_0, mq_0) = m\,\Phi(p_0, q_0)`$, which grows with $`m`$,
so the reduced fraction is the unique $`\Phi`$-minimal one. The convention $`q > 0`$
is what makes $`m`$ positive: without it, $`(-p_0, -q_0)`$ would generate the same
sequence with the same $`\Phi`$.

### The cell count picks the same fraction

`FCSR_size` is what the implementation computes when it needs a cell count for a
given fraction. Writing $`\operatorname{size}(p, q)`$ for it, the code in
`fcsrSynthesis.py` computes

```math
\operatorname{size}(p, q) = \begin{cases}
2 & (p, q) = (1, 1), \\
1 + \lceil \log_2 \max(|p|, q) \rceil & p > 0, \\
\max\bigl(1 + \lceil \log_2(|p|/3 + 1) \rceil,\ \lceil \log_2 q \rceil\bigr) & p \leq 0.
\end{cases}
```

This is a count *sufficient* to realize $`p/q`$ under the encoding
`FCSR.state_from_frac` uses to turn a fraction into a register state, and it
need not be the least $`d`$ over all FCSRs generating the sequence.
`FCSR_size(-1, 1)` returns $`2`$, while `FCSR(1, 1)` is a register with a single
value cell whose state `[1]` emits $`1, 1, 1, \ldots`$, the expansion of $`-1/1`$.

Within one family $`(mp_0, mq_0)`$, $`\operatorname{size}`$ is smallest at the
reduced fraction $`m = 1`$, though not always only there. Multiplying by $`m > 0`$
keeps the sign of the numerator, so one branch of the formula applies to the
whole family.

- **Non-positive numerator.** The value is non-decreasing in $`|p| = m|p_0|`$ and
  $`q = mq_0`$, so $`m = 1`$ is a minimum, and it can be tied:
  $`\operatorname{size}(-1, 1) = \max(1 + 1, 0) = 2`$ and
  $`\operatorname{size}(-3, 3) = \max(1 + 1, 2) = 2`$.
- **Positive numerator.** For $`(p_0, q_0) = (1, 1)`$ the special value $`2`$ is below
  $`\operatorname{size}(m, m) = 1 + \lceil \log_2 m \rceil \geq 3`$ for every
  $`m \geq 3`$. Otherwise
  $`\Phi_0 = \Phi(p_0, q_0) \geq 2`$, and with $`a = \lceil \log_2 \Phi_0 \rceil`$,
  $`\Phi_0 > 2^{a-1}`$ gives $`3\Phi_0 > 2^a`$, so
  $`\lceil \log_2 m\Phi_0 \rceil \geq a + 1`$ for $`m \geq 3`$. Either way $`m = 1`$ is
  the unique minimum.

This is what the convention of not reducing a fraction before encoding it
([FCSR Implementation](../../architecture/registers/fcsr-implementation/Encoding%20a%20Fraction.md)
§Encoding a fraction) needs: `from_seq`, which encodes the fraction `BM_FCSR`
returns without reducing it, loses nothing in register size, provided `BM_FCSR`
returns the $`\Phi`$-minimal fraction. That proviso is the step
[How many bits pin the minimal fraction](#how-many-bits-pin-the-minimal-fraction)
leaves to the algorithm's source.

Across *different* sequences the two measures need not be in the same order. In
the positive branch $`\operatorname{size} = 1 + \lceil \log_2 \Phi \rceil`$, but the
non-positive branch depends on $`|p|`$ and $`q`$ separately. At $`-70/1`$,
$`\Phi = 70`$ and $`\operatorname{size} = 6`$; at $`-1/65`$, $`\Phi = 65`$ and
$`\operatorname{size} = 7`$: the larger $`\Phi`$ with the smaller cell count.

## How many bits pin the minimal fraction

Two different fractions can agree on a prefix. The integer $`5`$, which is
$`1, 0, 1, 0, 0, \ldots`$, agrees with $`-1/3`$, which is $`1, 0, 1, 0, 1, \ldots`$,
on four bits. So a fraction consistent with the bits seen so far is only known to
be *the* fraction once enough bits have been seen. The answer below is
$`N > 2\log_2 \Phi + 1`$. Matching $`\log_2 \Phi`$ with an LFSR's length $`L`$, this
is the $`2L`$ bits Berlekamp–Massey needs, plus one.

Agreement on a prefix is a congruence. Carries move only upward, so the low $`N`$
bits of a sum or product depend only on the low $`N`$ bits of the operands, and
keeping the low $`N`$ bits is a ring homomorphism $`\mathbb{Z}_2 \to \mathbb{Z}/2^N`$,
which on $`\mathbb{Z}`$ is reduction mod $`2^N`$.

> **Lemma.** Let $`p_1/q_1`$ and $`p_2/q_2`$ have odd denominators. Their
> expansions agree on the first $`N`$ bits if and only if
> $`2^N \mid p_1q_2 - p_2q_1`$.
>
> *Proof.* Agreement on $`N`$ bits means
> $`p_1q_1^{-1} \equiv p_2q_2^{-1} \pmod{2^N}`$, the inverses existing because
> $`q_1, q_2`$ are odd. Multiplying by the unit $`q_1q_2`$ turns this into
> $`p_1q_2 \equiv p_2q_1 \pmod{2^N}`$. $`\square`$

In the example, $`(-1)\cdot 1 - 5 \cdot 3 = -16`$, divisible by $`2^4`$ and not by
$`2^5`$: four bits of agreement, exactly.

> **Proposition.** If in addition $`2\,\Phi_1\Phi_2 < 2^N`$, where
> $`\Phi_i = \Phi(p_i, q_i)`$, then $`p_1/q_1 = p_2/q_2`$ as rationals, and the two
> expansions agree everywhere.
>
> *Proof.* $`|p_1q_2 - p_2q_1| \leq |p_1||q_2| + |p_2||q_1| \leq 2\,\Phi_1\Phi_2 < 2^N`$,
> and the only multiple of $`2^N`$ that small is $`0`$. $`\square`$

The factor $`2`$ in the hypothesis, from bounding a difference of two products
each up to $`\Phi_1\Phi_2`$, is where the extra bit comes from.

Equal as rationals is weaker than equal as pairs, and the difference matters:
$`-1/3`$ and $`-3/9`$ satisfy the hypothesis at $`N = 8`$ ($`2\Phi_1\Phi_2 = 54 < 256`$)
and are different pairs, and a fraction and its reduction name *different
registers*, as
[FCSR Implementation](../../architecture/registers/fcsr-implementation/Encoding%20a%20Fraction.md)
§Encoding a fraction shows. Minimality closes the gap.

> **Corollary.** Let $`p/q`$ generate the observed sequence, with $`q > 0`$ odd and
> $`\Phi = \Phi(p,q)`$ minimal among all such fractions generating it, and
> suppose $`N > 1 + 2\log_2 \Phi`$, so that $`2\Phi^2 < 2^N`$. Then $`(p,q)`$ is the
> **only** pair with $`q' > 0`$ odd and $`\Phi' \leq \Phi`$ whose expansion agrees
> with the sequence on $`N`$ bits.
>
> *Proof.* By the [lemma on one sequence's fractions](#fractions-that-generate-one-sequence),
> $`p/q`$ is in lowest terms. A competitor $`p'/q'`$ with $`\Phi' \leq \Phi`$ agreeing
> on $`N`$ bits has $`2\Phi'\Phi \leq 2\Phi^2 < 2^N`$, so by the proposition it
> generates the same sequence, and by that lemma $`(p', q') = (mp, mq)`$ for an odd
> $`m \geq 1`$. Then $`\Phi' = m\Phi \leq \Phi`$ forces $`m = 1`$. $`\square`$

So past $`2\log_2\Phi + 1`$ observed bits, a search that returns a consistent
fraction no larger than the true minimum has returned that minimum, because no
other fraction qualifies.

What the corollary does not supply is that `BM_FCSR`'s approximation loop does
return a fraction with $`\Phi' \leq \Phi`$, rather than merely a consistent one.
That is a property of the algorithm, not of the arithmetic. The reference for it
is [Klapper and Goresky 1993](../Bibliography.md#klappergoresky1993), the primary
source for the algorithm `BM_FCSR` follows, with some modifications taken from
[Klapper and Goresky 1997](../Bibliography.md#klappergoresky1997). When reading
its guarantee against this implementation, note that `fcsrSynthesis.py`'s `D()`
helper follows
[Arnault, Berger and Minier 2005](../Bibliography.md#arnaultbergerminier2005)
instead of the published version.
