# Expansions and Rationality

[Two Rings of Sequences](Two%20Rings%20of%20Sequences.md) built $`\mathbb{Z}_2`$
as the completion of $`\mathbb{Z}`$. This page works with its arithmetic, toward
one result: a bit stream is eventually periodic exactly when it is the 2-adic
expansion of a fraction $`p/q`$ with $`q`$ odd. The tool for both directions is a
single map $`\sigma`$ on numerators, and $`\sigma`$ is also what one clock of an
FCSR does.

## The 2-adic integers

A **2-adic integer** is a sum $`\sum_{i \geq 0} s_i 2^i`$ with $`s_i \in \{0,1\}`$
that need not terminate, added and multiplied with carries passed upward. Each
binary string, read low bit first, is one 2-adic integer, and each 2-adic integer
is one string. Negative integers are infinite strings:

```math
-1 = 1 + 2 + 4 + 8 + \cdots = \ldots1111_2,
```

since adding $`1`$ carries forever and leaves $`0`$.

An odd integer $`q`$ has an inverse, built one bit at a time. If
$`qu \equiv 1 \pmod{2^n}`$, then replacing $`u`$ by $`u + 2^n`$ changes $`qu`$ by
$`q\,2^n \equiv 2^n \pmod{2^{n+1}}`$, so exactly one of $`u`$ and $`u + 2^n`$ satisfies
$`qu \equiv 1 \pmod{2^{n+1}}`$. Starting from $`u = 1`$ modulo $`2`$, each step
fixes one more bit, and the limit is the unique $`u`$ with $`qu = 1`$. For
$`q = 3`$ the bits are $`1, 1, 0, 1, 0, 1, \ldots`$, and multiplying $`3`$ by the
first $`n`$ of them gives $`1`$ plus a multiple of $`2^n`$: $`3 \cdot 11_2 = 9`$,
$`3 \cdot 1011_2 = 33`$, $`3 \cdot 101011_2 = 129`$. An even integer has no inverse,
since its product with anything has low bit $`0`$.

So a fraction $`p/q`$ in lowest terms names an element of $`\mathbb{Z}_2`$, an
$`x`$ with $`qx = p`$, exactly when $`q`$ is odd. If $`q`$ is odd, $`x = pq^{-1}`$ is
that element and the only one. If $`q`$ is even, $`p = qx`$ would have low bit $`0`$,
and $`p`$ and $`q`$ both even contradicts lowest terms.

From here on denominators are odd and positive. Negating $`p`$ and $`q`$ together
leaves the fraction unchanged, so this loses nothing, and the size bound in
[Which sequences are rational](#which-sequences-are-rational) uses $`q > 0`$.

## Reading off the expansion

The low bit of $`p/q`$ is the low bit of $`p`$, because $`q`$ is odd. Subtracting it
and dividing by $`2`$ leaves a fraction with the same denominator:

```math
\frac{p}{q} = s_0 + 2\cdot\frac{\sigma(p)}{q}, \qquad
\sigma(p) = \frac{p - s_0 q}{2}, \qquad s_0 = p \bmod 2.
```

$`p - s_0q`$ is even by the choice of $`s_0`$, so $`\sigma(p)`$ is an integer. The
expansion of $`p/q`$ is therefore the sequence of low bits of
$`p, \sigma(p), \sigma^2(p), \ldots`$.

**Example.** For $`5/7`$:

| $`t`$ | $`\sigma^t(5)`$ | bit $`s_t`$ |
|---|---|---|
| 0 | $`5`$ | 1 |
| 1 | $`(5 - 7)/2 = -1`$ | 1 |
| 2 | $`(-1 - 7)/2 = -4`$ | 0 |
| 3 | $`-4/2 = -2`$ | 0 |
| 4 | $`-2/2 = -1`$ | 1 |

The numerator returns to $`-1`$ at $`t = 4`$, so from $`t = 1`$ on the bits repeat
with period $`3`$: $`5/7 = 1\,\overline{100}`$, low bit first.

**This is what an FCSR does**: one clock is one application of $`\sigma`$, and the
bit it emits is the parity of the current numerator. The identification of a
register state with a numerator, and the proof that the clock acts on it as
$`\sigma`$, are in
[FCSR Implementation](../../architecture/registers/fcsr-implementation/The%20State%20as%20a%20Numerator.md#one-clock-as-an-integer-identity)
§One clock as an integer identity.

## Which sequences are rational

> **Proposition.** A binary sequence is eventually periodic if and only if it is
> the expansion of some $`p/q`$ with $`q`$ odd.

*A repeating block is a geometric series.* Let the block $`s_0 \cdots s_{T-1}`$
repeat forever, and let $`c = \sum_{i<T} s_i 2^i`$ be its value as a $`T`$-bit
integer. Multiplying the string's value $`S`$ by $`2^T`$ shifts it up $`T`$ places,
so $`S`$ and $`2^TS`$ agree from position $`T`$ on, and below it $`S`$ holds $`c`$ and
$`2^TS`$ holds zeros. Hence $`S - 2^TS = c`$, and

```math
S = \frac{c}{1 - 2^T} = -\frac{c}{2^T - 1}.
```

For the block $`10`$, $`c = 1`$, $`T = 2`$, and $`1 + 4 + 16 + \cdots = -1/3`$.

Compare the real binary fraction with the same repeating block. In
$`\mathbb{R}`$, $`0.\overline{s_0 \cdots s_{T-1}}`$ is
$`B \sum_{k \geq 1} 2^{-kT} = B/(2^T - 1)`$, where $`B = \sum_{i<T} s_i 2^{T-1-i}`$ is
the block read most significant bit first; the 2-adic value is
$`c \sum_{k \geq 0} 2^{kT}`$, with $`c`$ read least significant bit first. The denominator is the same, the sign is
opposite, and the block is read in opposite orders: $`0.\overline{10}_2 = 2/3`$,
while $`\overline{10}`$ read 2-adically is $`-1/3`$.

*Eventually periodic implies a fraction.* With a transient of $`k`$ bits whose
value is $`A`$, followed by the repeating block,

```math
S = A + 2^k\cdot\frac{-c}{2^T - 1} = \frac{A(2^T - 1) - 2^k c}{2^T - 1},
```

whose denominator $`2^T - 1`$ is odd. For $`5/7 = 1\,\overline{100}`$, $`A = 1`$,
$`k = 1`$, $`c = 1`$ and $`T = 3`$, and $`S = 1 - 2/7 = 5/7`$.

This direction is what synthesis rests on. Every finite prefix begins the
expansion of some fraction, so a fraction consistent with the bits seen so far
always exists: the prefix read as a non-negative integer, over $`1`$, is one. What the
proposition adds is that an eventually periodic sequence comes from one fixed
fraction, consistent with every prefix. The smallest fraction consistent with a
prefix, in the size $`\Phi(p, q) = \max(|p|, |q|)`$ that synthesis compares, is
therefore never larger than that one, however many bits arrive, and
[Two Measures of Size](Two%20Measures%20of%20Size.md) shows when the two
coincide.

*A fraction gives an eventually periodic sequence.* This direction is what makes
an FCSR's output periodic. It follows from a bound on how fast $`\sigma`$ can
grow a numerator: $`|p - s_0q| \leq |p| + q`$, so

```math
|\sigma(p)| \leq \frac{|p| + q}{2}.
```

If $`|p| > q`$, the right side is less than $`|p|`$, so the magnitude strictly
drops, and a non-negative integer cannot drop forever: some iterate has
$`|p| \leq q`$. From then on the right side is at most $`q`$, so the numerators stay
in $`[-q, q]`$. That interval holds finitely many integers, so two iterates are
equal, and since $`\sigma`$ is a function the numerators repeat from there, and
the bits with them. $`\square`$

In the example the numerators $`5, -1, -4, -2`$ all lie in $`[-7, 7]`$ from the
start, and the cycle $`-1, -4, -2`$ lies in $`[-7, 0]`$.
[Purely Periodic Sequences](Purely%20Periodic%20Sequences.md) shows that every
cycle lies in $`[-q, 0]`$, and that these numerators are exactly the ones with
no transient.
