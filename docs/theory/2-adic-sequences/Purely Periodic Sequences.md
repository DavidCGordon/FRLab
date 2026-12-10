# Purely Periodic Sequences

[Expansions and Rationality](Expansions%20and%20Rationality.md) showed that the
expansion of $`p/q`$, with $`q > 0`$ odd, is eventually periodic: iterating the map

```math
\sigma(p) = \frac{p - s_0 q}{2}, \qquad s_0 = p \bmod 2,
```

the numerators enter $`[-q, q]`$ and cycle. This page asks which fractions have
no transient at all, so that the sequence repeats from its first bit. The answer
is a single interval of numerators, on which $`\sigma`$ is a permutation; its
cycles give the possible periods, and every other numerator falls into it.

## The numerators with no transient

> **Proposition.** The expansion of $`p/q`$ is purely periodic if and only if
> $`-q \leq p \leq 0`$.

Call $`[-q, 0]`$ the **periodic core**. It holds $`q + 1`$ numerators.

*In the core, $`\sigma`$ is a permutation.* Take $`-q \leq p \leq 0`$. If $`p`$ is
even, $`\sigma(p) = p/2`$ lies between $`-q/2`$ and $`0`$. If $`p`$ is odd,
$`\sigma(p) = (p - q)/2`$ lies between $`(-q - q)/2 = -q`$ and $`(0 - q)/2 < 0`$.
Either way $`\sigma(p)`$ is in the core. And no two core numerators have the same
image: if $`\sigma(p_1) = \sigma(p_2)`$ with $`p_1 \neq p_2`$, then $`p_1`$ and $`p_2`$
have different parities, since on each parity $`\sigma`$ is an injective affine
map; with $`p_1`$ even and $`p_2`$ odd, $`p_1 = p_2 - q`$, and $`p_1 \geq -q`$
forces $`p_2 \geq 0`$, so $`p_2 = 0`$, which is even. A map from a finite set to
itself with no two points sharing an image is a permutation, so every core
numerator returns to itself after some number of steps $`T \geq 1`$, and from
$`\sigma^T(p) = p`$ the bits repeat with period $`T`$ from the very first one.
This proves the "if" direction.

*A purely periodic expansion has its numerator in the core.* If the expansion
repeats a block of value $`c`$ and length $`T`$ from the start, its value is
$`-c/(2^T - 1)`$ by the geometric series of
[Which sequences are rational](Expansions%20and%20Rationality.md#which-sequences-are-rational).
Since $`0 \leq c \leq 2^T - 1`$, that value lies in $`[-1, 0]`$. The 2-adic integer
$`x`$ satisfies both $`qx = p`$ and $`(2^T - 1)x = -c`$, so
$`(2^T - 1)p = (2^T - 1)qx = -cq`$, an equation between integers. Hence
$`p/q = -c/(2^T - 1)`$ as rationals, and $`-1 \leq p/q \leq 0`$. Multiplying by $`q > 0`$ gives $`-q \leq p \leq 0`$.
$`\square`$

**Example.** For $`q = 7`$ the core is $`-7, \ldots, 0`$. The numerator $`5`$ of
$`5/7`$ is outside it, and its expansion $`1\,\overline{100}`$ has a one-bit
transient; $`\sigma(5) = -1`$ is inside, and $`-1/7`$ expands to $`\overline{100}`$
with none. When $`q = 2^T - 1`$, the core is exactly the $`2^T`$ fractions
$`-c/(2^T - 1)`$, one for each $`T`$-bit block $`c`$: at $`q = 3`$, the numerators
$`0, -1, -2, -3`$ expand to $`\overline{00}`$, $`\overline{10}`$, $`\overline{01}`$ and
$`\overline{11}`$.

The two ends of the core are fixed points: $`\sigma(0) = 0`$, the expansion
$`000\ldots`$ of $`0`$, and $`\sigma(-q) = (-q - q)/2 = -q`$, the expansion
$`111\ldots`$ of $`-q/q = -1`$.

## The cycles

The periods available to a given $`q`$ are the lengths of the cycles of $`\sigma`$
on the core. They come from arithmetic modulo $`q`$. Since
$`2\sigma(p) = p - s_0q \equiv p \pmod q`$, reducing modulo $`q`$ turns $`\sigma`$
into multiplication by $`2^{-1}`$, which exists because $`q`$ is odd.

Leave out the fixed point $`0`$. The remaining numerators $`-q, \ldots, -1`$ are
$`q`$ consecutive integers, one in each residue class modulo $`q`$, and $`\sigma`$
maps them to themselves: it maps the core onto itself and fixes $`0`$, so it
cannot send anything else to $`0`$. On these $`q`$ numerators $`\sigma`$ is
therefore multiplication by $`2^{-1}`$ on $`\mathbb{Z}/q`$, and its cycles are the
orbits of that multiplication, which are the orbits of multiplication by $`2`$
traversed backwards.

The orbit of a residue $`r`$ under multiplication by $`2`$ closes after $`k`$ steps
when $`q \mid (2^k - 1)r`$. Writing $`g = \gcd(r, q)`$, this says
$`q/g \mid (2^k - 1)(r/g)`$ with $`r/g`$ coprime to $`q/g`$, that is
$`2^k \equiv 1 \pmod{q/g}`$. So the cycle through $`p`$ has length

```math
\operatorname{ord}_{q/\gcd(p,q)}(2),
```

the multiplicative order of $`2`$ modulo $`q/\gcd(p, q)`$. At $`p = -q`$ this is
$`\operatorname{ord}_1(2) = 1`$, the fixed point. Every cycle length divides
$`\operatorname{ord}_q(2)`$, since each $`q/\gcd(p, q)`$ divides $`q`$, and
$`p = -1`$ attains it.

**Examples.** At $`q = 7`$, $`\operatorname{ord}_7(2) = 3`$, and the six numerators
$`-1, \ldots, -6`$ form two 3-cycles:

```text
-1 -> -4 -> -2 -> -1     bits 1 0 0     -1/7
-3 -> -5 -> -6 -> -3     bits 1 1 0     -3/7
```

At $`q = 9`$, $`\operatorname{ord}_9(2) = 6`$: the six numerators
$`-1, -2, -4, -5, -7, -8`$ coprime to $`9`$ form one 6-cycle, $`-3`$ and $`-6`$ form a
2-cycle ($`\operatorname{ord}_3(2) = 2`$), and $`-9`$ and $`0`$ are fixed, accounting
for all $`6 + 2 + 1 + 1 = 10 = q + 1`$. When $`q`$ is prime and $`2`$ has order
$`q - 1`$ modulo $`q`$, the core is the two fixed points and one cycle through all
of $`-1, \ldots, -(q-1)`$.

## How other numerators fall into the core

The core is closed under $`\sigma`$, but numerators outside it also map into it.
Each core numerator $`r`$ has two preimages under $`\sigma`$ in $`\mathbb{Z}`$:
$`2r`$, which is even, and $`2r + q`$, which is odd. Since $`\sigma`$ permutes the
core, exactly one of the two is in the core, and the other is outside. At
$`q = 7`$ the core numerator $`-1`$ has preimages $`-2`$, in the core, and $`5`$,
outside: the step $`5 \to -1`$ is the transient of $`5/7`$.

The path from outside into the core is direct. Below the core, for $`p < -q`$,
both branches of $`\sigma`$ give at least $`(p - q)/2`$, which is greater than $`p`$
exactly when $`p < -q`$, and at most $`p/2 < 0`$; so negative numerators climb
toward the core without passing $`0`$. Above it, for $`p > 0`$, both branches give
at most $`p/2 < p`$, so positive numerators descend. While $`p`$ is even,
$`\sigma(p) = p/2`$ stays positive. When $`p`$ is odd and $`p > q`$,
$`\sigma(p) = (p - q)/2`$ is still positive; when $`p`$ is odd and $`p \leq q`$, it
lands in $`[-q/2, 0]`$, inside the core. So a positive numerator halves and
shrinks until it is odd and at most $`q`$, then crosses $`0`$ in one step and is in
the core.
