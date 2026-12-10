# Algebraic Feedback Shift Registers

An LFSR expands a fraction of polynomials in powers of $`x`$, and an FCSR expands
a fraction of integers in powers of $`2`$. The earlier pages ran the two side by
side; this page shows that they are two cases of one construction, the
**algebraic feedback shift register** (AFSR) of
[Klapper and Xu 1999](../Bibliography.md#klapperxu1999), developed in chapter 5
of [Goresky and Klapper 2012](../Bibliography.md#goreskyklapper2012). The
construction needs three ingredients: a ring to compute in, an element to
expand in powers of, and a set of digits. Running the general version explains
which facts on the earlier pages are algebra, true for every AFSR, and which
depend on a notion of size that only the particular rings have.

FRLab has no AFSR implementation; this page is theory only.

## Ring, base and digits

An AFSR is specified by

- an integral domain $`R`$ (a commutative ring in which $`ab = 0`$ forces $`a = 0`$
  or $`b = 0`$),
- a nonzero element $`\pi \in R`$ that is not a unit, the base, and
- a set $`S \subset R`$ containing exactly one element of each residue class of
  $`R/(\pi)`$, the digits.

| Register | $`R`$ | $`\pi`$ | $`S`$ | $`R/(\pi)`$ |
|---|---|---|---|---|
| LFSR | $`\mathbb{F}_2[x]`$ | $`x`$ | $`\{0, 1\}`$ | $`\mathbb{F}_2`$ |
| FCSR | $`\mathbb{Z}`$ | $`2`$ | $`\{0, 1\}`$ | $`\mathbb{F}_2`$ |
| FCSR with base $`N \geq 2`$ | $`\mathbb{Z}`$ | $`N`$ | $`\{0, \ldots, N-1\}`$ | $`\mathbb{Z}/N`$ |
| (example below) | $`\mathbb{Z}[i]`$ | $`1 + i`$ | $`\{0, 1\}`$ | $`\mathbb{F}_2`$ |

The first two rows are the registers FRLab simulates. The last row is a check
that the definition reaches beyond them: in the Gaussian integers
$`\mathbb{Z}[i]`$, $`i \equiv -1 \pmod{1+i}`$ because $`i - (-1) = 1 + i`$, so
$`a + bi \equiv a + b \pmod{1+i}`$, and the residue classes are the two classes
of $`a + b`$ modulo $`2`$. The digits $`0`$ and $`1`$ represent them.

The strings of digits play the role $`\mathbb{Z}_2`$ plays for the FCSR. The
$`\pi`$-adic completion $`\widehat{R} = \varprojlim R/(\pi^n)`$, built exactly as in
[Two Rings of Sequences](Two%20Rings%20of%20Sequences.md#localizations-and-completions),
is in one-to-one correspondence with the infinite digit strings
$`a_0 a_1 a_2 \cdots`$, read as $`\sum a_i \pi^i`$. The reason is that each class
modulo $`\pi^n`$ is written in exactly one way as
$`a_0 + a_1\pi + \cdots + a_{n-1}\pi^{n-1}`$ with digits in $`S`$. For existence,
take $`a_0`$ the digit with $`r \equiv a_0 \pmod \pi`$, write $`r - a_0 = \pi r'`$, and
repeat with $`r'`$ modulo $`\pi^{n-1}`$; $`r'`$ is well defined modulo
$`\pi^{n-1}`$ because $`\pi y \in (\pi^n)`$ forces $`y \in (\pi^{n-1})`$ by
cancelling $`\pi`$, which an integral domain allows. For uniqueness, two such sums
congruent modulo $`\pi^n`$ have congruent first digits modulo $`\pi`$, hence equal
first digits since $`S`$ holds one per class; cancelling $`\pi`$ from the
difference repeats the argument one place up.

## The map on numerators

Let $`u, q \in R`$ with $`q`$ a unit modulo $`\pi`$. The FCSR's map $`\sigma`$
([Reading off the expansion](Expansions%20and%20Rationality.md#reading-off-the-expansion))
generalizes word for word. The digit of $`u`$ is the unique $`a \in S`$ with
$`u \equiv aq \pmod \pi`$; it exists because $`a`$ must lie in the class of
$`uq^{-1}`$ modulo $`\pi`$, and $`S`$ has exactly one element there. Then
$`u - aq`$ is divisible by $`\pi`$, and

```math
\sigma(u) = \frac{u - aq}{\pi}.
```

For the FCSR, $`a \equiv u \pmod 2`$ and this is $`\sigma(p) = (p - s_0q)/2`$. For
the LFSR, $`q(0) = 1`$, so $`a = u(0)`$, and $`\sigma`$ subtracts $`u(0)\,q`$ to clear
the constant term and divides by $`x`$.

Writing $`a_t`$ for the digit of $`\sigma^t(u)`$, the definition
$`\sigma^t(u) = a_t q + \pi\,\sigma^{t+1}(u)`$, applied $`n`$ times, gives

```math
u = q\,(a_0 + a_1\pi + \cdots + a_{n-1}\pi^{n-1}) + \pi^n \sigma^n(u),
```

so $`q \cdot \sum_i a_i\pi^i = u`$ in $`\widehat{R}`$. And $`q`$ is invertible in
$`\widehat{R}`$: choosing $`v`$ with $`qv \equiv 1 \pmod \pi`$ gives $`qv = 1 - \pi t`$,
and $`1 - \pi t`$ has the inverse $`1 + \pi t + (\pi t)^2 + \cdots`$, whose
partial sums are compatible modulo every $`\pi^n`$. So the digits produced by
$`\sigma`$ are the expansion of the fraction $`u/q`$, the only element of
$`\widehat{R}`$ that $`q`$ multiplies to $`u`$. For the FCSR, applying $`\sigma`$ is
what one clock does to the numerator the state encodes; the AFSR is the register
that does the same over $`R`$.

**Example.** In $`\mathbb{Z}[i]`$ with $`\pi = 1 + i`$, expand $`-1 = -1/1`$. With
$`q = 1`$ the digit of $`u`$ is the parity of the sum of its two coordinates, and
$`\sigma(u) = (u - a)/(1+i)`$:

| $`t`$ | $`\sigma^t(u)`$ | digit | $`\sigma^{t+1}(u)`$ |
|---|---|---|---|
| 0 | $`-1`$ | 1 | $`-2/(1+i) = -1 + i`$ |
| 1 | $`-1 + i`$ | 0 | $`(-1 + i)/(1+i) = i`$ |
| 2 | $`i`$ | 1 | $`(i - 1)/(1+i) = i`$ |

From $`t = 2`$ on the numerator stays at $`i`$, so the expansion is
$`1, 0, 1, 1, 1, \ldots`$. To check it, $`1 + \pi^2(1 + \pi + \pi^2 + \cdots) = 1 + \pi^2/(1 - \pi)`$,
and $`\pi^2 = 2i`$, $`1 - \pi = -i`$, so the sum is $`1 + 2i/(-i) = 1 - 2 = -1`$. The
same check shows that the all-ones string is $`1/(1 - \pi) = 1/(-i) = i`$, the
fixed point the numerators reached. In $`\mathbb{Z}_2`$ the all-ones string is
$`-1`$; which element it names depends on the base.

## Rationality

[Which sequences are rational](Expansions%20and%20Rationality.md#which-sequences-are-rational)
proves both directions for the FCSR. One direction holds in every AFSR; the
other needs more than the algebra.

**Eventually periodic digits come from a fraction.** Let the digits have
preperiod $`k`$ and period $`T`$, with $`A = \sum_{i<k} a_i\pi^i`$ the transient and
$`C = \sum_{i<T} a_{k+i}\pi^i`$ one period, both elements of $`R`$. The tail $`B`$
satisfies $`B = C + \pi^T B`$, so

```math
x = A + \pi^k B = A + \frac{\pi^k C}{1 - \pi^T} = \frac{A(1 - \pi^T) + \pi^k C}{1 - \pi^T},
```

where $`1 - \pi^T`$ is invertible in $`\widehat{R}`$ by the geometric series above
and is nonzero in $`R`$, since $`\pi^T = 1`$ would make $`\pi`$ a unit. The
denominator is congruent to $`1`$ modulo $`\pi`$, so it is one of the $`q`$ the map
$`\sigma`$ accepts. For the FCSR this is the formula with denominator $`2^T - 1`$,
up to the sign of numerator and denominator together.

**A fraction need not give eventually periodic digits.** Take $`R = \mathbb{Q}[x]`$,
$`\pi = x`$ and $`S = \mathbb{Q}`$, the constants. The fraction $`1/(1 - 2x)`$ has
expansion $`\sum 2^i x^i`$, with digits $`1, 2, 4, 8, \ldots`$, never repeating. The
numerators are $`\sigma^t(1) = 2^t`$, all different. Here $`R/(\pi) \cong \mathbb{Q}`$
is infinite, so there are infinitely many digits and infinitely many
numerators to run through.

In the two registers FRLab has, the converse holds because $`\sigma`$ shrinks the
numerator, in a measure of size other than the $`\pi`$-adic one, until it reaches
a finite set it cannot leave:

- **FCSR.** By the triangle inequality, $`|\sigma(p)| \leq (|p| + q)/2`$, so the
  numerator enters $`[-q, q]`$ and stays
  ([Which sequences are rational](Expansions%20and%20Rationality.md#which-sequences-are-rational)).
- **LFSR.** Dividing by $`x`$ lowers the degree by one, so
  $`\deg \sigma(u) \leq \max(\deg u, \deg q) - 1`$. While $`\deg u \geq \deg q`$ the
  degree drops at every step, and once $`\deg u < \deg q`$ the bound keeps it
  there. The numerators end among the $`2^{\deg q}`$ polynomials of degree less
  than $`\deg q`$.

Either way $`\sigma`$ is a function on a finite set, so the numerators repeat, and
with them the digits. For a general $`R`$ the question of when every fraction
has an eventually periodic expansion is taken up in §5.5 (Periodicity) of
[Goresky and Klapper 2012](../Bibliography.md#goreskyklapper2012).

## No transient

The same measures of size say which fractions have purely periodic expansions.
For the FCSR the answer is $`-q \leq p \leq 0`$
([Purely Periodic Sequences](Purely%20Periodic%20Sequences.md)). For the LFSR it
is $`\deg u < \deg q`$, by the same two steps.

- $`\sigma`$ permutes the polynomials of degree less than $`\deg q`$. The degree
  bound above shows it maps them into themselves. If
  $`\sigma(u_1) = \sigma(u_2)`$ then $`u_1 - u_2 = (a_1 - a_2)q`$, and the left side
  has degree less than $`\deg q`$, so $`a_1 = a_2`$ and $`u_1 = u_2`$. An injective
  map of a finite set to itself is a permutation, so every such $`u`$ returns to
  itself and its digits repeat from the first.
- Conversely, a purely periodic expansion with period $`T`$ and block $`C`$, of
  degree less than $`T`$, is $`C/(1 + x^T)`$ (over $`\mathbb{F}_2`$,
  $`1 - x^T = 1 + x^T`$). If it equals $`u/q`$ then $`u(1 + x^T) = Cq`$, an equation
  between polynomials, and comparing degrees, $`\deg u + T < T + \deg q`$.

In both rings the condition bounds the fraction in the size that drives the
converse above: $`|p/q| \leq 1`$ in the real absolute value, with the sign
condition $`p \leq 0`$ on top, and $`\deg u - \deg q < 0`$ in the degree.

## What carries over

| | LFSR | FCSR | AFSR in general |
|---|---|---|---|
| expansions match digit strings one to one | yes | yes | yes |
| $`\sigma`$ reads off the expansion of $`u/q`$ | yes | yes | yes, for $`q`$ a unit mod $`\pi`$ |
| eventually periodic $`\Rightarrow`$ fraction | yes | yes | yes |
| fraction $`\Rightarrow`$ eventually periodic | yes, by degree | yes, by absolute value | not always: $`\mathbb{Q}[x]`$ above |
| purely periodic exactly when | $`\deg u < \deg q`$ | $`-q \leq p \leq 0`$ | depends on the ring |

The first three rows used only that $`R`$ is an integral domain and $`S`$ a set of
representatives. The last two used a size on $`R`$ that $`\sigma`$ decreases.

Two further pieces of the earlier pages are worth reading with this in mind.
[Two Measures of Size](Two%20Measures%20of%20Size.md) proves that the fractions
generating one sequence are the multiples of a fraction in lowest terms. The
proof uses that if $`q_0`$ divides $`p_0q`$ and shares no factor with $`p_0`$, then
$`q_0`$ divides $`q`$. That holds in $`\mathbb{Z}`$ and $`\mathbb{F}_2[x]`$ but not in
every integral domain: in $`\mathbb{Z}[\sqrt{-5}]`$, $`3`$ divides
$`(1 + \sqrt{-5})(1 - \sqrt{-5}) = 6`$ and divides neither factor. And
synthesis, recovering $`u/q`$ from a prefix, is the subject of chapter 17 of
[Goresky and Klapper 2012](../Bibliography.md#goreskyklapper2012), which
presents Xu's rational approximation algorithm for AFSRs.
