# Two Rings of Sequences

An LFSR and an FCSR both emit a stream of bits $`s_0, s_1, s_2, \ldots`$ and do
different arithmetic on it. An LFSR's output is the power series
$`\sum s_i x^i`$ over $`\mathbb{F}_2`$, added and multiplied without carries; an
FCSR's output is the 2-adic integer $`\sum s_i 2^i`$, added and multiplied with
carries passed upward. This page sets the two rings side by side, so that each
later result about FCSRs can be compared with the LFSR result it mirrors.

Each ring grows from finite strings in two steps. The polynomials
$`\mathbb{F}_2[x]`$ and the integers $`\mathbb{Z}`$ are the strings that end in a
constant run. The **localization** admits the denominators registers produce,
and its elements are the eventually periodic strings. The **completion** admits
every infinite string. The diagram draws $`\mathbb{Z}`$ in the left column and
$`\mathbb{F}_2[x]`$ in the right. Its middle column holds the dyadic rationals
$`\mathbb{Z}[1/2]`$, the rationals $`\mathbb{Q}`$ and the reals $`\mathbb{R}`$, which
read the same strings as ordinary binary fractions.

![Z[x] maps by x ↦ 2, x ↦ 1/2 and reduction mod 2 onto Z, Z[1/2] and F2[x]; below each ring are its localization and its completion, and below those in the outer columns their fields of fractions](../../images/Two-Rings-of-Sequences/rings-and-their-completions.svg)

## Three quotients of Z[x]

The diagram starts from $`\mathbb{Z}[x]`$ at the top and draws three arrows out of
it, each a surjective ring homomorphism labelled by what it does. Each one fixes
a value for $`x`$, and with it a way to read a finite binary string
$`s_0 s_1 \cdots s_{n-1}`$, the polynomial $`\sum s_i x^i`$.

- **$`x \mapsto 2`$, onto $`\mathbb{Z}`$.** Dividing by the monic $`x - 2`$ gives
  $`f = (x - 2)g + f(2)`$ for every $`f \in \mathbb{Z}[x]`$, so $`f(2) = 0`$ exactly
  when $`f \in (2 - x)`$, and $`\mathbb{Z}[x]/(2 - x) \cong \mathbb{Z}`$; the map is
  onto because the constants already reach every integer. A string is read as
  the integer $`\sum s_i 2^i`$, with $`s_0`$ the low bit, and two strings add with
  carries.
- **$`x \mapsto 1/2`$, onto $`\mathbb{Z}[1/2]`$.** Here
  $`\mathbb{Z}[1/2] = \{n/2^k\}`$ is the ring of dyadic rationals, and the kernel is
  $`(1 - 2x)`$: in $`\mathbb{Z}[x]/(1 - 2x)`$ the relation $`2x = 1`$ makes $`x`$ an
  inverse of $`2`$, and $`n/2^k \mapsto n x^k`$ is an inverse map. It is well defined
  because $`2n/2^{k+1}`$ goes to $`2n\,x^{k+1} = n x^k (2x) = n x^k`$, it respects
  sums and products, and the two composites fix the generators $`x`$ and $`1/2`$.
  A string is read as the binary fraction $`\sum s_i 2^{-i}`$, written
  $`s_0 . s_1 s_2 \cdots s_{n-1}`$ in base 2.
- **Reduction mod 2, onto $`\mathbb{F}_2[x]`$.** Its kernel, the polynomials whose
  coefficients are all even, is the ideal $`(2)`$, so
  $`\mathbb{Z}[x]/(2) \cong \mathbb{F}_2[x]`$. A string is read as the polynomial
  $`\sum s_i x^i`$ over $`\mathbb{F}_2`$, and two strings add by bitwise XOR.

## Localizations and completions

Below each of the three rings the diagram draws its localization and its
completion, with an arrow from the localization to the completion. In the outer
columns their fields of fractions sit underneath. In the middle column the
localization and the completion, $`\mathbb{Q}`$ and $`\mathbb{R}`$, are already
fields, so there is no further row.

| | Left | Middle | Right |
|---|---|---|---|
| Ring | $`\mathbb{Z}`$ | $`\mathbb{Z}[1/2]`$ | $`\mathbb{F}_2[x]`$ |
| Localization | $`\mathbb{Z}_{(2)}`$ | $`\mathbb{Q}`$ | $`\mathbb{F}_2[x]_{(x)}`$ |
| Completion | $`\mathbb{Z}_2`$ | $`\mathbb{R}`$ | $`\mathbb{F}_2[[x]]`$ |
| Fields of fractions | $`\mathbb{Q}`$, $`\mathbb{Q}_2`$ | (none needed) | $`\mathbb{F}_2(x)`$, $`\mathbb{F}_2((x))`$ |

**Localization.** The localization makes invertible every element outside one
prime ideal:

```math
\mathbb{Z}_{(2)} = \Bigl\{ \tfrac{a}{b} \in \mathbb{Q} : b \text{ odd} \Bigr\},
\qquad
\mathbb{F}_2[x]_{(x)} = \Bigl\{ \tfrac{a}{b} \in \mathbb{F}_2(x) : b(0) = 1 \Bigr\},
```

since in $`\mathbb{F}_2[x]`$, $`x`$ fails to divide $`b`$ exactly when $`b(0) = 1`$.
These are the fractions registers produce: an FCSR generates $`p/q`$ with $`q`$
odd, and the right-hand localization is shown below to be exactly the eventually
periodic power series. Those are the outputs of LFSRs: an LFSR has finitely many
states, so its output is eventually periodic, and a sequence with preperiod $`k`$
and period $`T`$ satisfies the linear recurrence $`s_{t+k+T} = s_{t+k}`$. In the
middle column, admitting the odd denominators into $`\mathbb{Z}[1/2]`$ gives all of
$`\mathbb{Q}`$, since every rational is $`n/(2^k b)`$ with $`b`$ odd.

**Completion.** For a ring $`R`$ and an element $`\pi`$, the $`\pi`$-adic
completion is the inverse limit $`\varprojlim R/(\pi^n)`$: the sequences
$`(r_1, r_2, \ldots)`$ with $`r_n \in R/(\pi^n)`$ and each $`r_{n+1}`$ reducing to
$`r_n`$. For $`R = \mathbb{Z}`$ and $`\pi = 2`$, a residue modulo $`2^n`$ is an
$`n`$-bit string and $`r_{n+1}`$ extends $`r_n`$ by one bit, so a compatible
sequence is exactly one infinite string: $`\mathbb{Z}_2`$ is the set of all
binary strings $`s_0 s_1 s_2 \cdots`$, in one-to-one correspondence, added and
multiplied with carries passed upward. For $`R = \mathbb{F}_2[x]`$ and
$`\pi = x`$, the quotient $`\mathbb{F}_2[x]/(x^n)`$ is the polynomials of degree
less than $`n`$, again $`n`$-bit strings, and $`\mathbb{F}_2[[x]]`$ is all strings
with carry-free arithmetic. The middle column completes with respect to the
usual absolute value instead: $`\mathbb{R}`$ is the completion of
$`\mathbb{Z}[1/2]`$, because every real number is the limit of its truncated
binary expansions.

The arrow from the localization to the completion needs the localization's new
denominators to be invertible in the completion. In $`\mathbb{Z}_2`$ every element
whose low bit is 1, in particular every odd integer $`b`$, has an inverse, found
one bit at a time: if $`bu \equiv 1 \pmod{2^n}`$, then adding $`2^n`$ to $`u`$
changes $`bu`$ by $`b \cdot 2^n \equiv 2^n \pmod{2^{n+1}}`$, so exactly one of
$`u`$ and $`u + 2^n`$ satisfies $`bu \equiv 1 \pmod{2^{n+1}}`$
([The 2-adic integers](Expansions%20and%20Rationality.md#the-2-adic-integers)
computes the inverse of $`3`$ this way). The same argument with $`x^n`$ in place of $`2^n`$ inverts
every power series with constant term 1 in $`\mathbb{F}_2[[x]]`$.

**Localizing first gives the same completion.** Each column has two routes from
the ring to its completion: the direct arrow, and the path through the
localization. They end at the same place because the localization adds nothing
modulo $`2^n`$. A fraction $`a/b`$ with $`b`$ odd is congruent modulo $`2^n`$ to the
integer $`ab'`$, where $`bb' \equiv 1 \pmod{2^n}`$, since
$`a/b - ab' = a(1 - bb')/b`$ has a numerator divisible by $`2^n`$ and an odd
denominator. And an integer that is $`2^n`$ times a fraction with odd denominator
is $`2^n`$ times an integer. So $`\mathbb{Z}/2^n \to \mathbb{Z}_{(2)}/2^n\mathbb{Z}_{(2)}`$
is an isomorphism at every $`n`$, and the two inverse limits coincide. The same
argument with $`x^n`$ in place of $`2^n`$ applies on the right. In the middle
column, $`\mathbb{Z}[1/2]`$ is already dense in $`\mathbb{R}`$, so completing
$`\mathbb{Q}`$ instead gives $`\mathbb{R}`$ again.

## Reading the columns as strings

On the left a string is read as $`\sum s_i 2^i`$ and on the right as
$`\sum s_i x^i`$. In the middle a string $`s_1 s_2 s_3 \cdots`$ is read as the
binary fraction $`0.s_1 s_2 s_3 \ldots = \sum_{i \geq 1} s_i 2^{-i}`$, taken modulo
1: as an element of $`\mathbb{R}/\mathbb{Z}`$. Every class modulo 1 has a
representative in $`[0, 1)`$ and so is the value of some string, and the
all-ones string, whose value is $`1`$, lands on the class of $`0`$. The three rows
of the middle column are then read through their classes modulo 1,
$`\mathbb{Z}[1/2]/\mathbb{Z}`$, $`\mathbb{Q}/\mathbb{Z}`$ and
$`\mathbb{R}/\mathbb{Z}`$. These are groups under addition, not rings:
$`0 \equiv 1 \pmod 1`$, but $`\tfrac12 \cdot 0 = 0`$ and $`\tfrac12 \cdot 1 = \tfrac12`$
are different modulo 1, so multiplication is not defined on the classes.

| | Left: $`\sum s_i 2^i`$ | Middle: $`\sum_{i \geq 1} s_i 2^{-i} \bmod 1`$ | Right: $`\sum s_i x^i`$ |
|---|---|---|---|
| Ring | $`\mathbb{Z}`$: eventually constant | $`\mathbb{Z}[1/2]/\mathbb{Z}`$: eventually constant | $`\mathbb{F}_2[x]`$: eventually 0 |
| Localization | $`\mathbb{Z}_{(2)}`$: eventually periodic | $`\mathbb{Q}/\mathbb{Z}`$: eventually periodic | $`\mathbb{F}_2[x]_{(x)}`$: eventually periodic |
| Completion | $`\mathbb{Z}_2`$: all strings | $`\mathbb{R}/\mathbb{Z}`$: all strings | $`\mathbb{F}_2[[x]]`$: all strings |

### The rings

- **$`\mathbb{Z}`$: the eventually constant strings.** A non-negative integer has
  a terminating binary expansion, so its string is eventually 0. A negative
  integer $`n`$ is the bitwise complement of $`-n - 1`$: for any string $`y`$, adding
  $`y`$ to its complement gives $`\ldots 1111_2 = -1`$, so the complement of $`y`$
  is $`-1 - y`$, and taking $`y = -n - 1 \geq 0`$ gives $`n`$. Its string is
  therefore eventually 1.
- **$`\mathbb{F}_2[x]`$: the eventually 0 strings**, that is, the finite ones.
  There are no eventually-1 strings here, because negation does nothing in
  $`\mathbb{F}_2`$: the series $`1 + x + x^2 + \cdots = 1/(1 + x)`$ is not a
  polynomial, and it first appears in the localization.
- **$`\mathbb{Z}[1/2]/\mathbb{Z}`$: the eventually constant strings.** A class
  $`n/2^k \bmod 1`$ has a terminating expansion, a string that is eventually 0,
  and a string that is eventually 1 names such a class too:
  $`0.b_1 \cdots b_k 0111\ldots = 0.b_1 \cdots b_k 1`$.

### The localizations

**Right column.** A power series is in $`\mathbb{F}_2[x]_{(x)}`$ exactly when its
string is eventually periodic.

- If the string has preperiod $`k`$ and period $`T`$, with transient polynomial
  $`A`$ of degree less than $`k`$ and one period $`B`$ of degree less than $`T`$, then
  the series is $`A + x^k B\,(1 + x^T + x^{2T} + \cdots) = A + x^k B/(1 + x^T)`$, a
  fraction whose denominator $`1 + x^T`$ has constant term 1.
- Conversely, let $`b(0) = 1`$. Then $`x`$ and $`b`$ are coprime, so $`x`$ is a unit of
  the finite ring $`\mathbb{F}_2[x]/(b)`$ and has some finite order $`T`$ in its
  unit group: $`b`$ divides $`1 + x^T`$. Writing $`1 + x^T = bh`$,
  $`a/b = ah/(1 + x^T) = ah\,(1 + x^T + x^{2T} + \cdots)`$, a sum of finitely many
  shifted copies of the periodic string $`1 0 \cdots 0 1 0 \cdots 0 \cdots`$. Past
  the degree of $`ah`$ the coefficient at position $`n`$ depends only on
  $`n \bmod T`$, so the string is eventually periodic.

**Left column.** A 2-adic integer is in $`\mathbb{Z}_{(2)}`$ exactly when its
string is eventually periodic. This is the proposition of
[Which sequences are rational](Expansions%20and%20Rationality.md#which-sequences-are-rational).
Its first half is the computation above with $`2`$ in place of $`x`$ and
$`1 - 2^T`$ in place of $`1 + x^T`$. In the second half the same finite-order
fact holds — $`2`$ is a unit modulo the odd number $`q`$, so $`q \mid 2^T - 1`$ —
but the last step changes: an integer multiple of a periodic string is no longer
a sum of shifted copies taken bit by bit, because the additions carry.
Expansions and Rationality proves this half by following the map $`\sigma`$
instead.

**Middle column.** A class in $`\mathbb{R}/\mathbb{Z}`$ is in
$`\mathbb{Q}/\mathbb{Z}`$ exactly when its string is eventually periodic; taking
the representative in $`[0, 1)`$, this says a number there is rational exactly
when its binary expansion is eventually periodic.

- For $`p/q \in [0, 1)`$ with $`q > 0`$, the digits come from long division: with
  $`r_0 = p`$, each step sets $`b_i = \lfloor 2r_{i-1}/q \rfloor \in \{0, 1\}`$ and
  $`r_i = 2r_{i-1} - b_i q \in [0, q)`$. The remainders take at most $`q`$ values,
  so one repeats, and since each step depends only on the current remainder, the
  digits repeat from there on.
- Conversely, a period $`B`$ of $`T`$ digits, read most significant digit first,
  contributes $`B(2^{-T} + 2^{-2T} + \cdots) = B/(2^T - 1)`$, so an expansion with
  preperiod $`k`$ and period $`T`$ is $`A/2^k + B/\bigl(2^k(2^T - 1)\bigr)`$ for
  integers $`A`$ and $`B`$, a rational number.

### The completions

In the left and right columns the completion is the set of all strings, each
string a distinct element, as the inverse-limit description shows. In the middle
column every string $`s_1 s_2 \cdots`$ gives a convergent sum and every class in
$`\mathbb{R}/\mathbb{Z}`$ is reached, but a terminating fraction is reached twice:
$`0.1000\ldots`$ and $`0.0111\ldots`$ both equal $`1/2`$. The 2-adic reading makes no
such identification: the strings $`1000\ldots`$ and $`0111\ldots`$ are the distinct
elements $`1`$ and $`2 + 4 + 8 + \cdots = -2`$ of $`\mathbb{Z}_2`$.

In the left and right columns, reducing an element of the localization or the
completion modulo $`2`$, respectively $`x`$, keeps only the first symbol $`s_0`$ of
its string, an element of $`\mathbb{F}_2`$.

## The fields of fractions

The bottom row of the outer columns holds fields of fractions: $`\mathbb{Q}`$ of
$`\mathbb{Z}`$ and of $`\mathbb{Z}_{(2)}`$, $`\mathbb{Q}_2`$ of $`\mathbb{Z}_2`$, and
on the right $`\mathbb{F}_2(x)`$ and $`\mathbb{F}_2((x))`$. In $`\mathbb{Z}_2`$ every
nonzero element is $`2^k u`$ with the low bit of $`u`$ equal to 1 (strip the low
zeros), and such a $`u`$ is invertible, as shown above. So
$`\mathbb{Q}_2 = \mathbb{Z}_2[1/2]`$ is the set of strings with finitely many
digits at negative positions, $`\sum_{i \geq -k} s_i 2^i`$, just as
$`\mathbb{F}_2((x))`$ is the set of Laurent series $`\sum_{i \geq -k} s_i x^i`$. The
middle column's $`\mathbb{Q}`$ and $`\mathbb{R}`$ correspond to the same step taken
in the other direction: dropping "mod 1" allows finitely many digits before the
point, the integer part. $`\mathbb{R}`$ also needs a sign, which $`\mathbb{Q}_2`$
and $`\mathbb{F}_2((x))`$ do not: $`-1`$ is the string $`\ldots 1111`$ in
$`\mathbb{Z}_2`$ and equals $`1`$ in $`\mathbb{F}_2`$.
