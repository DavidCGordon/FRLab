# Decimation, Expansion, and Linear Complexity

This document describes what two operations on a binary sequence do to its [roots](../foundations/Roots%20and%20the%20Algebraic%20Closure.md): **decimation**, which keeps every $`d`$-th sample, and **expansion**, which inserts $`d-1`$ zeros between consecutive samples. For each operation it gives the effect on roots, on [Frobenius orbits](../foundations/Roots%20and%20the%20Algebraic%20Closure.md), and on [Jordan structure](../linear-complexity/Root%20Multiplicities%20and%20Jordan%20Decomposition.md), and it shows how the effects compose. The two operations are the root-level mechanics of [interleaving](Interleaving%20and%20Clock-Controlled%20Registers.md) and [shrinking](Interleaving%20and%20Clock-Controlled%20Registers.md#shrinking): interleaving introduces new roots through expansion (root fans and larger Jordan blocks), and extracting one phase of an interleaved stream is a decimation, which multiplies each root's exponent by $`d`$.

The document assumes the exponential notation $`\alpha^{p/q}`$ for roots and the Frobenius orbit of a root (its orbit under repeated squaring), both from [Roots and the Algebraic Closure](../foundations/Roots%20and%20the%20Algebraic%20Closure.md). It also assumes Jordan blocks as developed in [Root Multiplicities and Jordan Decomposition](../linear-complexity/Root%20Multiplicities%20and%20Jordan%20Decomposition.md): a root $`\alpha`$ carrying a Jordan block of size $`m`$ contributes the terms $`\binom{t}{r}\alpha^t`$, $`0 \le r < m`$, to the sequence. $`L(s)`$ denotes the linear complexity of a sequence $`s`$, abbreviated LC.

Sequences are purely periodic unless a statement says otherwise. Such a sequence is a sum over its roots $`\rho`$,

```math
s[t] = \sum_{\rho} \sum_{r < m_\rho} a_{\rho, r} \binom{t}{r} \rho^t, \qquad a_{\rho, r} \in \overline{\mathbb{F}_2}, \quad a_{\rho, m_\rho - 1} \neq 0,
```

so that $`m_\rho`$ is the Jordan size at $`\rho`$. In a root label $`\alpha^{p/q}`$, $`q`$ is the denominator of that root. The least period of a sequence is written $`T`$.

## Jordan Sizes in the D-Transform

The **D-transform** of a sequence $`s`$ is the power series $`S(D) = \sum_t s[t] D^t`$. Expansion is a substitution in it, and the linear-complexity bound for decimation counts Jordan sizes; this section records how the roots and Jordan sizes of $`s`$ appear in $`S(D)`$.

For each $`r \geq 0`$,

```math
\sum_{t \geq 0} \binom{t}{r} y^t = \frac{y^r}{(1 - y)^{r+1}}.
```

Over $`\mathbb{Z}`$ this is the geometric series $`\sum_t y^t = 1/(1-y)`$ differentiated $`r`$ times, divided by $`r!`$ and multiplied by $`y^r`$; both sides have integer coefficients, so it holds over $`\overline{\mathbb{F}_2}`$ after reduction. With $`y = \rho D`$, the part of $`s`$ at a root $`\rho`$ of Jordan size $`m`$ transforms to

```math
\sum_{r<m} a_{\rho,r} \frac{(\rho D)^r}{(1 - \rho D)^{r+1}} = \frac{N_\rho(D)}{(1 - \rho D)^{m}}, \qquad N_\rho(D) = \sum_{r<m} a_{\rho,r} (\rho D)^r (1 - \rho D)^{m-1-r}.
```

At $`D = \rho^{-1}`$ every term of $`N_\rho`$ except $`r = m-1`$ vanishes, so $`N_\rho(\rho^{-1}) = a_{\rho,m-1} \neq 0`$ and this fraction is in lowest terms; $`N_\rho`$ has degree less than $`m`$. Adding the fractions of distinct roots keeps the sum in lowest terms: a factor $`1 - \rho D`$ of the product of the denominators divides every term of the combined numerator except the one coming from $`\rho`$ itself, which is $`N_\rho`$ times a product of factors $`(1 - \rho' D)`$ with $`\rho' \neq \rho`$. So the D-transform of $`s`$ in lowest terms is $`N(D)/C(D)`$ with $`\deg N < \deg C`$ and

```math
C(D) = \prod_\rho (1 - \rho D)^{m_\rho}.
```

The roots of $`s`$ are the $`\rho`$ with $`1 - \rho D`$ dividing $`C`$, and the Jordan size at $`\rho`$ is the exponent of that factor. Since $`C \cdot S = N`$ is a polynomial of degree less than $`\deg C`$, $`C`$ convolves $`s`$ to zero from position $`\deg C`$ on, and it is the dual minimal polynomial of $`s`$ ([Polynomial Conventions](../conventions/Polynomial%20Conventions.md)). For a D-transform $`N/C`$ in lowest terms the LC is $`\max(\deg C, \deg N + 1)`$ ([Linear Complexity and Berlekamp–Massey](../linear-complexity/registers-as-linear-systems/Linear%20Complexity%20and%20Berlekamp-Massey.md#linear-complexity)), and $`\deg N < \deg C`$ makes this $`\deg C`$:

```math
L(s) = \deg C = \sum_\rho m_\rho.
```

## Decimation

**Decimation by $`d`$** extracts every $`d`$-th sample from a sequence:

```math
s'[t] = s[dt].
```

This is the operation that extracts a single phase from a $`d`$-phase interleaved stream. It is also how the phase sequences of the shrinking generator sample the data: at stride $`q_A`$, the period of the control sequence.

### Root Rule

Decimation turns a term $`\binom{t}{r}\rho^t`$ into $`\binom{dt}{r}(\rho^d)^t`$. Every root moves to its $`d`$-th power; in exponential notation, the exponent is multiplied by $`d`$:

```math
\boxed{\alpha^{p/q} \;\longmapsto\; \alpha^{(dp \bmod q)/q}}
```

For a root of Jordan size 1 that is the whole effect. What happens to larger Jordan blocks is the subject of [Jordan Blocks Under Decimation](#jordan-blocks-under-decimation).

Two roots written over a common denominator $`q`$ (the least common multiple of their orders will do) collide exactly when $`dp_1 \equiv dp_2 \pmod q`$, that is when $`p_1 \equiv p_2 \pmod{q/\gcd(d, q)}`$.

- **$`\gcd(d, q) = 1`$:** the map $`p \mapsto dp`$ is a bijection on $`\mathbb{Z}/q\mathbb{Z}`$, so the roots are permuted and none collide. This is the case in the shrinking generator when $`\gcd(q_A, q_B) = 1`$, where $`q_B`$ is the period of the data sequence: the decimation $`\rho \mapsto \rho^{q_A}`$ of the data roots is then a bijection, so distinct roots stay distinct and each phase has as many roots as the data sequence.

- **$`\gcd(d, q) = g > 1`$:** distinct roots $`\alpha^{p_1/q}`$ and $`\alpha^{p_2/q}`$ with $`p_1 \equiv p_2 \pmod{q/g}`$ map to the same root. Their coefficients, which are elements of $`\overline{\mathbb{F}_2}`$, add, and for roots of Jordan size 1 the merged root is present in the decimated sequence if and only if the sum is nonzero. **LC can drop.** The worst case is $`d = q`$, where every root maps to $`\alpha^0 = 1`$.

Two period-3 sequences decimated by 3 show both outcomes of a collision. Each has the two roots $`\alpha^{1/3}`$ and $`\alpha^{2/3}`$, which both map to 1. The sequence $`1,1,0,1,1,0,\ldots`$ decimates to the all-ones sequence, of LC 1: the coefficients sum to a nonzero value and the merged root survives. The sequence $`0,1,1,0,1,1,\ldots`$ decimates to the zero sequence: the coefficients cancel.

When $`\gcd(d, q) > 1`$ the LC may drop, but it need not. The degree-4 m-sequence of period 15, decimated by 3, has period 5 and still has LC 4: its roots have numerators $`\{1, 2, 4, 8\}`$ over the denominator 15, and these are distinct modulo $`15/3 = 5`$, so no two roots collide.

### Linear Complexity and Period

For $`s`$ of least period $`T`$,

```math
L(s') \leq \min\bigl(L(s),\; T/\gcd(d, T)\bigr).
```

*Second bound.* With $`g = \gcd(d, T)`$, $`s'[t + T/g] = s[dt + (d/g)T] = s[dt] = s'[t]`$, so the period of $`s'`$ divides $`T/g`$, and a sequence of period $`N`$ has LC at most $`N`$.

*First bound.* Decimation turns each term $`\binom{t}{r}\rho^t`$ of $`s`$ into $`\binom{dt}{r}(\rho^d)^t`$, and by the [Binomial Decimation Identity](Binomial%20Decimation%20Identity.md), $`\binom{dt}{r}`$ is, modulo 2, a combination of the $`\binom{t}{i}`$ with $`i \leq r`$. So at each root $`\gamma`$ of $`s'`$ only terms $`\binom{t}{i}\gamma^t`$ with $`i < M_\gamma`$ occur, where $`M_\gamma`$ is the largest $`m_\rho`$ among the roots $`\rho`$ with $`\rho^d = \gamma`$. The Jordan size at $`\gamma`$ is at most $`M_\gamma`$, and summing over $`\gamma`$, $`L(s') \leq \sum_\gamma M_\gamma \leq \sum_\rho m_\rho = L(s)`$.

**Decimation coprime to the period preserves LC and period.** If $`\gcd(d, T) = 1`$, choose $`e`$ with $`de \equiv 1 \pmod T`$. Then $`s'[et] = s[det] = s[t]`$, so $`s`$ is itself the decimation of $`s'`$ by $`e`$. Applying the bound in both directions gives $`L(s') \leq L(s) \leq L(s')`$. For the period: $`s'`$ has period $`T`$, and any period $`P`$ of $`s'`$ is a period of $`s`$, because $`s[t + P] = s'[et + eP] = s'[et] = s[t]`$; so the least period of $`s'`$ is $`T`$.

Being coprime to every root denominator is a weaker condition, and it does not suffice once a Jordan block has size greater than 1. The sequence $`t \bmod 2 = \binom{t}{1}`$ has the single root $`1`$, of denominator 1 and Jordan size 2, so LC 2 and period 2. Every $`d`$ is coprime to the root denominator, but $`d = 2`$ is not coprime to the period, and $`s[2t] = 0`$.

### Frobenius Orbits Under Decimation

Frobenius (squaring) commutes with decimation: the orbit $`\{p, 2p, 4p, \ldots\}`$ maps to $`\{dp, 2dp, 4dp, \ldots\}`$. When $`\gcd(d,q)=1`$, each orbit maps bijectively to another of the same size.

### Coset Weight

In $`\mathbb{F}_{2^e}`$, write a root as the $`k`$-th power of the primitive element, with the exponent $`k`$ taken modulo $`2^e - 1`$; for a root $`\alpha^{p/q}`$ this exponent is $`k = p(2^e-1)/q`$. Squaring the root doubles $`k`$ modulo $`2^e - 1`$, which is a cyclic shift of the $`e`$-bit binary string of $`k`$. The exponents in one Frobenius orbit therefore share a Hamming weight, called the **coset weight** (see [coset classes](../linear-complexity/root-expressions-and-lc-estimation/Root%20Expressions%20and%20Coset%20Classes.md#coset-classes)). The statement is about the exponents $`k`$, not the numerators $`p`$: for $`q = 5`$ and $`e = 4`$ the orbit of numerators $`\{1, 2, 4, 3\}`$ has binary weights $`1, 1, 1, 2`$.

Decimation does not preserve coset weight. For $`e = 4`$ and $`d = 7`$, the exponent $`k = 1`$ (weight 1) maps to $`7`$ (weight 3). Nor is the weight after decimation a function of the weight before it: for $`e = 5`$ and $`d = 3`$, the exponents $`3 = 00011_2`$ and $`5 = 00101_2`$ both have weight 2, and they map to $`9 = 01001_2`$, of weight 2, and $`15 = 01111_2`$, of weight 4. So the effect of decimation cannot be tracked on coset weights alone.

### Jordan Blocks Under Decimation

Write $`d = 2^a d'`$ with $`d'`$ odd. Decimating by $`d`$ is decimating by $`2^a`$ and then by $`d'`$, since $`s[2^a d' t]`$ is the $`d'`$-decimation of $`t \mapsto s[2^a t]`$. The two factors act on Jordan blocks differently.

**Decimation by $`2^a`$.** A Jordan term $`\binom{t}{r}\alpha^t`$ becomes $`\binom{2^a t}{r}(\alpha^{2^a})^t`$. Modulo 2, $`\binom{2^a t}{r}`$ is the coefficient of $`x^r`$ in $`(1+x)^{2^a t}`$. In characteristic 2 squaring is additive, $`(u + v)^2 = u^2 + v^2`$, so $`(1+x)^{2^a} = 1 + x^{2^a}`$ and

```math
(1+x)^{2^a t} = \bigl(1 + x^{2^a}\bigr)^t = \sum_{r'} \binom{t}{r'} x^{2^a r'} \pmod{2}.
```

Reading off the coefficient of $`x^r`$:

```math
\binom{2^a t}{r} \equiv \begin{cases} \binom{t}{r'} & r = 2^a r' \\ 0 & 2^a \nmid r \end{cases} \pmod{2}.
```

The map $`\alpha \mapsto \alpha^{2^a}`$ is injective on $`\overline{\mathbb{F}_2}`$ (from $`x^2 = y^2`$ follows $`(x + y)^2 = 0`$, so $`x = y`$), so no two blocks merge and each is treated on its own. Write the part of the sequence at root $`\alpha`$ as $`\sum_{r=0}^{m-1} b_r \binom{t}{r}\alpha^t`$, writing $`b_r`$ for its coefficients $`a_{\alpha, r}`$. After decimation only the terms with $`r = 2^a r'`$ remain, and they become $`b_{2^a r'}\binom{t}{r'}(\alpha^{2^a})^t`$. The surviving indices are $`0 \leq r' \leq \lfloor (m-1)/2^a \rfloor`$, of which there are $`\lceil m/2^a \rceil`$. The Jordan size after decimation is therefore

```math
m' = 1 + \max\{\, r' : b_{2^a r'} \neq 0 \,\} \;\leq\; \lceil m / 2^a \rceil,
```

with equality if and only if $`b_{2^a \lfloor (m-1)/2^a \rfloor} \neq 0`$. If every $`b_{2^a r'}`$ is zero, the root disappears from the decimated sequence.

The table gives the bound $`\lceil m/2^a \rceil`$ for several block sizes.

| Original $`m`$ | Bound for $`\div 2`$ | Bound for $`\div 4`$ | Bound for $`\div 8`$ |
|---|---|---|---|
| 1 | 1 | 1 | 1 |
| 2 | 1 | 1 | 1 |
| 4 | 2 | 1 | 1 |
| 5 | 3 | 2 | 1 |
| 8 | 4 | 2 | 1 |

The bound is not always attained. The sequence $`s[t] = t \bmod 2 = \binom{t}{1}`$ has Jordan size 2 at the root 1, with $`a_0 = 0`$ and $`a_1 = 1`$. The table entry for $`m = 2`$ decimated by 2 is 1, but $`s[2t] = 0`$: the root disappears.

**Decimation by odd $`d`$.** Suppose the roots $`\rho_1, \ldots, \rho_n`$ of $`s`$ are those with $`\rho_j^d = \gamma`$; $`n = 1`$ is the case of no collision. Let $`\rho_j`$ have Jordan size $`m_j`$ and coefficients $`a_{j,r}`$. The part of the decimated sequence at $`\gamma`$ is

```math
\sum_{j=1}^{n} \sum_{r < m_j} a_{j,r} \binom{dt}{r} \gamma^t.
```

By the [Binomial Decimation Identity](Binomial%20Decimation%20Identity.md#consequences), when $`d`$ is odd, $`\binom{dt}{r} \equiv \binom{t}{r} + (\text{terms } \binom{t}{i},\ i < r) \pmod 2`$: the coefficient of $`\binom{t}{r}`$ is $`d^r`$, which is odd. Let $`M = \max_j m_j`$. No term $`\binom{t}{i}\gamma^t`$ with $`i \geq M`$ appears, and $`\binom{t}{M-1}\gamma^t`$ arises only from $`r = M - 1`$ in the blocks with $`m_j = M`$, each contributing its top coefficient once. Therefore:

- the Jordan size at $`\gamma`$ is at most $`M`$, and equals $`M`$ exactly when $`\sum_{j \,:\, m_j = M} a_{j, M-1} \neq 0`$;
- with no collision this sum is the single nonzero coefficient $`a_{1, m_1 - 1}`$, so **decimation by an odd $`d`$ coprime to every root denominator preserves every Jordan size**;
- if the sum cancels, the size is smaller than $`M`$. The coefficient of $`\binom{t}{i}\gamma^t`$ is then $`\sum_j \sum_{i \le r < m_j} a_{j,r}\, c_{r,i}`$, where $`c_{r,i} \bmod 2`$ is the coordinate of $`\binom{dt}{r}`$ on $`\binom{t}{i}`$ given by the identity, and the Jordan size is one more than the largest $`i`$ at which this coefficient is nonzero; if none is, $`\gamma`$ disappears;
- when every $`m_j = 1`$ this is the coefficient-sum rule of the [Root Rule](#root-rule).

*Example.* Let $`s`$ be $`t \bmod 2`$ added to the sequence repeating $`1, 1, 0`$, so $`s = 1, 0, 0, 0, 1, 1`$ repeating, with root $`1`$ of Jordan size 2 (top coefficient 1) and roots $`\alpha^{1/3}, \alpha^{2/3}`$ of Jordan size 1; $`L(s) = 4`$. Decimation by 3 sends all three roots to $`1`$. Here $`M = 2`$, reached only at the root $`1`$, whose top coefficient is nonzero, so the decimated sequence has Jordan size 2 at $`1`$. Directly: $`s[3t] = 1, 0, 1, 0, \ldots`$, with D-transform $`1/(1 + D)^2`$, of LC 2. This meets the bound $`\min(L(s), T/\gcd(d,T)) = \min(4, 6/3) = 2`$.

## Expansion

**Expansion by $`d`$** inserts $`d-1`$ zeros between consecutive samples:

```math
s''[t] = \begin{cases} s[t/d] & d \mid t \\ 0 & \text{otherwise} \end{cases}
```

In the D-transform, expansion is the substitution $`S''(D) = S(D^d)`$. This is the operation that underlies each term in the [polyphase identity](Interleaving%20and%20Clock-Controlled%20Registers.md#the-polyphase-identity): interleaving $`d`$ sequences is a sum of $`d`$ expansions with phase offsets.

**LC multiplier.** If $`s`$ is purely periodic, expansion by any $`d \geq 1`$ multiplies LC by exactly $`d`$: $`L(s'') = d \cdot L(s)`$. The hypothesis is needed: $`s = 1, 0, 0, \ldots`$ has $`S(D) = 1`$ and LC 1, and its expansion is the same sequence.

*Proof.* Write $`S(D) = N(D)/C(D)`$ in lowest terms, with $`\deg N < \deg C = L(s)`$, as in [Jordan Sizes in the D-Transform](#jordan-sizes-in-the-d-transform). The expanded sequence has transform $`N(D^d)/C(D^d)`$. Because $`N`$ and $`C`$ are coprime, there are polynomials $`u, v`$ with $`uN + vC = 1`$; substituting $`D^d`$ for $`D`$ gives $`u(D^d)N(D^d) + v(D^d)C(D^d) = 1`$, so $`N(D^d)/C(D^d)`$ is still in lowest terms, and its numerator still has the smaller degree. Its denominator has degree $`\deg C(D^d) = d \cdot L(s)`$. $`\square`$

**Period.** For $`s`$ nonzero of least period $`T`$, $`s''`$ has least period $`dT`$. It has period $`dT`$ by construction. Conversely, let $`P`$ be a period of $`s''`$ and pick $`t_0`$ with $`s[t_0] = 1`$. Then $`s''[dt_0 + P] = s''[dt_0] = 1`$, and only positions divisible by $`d`$ can be nonzero, so $`d \mid P`$. Then $`s[t + P/d] = s''[dt + P] = s''[dt] = s[t]`$ for every $`t`$, so $`P/d`$ is a period of $`s`$ and $`T`$ divides it.

The roots behind the factor $`d`$ come from factoring the new denominator. With $`C(D) = \prod_\rho (1 - \rho D)^{m_\rho}`$,

```math
C(D^d) = \prod_\rho \bigl(1 - \rho D^d\bigr)^{m_\rho},
```

so everything depends on how $`1 - \rho D^d`$ factors over $`\overline{\mathbb{F}_2}`$. The odd and even parts of $`d`$ behave differently.

- **$`d`$ odd.** The polynomial $`x^d - \rho`$ has derivative $`d x^{d-1} = x^{d-1}`$ (as $`d`$ is odd), which is nonzero at every root because $`\rho \neq 0`$. So $`\rho`$ has $`d`$ distinct $`d`$-th roots $`\beta`$, and $`1 - \rho D^d = \prod_\beta (1 - \beta D)`$: both sides have degree $`d`$, constant term $`1`$, and a zero at each of the $`d`$ distinct points $`D = \beta^{-1}`$. Each root of $`s`$ is replaced by its $`d`$-th roots, each with the same Jordan size.
- **$`d = 2`$.** In characteristic 2, $`1 - \rho D^2 = (1 - \sigma D)^2`$, where $`\sigma`$ is the square root of $`\rho`$, unique because squaring is injective. Each root of $`s`$ is replaced by one root, with Jordan size doubled.

The next two subsections work these out; the third combines them.

### Odd Expansion: Root Fans

When $`d`$ is odd, $`dq`$ is odd, and the $`d`$-th roots of a root have labels with denominator $`dq`$:

```math
\boxed{\alpha^{p/q} \;\longmapsto\; \left\{\, \alpha^{(p + kq)/(dq)} \;:\; k = 0, \ldots, d-1 \,\right\}}
```

Each fan element $`\beta_k = \alpha^{(p+kq)/(dq)}`$ satisfies $`\beta_k^d = \alpha^{(p+kq)/q} = \alpha^{p/q}`$, since integer shifts of the exponent are trivial in $`\mathbb{Q}/\mathbb{Z}`$, and the $`d`$ numerators $`p + kq`$ are distinct modulo $`dq`$. So the fan consists of the $`d`$ distinct $`d`$-th roots of the original root, and by the factorization above each carries the Jordan size of the original root.

**Fans are disjoint.** Distinct roots produce disjoint fans. *Proof:* every element $`\beta`$ of the fan of $`\alpha^{p/q}`$ satisfies $`\beta^d = \alpha^{p/q}`$, so a fan element determines the root it came from. An element cannot lie in the fans of two distinct roots. $`\square`$

**Frobenius closure.** A single fan need not be a complete Frobenius orbit — squaring can carry fan elements across fans. But the union of fans over a complete original orbit is always a union of complete orbits at the expanded level.

*Proof.* Write $`C_q(p) = \{p, 2p, 4p, \ldots\} \subseteq \mathbb{Z}/q\mathbb{Z}`$ for the Frobenius orbit of $`p`$, as a set of exponent numerators modulo $`q`$. Let $`U = \pi^{-1}(C_q(p))`$ where $`\pi: \mathbb{Z}/(dq)\mathbb{Z} \to \mathbb{Z}/q\mathbb{Z}`$ is reduction mod $`q`$. Since $`C_q(p)`$ is closed under doubling and $`\pi`$ commutes with doubling, $`U`$ is closed under doubling. Since $`dq`$ is odd, doubling permutes $`\mathbb{Z}/(dq)\mathbb{Z}`$, so $`U`$ decomposes into complete orbits. $`\square`$

**Example.** Take a period-3 sequence with roots $`\alpha^{1/3}, \alpha^{2/3}`$ (LC 2) and expand it by 5. The fan roots have denominator 15; the table lists their exponent numerators and the Frobenius orbits modulo 15 that they fall in.

| Original | Fan roots (mod 15) | Orbits hit |
|---|---|---|
| $`\alpha^{1/3}`$ | $`1, 4, 7, 10, 13`$ | $`\{1,2,4,8\}`$, $`\{7,14,13,11\}`$, $`\{5,10\}`$ |
| $`\alpha^{2/3}`$ | $`2, 5, 8, 11, 14`$ | same three orbits |

The expanded sequence has LC $`= 4 + 4 + 2 = 10 = 5 \times 2`$. Fan elements can reduce to the original roots: here $`\alpha^{10/15} = \alpha^{2/3}`$ and $`\alpha^{5/15} = \alpha^{1/3}`$.

### Even Expansion: Frobenius Squaring

When $`d = 2`$, the characteristic-2 identity $`(f(D))^2 = f(D^2)`$ for polynomials and power series over $`\mathbb{F}_2`$ gives $`S(D^2) = (S(D))^2`$, and for the denominator

```math
C(D^2) = (C(D))^2.
```

Every factor $`(1 - \rho D)^{m_\rho}`$ of $`C`$ becomes $`(1 - \rho D)^{2m_\rho}`$, so the roots are unchanged as a set and each **Jordan block size doubles**. (Root by root, the factorization above sends $`\rho`$ to its square root $`\sigma`$; the roots of $`s`$ form whole Frobenius orbits, a finite set on which squaring is injective and hence a bijection, so the square roots run over the same set.) Applying this $`a`$ times, expansion by $`2^a`$ gives

```math
C(D^{2^a}) = (C(D))^{2^a}, \qquad \text{LC} = 2^a \cdot L(s), \qquad \text{Jordan: } m \mapsto 2^a m
```

**Example.** For a period-3 sequence with $`C(D) = 1+D+D^2`$:

| $`2^a`$ | Denominator | Jordan | Period | LC |
|---|---|---|---|---|
| 1 | $`1+D+D^2`$ | 1 | 3 | 2 |
| 2 | $`(1+D+D^2)^2`$ | 2 | 6 | 4 |
| 4 | $`(1+D+D^2)^4`$ | 4 | 12 | 8 |
| 8 | $`(1+D+D^2)^8`$ | 8 | 24 | 16 |

### General Expansion: Odd–Even Decomposition

For $`d = 2^a \cdot d'`$ with $`d'`$ odd, expansion by $`d`$ is expansion by $`d'`$ followed by expansion by $`2^a`$: substituting $`D^{d'}`$ and then $`D^{2^a}`$ gives $`S(D^{d})`$. So the two mechanisms apply in turn:

```math
\boxed{L(s'') = d \cdot L(s) = \underbrace{d'}_{\text{fan}} \cdot \underbrace{2^a}_{\text{Jordan}} \cdot L(s)}
```

The odd part replaces each root by $`d'`$ roots. The even part scales each Jordan block by $`2^a`$. The period of $`s''`$ is $`dT`$, as shown above.

**Example.** Expand a period-3, LC-2 sequence by $`6 = 2 \cdot 3`$. The odd part fans its 2 roots into 6 roots of order 9, then the even part doubles each Jordan block. The result has 6 roots with Jordan size 2, period $`6 \cdot 3 = 18`$, and LC $`12`$.

## The Duality

Decimation by $`d`$ is a left inverse of expansion by $`d`$: expanding and then decimating recovers the original sequence, but decimating and then expanding need not. The table sets the results of the two preceding sections side by side, with $`d = 2^a d'`$ and $`d'`$ odd. In the Root map row $`q`$ is a root's denominator; in the LC and Period rows $`T`$ is the least period of $`s`$.

| | Decimation by $`d`$ | Expansion by $`d`$ |
|---|---|---|
| **Operation** | $`s'[t] = s[dt]`$ | $`s''[t] = s[t/d]`$ if $`d \mid t`$, else 0 |
| **Root map** | $`\alpha^{p/q} \mapsto \alpha^{dp/q}`$ (can collide) | $`\alpha^{p/q} \mapsto d'`$ fan roots (no overlap) |
| **Jordan sizes** | $`m \mapsto`$ at most $`\lceil m/2^a \rceil`$ from the factor $`2^a`$; the odd factor $`d'`$ can lower sizes further where colliding blocks cancel | $`m \mapsto 2^a m`$ |
| **LC** | $`\leq L(s)`$, with equality if $`\gcd(d,T)=1`$ | $`= d \cdot L(s)`$ for purely periodic $`s`$ |
| **Period** | divides $`T/\gcd(d,T)`$ | exactly $`dT`$ for $`s \neq 0`$ |

**Asymmetry.** Expansion of a purely periodic sequence always multiplies LC by $`d`$, as proved in [Expansion](#expansion). Decimation preserves LC when $`\gcd(d,T)=1`$; otherwise the LC may drop. The cases quoted in this document (odd decimation coprime to the period, the period-15 m-sequence decimated by 3, the two period-3 collisions, $`t \bmod 2`$ decimated by 2, and expansion by $`d \le 5`$) are asserted in `test/spec_tests/Tools/test_decimation_expansion.py`.

**Round trip.** Expanding and then decimating recovers the original sequence. Decimating and then expanding need not: the result is the zero-stuffing of the decimated sequence $`s'`$, its LC is $`d \cdot L(s')`$, and it equals $`s`$ exactly when $`s[t] = 0`$ for every $`t`$ with $`d \nmid t`$. On Jordan sizes the same asymmetry shows. Expansion by $`2^a`$ scales a block of size $`m`$ to $`2^a m`$, and decimation by $`2^a`$ brings it back to $`m`$, matching the bound $`\lceil 2^a m/2^a \rceil = m`$. In the other order, a block of size 5 decimated by 2 has size at most 3, and expansion by 2 then gives at most 6, and in any case an even size, so not 5.

## Primitive Polynomial Enumeration

The library's `generate_primitive_polynomials` (in `FRLab.Tools.AlgClosure.NumberTheory`) uses decimation coprime to the period. Decimating a maximal-length sequence by $`d`$ with $`\gcd(d, 2^n - 1) = 1`$ permutes its roots onto their $`d`$-th powers, which again have order $`2^n - 1`$, so the result is a maximal-length sequence of the same degree, whose minimal polynomial is primitive. Two decimations $`d_1, d_2`$ give the same polynomial when $`d_1 \equiv 2^k d_2 \pmod{2^n-1}`$, since the roots then differ by the Frobenius map, which permutes each orbit. The function `fast_decimate` runs the register, decimates, and recovers the polynomial via Berlekamp-Massey.

## Connections

- **[Interleaving and Clock-Controlled Registers](Interleaving%20and%20Clock-Controlled%20Registers.md)** uses expansion (root fans and Jordan scaling) for interleaving LC analysis, and decimation for shrinking-generator phase roots.
- **[Roots and the Algebraic Closure](../foundations/Roots%20and%20the%20Algebraic%20Closure.md)** defines root labels $`\alpha^{p/q}`$, Frobenius orbits, and the odd-denominator constraint.
- **[Root Multiplicities and Jordan Decomposition](../linear-complexity/Root%20Multiplicities%20and%20Jordan%20Decomposition.md)** develops Jordan blocks, multiplicity brackets, and the period staircase.
- **[Root Expressions and LC Estimation](../linear-complexity/root-expressions-and-lc-estimation/Root%20Expressions%20and%20Coset%20Classes.md#coset-classes)** defines coset classes and coset weight; [Coset Weight](#coset-weight) above shows that decimation does not preserve it.
- **[Binomial Decimation Identity](Binomial%20Decimation%20Identity.md)** decomposes $`\binom{dn}{k}`$ in the binomial basis; it gives the LC bound for decimation, and its odd top coefficient $`d^k`$ gives the Jordan sizes after decimation by an odd $`d`$.
