# Properties of Roots

The notation $`\alpha^{p/q}`$ is defined under [Fractional Exponent Notation](The%20Compatible%20Primitive%20Element%20Hierarchy.md#fractional-exponent-notation).

The period $`q`$ of a root and the degree $`\text{Ord}(q)`$ of the smallest field containing it were established under [Period and Field Membership](The%20Algebraic%20Closure%20and%20the%20Exponential%20Representation.md#period-and-field-membership). The subsections below build on them.

## Primitive Roots

A root is **primitive** if it has the form $`\alpha^{p/q}`$ where $`q = 2^k - 1`$ for some $`k`$, placing it as a primitive element of $`\mathbb{F}_{2^k}`$ (a generator of the full multiplicative group $`\mathbb{F}_{2^k}^\times`$). Equivalently, $`\alpha^{p/q}`$ is primitive iff $`\text{Ord}(q) = k`$ and $`q = 2^k - 1`$ — the period exhausts the entire multiplicative group of the field.

Primitive roots are special because their minimal polynomials are primitive polynomials (see [Polynomial Types](../Polynomial%20Types.md)), and LFSRs with primitive polynomials achieve the maximum possible period $`2^n - 1`$. Most of the library's register types are built from primitive polynomials, making primitive roots the common case.

Non-primitive roots arise when a register's characteristic polynomial is reducible or when the polynomial is irreducible but not primitive. They also appear naturally when analyzing CMPRs, where products of roots from different component registers produce roots of composite period.

## The Frobenius Automorphism and Conjugates

The map $`\phi: x \mapsto x^2`$ is the **Frobenius automorphism** of $`\overline{\mathbb{F}_2}`$. It fixes $`\mathbb{F}_2`$ pointwise and permutes the elements of each finite subfield $`\mathbb{F}_{2^n}`$. It topologically generates the Galois group $`\text{Gal}(\overline{\mathbb{F}_2}/\mathbb{F}_2) \cong \hat{\mathbb{Z}}`$ of [The Choice of Roots](Exponential%20and%20Polynomial%20Forms.md#the-choice-of-roots), as complex conjugation generates $`\text{Gal}(\mathbb{C}/\mathbb{R})`$.

**Frobenius orbits (cyclotomic cosets).** The orbit of an element $`\alpha`$ under repeated application of $`\phi`$ is the set:

```math
\{\alpha, \alpha^2, \alpha^{2^2}, \alpha^{2^3}, \ldots\}
```

This orbit is finite: if $`\alpha \in \mathbb{F}_{2^n}`$, then $`\alpha^{2^n} = \alpha`$ (by Fermat's little theorem for finite fields), so the orbit has length dividing $`n`$. The orbit length equals the degree of $`\alpha`$ over $`\mathbb{F}_2`$ — the degree of its minimal polynomial.

The elements of a Frobenius orbit are called the **conjugates** of $`\alpha`$ over $`\mathbb{F}_2`$. In exponential notation, the conjugates of $`\alpha^{p/q}`$ are:

```math
\alpha^{p/q},\ \alpha^{2p/q},\ \alpha^{4p/q},\ \ldots,\ \alpha^{2^{d-1}p/q}
```

where all exponent numerators are taken modulo $`q`$, and $`d = \text{Ord}(q)`$ is the orbit length. The set $`\{p, 2p, 4p, \ldots, 2^{d-1}p\} \pmod{q}`$ is a **cyclotomic coset** of 2 modulo $`q`$.

**Example:** Over $`\mathbb{F}_{2^4}`$ with $`q = 15`$, the element $`\alpha^{1/15}`$ (a primitive 15th root of unity, i.e. a primitive element of $`\mathbb{F}_{2^4}`$) has conjugates $`\alpha^{1/15}, \alpha^{2/15}, \alpha^{4/15}, \alpha^{8/15}`$, corresponding to the cyclotomic coset $`\{1, 2, 4, 8\} \pmod{15}`$.

**Why conjugates matter.** In the root representation of an $`\mathbb{F}_2`$-valued sequence, conjugates appear together or not at all. Precisely, let

```math
s[t] = \sum_\alpha A_\alpha\, \alpha^t
```

be a sequence with values in $`\mathbb{F}_2`$, where the sum runs over finitely many distinct nonzero $`\alpha \in \overline{\mathbb{F}_2}`$ and the coefficients $`A_\alpha`$ lie in $`\overline{\mathbb{F}_2}`$. Since $`s[t] \in \mathbb{F}_2`$, we have $`s[t]^2 = s[t]`$, and squaring is additive in characteristic 2, so

```math
\sum_\alpha A_\alpha^2\, (\alpha^2)^t = \sum_\alpha A_\alpha\, \alpha^t.
```

The sequences $`t \mapsto \alpha^t`$ for distinct $`\alpha`$ are linearly independent (a Vandermonde determinant), so the representation is unique, and comparing the coefficient of $`(\alpha^2)^t`$ on both sides gives $`A_{\alpha^2} = A_\alpha^2`$. Hence $`A_\alpha = 0`$ if and only if $`A_{\alpha^2} = 0`$: a root is present exactly when every conjugate is.

Three places where this shows up:

1. **Minimal polynomials have $`\mathbb{F}_2`$ coefficients.** The minimal polynomial of $`\alpha`$ has exactly the Frobenius orbit of $`\alpha`$ as its roots. If one conjugate is a root of a polynomial over $`\mathbb{F}_2`$, all conjugates are.

2. **The trace function sums over conjugates.** The field trace $`\text{Tr}: \mathbb{F}_{2^n} \to \mathbb{F}_2`$ is $`\text{Tr}(\alpha) = \alpha + \alpha^2 + \alpha^{2^2} + \cdots + \alpha^{2^{n-1}}`$, which sums over the full Frobenius orbit (with repetitions if $`\alpha`$ lives in a proper subfield). The trace is the bridge between field elements and $`\mathbb{F}_2`$-valued sequences: a sequence $`s[t] = \text{Tr}(c \cdot \alpha^t)`$ is an $`\mathbb{F}_2`$-valued sequence parameterized by a root $`\alpha`$ and a coefficient $`c`$.

3. **Root expressions count by cosets.** The [root expression](../../linear-complexity/Root%20Expressions%20and%20LC%20Estimation.md) framework counts roots in units of Frobenius cosets, not individual roots. A coset of size $`d`$ in $`\mathbb{F}_{2^e}`$ contributes $`d`$ to the linear complexity — all $`d`$ conjugates are either all present or all absent. This is why random cancellation of an entire Frobenius coset has probability only $`1/2^d`$ (see [Monomial Profile Theory](../../linear-complexity/Monomial%20Profile%20Theory.md) for the statistical model).

Generalized eigenspaces add Jordan-length information to this Frobenius-orbit picture; see [Root Multiplicities and Jordan Decomposition](../../linear-complexity/Root%20Multiplicities%20and%20Jordan%20Decomposition.md).

## Arithmetic in Exponential Form

The exponential representation makes multiplication and several structural properties immediate, at the cost of making addition opaque (requiring the detour through polynomial form described under [Why the Hierarchy Matters](The%20Compatible%20Primitive%20Element%20Hierarchy.md#why-the-hierarchy-matters)).

**Multiplication.** Products of roots correspond to sums of exponents. If two elements have exponential labels $`\alpha^{p_1/q_1}`$ and $`\alpha^{p_2/q_2}`$, their product is $`\alpha^{p_1/q_1 + p_2/q_2}`$, where the sum is taken in $`\mathbb{Z}_{(2)}/\mathbb{Z}`$, the odd-denominator fractions modulo 1 of [Fractional Exponent Notation](The%20Compatible%20Primitive%20Element%20Hierarchy.md#fractional-exponent-notation) (reduce the combined fraction and extract its period). The resulting element has multiplicative order dividing $`\text{lcm}(q_1, q_2)`$.

**The LCM rule for field membership.** The smallest field containing two elements $`\alpha^{p_1/q_1}`$ and $`\alpha^{p_2/q_2}`$ — and therefore any expression formed from them — has degree $`\text{lcm}(\text{Ord}(q_1), \text{Ord}(q_2))`$ over $`\mathbb{F}_2`$, as shown in step 1 of [Why the Hierarchy Matters](The%20Compatible%20Primitive%20Element%20Hierarchy.md#why-the-hierarchy-matters). The same degree is the order of 2 modulo $`\text{lcm}(q_1, q_2)`$:

```math
\text{Ord}(\text{lcm}(q_1, q_2)) = \text{lcm}(\text{Ord}(q_1), \text{Ord}(q_2))
```

*Proof.* Factor each $`q_i`$ into prime powers $`q_i = \prod_j p_j^{a_{ij}}`$. Then $`\text{lcm}(q_1, q_2) = \prod_j p_j^{\max(a_{1j}, a_{2j})}`$. By CRT, $`\text{Ord}_q(2) = \text{lcm}_j(\text{Ord}_{p_j^{a_j}}(2))`$ for any $`q = \prod_j p_j^{a_j}`$. Since each prime-power component $`p_j^{\max(a_{1j}, a_{2j})}`$ of $`\text{lcm}(q_1, q_2)`$ comes from whichever $`q_i`$ contributes the larger power of $`p_j`$, the lcm of the resulting orders equals the lcm of the orders from $`q_1`$ and $`q_2`$ individually. $`\square`$

This rule is pervasive: it governs the field degree needed for [root expression](../../linear-complexity/Root%20Expressions%20and%20LC%20Estimation.md) computations, determines where products of roots from different CMPR blocks land, and underlies the period analysis of composite registers.

**Counting elements of a given period.** The number of elements of multiplicative order exactly $`q`$ in $`\overline{\mathbb{F}_2}`$ is $`\phi(q)`$, where $`\phi`$ is Euler's totient function. These $`\phi(q)`$ elements partition into $`\phi(q) / \text{Ord}(q)`$ Frobenius orbits, each of size $`\text{Ord}(q)`$ — so there are exactly $`\phi(q)/\text{Ord}(q)`$ irreducible polynomials over $`\mathbb{F}_2`$ whose roots have period $`q`$. For the primitive case $`q = 2^n - 1`$, this recovers the count $`\phi(2^n - 1)/n`$ of primitive polynomials of degree $`n`$.

**The Carmichael function and the multiplicative group.** The multiplicative group $`\mathbb{F}_{2^n}^\times \cong \mathbb{Z}/(2^n - 1)\mathbb{Z}`$ is cyclic, so every element's order divides $`2^n - 1`$. The Carmichael function $`\lambda(m)`$ gives the exponent of the group $`(\mathbb{Z}/m\mathbb{Z})^\times`$ — the largest order of any element. The group $`(\mathbb{Z}/m\mathbb{Z})^\times`$ is cyclic exactly when $`m`$ is 1, 2, 4, an odd prime power $`p^k`$, or twice an odd prime power $`2p^k`$, and in those cases its exponent $`\lambda(m)`$ equals its order $`\phi(m)`$; otherwise $`\lambda(m) < \phi(m)`$.

In the register context, $`\lambda(2^n - 1)`$ is less directly relevant (since $`\mathbb{F}_{2^n}^\times`$ is cyclic, every divisor of $`2^n - 1`$ occurs as an element order). The Carmichael function becomes important when working with $`(\mathbb{Z}/q\mathbb{Z})^\times`$ for composite $`q`$ — for instance, the decimation-based primitive polynomial enumeration in `NumberTheory.py` uses $`\lambda(p^k)`$ to identify primitive elements modulo prime powers and then lifts them via CRT. The key identity is:

```math
\lambda(p^k) = \begin{cases} p^{k}/2 & \text{if } p^k \in \{2, 4\} \\ p^{k-2} & \text{if } p = 2, k \geq 3 \\ p^{k-1}(p-1) & \text{if } p \text{ is odd} \end{cases}
```

**Exponentiation (decimation).** Raising a root to a power $`d`$ maps $`\alpha^{p/q} \mapsto \alpha^{dp/q}`$ (reducing $`dp \bmod q`$). In sequence terms, this corresponds to **decimation**: sampling every $`d`$-th element of the output sequence. Decimation by $`d`$ permutes the roots within $`\mathbb{F}_{2^n}`$ (when $`\gcd(d, 2^n - 1) = 1`$) and sends one primitive polynomial to another. This is the mechanism behind `fast_decimate` and `generate_primitive_polynomials` in the library. For the full treatment — including the inverse operation (expansion), effects on linear complexity, root fans, and Jordan structure — see [Decimation, Expansion, and Linear Complexity](../../sequence-operations/Decimation%20Expansion%20and%20Linear%20Complexity.md).
