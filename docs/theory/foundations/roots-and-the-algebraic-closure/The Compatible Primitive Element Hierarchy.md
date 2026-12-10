# The Compatible Primitive Element Hierarchy

The period $`q`$ of an element, the shorthand $`\text{Ord}(q)`$, and the equivalence between period and field membership used below are established under [Period and Field Membership](The%20Algebraic%20Closure%20and%20the%20Exponential%20Representation.md#period-and-field-membership).

The numerator of the exponential notation is defined relative to a "compatible system of primitive elements" — one primitive element $`\alpha_n`$ per field $`\mathbb{F}_{2^n}`$, chosen so that they agree across subfield embeddings. A **primitive element** of $`\mathbb{F}_{2^n}`$ is a generator of the cyclic group $`\mathbb{F}_{2^n}^\times`$. This section states the compatibility condition, defines the notation $`\alpha^{p/q}`$ from it, and proves that a compatible system exists; what depends on the choice of system is taken up under [The Choice of Roots](Exponential%20and%20Polynomial%20Forms.md#the-choice-of-roots).

## The Compatibility Condition

When $`m \mid n`$, the subfield $`\mathbb{F}_{2^m}`$ embeds into $`\mathbb{F}_{2^n}`$. The **norm map** $`N_{n/m}: \mathbb{F}_{2^n}^\times \to \mathbb{F}_{2^m}^\times`$ is the product of the conjugates of $`x`$ over $`\mathbb{F}_{2^m}`$, and it is a power map:

```math
N_{n/m}(x) = \prod_{j=0}^{n/m - 1} x^{2^{mj}} = x^{(2^n - 1)/(2^m - 1)}, \qquad \text{since } \sum_{j=0}^{n/m - 1} 2^{mj} = \frac{2^n - 1}{2^m - 1}.
```

A primitive element $`\alpha_n`$ of $`\mathbb{F}_{2^n}`$ is not an element of $`\mathbb{F}_{2^m}`$ when $`m < n`$. The norm map sends it to a primitive element of $`\mathbb{F}_{2^m}`$ (shown under [Existence](#existence)), but not necessarily to the one that was chosen for $`\mathbb{F}_{2^m}`$.

A system $`\{\alpha_n\}_{n \geq 1}`$ of primitive elements is **compatible** if for every pair $`m \mid n`$:

```math
\alpha_n^{(2^n - 1)/(2^m - 1)} = \alpha_m
```

This ensures that the exponential label of an element does not depend on which ambient field we view it in: the element $`\alpha_m^j`$ in $`\mathbb{F}_{2^m}`$ has the same identity whether we name it using $`\alpha_m`$ or by embedding into $`\mathbb{F}_{2^n}`$ and using $`\alpha_n`$. The definition below makes this precise.

## Fractional Exponent Notation

Fix a compatible system $`\{\alpha_n\}`$; one exists by the [next subsection](#existence). Let $`q > 1`$ be an odd integer and $`p`$ an integer with $`\gcd(p, q) = 1`$ and $`0 < p < q`$. Define

```math
\alpha^{p/q} := \alpha_n^{\,p(2^n - 1)/q} \qquad \text{for any } n \text{ with } q \mid 2^n - 1.
```

Such an $`n`$ exists, for instance $`n = \text{Ord}(q)`$, and the exponent is an integer because $`q \mid 2^n - 1`$.

*The definition does not depend on $`n`$.* If $`m \mid n`$ and $`q \mid 2^m - 1`$, then by compatibility

```math
\alpha_n^{\,p(2^n - 1)/q} = \left(\alpha_n^{(2^n - 1)/(2^m - 1)}\right)^{p(2^m - 1)/q} = \alpha_m^{\,p(2^m - 1)/q}.
```

Any $`n`$ with $`q \mid 2^n - 1`$ is a multiple of $`m = \text{Ord}(q)`$ by the equivalence under [Period and Field Membership](The%20Algebraic%20Closure%20and%20the%20Exponential%20Representation.md#period-and-field-membership), so every admissible $`n`$ gives the same element as $`\text{Ord}(q)`$ does.

*The element has period $`q`$.* Since $`\alpha_n`$ has order $`2^n - 1`$, the power $`\alpha_n^{(2^n - 1)/q}`$ has order $`q`$, and raising an element of order $`q`$ to a power $`p`$ coprime to $`q`$ leaves its order unchanged.

*Every nonzero element other than 1 has exactly one such name.* An element $`\beta`$ of period $`q > 1`$ lies in $`\mathbb{F}_{2^n}`$ for $`n = \text{Ord}(q)`$, so $`\beta = \alpha_n^j`$ for a unique $`j`$ with $`0 < j < 2^n - 1`$. The order of $`\alpha_n^j`$ is $`(2^n - 1)/\gcd(j, 2^n - 1)`$, and this equals $`q`$ exactly when $`j = p(2^n - 1)/q`$ with $`\gcd(p, q) = 1`$; the range of $`j`$ gives $`0 < p < q`$. The element 1 is the case $`q = 1`$, for which no such $`p`$ exists; it is written $`1`$.

*Exponents are fractions modulo 1.* Write $`\mathbb{Z}_{(2)}`$ for the ring of fractions with odd denominator. The formula $`a/q \mapsto \alpha_n^{\,a(2^n - 1)/q}`$ makes sense for any integer $`a`$ and odd $`q`$ with $`q \mid 2^n - 1`$. It is unchanged when the fraction is reduced to lowest terms, and unchanged when an integer is added to $`a/q`$, because $`\alpha_n^{2^n - 1} = 1`$. So it is a map on the group $`\mathbb{Z}_{(2)}/\mathbb{Z}`$ of odd-denominator fractions modulo 1, and it sends sums to products, because for a common $`n`$ the exponents of $`\alpha_n`$ add. This is the sense in which exponents add under [Arithmetic in Exponential Form](Properties%20of%20Roots.md#arithmetic-in-exponential-form).

Period, field membership, Frobenius conjugates, and multiplicative arithmetic are read from this notation in the [Properties of Roots](Properties%20of%20Roots.md) part. What is needed to work with these elements concretely comes first: the existence of a compatible hierarchy under [Existence](#existence) below, then, in [Exponential and Polynomial Forms](Exponential%20and%20Polynomial%20Forms.md), a comparison with $`\mathbb{C}`$ that sets the exponential and polynomial representations side by side, and the polynomial, matrix, and vector forms the library computes with.

## Existence

**Claim.** A compatible system of primitive elements exists.

*Proof.* The construction chooses generators along the chain of fields $`\mathbb{F}_{2^{k!}}`$, $`k = 1, 2, 3, \ldots`$, and obtains every other $`\alpha_m`$ as a norm.

1. *The norm is a surjection of cyclic groups.* For $`m \mid n`$, the map $`N_{n/m}(x) = x^{(2^n - 1)/(2^m - 1)}`$ is a homomorphism on the cyclic group $`\mathbb{F}_{2^n}^\times`$ of order $`2^n - 1`$. It sends a generator to an element of order $`2^m - 1`$, so its image is the subgroup of order $`2^m - 1`$. A cyclic group has only one subgroup of each order, and $`\mathbb{F}_{2^m}^\times`$ is a subgroup of that order, so the image is $`\mathbb{F}_{2^m}^\times`$.

2. *A surjection of cyclic groups sends generators onto generators.* Fix a generator $`g`$ of $`\mathbb{F}_{2^n}^\times`$ and let $`h = N_{n/m}(g)`$, which generates the image. Writing $`N = 2^n - 1`$ and $`M = 2^m - 1`$, the map sends $`g^u \mapsto h^u`$, so on exponents it is the reduction $`\mathbb{Z}/N \to \mathbb{Z}/M`$. The generators are the powers $`g^u`$ with $`u`$ a unit modulo $`N`$, respectively $`h^u`$ with $`u`$ a unit modulo $`M`$, and for $`M \mid N`$ reduction maps the units $`(\mathbb{Z}/N)^\times`$ onto the units $`(\mathbb{Z}/M)^\times`$. To see this, take $`u`$ prime to $`M`$ and put $`u' = u + tM`$, where $`t`$ is the product of the primes dividing $`N`$ that divide neither $`u`$ nor $`M`$. For each prime $`p \mid N`$: if $`p \mid M`$ then $`p \nmid u`$, so $`p \nmid u'`$; if $`p \nmid M`$ and $`p \mid u`$ then $`p \nmid tM`$, so $`p \nmid u'`$; and if $`p \nmid M`$ and $`p \nmid u`$ then $`p \mid t`$, so $`u' \equiv u \not\equiv 0 \pmod p`$. Thus $`u'`$ is a unit modulo $`N`$ that reduces to $`u`$ modulo $`M`$. So the image of a generator of $`\mathbb{F}_{2^n}^\times`$ under $`N_{n/m}`$ is a generator of $`\mathbb{F}_{2^m}^\times`$, and every generator of $`\mathbb{F}_{2^m}^\times`$ is the norm of some generator of $`\mathbb{F}_{2^n}^\times`$.

3. *Choose generators along the factorials.* Set $`\alpha_{1!} = 1`$, the only element of $`\mathbb{F}_2^\times`$. Given a generator $`\alpha_{k!}`$ of $`\mathbb{F}_{2^{k!}}^\times`$, step 2 applied to $`k! \mid (k+1)!`$ gives a generator $`\alpha_{(k+1)!}`$ of $`\mathbb{F}_{2^{(k+1)!}}^\times`$ with $`N_{(k+1)!/k!}(\alpha_{(k+1)!}) = \alpha_{k!}`$.

4. *Define the rest by norms.* Every $`m`$ divides $`k!`$ for $`k \geq m`$. Define $`\alpha_m := N_{k!/m}(\alpha_{k!})`$ for any such $`k`$.

5. *This is well defined and compatible.* Norms compose, because the exponents multiply: for $`m \mid n \mid l`$,
   ```math
   N_{n/m} \circ N_{l/n} = N_{l/m}, \qquad \frac{2^l - 1}{2^n - 1} \cdot \frac{2^n - 1}{2^m - 1} = \frac{2^l - 1}{2^m - 1}.
   ```
   By step 3 and composition, $`N_{k'!/k!}(\alpha_{k'!}) = \alpha_{k!}`$ for $`k \leq k'`$, so $`N_{k'!/m}(\alpha_{k'!}) = N_{k!/m}(\alpha_{k!})`$ and the definition in step 4 does not depend on $`k`$. For $`m \mid n`$, choose $`k`$ with $`n \mid k!`$; then $`N_{n/m}(\alpha_n) = N_{n/m}(N_{k!/n}(\alpha_{k!})) = N_{k!/m}(\alpha_{k!}) = \alpha_m`$, which is the compatibility condition. Each $`\alpha_m`$ is a generator by step 2. $`\square`$

The system is not unique, because step 3 can offer more than one admissible generator. Already at $`k = 2`$, both generators of $`\mathbb{F}_{2^2}^\times`$ have norm $`x^3 = 1 = \alpha_1`$. More generally, any generator $`\gamma`$ of $`\mathbb{F}_{2^m}^\times`$ occurs as $`\alpha_m`$ in some compatible system: by step 2 choose a generator $`\alpha_{m!}`$ with $`N_{m!/m}(\alpha_{m!}) = \gamma`$, take $`\alpha_{k!}`$ for $`k < m`$ to be its norms, and continue step 3 from $`k = m`$. What does and does not depend on the choice is taken up under [The Choice of Roots](Exponential%20and%20Polynomial%20Forms.md#the-choice-of-roots).

## Why the Hierarchy Matters

The compatible hierarchy is what connects the exponential and polynomial representations.

**Naming across fields.** Without compatibility, saying "$`\alpha^{3/7}`$" is ambiguous: it depends on which primitive element we chose for $`\mathbb{F}_{2^3}`$. With a compatible hierarchy, the name is universal — the element $`\alpha^{3/7}`$ is the same whether we work in $`\mathbb{F}_{2^3}`$, $`\mathbb{F}_{2^6}`$, $`\mathbb{F}_{2^{12}}`$, or any other field containing $`\mathbb{F}_{2^3}`$.

**Enabling addition.** The exponential representation has no direct formula for addition: $`\alpha^{p_1/q_1} + \alpha^{p_2/q_2}`$ cannot in general be simplified to $`\alpha^{p_3/q_3}`$ without computing in a concrete representation. To add two elements, one must:

1. Identify the smallest common field $`\mathbb{F}_{2^N}`$ containing both. By [Period and Field Membership](The%20Algebraic%20Closure%20and%20the%20Exponential%20Representation.md#period-and-field-membership), $`\mathbb{F}_{2^N}`$ contains both exactly when $`\text{Ord}(q_1) \mid N`$ and $`\text{Ord}(q_2) \mid N`$, so the smallest is $`N = \text{lcm}(\text{Ord}(q_1), \text{Ord}(q_2))`$.
2. Choose a representation — a primitive polynomial $`P_N`$ of degree $`N`$ — which fixes $`\alpha_N`$ as the root of $`P_N`$.
3. Express both elements as polynomials of degree $`< N`$ in $`\alpha_N`$ (their vector representations).
4. Add the vectors (XOR the coefficient arrays).
5. If needed, convert the result back to exponential form (a discrete logarithm).

Steps 2–4 are polynomial arithmetic modulo $`P_N`$. The compatible hierarchy ensures that the embedding in step 3 is consistent: by the definition of the notation, $`\alpha^{p_1/q_1}`$ is $`\alpha_N^{p_1(2^N - 1)/q_1}`$, which can be computed as a polynomial in $`\alpha_N`$ by repeated squaring modulo $`P_N`$.

Multiplication is immediate in exponential form, while addition requires this detour through polynomial form. Polar and rectangular coordinates on $`\mathbb{C}`$ show the same asymmetry, and [Exponential and Polynomial Forms](Exponential%20and%20Polynomial%20Forms.md) sets the two cases side by side.
