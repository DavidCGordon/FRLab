# The Algebraic Closure and the Exponential Representation

## The Algebraic Closure of $`\mathbb{F}_2`$

The base field $`\mathbb{F}_2 = \{0, 1\}`$ is too small to contain the roots of most polynomials over it. For instance, $`x^2 + x + 1`$ is irreducible over $`\mathbb{F}_2`$ — it has no roots in $`\{0, 1\}`$. To factor polynomials completely and express sequences in terms of their spectral components, we need a field large enough to contain every root of every polynomial over $`\mathbb{F}_2`$.

The **algebraic closure** $`\overline{\mathbb{F}_2}`$ is that field. It is the smallest field extension of $`\mathbb{F}_2`$ in which every polynomial $`P \in \mathbb{F}_2[x]`$ splits into linear factors. It is unique up to isomorphism, infinite, and has characteristic 2 (so $`1 + 1 = 0`$, and addition is XOR).

Concretely, $`\overline{\mathbb{F}_2}`$ is the union of all finite fields of characteristic 2:

```math
\overline{\mathbb{F}_2} = \bigcup_{n \geq 1} \mathbb{F}_{2^n}
```

This union is well-defined because the finite fields nest in a lattice governed by divisibility: $`\mathbb{F}_{2^m} \subseteq \mathbb{F}_{2^n}`$ if and only if $`m \mid n`$. The lattice means that, for example, $`\mathbb{F}_{2^3}`$ and $`\mathbb{F}_{2^6}`$ share a common subfield $`\mathbb{F}_{2^3}`$, but $`\mathbb{F}_{2^3}`$ and $`\mathbb{F}_{2^5}`$ meet only at $`\mathbb{F}_2`$ itself (since $`\gcd(3, 5) = 1`$).

Every element of $`\overline{\mathbb{F}_2}`$ lives in some specific finite subfield $`\mathbb{F}_{2^n}`$, and the smallest such $`n`$ determines the element's algebraic degree over $`\mathbb{F}_2`$. This is why the subfield structure matters: it tells us how "complex" each root is and which roots can interact algebraically.

### Why the Algebraic Closure Matters for Registers

A feedback register of width $`n`$ bits has its state space naturally identified with $`\mathbb{F}_{2^n}`$ (for linear registers) or $`\mathbb{F}_2^n`$ (as a vector space). The output sequence of a linear register satisfies a linear recurrence, and the roots of that recurrence's characteristic polynomial live in $`\overline{\mathbb{F}_2}`$ — typically spread across several subfields. The [root expression](../../linear-complexity/Root%20Expressions%20and%20LC%20Estimation.md) framework tracks which subfields contain active roots, and the [primal/dual distinction](../../conventions/Polynomial%20Conventions.md) determines which polynomial's roots we mean.

## The Exponential Representation

The nonzero elements of $`\overline{\mathbb{F}_2}`$ are named in this library by a fractional exponent, $`\alpha^{p/q}`$. The denominator $`q`$ is the multiplicative order of the element and involves no choice. The numerator $`p`$ is defined relative to a choice of one generator per finite field. This section treats the denominator; [The Compatible Primitive Element Hierarchy](The%20Compatible%20Primitive%20Element%20Hierarchy.md) makes the choice of generators and then defines the notation.

### Period and Field Membership

Let $`\beta`$ be a nonzero element of $`\overline{\mathbb{F}_2}`$. It lies in some $`\mathbb{F}_{2^n}`$, whose multiplicative group $`\mathbb{F}_{2^n}^\times`$ is cyclic of order $`2^n - 1`$, so $`\beta`$ has a finite multiplicative order $`q`$ dividing $`2^n - 1`$. In particular $`q`$ is odd. We call $`q`$ the **period** of $`\beta`$: it is the period of the sequence $`t \mapsto \beta^t`$. It is not the period of $`\beta`$ under repeated squaring; that is the length of its Frobenius orbit, treated under [The Frobenius Automorphism and Conjugates](Properties%20of%20Roots.md#the-frobenius-automorphism-and-conjugates).

The period determines which subfields contain $`\beta`$:

```math
\beta \in \mathbb{F}_{2^n} \iff q \mid 2^n - 1 \iff \text{Ord}_q(2) \mid n
```

where $`\text{Ord}_q(2)`$ is the multiplicative order of 2 modulo $`q`$ — the smallest positive $`k`$ such that $`2^k \equiv 1 \pmod{q}`$. For the first equivalence, the nonzero elements of $`\mathbb{F}_{2^n}`$ are exactly the solutions of $`x^{2^n - 1} = 1`$ in $`\overline{\mathbb{F}_2}`$ (all $`2^n - 1`$ of them satisfy it, and the equation has at most $`2^n - 1`$ solutions), and $`\beta^{2^n - 1} = 1`$ exactly when $`q \mid 2^n - 1`$. For the second, $`q \mid 2^n - 1`$ says $`2^n \equiv 1 \pmod q`$, which holds exactly when the order of 2 modulo $`q`$ divides $`n`$. The **smallest** field containing $`\beta`$ is therefore $`\mathbb{F}_{2^{\text{Ord}_q(2)}}`$. In the other direction, since $`\mathbb{F}_{2^n}^\times`$ is cyclic of order $`2^n - 1`$, an element of multiplicative order $`q`$ exists in $`\mathbb{F}_{2^n}`$ precisely when $`q \mid 2^n - 1`$.

We write $`\text{Ord}(q)`$ as shorthand for $`\text{Ord}_q(2)`$ throughout the library, since the order of 2 is almost always what is meant.

**Example:** Consider $`q = 7`$. Since $`2^3 = 8 \equiv 1 \pmod{7}`$, we have $`\text{Ord}(7) = 3`$. So any element of period 7 lives in $`\mathbb{F}_{2^3}`$. There are six of them, and they are exactly the primitive elements of $`\mathbb{F}_{2^3}`$ — the elements of multiplicative order 7 in the cyclic group $`\mathbb{F}_{2^3}^\times \cong \mathbb{Z}/7\mathbb{Z}`$. In the notation defined under [Fractional Exponent Notation](The%20Compatible%20Primitive%20Element%20Hierarchy.md#fractional-exponent-notation) they are $`\alpha^{p/7}`$ for $`p = 1, 2, 3, 4, 5, 6`$.

**Example:** Consider $`q = 21 = 3 \cdot 7`$. We have $`\text{Ord}_{21}(2) = \text{lcm}(\text{Ord}_3(2), \text{Ord}_7(2)) = \text{lcm}(2, 3) = 6`$. So roots of period 21 live in $`\mathbb{F}_{2^6}`$. These roots are neither primitive in $`\mathbb{F}_{2^6}`$ (since $`21 \neq 2^6 - 1 = 63`$) nor do they live in any proper subfield (since no proper divisor of 6 gives $`21 \mid 2^k - 1`$).
