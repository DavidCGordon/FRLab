# Root Expressions and Coset Classes

The linear complexity of a signal is determined by which roots appear in its exponential representation. Let $`s[t]`$ be a signal over $`\mathbb{F}_2`$ that satisfies a linear recurrence whose characteristic polynomial has no repeated roots. Then it can be written as

```math
s[t] = \sum_\alpha A_\alpha\, \alpha^t
```

where the sum is over finitely many distinct roots $`\alpha`$ in the algebraic closure $`\overline{\mathbb{F}_2}`$, with coefficients $`A_\alpha \in \overline{\mathbb{F}_2}`$. This is the $`\mathbb{F}_2`$ counterpart of Binet's formula, which writes the Fibonacci numbers as a sum of exponentials at the roots of $`x^2 - x - 1`$: the roots $`\alpha`$ correspond to the two roots of that polynomial, and the $`A_\alpha`$ to its two constants.

Because $`s`$ takes values in $`\mathbb{F}_2`$, the coefficients satisfy $`A_{\alpha^2} = A_\alpha^2`$ (derived in [Roots — The Frobenius Automorphism and Conjugates](../../foundations/roots-and-the-algebraic-closure/Properties%20of%20Roots.md#the-frobenius-automorphism-and-conjugates)). If the Frobenius orbit of $`\alpha`$ has $`d`$ elements, then $`\alpha^{2^d} = \alpha`$ gives $`A_\alpha^{2^d} = A_\alpha`$, so $`A_\alpha \in \mathbb{F}_{2^d}`$, and the terms of one orbit add up to a trace:

```math
\sum_{j=0}^{d-1} A_\alpha^{2^j} \left(\alpha^{2^j}\right)^t = \text{Tr}_{\mathbb{F}_{2^d}/\mathbb{F}_2}\!\left(A_\alpha\, \alpha^t\right).
```

So $`s[t]`$ is a sum, over Frobenius orbits, of $`\text{Tr}_{\mathbb{F}_{2^d}/\mathbb{F}_2}(A_\alpha \alpha^t)`$ with one representative $`\alpha`$ per orbit and the coefficient $`A_\alpha \in \mathbb{F}_{2^d}`$ inside the trace. The coefficient cannot be pulled out as a bit: for $`\alpha`$ primitive in $`\mathbb{F}_{2^3}`$, the sequence $`\text{Tr}(\alpha \cdot \alpha^t) = \text{Tr}(\alpha^{t+1})`$ is a shift of $`\text{Tr}(\alpha^t)`$, neither zero nor equal to it.

The linear complexity equals the number of roots $`\alpha`$ with $`A_\alpha \neq 0`$. To see this, write $`E`$ for the shift $`(Es)[t] = s[t+1]`$. For a polynomial $`g \in \mathbb{F}_2[E]`$,

```math
g(E)\,s = \sum_\alpha A_\alpha\, g(\alpha)\, \alpha^t,
```

and by the linear independence of the sequences $`t \mapsto \alpha^t`$ (the Vandermonde argument used in that derivation) this is zero if and only if $`g(\alpha) = 0`$ for every $`\alpha`$ with $`A_\alpha \neq 0`$. So the minimal polynomial annihilating $`s`$ is the product of $`(E - \alpha)`$ over those $`\alpha`$, and its degree is their number. This product has coefficients in $`\mathbb{F}_2`$: since $`A_{\alpha^2} = A_\alpha^2`$, the set of roots present is closed under squaring, so it is a union of Frobenius orbits, and the product over one orbit is the minimal polynomial of its elements over $`\mathbb{F}_2`$. The formula above is the multiplicity-free case. When the recurrence has repeated roots, terms of the form $`\binom{t}{r}\alpha^t`$ appear as well; those are the subject of [Root Multiplicities and Jordan Decomposition](../Root%20Multiplicities%20and%20Jordan%20Decomposition.md).

Rather than computing the exact set of roots in a signal, a **root expression** bounds which roots can possibly appear, expressed in terms of **coset classes** — sets of roots grouped by field and coset weight.

## Coset Classes

Fix a primitive element $`\alpha`$ of $`\mathbb{F}_{2^e}`$, so that every nonzero element is $`\alpha^k`$ for exactly one exponent $`k`$ in $`\{1, \ldots, 2^e - 1\}`$. Exponents are always represented in this range. In particular the identity is $`1 = \alpha^{2^e - 1}`$, whose exponent is the all-ones $`e`$-bit string, of Hamming weight $`e`$; the exponent 0 is not used.

Squaring an element $`\alpha^k`$ gives $`\alpha^{2k}`$ — a cyclic left shift of $`k`$'s $`e`$-bit binary representation (since $`\alpha^{2^e} = \alpha`$). The **cyclotomic coset** of $`k`$ is the orbit $`\{k, 2k, 4k, \ldots \bmod 2^e - 1\}`$ under this shift. Because cyclic left shift preserves Hamming weight, all elements of a cyclotomic coset share the same binary weight, called the **coset weight**. With exponents in $`\{1, \ldots, 2^e - 1\}`$, coset weights run from 1 to $`e`$.

The **coset class** $`\langle e \cdot w \rangle`$ is the set of all roots in $`\mathbb{F}_{2^e}`$ whose exponent belongs to a cyclotomic coset with weight from 1 to $`w`$. The paper calls $`e`$ the exponent of the class; these pages call $`e`$ its **degree**, the degree of the field $`\mathbb{F}_{2^e}`$ over $`\mathbb{F}_2`$, and keep "exponent" for the $`k`$ in $`\alpha^k`$. A class is **full** when its weight equals its degree, $`w = e`$. A **root expression** is a formal algebraic expression of coset classes — a sum of products $`\sum_j \prod_i \langle e_{ji} \cdot w_{ji} \rangle`$, where each product represents roots from independent component fields and the sum represents the union of possibilities across terms. Both definitions are those of [Gordon et al. 2025](../../Bibliography.md#gordonetal2025), Section 5.2. The upper bound on linear complexity is computed by counting the maximum number of roots the expression could represent, using the rules of [The Five Root-Expression Propositions](The%20Five%20Root-Expression%20Propositions.md).

Cross-field products of coset classes have a geometric interpretation as rectangular **regions** in a grid whose axes are the component fields and whose coordinates are coset weights. See [Coset Regions](../../conventions/Coset%20Regions.md) for diagrams and examples of this picture.
