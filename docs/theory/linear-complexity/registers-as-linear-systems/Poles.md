# Poles

Part of [Registers as Linear Systems](../Registers%20as%20Linear%20Systems.md). It continues from [Transfer Functions](Transfer%20Functions.md), which wrote a register's output as $`S = R/P`$, and uses the algebraic closure $`\overline{\mathbb{F}_2}`$, Frobenius conjugates and the exponential labels $`\alpha^{p/q}`$ of [Roots and the Algebraic Closure](../../foundations/Roots%20and%20the%20Algebraic%20Closure.md).

A real linear system's impulse response is a sum of exponentials $`p^t`$, one for each pole $`p`$. This part shows that the same holds for a register, with the poles in an extension of $`\mathbb{F}_2`$, and establishes the facts about poles that the later parts count.

## Where the Poles Are

Suppose $`c_L = 1`$, so $`\deg P = L`$. The reverse $`\mu(x) = x^L P(1/x)`$ is monic of degree $`L`$ with $`\mu(0) = c_L = 1`$. It is the **primal** polynomial of [Polynomial Conventions](../../conventions/Polynomial%20Conventions.md#the-primaldual-framework), the one whose roots are the sequence's roots. Over a splitting field, $`\mu(x) = \prod_{i=1}^{L} (x + \alpha_i)`$ with every $`\alpha_i \neq 0`$, and

```math
P(D) = D^L \mu(D^{-1}) = D^L \prod_i (D^{-1} + \alpha_i) = \prod_{i=1}^{L} (1 + \alpha_i D).
```

So $`P(D)`$ vanishes at $`D = \alpha_i^{-1}`$, and $`P(z^{-1}) = z^{-L}\mu(z)`$ vanishes at $`z = \alpha_i`$. The $`\alpha_i`$ are the **poles** of the register, in the z-plane where a control engineer would look for them. After the common factors of $`R`$ and $`P`$ are cancelled, the poles that remain are what the rest of the documentation calls the roots of the sequence.

## Partial Fractions Are the Binet Formula

Assume the $`\alpha_i`$ are distinct. The $`L`$ polynomials $`P/(1 + \alpha_i D) = \prod_{j \neq i}(1 + \alpha_j D)`$ have degree $`L - 1`$. At $`D = \alpha_k^{-1}`$ only the $`k`$-th of them is nonzero, so they are linearly independent and form a basis of the polynomials of degree less than $`L`$. Writing $`R`$ in this basis, dividing by $`P`$ and expanding each term as a geometric series gives

```math
\frac{R(D)}{P(D)} = \sum_{i=1}^{L} \frac{A_i}{1 + \alpha_i D}
\quad\Longleftrightarrow\quad
s[t] = \sum_{i=1}^{L} A_i\, \alpha_i^t .
```

Multiplying by $`1 + \alpha_i D`$ and setting $`D = \alpha_i^{-1}`$ isolates one coefficient (the cover-up rule):

```math
A_i = \frac{R(\alpha_i^{-1})}{\prod_{j \neq i} (1 + \alpha_j \alpha_i^{-1})}.
```

Over $`\mathbb{R}`$ this is the expansion of an impulse response into modes, one exponential per pole, with the residues as amplitudes. Over $`\mathbb{F}_2`$ it is Binet's formula as developed in [Root Expressions and Coset Classes](../root-expressions-and-lc-estimation/Root%20Expressions%20and%20Coset%20Classes.md). That page also shows the representation is unique, because the sequences $`t \mapsto \alpha^t`$ for distinct $`\alpha`$ are linearly independent.

## Poles Come in Frobenius Orbits

A real signal's poles come in complex-conjugate pairs, and a binary sequence's come in Frobenius orbits $`\alpha, \alpha^2, \alpha^4, \ldots`$. Both facts have one proof. Let $`K`$ be the field the values lie in and $`E \supseteq K`$ the field holding the poles and amplitudes: $`\mathbb{R} \subset \mathbb{C}`$ in one case, $`\mathbb{F}_2 \subset \mathbb{F}_{2^m}`$ in the other. Let $`\sigma`$ be an automorphism of $`E`$ fixing $`K`$: complex conjugation in the first case, the Frobenius map $`x \mapsto x^2`$ in the second. Applying $`\sigma`$ to $`s[t] = \sum_\alpha A_\alpha \alpha^t`$ leaves the left side unchanged, since $`s[t] \in K`$, and turns the right side into $`\sum_\alpha \sigma(A_\alpha)\, \sigma(\alpha)^t`$. By uniqueness,

```math
A_{\sigma(\alpha)} = \sigma(A_\alpha), \qquad\text{that is,}\qquad A_{\bar p} = \overline{A_p} \quad\text{and}\quad A_{\alpha^2} = A_\alpha^2 .
```

So $`\sigma`$ permutes the poles that are present, and a pole is present exactly when its whole orbit is. Summing over an orbit gives a trace in both cases. A complex pair contributes $`A p^t + \overline{A p^t} = 2\operatorname{Re}(A p^t)`$, and $`z + \bar z`$ is the field trace $`\operatorname{Tr}_{\mathbb{C}/\mathbb{R}}`$. A Frobenius orbit of size $`d`$ contributes $`\operatorname{Tr}_{\mathbb{F}_{2^d}/\mathbb{F}_2}(A_\alpha \alpha^t)`$. The binary case is written out in [Properties of Roots](../../foundations/roots-and-the-algebraic-closure/Properties%20of%20Roots.md#the-frobenius-automorphism-and-conjugates).

A real pole, an orbit of size 1, corresponds to a pole in $`\mathbb{F}_2`$, and the only nonzero element of $`\mathbb{F}_2`$ is 1: the constant mode.

## The Running Example

For $`P = 1 + D^2 + D^3`$, $`\mu(x) = x^3 + x + 1`$. Let $`\alpha`$ be a root of $`\mu`$, and fix the hierarchy as [Using Both Forms](../../foundations/roots-and-the-algebraic-closure/Using%20Both%20Forms.md#working-with-both-forms-a-concrete-example) does, by taking this root as $`\alpha^{1/7}`$; then $`\alpha`$ names both the root and the base of the labels. That page tabulates the powers of $`\alpha`$ in $`\mathbb{F}_8`$; the ones used here are $`\alpha^3 = \alpha + 1`$, $`\alpha^4 = \alpha^2 + \alpha`$, $`\alpha^5 = \alpha^2 + \alpha + 1`$ and $`\alpha^6 = \alpha^2 + 1`$. The poles are the orbit $`\alpha, \alpha^2, \alpha^4`$.

For the pole $`\alpha`$: $`\alpha^{-1} = \alpha^6`$ and $`\alpha^{-2} = \alpha^5`$, so $`R(\alpha^{-1}) = 1 + \alpha^5 = \alpha^2 + \alpha = \alpha^4`$. The denominator is $`(1 + \alpha^2\alpha^{-1})(1 + \alpha^4\alpha^{-1}) = (1 + \alpha)(1 + \alpha^3) = \alpha^3 \cdot \alpha = \alpha^4`$. So $`A_\alpha = 1`$, and by the orbit rule $`A_{\alpha^2} = A_{\alpha^4} = 1`$:

```math
s[t] = \alpha^t + \alpha^{2t} + \alpha^{4t} = \operatorname{Tr}(\alpha^t).
```

At $`t = 3`$: $`\alpha^3 + \alpha^6 + \alpha^{12} = (\alpha + 1) + (\alpha^2 + 1) + (\alpha^2 + \alpha + 1) = 1`$, which is $`s[3]`$.

## Which Poles a Sequence Shows

In the state-space form the denominator before cancellation is $`\det(I + UD)`$, which in $`z`$ vanishes at the nonzero eigenvalues of $`U`$. A factor of it that also divides the numerator $`\ell\, \operatorname{Adj}(I + UD)\, x_0`$ cancels. So **the poles of a sequence are among the nonzero eigenvalues of the update**. In control terms, the ones missing are modes that the initial state does not excite or that the output does not observe.

For a Fibonacci register whose $`P`$ is irreducible and whose seed is nonzero, nothing cancels: the burst $`R`$ is nonzero with $`\deg R < \deg P`$, so $`P \nmid R`$, and since $`P`$ is irreducible, $`\gcd(R, P) = 1`$. When $`P`$ is reducible a seed can excite some poles and not others: the seed whose burst is $`R = P/f`$, for a factor $`f`$ of $`P`$, gives $`S = 1/f`$.

## Repeated Poles

Let $`P = \prod_i (1 + \alpha_i D)^{m_i}`$ with the $`\alpha_i`$ distinct. The factors are pairwise coprime, so by Bézout's identity $`R/P`$ is a sum of terms $`R_i/(1 + \alpha_i D)^{m_i}`$ with $`\deg R_i < m_i`$, and there is no polynomial part because $`\deg R < \deg P`$. Writing $`R_i`$ in powers of $`1 + \alpha_i D`$ splits its term into multiples of $`1/(1 + \alpha_i D)^{k+1}`$ for $`0 \leq k < m_i`$, and

```math
\frac{1}{(1 + \alpha D)^{k+1}} = \sum_{t \geq 0} \binom{t+k}{k}\, \alpha^t D^t.
```

This comes from the identity $`(1 - x)^{-(k+1)} = \sum_t \binom{t+k}{k} x^t`$ in $`\mathbb{Z}[[x]]`$, which holds by induction on $`k`$: multiplying by $`\sum_t x^t`$ takes partial sums, and $`\sum_{u \leq t}\binom{u+k-1}{k-1} = \binom{t+k}{k}`$. Reducing mod 2, where $`1 - x = 1 + x`$, and substituting $`x = \alpha D`$ gives the display.

A pole of multiplicity $`m`$ therefore contributes the modes $`\binom{t+k}{k}\alpha^t`$ for $`k < m`$. [Root Multiplicities and Jordan Decomposition](../Root%20Multiplicities%20and%20Jordan%20Decomposition.md#from-eigenvalues-to-sequences) reaches the same space from the Jordan block $`J_m(\alpha)`$, in the basis $`\binom{t}{r}\alpha^t`$ for $`r < m`$. Vandermonde's identity $`\binom{t+k}{k} = \sum_{r=0}^{k} \binom{k}{r}\binom{t}{r}`$, which holds over $`\mathbb{Z}`$ and hence mod 2, passes between the two bases by a triangular matrix with ones on the diagonal.

## Every Pole Is a Root of Unity

A register with $`n`$ state bits has $`2^n`$ states and a deterministic update, so every trajectory eventually repeats and every output sequence is **eventually periodic**. If the update is a bijection, as when $`U`$ is invertible, the orbit of $`x_0`$ returns to $`x_0`$ and the output is **purely periodic**.

On the transform side, write $`S = R/P`$ in lowest terms. Then $`P(0) = 1`$: if $`D \mid P`$, coprimality gives $`R(0) \neq 0`$, but $`R = PS`$ gives $`R(0) = P(0)S(0) = 0`$.

**Proposition.** $`s`$ is purely periodic if and only if $`\deg R < \deg P`$.

*Proof.* If $`s`$ has period $`T`$ and $`F(D) = \sum_{t < T} s[t] D^t`$ is one period, then $`S = F/(1 + D^T)`$ with $`\deg F < T`$. Cancelling $`g = \gcd(F, 1 + D^T)`$ gives $`\deg R = \deg F - \deg g < T - \deg g = \deg P`$. Conversely, write $`P = 1 + DQ`$. Then $`DQ \equiv 1 \pmod P`$, so $`D`$ is a unit in the finite ring $`\mathbb{F}_2[D]/(P)`$ and has a finite order $`T`$, that is, $`P \mid 1 + D^T`$. Then $`S = R\,\bigl((1 + D^T)/P\bigr)/(1 + D^T)`$ with a numerator of degree less than $`T`$, which is a sequence repeating from $`t = 0`$ with period dividing $`T`$. $`\square`$

A singular update shows the other case: when $`\det(I + UD)`$ has degree less than $`n`$, the numerator can reach degree $`\deg P`$ or more, and the output then has a transient before it repeats.

The second half of the proof used only $`P(0) = 1`$, so for every sequence, periodic from the start or not, $`P \mid 1 + D^T`$ for some $`T`$. Each pole then satisfies $`\alpha^{-T} = 1`$: **every pole is a root of unity**. Its multiplicative order is odd, as is that of every nonzero element of $`\overline{\mathbb{F}_2}`$ ([Period and Field Membership](../../foundations/roots-and-the-algebraic-closure/The%20Algebraic%20Closure%20and%20the%20Exponential%20Representation.md#period-and-field-membership)). Over $`\mathbb{C}`$, the poles whose modes $`p^t`$ are periodic are the roots of unity, on the unit circle; a register has no others.

## Poles as Frequencies

That picture can be made exact for multiplication. With a compatible hierarchy fixed, every nonzero element of $`\overline{\mathbb{F}_2}`$ has a unique label $`\alpha^r`$ with $`r`$ an odd-denominator fraction modulo 1, and multiplying elements adds labels ([Fractional Exponent Notation](../../foundations/roots-and-the-algebraic-closure/The%20Compatible%20Primitive%20Element%20Hierarchy.md#fractional-exponent-notation)). The map $`r \mapsto e^{2\pi i r}`$ from these fractions to $`\mathbb{C}^\times`$ turns sums into products and is injective, since $`e^{2\pi i r} = 1`$ only for integer $`r`$. Composing,

```math
\Theta: \overline{\mathbb{F}_2}^{\times} \to \mathbb{C}^{\times}, \qquad \alpha^{p/q} \mapsto e^{2\pi i p/q},
```

is a group isomorphism onto the complex roots of unity of odd order. A pole $`\alpha^{p/q}`$ corresponds to the complex pole $`e^{2\pi i p/q}`$, a tone of $`p/q`$ cycles per sample, and its period $`q`$ is the tone's period. In the running example the poles $`\alpha, \alpha^2, \alpha^4`$ are tones of $`1/7`$, $`2/7`$ and $`4/7`$ cycles per sample. Had the hierarchy taken a root of $`x^3 + x^2 + 1`$ as $`\alpha^{1/7}`$ instead, the same three poles would carry the labels $`\{3/7, 5/7, 6/7\}`$: $`\Theta`$ depends on the hierarchy. It also preserves multiplication only, which [Where the Analogy Stops](Where%20the%20Analogy%20Stops.md) takes up.

The next part, [Linear Complexity and Berlekamp–Massey](Linear%20Complexity%20and%20Berlekamp-Massey.md), counts the poles that survive cancellation and shows that the count is the size of the smallest register that generates the sequence.
