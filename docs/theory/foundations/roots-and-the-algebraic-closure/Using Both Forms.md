# Using Both Forms

The exponential form $`\alpha^{p/q}`$ is defined under [Fractional Exponent Notation](The%20Compatible%20Primitive%20Element%20Hierarchy.md#fractional-exponent-notation), and the polynomial, matrix and vector forms under [Representations of Field Elements](Exponential%20and%20Polynomial%20Forms.md#representations-of-field-elements).

## What Each Form Reveals

**Exponential form** (the period $`q`$, $`\text{Ord}(q)`$, orbit sizes, and field membership do not depend on the hierarchy; the numerator $`p`$ of a given element does):
- **Period and field membership:** Immediately visible from the denominator $`q`$ and $`\text{Ord}(q)`$.
- **Multiplication:** Exponents add in $`\mathbb{Z}_{(2)}/\mathbb{Z}`$.
- **Frobenius orbits:** Conjugates are $`\alpha^{2^k p/q}`$; the orbit structure is determined by the cyclotomic coset of $`p`$ mod $`q`$.
- **Minimal polynomial degree:** Equals the orbit size $`\text{Ord}(q)`$.
- **Subfield containment:** $`\alpha^{p/q} \in \mathbb{F}_{2^m}`$ iff $`\text{Ord}(q) \mid m`$.
- **Root counting and LC bounds:** The [root expression](../../linear-complexity/Root%20Expressions%20and%20LC%20Estimation.md) framework operates entirely in this world, tracking coset sizes and periods without materializing any polynomial representatives.

**Polynomial form** (requires a chosen hierarchy and representation polynomial):
- **Addition:** XOR of coefficient vectors.
- **Concrete state vectors:** Register states are vectors in $`\mathbb{F}_2^n`$, directly corresponding to polynomials in $`\alpha`$.
- **Matrix action:** Clocking a register applies $`M_\alpha`$ (the companion matrix) to the state vector.
- **Equation solving:** Linear algebra over $`\mathbb{F}_2`$ — Gaussian elimination, LU decomposition, Gröbner bases — all operate on the polynomial/vector form.
- **Evaluation and interpolation:** Computing outputs, building equation systems for [algebraic attacks](../../attacks/Algebraic%20Attacks.md).

## Working with Both Forms: A Concrete Example

Consider $`\mathbb{F}_{2^3}`$ with primitive polynomial $`P(x) = x^3 + x + 1`$ (coefficient list `[1,1,0,1]`). Choosing $`\alpha = \alpha^{1/7}`$ as the root of $`P`$ fixes the hierarchy at level 3. Every nonzero element has an exponential label $`\alpha^{j/7}`$ and a polynomial representative in $`\mathbb{F}_2[\alpha]/\langle P(\alpha) \rangle`$:

| Exponential | Power | Polynomial | Vector |
|---|---|---|---|
| $`\alpha^{1/7}`$ | $`\alpha^1`$ | $`\alpha`$ | $`(0,1,0)`$ |
| $`\alpha^{2/7}`$ | $`\alpha^2`$ | $`\alpha^2`$ | $`(0,0,1)`$ |
| $`\alpha^{3/7}`$ | $`\alpha^3`$ | $`\alpha + 1`$ | $`(1,1,0)`$ |
| $`\alpha^{4/7}`$ | $`\alpha^4`$ | $`\alpha^2 + \alpha`$ | $`(0,1,1)`$ |
| $`\alpha^{5/7}`$ | $`\alpha^5`$ | $`\alpha^2 + \alpha + 1`$ | $`(1,1,1)`$ |
| $`\alpha^{6/7}`$ | $`\alpha^6`$ | $`\alpha^2 + 1`$ | $`(1,0,1)`$ |

(The polynomial column is computed by reducing powers of $`\alpha`$ modulo $`P`$: $`\alpha^3 = \alpha + 1`$, then $`\alpha^4 = \alpha \cdot \alpha^3 = \alpha(\alpha+1) = \alpha^2 + \alpha`$, and so on.)

**Multiplication (easy in exponential form).** What is $`\alpha^{1/7} \cdot \alpha^{3/7}`$? In exponential form: $`1/7 + 3/7 = 4/7`$, so the answer is $`\alpha^{4/7}`$. No computation needed — the representation makes it trivial. In polynomial form, the same result requires multiplying $`\alpha \cdot (\alpha + 1) = \alpha^2 + \alpha`$ and checking the table to verify this is indeed $`\alpha^4`$.

**Addition (requires polynomial form).** What is $`\alpha^{1/7} + \alpha^{2/7}`$? The exponential labels give no hint. Converting to vectors: $`(0,1,0) \oplus (0,0,1) = (0,1,1)`$. Reading off the table: $`(0,1,1) = \alpha^2 + \alpha = \alpha^{4/7}`$. The fact that $`\alpha^{1/7} + \alpha^{2/7} = \alpha^{4/7}`$ is not predictable from the exponential labels — it depends entirely on the choice of representation polynomial $`P`$.

**Minimal polynomial (using both forms together).** The minimal polynomial of $`\alpha^{3/7}`$ has roots at its Frobenius conjugates. From the exponential form, the cyclotomic coset of 3 mod 7 is $`\{3, 6, 5\}`$ (since $`3 \cdot 2 = 6`$, $`6 \cdot 2 = 12 \equiv 5`$, $`5 \cdot 2 = 10 \equiv 3 \pmod{7}`$). So the minimal polynomial is:

```math
(x + \alpha^{3/7})(x + \alpha^{6/7})(x + \alpha^{5/7})
```

The exponential form identified the roots; to expand this product into coefficients over $`\mathbb{F}_2`$, we switch to polynomial form: $`(\alpha+1)`$, $`(\alpha^2+1)`$, $`(\alpha^2+\alpha+1)`$. Expanding and reducing modulo 2 gives $`x^3 + x^2 + 1`$ — the other primitive polynomial of degree 3.

## Where the Library's Frameworks Live

The [root expression](../../linear-complexity/Root%20Expressions%20and%20LC%20Estimation.md) framework lives almost entirely in the exponential world — it tracks periods and coset sizes without ever materializing polynomial representatives. The [resolvent analysis](../../linear-complexity/Resolvent%20Analysis.md), by contrast, works in the polynomial/power-series world. The primal/dual framework in [Polynomial Conventions](../../conventions/Polynomial%20Conventions.md) uses both: the primal perspective describes a polynomial by its roots, which are named in exponential form, while the dual perspective describes it by the sequences it annihilates under convolution, which is a computation on coefficients.

The `fast_decimate` function in `NumberTheory.py` illustrates the alternation pattern in practice: it starts with a primitive polynomial (polynomial form), generates a sequence by running a register (vector form), decimates the sequence (an operation defined by exponential-form reasoning — decimation by $`d`$ maps $`\alpha^{p/q} \mapsto \alpha^{dp/q}`$), then applies Berlekamp-Massey to recover the result as a polynomial. Each step uses whichever representation makes that particular operation natural.

## Polynomial Types

Minimal, characteristic, and primitive polynomials each play a distinct role in register analysis. See [Polynomial Types](../Polynomial%20Types.md) for their definitions, relationships, and how they connect to the concepts developed in the earlier parts of [Roots and the Algebraic Closure](../Roots%20and%20the%20Algebraic%20Closure.md).

## Connections to Other Documents

- **[Polynomial Conventions](../../conventions/Polynomial%20Conventions.md):** Defines the primal/dual framework — how a polynomial relates to a sequence through its roots (primal) or through convolution (dual). The algebraic closure is where those roots live.
- **[Polynomial Types](../Polynomial%20Types.md):** Minimal, characteristic, and primitive polynomials — their definitions, relationships, and role in register analysis.
- **[Root Expressions and LC Estimation](../../linear-complexity/Root%20Expressions%20and%20LC%20Estimation.md):** Uses the subfield structure of $`\overline{\mathbb{F}_2}`$ to bound linear complexity. Root expressions track how many roots from each subfield $`\mathbb{F}_{2^e}`$ can appear in a signal.
- **[Monomial Profile Theory](../../linear-complexity/Monomial%20Profile%20Theory.md):** Parallels root expressions for ANF degree. The full-coset degeneracy (§1 of that document) is a direct consequence of $`\alpha^{2^e - 1} = 1`$ in $`\mathbb{F}_{2^e}`$.
- **[Resolvent Analysis](../../linear-complexity/Resolvent%20Analysis.md):** The resolvent matrix has entries in $`\mathbb{F}_2[[D]]`$, and its eigenstructure feeds the root expression computation.
- **[Decimation, Expansion, and Linear Complexity](../../sequence-operations/Decimation%20Expansion%20and%20Linear%20Complexity.md):** Develops the root-level theory of decimation ($`\alpha^{p/q} \mapsto \alpha^{dp/q}`$) and expansion (root fans), their effects on LC and Jordan structure, and the duality between them.
- **[Two Rings of Sequences](../../2-adic-sequences/Two%20Rings%20of%20Sequences.md):** A diagram of three quotients of $`\mathbb{Z}[x]`$ with their localizations and completions, read as sets of binary strings (eventually constant, eventually periodic, arbitrary).
