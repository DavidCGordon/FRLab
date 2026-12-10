# How Root Expressions Are Propagated

CMPRs and chaining functions are defined in [Root Expressions and Linear Complexity Estimation](../Root%20Expressions%20and%20LC%20Estimation.md), and the propositions cited by number are those of [The Five Root-Expression Propositions](The%20Five%20Root-Expression%20Propositions.md).

Root expressions propagate through a CMPR block by block: each block's root expression combines its own roots with the roots inherited from upstream chaining. This section justifies why the propagation is valid and gives the algorithm, which is Algorithm 1 of [Gordon et al. 2025](../../Bibliography.md#gordonetal2025), Section 5.3; the paper states the resolvent with the Z-transform, and this section uses the D-transform.

## Propagation Through Boolean Functions

A chaining function $`\mathcal{C}`$ is a Boolean function of the upstream blocks' state bits. Since its ANF decomposes into XOR and AND operations, the root expression of $`\mathcal{C}`$'s output can be computed symbolically from the root expressions of its inputs:

- **XOR** combines root expressions via union (Proposition 4).
- **AND** multiplies root expressions — same-field products add coset weights (Proposition 2), cross-field products multiply cardinalities (Proposition 3).
- **CONST(1)** contributes the single root $`\alpha = 1`$. The all-ones sequence is nonzero and satisfies $`s[t+1] = s[t]`$, so its linear complexity is 1. In code it is `RootExpression.logical_one()`, a term with no field component and Jordan length set $`\{1\}`$.

In code, this is `BooleanFunction.eval_ANF(root_expressions)`.

## Why the Resolvent Justifies Propagation

A block with $`s`$-bit update matrix $`U`$ driven by chaining input $`\mathcal{C}(A[t])`$ satisfies the recurrence $`B[t+1] = UB[t] \oplus \mathcal{C}(A[t])`$. Taking the D-transform (see [Resolvent Analysis](../Resolvent%20Analysis.md) for the full derivation):

```math
B(D) = (I \oplus UD)^{-1}\bigl(D\,\mathcal{C}(D) \oplus B[0]\bigr)
```

Expanding the inverse via the adjugate:

```math
B(D) = \frac{1}{\tilde{\chi}_U(D)}\,\operatorname{Adj}(I \oplus UD)\bigl(D\,\mathcal{C}(D) \oplus B[0]\bigr), \qquad \tilde{\chi}_U(D) = \det(I \oplus UD) = D^s \chi_U(D^{-1}).
```

Here $`\chi_U(x) = \det(xI \oplus U)`$ is the characteristic polynomial of $`U`$, and $`\tilde{\chi}_U`$ is its reciprocal, the polynomial with the coefficients in reverse order ([Registers as Linear Systems — The State-Space Form](../registers-as-linear-systems/Transfer%20Functions.md#the-state-space-form) derives the identity). In the vocabulary of [Polynomial Conventions](../../conventions/Polynomial%20Conventions.md#the-primaldual-framework), $`\chi_U`$ is primal: its zeros are the eigenvalues $`\alpha`$ of $`U`$, which are the roots of the block's sequences. $`\tilde{\chi}_U`$ is dual: it vanishes at $`D = \alpha^{-1}`$, since $`\tilde{\chi}_U(D) = \prod_\alpha (1 \oplus \alpha D)`$ over the eigenvalues with multiplicity, all nonzero because an MPR's update is invertible. Each entry of $`B(D)`$ is a linear combination of entries of $`\mathcal{C}(D)`$, filtered through rational functions with denominator $`\tilde{\chi}_U(D)`$.

The roots of each bit's output sequence therefore come from two sources:

1. **The block's own roots** — the eigenvalues of $`U`$, from the denominator $`\tilde{\chi}_U(D)`$. An MPR's update multiplies its state by a fixed nonzero element $`u`$ of $`\mathbb{F}_{2^s}`$, and the eigenvalues of multiplication by $`u`$ are $`u`$ and its conjugates $`u^{2^j}`$ ([Polynomial Types](../../foundations/Polynomial%20Types.md)). When $`2^s - 1`$ is prime, as for the Mersenne exponents the paper builds CMPRs from, and $`u \neq 1`$, the order of $`u`$ divides $`2^s - 1`$ and is not 1, so it is $`2^s - 1`$: the block's own sequences have period $`2^s - 1`$, and $`u`$ is a primitive element. Measured against $`u`$, the conjugates have exponents $`2^j`$, the weight-1 cyclotomic coset, so the block's own roots are the coset class $`\langle s \cdot 1 \rangle`$.
2. **The chaining input's roots** — from $`\mathcal{C}(D)`$ in the numerator, bounded by the root expression of $`\mathcal{C}`$ evaluated symbolically on the upstream blocks' root expressions.

The adjugate entries are polynomials in $`D`$: multiplying a rational function by a polynomial adds no factor to its denominator, so they select and combine entries of $`\mathcal{C}(D)`$ without adding roots. The denominator $`\tilde{\chi}_U`$ is fixed by the block's update matrix. So the resolvent cannot create roots beyond these two sources, and the root expression for each bit of the driven block is bounded by $`\text{RE}(\mathcal{C}) + \langle s \cdot 1 \rangle`$.

For the full resolvent derivation in both D-transform and Z-transform conventions, and the relationship between the two resolvent matrices, see [Resolvent Analysis](../Resolvent%20Analysis.md). When the chaining input already carries one of the block's own eigenvalues, the denominator meets that root a second time and the root can repeat; [Root Multiplicities — The Resolvent Pushes Past the Ceiling](../Root%20Multiplicities%20and%20Jordan%20Decomposition.md#the-resolvent-pushes-past-the-ceiling) works this out for one-bit blocks.

## The CMPR Root Expression Algorithm

Given a CMPR with $`k`$ MPR blocks $`\{M_1, \ldots, M_k\}`$ of sizes $`\{s_1, \ldots, s_k\}`$ and chaining functions $`\mathcal{C}_1, \ldots, \mathcal{C}_{k-1}`$:

```text
procedure UPPER_BOUND(CMPR):
    RootExpressions ← table indexed by bit position

    # Block 1 (source) — no chaining input
    for b in bits(M_1):
        RootExpressions[b] ← ⟨s_1 · 1⟩

    # Each subsequent block: chaining composition + own roots
    for i ← 2 to k:
        composition ← C_{i-1}.eval_ANF(RootExpressions)
        for b in bits(M_i):
            RootExpressions[b] ← composition + ⟨s_i · 1⟩

    # Evaluate the output function on the full table
    return Evaluate(RootExpressions[output_bit])
```

Block 1 (the source) has no chaining input, so each of its bits gets $`\langle s_1 \cdot 1 \rangle`$. For each subsequent block $`i`$, the chaining function $`\mathcal{C}_{i-1}`$ is evaluated symbolically on the current root expression table — applying Propositions 1–5 gate by gate — and the result is summed with the block's own $`\langle s_i \cdot 1 \rangle`$. The algorithm processes blocks from upstream to downstream, matching CMPR's chaining order (see [Notation and Terminology](../../conventions/Notation%20and%20Terminology.md)). The final `Evaluate` step counts the maximum number of roots in the output bit's root expression, giving the upper bound $`\Lambda`$.

In the implementation (`CMPR.root_expressions` in `src/FRLab/FeedbackFunctions/CMPR.py`), the step "composition + $`\langle s_i \cdot 1 \rangle`$" is `RootExpression.extend`. Besides adding the block's own class, `extend` records a Jordan length one greater than the largest Jordan length of any term already present that covers the block's roots. Jordan lengths, and the multiplicity-aware handling of same-field products, are described in [Root Multiplicities and Jordan Decomposition](../Root%20Multiplicities%20and%20Jordan%20Decomposition.md).
