# Root Expressions and Linear Complexity Estimation

This document describes how the library bounds the linear complexity of a CMPR output sequence without running the register. A **CMPR** is a composite MPR, built by chaining MPRs (Mersenne product registers) together. Each MPR block is a linear register over $`\mathbb{F}_2`$; every block after the first is also driven by a **chaining function**, a Boolean function of upstream blocks' state bits that is added into its update. The **linear complexity** (LC) of a sequence is the length of the shortest LFSR that generates it.

The document defines root expressions and coset classes, states the five propositions that govern their arithmetic, shows how root expressions propagate through the blocks of a CMPR, and then covers the `estimate_LC` method, its limits, and its cost. Root expressions, the propositions and the estimation algorithm are from [Gordon et al. 2025](../Bibliography.md#gordonetal2025), Section 5. The document assumes the root and field background of [Roots and the Algebraic Closure](../foundations/Roots%20and%20the%20Algebraic%20Closure.md): the algebraic closure $`\overline{\mathbb{F}_2}`$, Frobenius orbits, and the field trace.

## Why We Need Estimation

The linear complexity expected of a CMPR's output can be exponential in its size $`n`$: for the 128-bit CMPR of the paper's Section 5.5.1, built from blocks of sizes 61, 31, 19 and 17, the lower estimate described below is about $`2.0 \times 10^{19}`$ and the upper bound about $`2.9 \times 10^{19}`$, both between $`2^{64}`$ and $`2^{65}`$. Computing a linear complexity $`L`$ exactly with Berlekamp–Massey requires at least $`2L`$ output bits ([Massey 1969](../Bibliography.md#massey1969)), which is infeasible when $`L`$ is exponential in $`n`$.

The estimation algorithm computes a pair (lower, upper) without running the register at all. The upper value counts every root the analysis allows, so it is the linear complexity the sequence would have if none of those roots cancelled. The lower value is a statistical estimate, not a bound. In the paper's test on 6400 small CMPRs, described under [When the Upper Bound is Not Tight](root-expressions-and-lc-estimation/Estimating%20Linear%20Complexity.md#when-the-upper-bound-is-not-tight), the linear complexity measured by Berlekamp–Massey lay between the two values in 99.547% of cases. Both values are computed in time polynomial in $`n`$ for a fixed number of blocks $`k`$.

## Parts

<!-- toctree -->
- [Root Expressions and Coset Classes](root-expressions-and-lc-estimation/Root%20Expressions%20and%20Coset%20Classes.md):
  the representation of a sequence as a sum over its roots, why, when no root
  is repeated, its linear complexity is the number of roots present, and the
  coset classes that root expressions are built from.
- [The Five Root-Expression Propositions](root-expressions-and-lc-estimation/The%20Five%20Root-Expression%20Propositions.md):
  the counting, product, sum and intersection rules for coset classes with
  their proofs, and the examples showing that the coprimality hypotheses of
  Propositions 3 and 5 are needed.
- [How Root Expressions Are Propagated](root-expressions-and-lc-estimation/How%20Root%20Expressions%20Are%20Propagated.md):
  evaluating a chaining function on root expressions gate by gate, the
  resolvent argument that bounds the roots of a driven block, and the
  block-by-block algorithm for a CMPR.
- [Estimating Linear Complexity](root-expressions-and-lc-estimation/Estimating%20Linear%20Complexity.md):
  the `estimate_LC` method and its lower and upper values, how
  `RootExpression.upper()` and `lower()` count a sum of terms, including
  terms over fields whose degrees are not coprime, locked blocks, the closed
  form used for T-functions, the running time of root counting, and the API.
