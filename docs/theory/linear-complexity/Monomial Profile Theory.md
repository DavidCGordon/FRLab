# Monomial Profile Theory

A monomial profile is an upper bound on the set of monomials that can appear in the [Algebraic Normal Form](../boolean-functions/Algebraic%20Normal%20Form.md) (ANF) of a bit of a CMPR, a register composed of several MPR blocks in which some blocks receive chaining input (extra nonlinear feedback terms) from others. After $`t`$ clocks, each bit of the register is a Boolean function of the starting state, and the profile bounds the monomials of that function for every $`t`$. This document defines monomial profiles, states the five propositions used to count and combine them, compares them with [root expressions](Root%20Expressions%20and%20LC%20Estimation.md), and gives a statistical model for how many of the bounded monomials appear in an actual ANF, with a measured example. Monomial profiles are introduced in [Gordon et al. 2025](../Bibliography.md#gordonetal2025), Section 6.3.3, where they are used to select cubes for a cube attack. The document assumes the ANF and its monomials; block ordering follows [Notation and Terminology](../conventions/Notation%20and%20Terminology.md).

## What is a Monomial Profile?

The ANF of a CMPR bit, as a function of the starting state, can contain an enormous number of monomials. Rather than tracking the exact set, we track an **upper bound** on which monomials can appear. Root expressions do the same for the roots of a bit's output sequence; the two are compared [below](#comparison-with-root-expressions).

A **monomial profile** is built from pairs $`\langle e \cdot w \rangle`$. Each pair belongs to one component register (one MPR block) of $`e`$ bits and stands for the set of monomials in that block's variables that use from 1 to $`w`$ of them. A product of pairs from different blocks stands for the set of products of one monomial from each pair, and a sum of products stands for the union of their sets. A monomial profile for a bit is such a sum of products, possibly with the constant monomial $`1`$ as one more term, the empty product (`MonomialProfile.logical_one()`, a `TermSet` with no blocks). The constant enters through a constant in a chaining or output function, and `MonomialProfile.upper()` counts it as one monomial.

**Example:** Let $`C`$ be a 12-bit CMPR with a 7-bit MPR (bits 5--11) and a 5-bit MPR (bits 0--4), using the [high-to-low block ordering](../conventions/Notation%20and%20Terminology.md) standard in the library. The profile $`\langle 7 \cdot 4 \rangle \langle 5 \cdot 2 \rangle`$ covers all monomials with 1–4 variables from the 7-bit register and 1–2 variables from the 5-bit register — for example, $`c_0 c_5`$, $`c_0 c_3 c_8 c_9 c_{11}`$, $`c_0 c_5 c_6 c_7 c_8`$.

## The Five Core Propositions

The five propositions below give the rules for counting and combining monomial profiles. They are the paper's Proposition 1 of Section 6.3.3.1, which carries the five root-expression propositions of its Section 5.2 over to monomials. The section [Comparison with Root Expressions](#comparison-with-root-expressions) below states where the two sets of rules agree and where they differ.

---

**Proposition 1** (Counting): $`|\langle e \cdot w \rangle| = \sum_{i=1}^{w} \binom{e}{i}`$

*Proof:* For each degree $`i`$ from 1 to $`w`$, there are $`\binom{e}{i}`$ ways to choose $`i`$ variables from $`e`$ bits. Summing over all possible degrees gives the total count.

---

**Proposition 2** (Same-register product): If all pairs come from the same register, of size $`e`$, then

```math
\prod_{i=1}^{k} \langle e \cdot w_i \rangle = \left\langle e \cdot \sum_{i=1}^{k} w_i \right\rangle
```

where the weight saturates at $`e`$: a monomial cannot contain more than the $`e`$ variables of the register, so the right-hand side is $`\langle e \cdot \min(e, \sum_i w_i) \rangle`$.

*Proof:* For one inclusion, all variables come from the same register, so the product of monomials of lengths $`\leq w_1, \ldots, w_k`$ is a monomial of length at most $`\sum w_i`$ (with equality when all chosen variables are distinct), and at most $`e`$. For the other, take a monomial of degree $`D`$ with $`1 \leq D \leq \min(e, \sum_i w_i)`$. Distribute its $`D`$ variables among the $`k`$ factors so that factor $`i`$ receives at most $`w_i`$ of them, and give any factor left empty a copy of a variable already used. Since $`x^2 = x`$, the product of the factors is the original monomial.

---

**Proposition 3** (Cross-register product): If the pairs come from pairwise different registers (whose sizes $`e_i`$ may coincide), then

```math
\left| \prod_{i=1}^{k} \langle e_i \cdot w_i \rangle \right| = \prod_{i=1}^{k} |\langle e_i \cdot w_i \rangle|
```

*Proof:* The map $`(m_1, \ldots, m_k) \mapsto m_1 m_2 \cdots m_k`$, from tuples of one monomial of each pair onto the product, is injective: variables of different registers are different variables, so the variables of $`m_1 \cdots m_k`$ that belong to register $`i`$ are exactly those of $`m_i`$, and the product determines each factor. So the product has as many monomials as there are tuples. $`\square`$

---

**Proposition 4** (Sum / inclusion-exclusion): For any two monomial expressions $`E_1`$ and $`E_2`$,

```math
|E_1 + E_2| = |E_1| + |E_2| - |E_1 \cap E_2|
```

*Proof:* Directly from the principle of inclusion-exclusion on the sets of monomials.

---

**Proposition 5** (Intersection of single products): Let $`E_1`$ and $`E_2`$ each be a single product of pairs, one pair for each register it involves, with registers indexed by block.

- If they involve different sets of registers, $`E_1 \cap E_2 = \emptyset`$.
- If they involve the same registers $`1, \ldots, k`$, of sizes $`e_1, \ldots, e_k`$, with weights $`w_{1,i}`$ in $`E_1`$ and $`w_{2,i}`$ in $`E_2`$, then:

```math
E_1 \cap E_2 = \prod_{i=1}^{k} \langle e_i \cdot \min(w_{1,i}, w_{2,i}) \rangle
```

*Proof:* If the sets of registers differ, one product, say $`E_1`$, involves a register that $`E_2`$ does not. Every monomial of $`E_1`$ contains a variable of that register, since its pair there has weight at least 1, and no monomial of $`E_2`$ does. For the same registers, a monomial lies in $`E_j`$ exactly when, for every $`i`$, it uses between 1 and $`w_{j,i}`$ variables of register $`i`$ and no other variables. It lies in both exactly when that number is between 1 and $`\min(w_{1,i}, w_{2,i})`$ for every $`i`$, which is membership in the right-hand side. $`\square`$

---

## Comparison with Root Expressions

A [root expression](root-expressions-and-lc-estimation/Root%20Expressions%20and%20Coset%20Classes.md#coset-classes) bounds the roots $`\alpha`$ that appear in a bit's output sequence $`s[t] = \sum_\alpha A_\alpha \alpha^t`$, and the number of roots present is the sequence's linear complexity. A monomial profile bounds the monomials of the bit's ANF as a function of the starting state. The paper uses the notation $`\langle e \cdot w \rangle`$ for both, and five rules of the same form hold for both. The two differ in three places: the root $`1`$, registers of the same size, and how many of the bounded elements are expected to be present. The first two are below; the third is the subject of [Statistical Model for Expected Behavior](#statistical-model-for-expected-behavior).

### What Each Counts

For a single class the two counts agree, through an explicit correspondence. An exponent $`k`$ of $`\mathbb{F}_{2^e}`$, taken in $`\{1, \ldots, 2^e - 1\}`$, is an $`e`$-bit string with at least one 1. Number the $`e`$ variables of an $`e`$-bit block $`0, \ldots, e - 1`$, and send $`k`$ to the product of the variables at the positions of its 1s. This is a bijection from exponents to nonempty monomials of the block, and it sends coset weight to degree, so it maps the root class $`\langle e \cdot w \rangle`$ onto the monomial class $`\langle e \cdot w \rangle`$. For a product over fields of pairwise coprime degree, a root of the product determines its factor in each field (Proposition 3 of [The Five Root-Expression Propositions](root-expressions-and-lc-estimation/The%20Five%20Root-Expression%20Propositions.md)), just as a monomial of a product determines its part in each block, so the correspondence extends factor by factor and the counts of a single product agree too.

The correspondence is between the sets being counted. It says nothing about how the ANF coefficient of a monomial relates to the coefficient $`A_\alpha`$ of a root.

### The Root 1 and Full Classes

Under the correspondence, the monomial that uses all $`e`$ variables of a block is sent to the exponent $`2^e - 1`$, that is to the root $`1`$. The two behave differently. The monomial belongs only to products that involve its block. The root $`1`$ lies in every field, so it belongs to every full class $`\langle e \cdot e \rangle`$, whatever $`e`$ is, and it is also the root of the constant sequence. Three consequences follow.

**Intersections.** Two products of monomial pairs over different sets of blocks never share a monomial (Proposition 5 above). Two products of coset classes over different sets of fields, of pairwise coprime degree, share roots exactly when the classes of the fields that only one of them involves are full, for instance $`\langle 3 \cdot 3 \rangle \cap \langle 5 \cdot 5 \rangle = \{1\}`$ (Proposition 5 of [The Five Root-Expression Propositions](root-expressions-and-lc-estimation/The%20Five%20Root-Expression%20Propositions.md)).

**The count of a sum.** Take a root expression and a monomial profile with the same terms, over fields of pairwise coprime degree, one field for each block. A monomial of the register is a tuple $`(S_1, \ldots, S_k)`$ in which $`S_i`$ is the set of variables it uses from block $`i`$, possibly empty. Send it to the root whose factor in field $`i`$ corresponds to $`S_i`$ as above when $`S_i`$ is nonempty, and is $`1`$ when $`S_i`$ is empty. A product term of the profile requires $`S_i`$ nonempty, with at most $`w_i`$ variables, for the blocks it involves and $`S_i`$ empty for the others; the corresponding term of the root expression has factors of weight at most $`w_i`$ in its fields and $`1`$ in the others. So the map sends each term of the profile onto the corresponding term of the root expression, and the whole profile onto the whole root expression. Hence

```math
|\text{root expression}| \;\leq\; |\text{monomial profile}|,
```

and two monomials have the same image exactly when, in every block where they differ, one uses none of the block's variables and the other uses all of them. The two counts are equal unless the profile contains such a pair. The smallest case is a 1-bit block: the profile $`1 + \langle 1 \cdot 1 \rangle`$ has the two monomials $`1`$ and $`x_0`$, while the root expression $`1 + \langle 1 \cdot 1 \rangle`$ has the one root $`1`$, the only nonzero element of $`\mathbb{F}_2`$, to which both monomials go. With a 2-bit block, the profile $`1 + \langle 2 \cdot 2 \rangle`$ has the four monomials $`1, x_0, x_1, x_0 x_1`$, while the root expression $`1 + \langle 2 \cdot 2 \rangle`$ has the three roots $`1, \alpha, \alpha^2`$, because $`\alpha^3 = 1`$ and the monomials $`1`$ and $`x_0 x_1`$ both go to the root $`1`$.

For a CMPR whose block sizes are distinct primes, as in the paper, the default algorithms `CMPR._re_default` and `CMPR._mp_default` evaluate the same chaining profile for each block with the same sum and product rules, a field of degree $`e`$ standing for the block of size $`e`$. So a bit's root expression and monomial profile have the same terms, and every Jordan length is 1 ([Estimating Linear Complexity — Runtime Complexity of Root Counting](root-expressions-and-lc-estimation/Estimating%20Linear%20Complexity.md#runtime-complexity-of-root-counting)). `RootExpression.upper()` is then at most `MonomialProfile.upper()`. On CMPRs built as in the [measured example](#statistical-model-for-expected-behavior) below, the two values agreed at every bit for blocks of sizes (5, 3), (7, 5, 3), (7, 3, 2) and (5, 3, 2); for blocks (7, 5, 3, 2), with seed 3, bit 0 gave 2814 roots and 2815 monomials. The paper likewise observes that the number of possible monomials in a CMPR equation is slightly greater than the linear complexity (Section 6.3.2).

**Whole-sequence cancellation.** Because the root $`1`$ is shared, two terms of a root expression can contribute to the same roots and cancel there; the paper notes that whole sequences can cancel this way (Section 5.4). The pessimistic estimate of `RootExpression.lower()` caps every full class at weight $`e - 1`$, so it does not count a root at which a full class of a term contributes $`1`$ on that term's account; it still counts such a root when another term contains it ([Estimating Linear Complexity — The estimate_LC Algorithm](root-expressions-and-lc-estimation/Estimating%20Linear%20Complexity.md#the-estimate_lc-algorithm)). Distinct terms of a monomial profile never share a monomial across different sets of blocks, and `MonomialProfile` has no pessimistic count.

### Registers of the Same Size

A root expression identifies a root by the degree of its field, so two blocks of the same size $`s`$ put their roots in the same field $`\mathbb{F}_{2^s}`$, and `RootExpression` files their classes under one key and combines them by Proposition 2, adding weights, where blocks of coprime sizes combine by Proposition 3. Proposition 2 measures every exponent against one primitive element. Two blocks of the same size can multiply by different primitive elements, and then a product of their roots need not lie in the class whose weight is the sum. In $`\mathbb{F}_8`$, with $`\alpha`$ primitive, let one block multiply by $`u_A = \alpha`$ and another by $`u_B = \alpha^3`$, also primitive because 7 is prime. Each block's own roots are the class $`\langle 3 \cdot 1 \rangle`$ measured against its own multiplier, yet $`u_A^4 u_B = \alpha^7 = 1`$, an element of weight 3, outside $`\langle 3 \cdot 2 \rangle`$. The caps of [Counting a Root Expression](root-expressions-and-lc-estimation/Estimating%20Linear%20Complexity.md#counting-a-root-expression) apply to products over fields of different degrees that share a factor, not to one field reached from two blocks. So the upper value is not proved to bound the linear complexity of a register with two blocks of the same size.

Same field does not mean same root. A root of a block's chaining input meets the block's denominator in the resolvent ([How Root Expressions Are Propagated](root-expressions-and-lc-estimation/How%20Root%20Expressions%20Are%20Propagated.md#why-the-resolvent-justifies-propagation)), and can come out with a longer Jordan chain, only if it equals one of the block's own eigenvalues; [Root Multiplicities — The Resolvent Pushes Past the Ceiling](Root%20Multiplicities%20and%20Jordan%20Decomposition.md#the-resolvent-pushes-past-the-ceiling) works this out for one-bit blocks. One-bit blocks all have the eigenvalue $`1`$, so for them the same field is the same root; T-functions, built from one-bit blocks, are treated in [Root Multiplicities — Multiplicity Brackets and the Period Staircase](Root%20Multiplicities%20and%20Jordan%20Decomposition.md#multiplicity-brackets-and-the-period-staircase). The paper restricts root expressions to blocks of distinct prime sizes (Section 5.2).

A monomial profile indexes variables by block, not by size: in code each pair records the index of its block (the keys of a `TermSet`). The proofs above only use that variables of different blocks are different variables, so two blocks of the same size are two registers like any others, Proposition 3 applies to them, and no multiplicity is needed.

## Statistical Model for Expected Behavior

The upper bound is not always tight: some monomials in the profile may be absent from the actual ANF. Root expressions and monomial profiles call for different models of how many elements are absent, and the difference comes from the coefficients.

For **root expressions**, the coefficients of the roots in one Frobenius orbit are tied together, $`A_{\alpha^2} = A_\alpha^2`$, so the orbit is present or absent as a whole, and for an orbit of size $`d`$ the coefficient lies in $`\mathbb{F}_{2^d}`$. The model, Rueppel's as adapted in the paper (Section 5.4), lets an orbit of size $`d`$ vanish with probability $`1/2^d`$, the probability that a uniformly random element of $`\mathbb{F}_{2^d}`$ is zero ([Estimating Linear Complexity — The estimate_LC Algorithm](root-expressions-and-lc-estimation/Estimating%20Linear%20Complexity.md#the-estimate_lc-algorithm)). For a block of prime size $`b`$, every orbit below the full weight has $`b`$ roots, so the probability is $`1/2^b`$, small except for the smallest blocks. The paper reports, following Key and Rueppel, that the linear complexity is typically very close to the upper bound (Section 5.3); in its Example 10 the bound is 256 and the measured value 253.

For **monomial profiles**, each coefficient of the ANF is a single bit, and the coefficients of different monomials are not tied to each other. The model is that each monomial the profile allows is present independently with probability $`1/2`$. That is Rueppel's rule applied once to an orbit of size $`d = 1`$; `RootExpression.lower()` applies the rule twice, which for $`d = 1`$ would give survival probability $`1/4`$. The paper uses this model in its analysis of algebraic attacks (Section 6.3.2) and in choosing cubes (Section 6.3.3.2).

Under this model, for a profile allowing $`M`$ monomials, the number present is a sum of $`M`$ independent bits that are each 1 with probability $`1/2`$ and so have variance $`1/4`$. Its expected value is $`M/2`$ and its standard deviation $`\sqrt{M}/2`$.

**A measured example.** Four CMPRs were built from MPR blocks whose primitive polynomials were $`1 + x + x^7`$, $`1 + x^3 + x^5`$, $`1 + x + x^3`$ and $`1 + x + x^2`$ for the sizes 7, 5, 3 and 2 (coefficient lists `[1,1,0,0,0,0,0,1]`, `[1,0,0,1,0,1]`, `[1,1,0,1]`, `[1,1,1]`), with chaining from `arman_template(max_and=2)` (`src/FRLab/BooleanLogic/ChainingGeneration/Templates/arman_template.py`), calling `random.seed(k)` and `np.random.seed(k)` before `generate_chaining`. For bit 0 and each $`t`$ from 10 to 29, the ANF of the bit after $`t`$ clocks was computed exactly, as a function of the starting state: its truth table over all starting states, then the Möbius transform. The measured columns count nonconstant monomials. The profile column $`M`$ is `MonomialProfile.upper()` for the bit, which also counts the constant monomial when the profile contains it, so $`M`$ can exceed the number of nonconstant monomials the profile allows by 1. That moves $`M/2`$ by at most $`1/2`$ and does not change the comparison below.

| Blocks | Seed $`k`$ | Profile $`M`$ | Model mean $`M/2`$ | Model s.d. $`\sqrt{M}/2`$ | Measured mean | Measured range |
|---|---|---|---|---|---|---|
| 7, 5, 3 | 2 | 257 | 128.5 | 8.02 | 127.8 | 109–146 |
| 7, 3, 2 | 4 | 191 | 95.5 | 6.91 | 89.4 | 70–107 |
| 5, 3, 2 | 5 | 84 | 42 | 4.58 | 42.6 | 33–48 |
| 7, 5, 2 | 6 | 256 | 128 | 8.0 | 126.4 | 112–146 |

In all four the measured mean is within one model standard deviation of $`M/2`$. The counts at consecutive $`t`$ are not independent samples, so the ranges do not test the model's standard deviation.

## API

In the entries below, `C` is a `CMPR` instance and `mp` is a `MonomialProfile` (defined in `FRLab.Tools.RootCounting.MonomialProfile`).

- `C.monomial_profiles()` — returns a list of `MonomialProfile` objects, one per bit.
- `mp.upper()` — the upper bound on the number of monomials.
- `mp1 + mp2`, `mp1 * mp2` — the sum and product of Propositions 2 to 4. A profile keeps only its maximal terms, in one form, so `==` compares profiles; `mp.terms` reads them as `TermSet`s. The representation is in [Weight Tables](../../architecture/root-counting/Weight%20Tables.md).
- `BooleanFunction.eval_ANF(profiles)` — evaluate a function symbolically with monomial profiles as inputs, giving the output's profile. Works for any function using only AND, XOR, and CONST(1). The profiles also drive [cube-based equation generation cost estimates](../attacks/Cube%20Equation%20Generation.md), where each profile's degree vector determines the per-monomial cube-sum cost.
