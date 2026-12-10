# Cube-Based Equation Generation

An algebraic attack on a feedback register needs a large system of equations in [Algebraic Normal Form](../boolean-functions/Algebraic%20Normal%20Form.md) (ANF): one equation per observed output bit, expressing that bit as a polynomial over $`\mathbb{F}_2`$ in the initial-state variables (see [Algebraic Attacks](Algebraic%20Attacks.md)). The direct way to obtain these polynomials is to compose ANFs symbolically through the feedback function tree, at a cost that grows with the sizes of the internal ANFs; in a CMPR (composite Mersenne product register: several MPR blocks joined by nonlinear chaining functions) the chaining functions raise the degree of those ANFs, and an ANF of degree $`D`$ in $`n`$ variables can have up to $`\sum_{k \leq D}\binom{n}{k}`$ monomials, which is $`2^n`$ when $`D = n`$.

This document describes the cube-based alternative, implemented by `CubeEqGenerator`. It computes the same result, the coefficient of each monomial in the output ANF, by a different route: cube summation over evaluations of the register. Its cost per equation depends on the output's monomials and not on the internal ANFs. The tradeoff is that the method does not produce the ANF as a symbolic object; it produces only the coefficients.

The sections below state the identity the method rests on, derive the three optimizations that make it fast, give a cost model for comparing it with composition, and say what that model predicts.

## Background: The Cube Attack Identity

The starting point is this identity from the cube attack ([Dinur and Shamir 2009](../Bibliography.md#dinurshamir2009)). For a polynomial $`p(x_1, \ldots, x_n)`$ over $`\mathbb{F}_2`$ and a set of variable indices $`I \subseteq \{1, \ldots, n\}`$,

```math
p(x_1, \ldots, x_n) = T_I \cdot p_{S(I)}(x_1, \ldots, x_n) \oplus Q(x_1, \ldots, x_n)
```

where:
- $`T_I = \prod_{i \in I} x_i`$ is the monomial over index set $`I`$
- $`p_{S(I)}`$ is the **superpoly** of $`p`$ with respect to $`I`$ — a polynomial that does not depend on any variables in $`I`$
- $`Q`$ is a remainder containing no monomial divisible by $`T_I`$

Write $`v`$ for an assignment to the variables in $`I`$ (the **cube variables**) and $`y`$ for the remaining, non-cube variables, so that $`p = p(v, y)`$. A **cube sum** is the XOR of $`p`$ over all $`2^{|I|}`$ assignments $`v`$, with $`y`$ held fixed. Two observations evaluate it.

- Each monomial of $`Q`$ omits some variable $`x_i`$ with $`i \in I`$, so its value does not depend on $`v_i`$. Pairing each assignment with the one that differs from it only in $`v_i`$, the monomial takes the same value on both members of every pair, and its contributions cancel.
- Each monomial of $`T_I \cdot p_{S(I)}`$ has the form $`T_I \cdot \mu(y)`$, where $`\mu`$ is a monomial of the superpoly. Since $`T_I(v) = 1`$ only at the all-ones assignment, the monomial contributes $`\mu(y)`$ exactly once.

Hence

```math
\bigoplus_{v \in \{0,1\}^{I}} p(v, y) = p_{S(I)}(y),
```

the superpoly evaluated at the non-cube variables. Setting $`y = 0`$ leaves $`p_{S(I)}(0)`$, the constant term of the superpoly, and that constant is the coefficient of $`T_I`$ in $`p`$.

This gives a direct formula: the coefficient of any monomial $`T_I`$ in $`p`$ equals the cube sum of $`p`$ over $`I`$ with every non-cube variable fixed at 0. Applied to a register, $`p`$ is the output function evaluated after $`t`$ clock cycles, and the variables $`x_i`$ are the bits of the initial state.

## The Three Optimizations

### Precomputed Evaluations

A cube sum for index set $`I`$ requires summing $`p`$ over all $`2^{|I|}`$ assignments to variables in $`I`$, with the remaining variables fixed at 0. Many different cube sums share the same evaluation of $`p`$ at the same initial state. The first optimization is to precompute all needed evaluations and reuse them.

In practice the generator maintains one register for each initial state needed by any cube sum. On each clock cycle it updates all registers in parallel and evaluates the output function on all of them in parallel, filling a vector of evaluations. All cube sums are computed by summing subsets of this precomputed vector.

The library indexes these states by a dictionary called `var_map`, which assigns a row index to each monomial; the state for a monomial has 1 in exactly the positions of the monomial's variables and 0 elsewhere (`CubeEqGenerator` in `src/FRLab/Cryptanalysis/Components/EquationGenerators/CubeEqGenerator.py`). The size of `var_map` is therefore the number of register states maintained, and the sections below refer to it by that name.

### Graded Cube Splitting

If cube sums are computed in **graded order** (degree-1 first, then degree-2, etc.), any degree-$`d`$ sum can be computed from already-known smaller sums, cutting the cost from $`O(2^d)`$ to $`O(2^{d/2})`$ per monomial.

The argument is as follows. Let:
- $`V`$ be the set of all binary vectors (initial states)
- $`V_I \subseteq V`$ be the $`2^{|I|}`$ initial states used for the cube over $`I`$: every assignment to the variables in $`I`$, with all other variables fixed at 0
- $`F(V') = \bigoplus_{v \in V'} p(v)`$ be the XOR-sum of evaluations over a set of states

The key property is that $`F`$ is linear (over $`\mathbb{F}_2`$), so:

```math
\forall A, B \subseteq V: \quad F(A) \oplus F(B) = F(A \cup B) \oplus F(A \cap B)
```

Now pick any subset $`I' \subseteq I`$. Consider the collection of subcubes $`V_{I \setminus \{i\}}`$ for each $`i \in I'`$ (the cubes that "drop" one variable from $`I'`$ at a time).

Every vector in $`V_I`$ that does *not* have all bits in $`I'`$ set to 1 appears in at least one of these subcubes. The vectors that have all bits in $`I'`$ set form a remaining set $`V_{\text{remaining}}`$ of size $`2^{|I| - |I'|}`$. So:

```math
F(V_I) = F\!\left(\bigcup_{i \in I'} V_{I \setminus \{i\}}\right) \oplus F(V_{\text{remaining}})
```

The second term costs $`2^{|I| - |I'|}`$ to compute directly. For the first term, apply inclusion-exclusion with the identity $`V_{I \setminus S_1} \cap V_{I \setminus S_2} = V_{I \setminus (S_1 \cup S_2)}`$:

```math
F\!\left(\bigcup_{i \in I'} V_{I \setminus \{i\}}\right) = \bigoplus_{S \subseteq I',\, S \neq \emptyset} F(V_{I \setminus S})
```

Since the sums are computed in graded order, every $`F(V_{I \setminus S})`$ on the right-hand side was already computed (it is a smaller cube sum). There are $`2^{|I'|} - 1`$ such subsets.

**Total cost** = $`(2^{|I'|} - 1) + 2^{|I| - |I'|}`$

This is minimized by choosing $`|I'| \approx |I|/2`$. With $`d = |I|`$:

```math
\text{cost per monomial} = 2^{\lfloor d/2 \rfloor} + 2^{\lceil d/2 \rceil} - 1 = O(2^{d/2})
```

Compared with the naive cost of $`2^d`$, this is exponentially better in the degree.

### Loop Precomputation and JIT Compilation

Because the same index patterns are reused every clock cycle (the cube structure is fixed), all the indices into the evaluation vector can be precomputed once. The entire coefficient computation then reduces to a deeply nested loop of XOR operations on binary arrays, with no symbolic monomial objects and no data structure overhead.

The library compiles this loop with Numba.

## The Coefficient-Flip Cost Model

Both methods' costs are counted in **coefficient flips per ANF generated**. The unit does not depend on hardware or on how either method is implemented. Below, *comp* abbreviates the composition cost and *cube* the cube-based cost.

### ANF Composition Cost

The model makes two assumptions about how composition is implemented:
- Updating a monomial coefficient costs $`O(1)`$ (requires a hashmap or similar structure)
- It is possible to iterate over only the monomials that could possibly be nonzero (requires metadata about the ANF's monomial profile)

Neither holds in the current library implementation, and both lower the cost charged to composition.

The monomial counts the model uses work in the other direction. The estimator does not know the size of each internal ANF; it uses the number of monomials that the node's [monomial profile](../linear-complexity/Monomial%20Profile%20Theory.md) allows (`upper()` in `src/FRLab/Tools/CostEstimation.py`), which is an upper bound on that size. Where an ANF has fewer monomials than its profile allows, the model charges composition for monomials that are not there. Since both charges grow with the counts, the estimate is at least the cost of the idealized implementation run on the actual ANFs, with equality where the internal ANFs fill their profile bounds. That idealized cost is at most the library's own, by the two assumptions above. Where a bound is loose, the estimate is above the idealized cost, and how it compares with the library's cost is not determined.

With $`|M_1|`$ and $`|M_2|`$ the profile counts of the two operands, the model charges:
- **Multiplying** two ANFs: forming the product takes $`|M_1| \cdot |M_2|`$ monomial products, and the model charges half of that, $`(|M_1| \cdot |M_2|)/2`$
- **Adding** two ANFs: cost $`\min(|M_1|, |M_2|)`$

These are evaluated bottom-up on the binarized function tree using dynamic programming. Each node computes its own monomial profile and cost from its children's profiles. The total is the cost at the root, summed over all feedback functions and the output function.

### Cube-Based Cost

As derived in [Graded Cube Splitting](#graded-cube-splitting), for each output monomial of degree $`d`$, the cost is:

```math
2^{\lfloor d/2 \rfloor} + 2^{\lceil d/2 \rceil} - 1
```

To get the total cost, iterate over all possible degree vectors (one degree per register block) using the degree rollover logic from `MonomialProfile.get_monomials()` (see [Monomial Profile Theory](../linear-complexity/Monomial%20Profile%20Theory.md) for how profiles bound the monomial set):
- Maintain a vector of current degrees, one per register block.
- Increment one entry at a time; when it exceeds the block's maximum, "roll over" (reset and carry to the next block).
- For each degree vector, multiply the per-monomial cost by the number of monomials with those degrees (binomial coefficients per block, multiplied across independent blocks).

## What the Model Predicts

The cost estimators in `CostEstimation.py` implement the two models of the previous section. Both count monomials from profiles rather than from the ANFs themselves: the cube estimate counts the monomials of the output's profile, and the composition estimate charges each node by its operands' profile counts. As the previous section shows, the composition estimate equals the idealized composition cost where the internal ANFs fill their profile bounds and exceeds it where a bound is loose, so a lower cube estimate can be an artifact of a loose bound.

**What the model leaves out.** It counts coefficient flips only. It does not count the time a flip takes: the cube generator's flips are XORs on arrays inside compiled loops, while composition's are operations on Python objects. Nor does it count the cube generator's other work per equation, advancing every register state in `var_map` by one clock with the full feedback function. The ratio comp/cube is therefore a comparison of flip counts, not a prediction of running time.

**What each cost depends on.** The composition cost is a sum over every node of the binarized trees of the feedback functions and the output function, and a multiplication node is charged half the product of its operands' profile counts, so it grows with the profile bounds of the internal ANFs. The cube cost is a sum over the monomials of the output's profile alone; the internal ANFs do not enter it. Larger internal bounds therefore raise the composition estimate and leave the cube estimate unchanged, and the model favors cube where the internal bounds are large compared with the output's monomial set. Where they stay small the model gives cube no such advantage, and which estimate is lower depends on the output function; for a particular register and output, `estimate_cost_comp` and `estimate_cost_cube` compute both.

**The first equations.** The estimators evaluate each node with its monomial profile, the bound on the monomials its ANF can contain at any clock cycle. At the first clock cycles the state-bit ANFs are single variables or close to it, far inside those bounds, so composing them costs fewer flips than the estimate, while the cube generator does the same work at every clock cycle: it advances the same register states and computes the same cube sums. The model's comparison therefore describes the equations after the internal ANFs have grown, not the first ones.

**CMPRs.** The chaining functions feed products of upstream bits into each block, so the internal ANFs of a CMPR grow beyond degree 1, within the bounds of the [monomial profiles](../linear-complexity/Monomial%20Profile%20Theory.md), and composition multiplies through them at every clock cycle. This is the situation in which the model favors cube.

**Filter generators** (an MPR with a nonlinear output function): The internal state update for an MPR is linear: each state bit at time $`t`$ is a linear combination (XOR) of the $`n`$ initial state bits, so the symbolic ANFs of individual state bits stay at degree 1, with at most $`n`$ monomials each, and the internal ANFs do not grow. Composing a degree-$`d`$ AND output multiplies $`d`$ such linear forms. Each monomial of the expanded product is a product of $`d`$ variables, which idempotence ($`x_i^2 = x_i`$) reduces to a set of between 1 and $`d`$ variables, so the result has at most $`\sum_{k=1}^{d}\binom{n}{k}`$ monomials; lower degrees do occur, as in $`(x_0 \oplus x_1)\,x_0 = x_0 \oplus x_0x_1`$. The cube method maintains one register state per entry in `var_map`, which for this output has $`\sum_{k \leq d}\binom{n}{k}`$ entries (`get_var_map` sizes it from a monomial profile): the same monomials, plus the constant. As an instance of the formula, an MPR of $`n = 13`$ bits with a degree-10 AND output ($`d = 10`$) needs $`\sum_{k \leq 10} \binom{13}{k} = 2^{13} - \binom{13}{11} - \binom{13}{12} - \binom{13}{13} = 8192 - 78 - 13 - 1 = 8100`$ register states, each advanced at every equation, which is work the model does not count.

For the generator taxonomy and how `CubeEqGenerator` fits alongside `SymbolicEqGenerator` and `SubstitutionEqGenerator`, see [Components Architecture](../../architecture/cryptanalysis/Components_Architecture.md) section 4.

### Summary

The cube method computes exactly the coefficients that composition would, through the cube-sum identity, with a cost per equation that does not depend on the clock cycle: $`2^{\lfloor d/2 \rfloor} + 2^{\lceil d/2 \rceil} - 1`$ flips for each output monomial of degree $`d`$, plus advancing the `var_map` register states, which the model does not count. Composition's cost grows with the internal ANFs, and the model charges it by their profile bounds. The model therefore favors cube when the internal bounds are large compared with the output's monomial set, as chaining makes them in a CMPR; the comparison is against the idealized composition cost, exactly where the internal ANFs fill those bounds and from above where a bound is loose. Where the internal ANFs stay small, as in a filter generator, whose state bits stay linear, it gives cube no such advantage, and the output function decides which estimate is lower. For the first equations, before the internal ANFs have grown, the model's comparison does not apply.

## API

The two cost models are exposed in `FRLab.Tools.CostEstimation`. In the example, `C` is a feedback function and `output_fn` a Boolean function:

```python
from FRLab.Tools.CostEstimation import estimate_cost_comp, estimate_cost_cube

mps = C.monomial_profiles()
comp = estimate_cost_comp(C, output_fn, mps)
cube = estimate_cost_cube(C, output_fn, mps)
```

- `estimate_cost_comp(feedback_fn, output_fn, monomial_profiles)` — estimates composition cost in coefficient flips, walking the binarized function tree bottom-up.
- `estimate_cost_cube(feedback_fn, output_fn, monomial_profiles)` — estimates cube-based cost using the graded-split formula, iterating over all degree vectors via rollover logic.
- Both accept any `FeedbackFunction` (not just CMPR) and any `BooleanFunction` as output.
- `monomial_profiles` is the list returned by `C.monomial_profiles()` — one `MonomialProfile` per register bit.
