# The Recursion and Weight Vectors

This part uses the hypotheses (H) and (U) of [The Model Hypothesis](The%20Nested%20Power%20Model.md#the-model-hypothesis), and the block numbering, terms, weight vectors and dominance of [The Nested Power Model](The%20Nested%20Power%20Model.md).

## The Recursion

Assume (H) and (U). For a block $`i \ge 1`$ and a bit $`b`$ of it, write $`\mathcal{C}_{i,b}`$ for the chaining function of bit $`b`$: the function of block $`i-1`$'s bits that (H) adds to the bit's MPR update. Its **algebraic degree** is the largest number of variables in a monomial of its [ANF](../../../theory/boolean-functions/Algebraic%20Normal%20Form.md). The **chaining degree** $`d_i`$ is the largest of these degrees over the bits $`b`$ of block $`i`$. The code reads an exponent $`D_i \ge d_i`$ off a monomial profile instead; [Degree Extraction](The%20Iterator.md#degree-extraction) says how, and proves the inequality.

Suppose for now that $`d_i \ge 1`$ for every $`i \ge 1`$ and that no chaining function has a constant term; [Constants and Blocks Without Chaining Input](#constants-and-blocks-without-chaining-input) treats both exceptions. Then

```math
\text{RE}_0 = \langle s_0 \cdot 1 \rangle, \qquad \text{RE}_i = (\text{RE}_{i-1})^{d_i} + \langle s_i \cdot 1 \rangle \quad (1 \le i \le m),
```

where $`+`$ is the union of terms and the power is the product of $`d_i`$ copies. The power is expanded by distributing: a term of $`(\text{RE}_{i-1})^{d_i}`$ is the product of one term of $`\text{RE}_{i-1}`$ chosen for each of the $`d_i`$ factors, which is how `RootExpression.__mul__` forms a product (every pair of terms). The equation holds up to dominated terms: its two sides have the same maximal terms. The derivation has three steps.

1. **Each bit of block $`i`$ is bounded by its own roots and the roots of the block's whole chaining input.** [Root Expressions — Why the Resolvent Justifies Propagation](../../../theory/linear-complexity/root-expressions-and-lc-estimation/How%20Root%20Expressions%20Are%20Propagated.md#why-the-resolvent-justifies-propagation) shows that every entry of the block's output is a linear combination of the entries of its chaining input $`\mathcal{C}`$, filtered through rational functions whose denominator is the reciprocal polynomial $`\tilde{\chi}_U(D) = \det(I \oplus UD) = D^{s_i} \chi_U(D^{-1})`$ of the characteristic polynomial $`\chi_U`$ of the block's update matrix $`U`$. The zeros of $`\tilde{\chi}_U`$ are the inverses of the roots of $`\chi_U`$, so the only roots this filtering can add to a bit's sequence are roots of $`\chi_U`$. Under (U) of [The Model Hypothesis](The%20Nested%20Power%20Model.md#the-model-hypothesis), the block's update multiplies by a primitive element $`u_i`$ of $`\mathbb{F}_{2^{s_i}}`$, so these are $`u_i`$ and its conjugates, which form $`\langle s_i \cdot 1 \rangle`$ with weights in that field measured against $`u_i`$ ([Terms and Dominance](The%20Nested%20Power%20Model.md#terms-and-dominance) fixes this choice). So the root expression of every bit of block $`i`$ is bounded by $`\text{RE}(\mathcal{C}) + \langle s_i \cdot 1 \rangle`$. A linear combination of sequences has its roots among theirs (Proposition 4), so $`\text{RE}(\mathcal{C})`$ is the union of $`\text{RE}(\mathcal{C}_{i,b})`$ over the bits $`b`$ of the block, and the bound is the same for every bit.
2. **A monomial of degree $`a`$ contributes $`(\text{RE}_{i-1})^a`$.** Each $`\text{RE}(\mathcal{C}_{i,b})`$ is computed from the ANF ([Propagation Through Boolean Functions](../../../theory/linear-complexity/root-expressions-and-lc-estimation/How%20Root%20Expressions%20Are%20Propagated.md#propagation-through-boolean-functions)): AND multiplies root expressions and XOR takes their union. A monomial of degree $`a`$ is an AND of $`a`$ bits of block $`i-1`$, each with root expression $`\text{RE}_{i-1}`$. So $`\text{RE}(\mathcal{C})`$ is the union of $`(\text{RE}_{i-1})^a`$ over the monomials of all the block's chaining functions, and the largest exponent $`a`$ occurring is $`d_i`$.
3. **Lower powers are dominated.** Let $`E`$ be a root expression and $`1 \le a < d`$. A term of $`E^a`$ is a sum $`x_1 + \cdots + x_a`$ of term vectors of $`E`$. Adding $`d - a`$ further copies of $`x_1`$ gives a term of $`E^d`$ that uses the same blocks (those of $`x_1`$ are already among them) and whose saturated weights are at least as large. So every term of $`E^a`$ is dominated by a term of $`E^d`$, and the union in step 2 has the same maximal terms as $`(\text{RE}_{i-1})^{d_i}`$ alone.

For monomial profiles, the default path builds the same recursion directly: `_mp_default` evaluates block $`i`$'s chaining profile on the table of profiles already computed and adds the term with count 1 at block $`i`$ (`TermSet({block_id: size}, {block_id: 1})`), the profile counterpart of $`\langle s_i \cdot 1 \rangle`$.

When `locked_list` locks blocks, the recursion drops the own term $`\langle s_j \cdot 1 \rangle`$ of each locked block; [Locked Blocks](Locked%20Blocks%20and%20Tests.md#locked-blocks) states that recursion and proves what the mesh computes for it.

## Constants and Blocks Without Chaining Input

The constant sequence 1 has the single root $`1`$ ([Propagation Through Boolean Functions](../../../theory/linear-complexity/root-expressions-and-lc-estimation/How%20Root%20Expressions%20Are%20Propagated.md#propagation-through-boolean-functions)). In a root expression it is the **constant term**, the term with no fields (`RootExpression.logical_one()`), and its weight vector is $`0`$. The constant term is not the same as the root $`1`$: a full class $`\langle s \cdot s \rangle`$ also contains the root $`1`$, but it is a term over the field $`\mathbb{F}_{2^s}`$. The constant term enters $`\text{RE}_i`$ in two ways.

- **A constant term in block $`i`$'s chaining.** If some $`\mathcal{C}_{i,b}`$ has the constant 1 in its ANF, step 2 puts the constant term into $`\text{RE}(\mathcal{C})`$, so $`\text{RE}_i`$ contains it.
- **A constant term inherited from upstream.** Suppose $`\text{RE}_{i-1} = E + 1`$, where $`E`$ does not contain the constant term. Choosing $`1`$ for $`d_i - a`$ of the factors and a term of $`E`$ for the other $`a`$ shows that $`(E + 1)^{d_i}`$ is the union of $`E^a`$ for $`0 \le a \le d_i`$, where $`E^0 = 1`$. By step 3, the powers $`E^a`$ with $`1 \le a < d_i`$ are dominated by $`E^{d_i}`$. So the maximal terms of $`(\text{RE}_{i-1})^{d_i}`$ are those of $`E^{d_i}`$ together with the constant term.

In both cases the constant term stands by itself: no other term has empty support, so it neither dominates nor is dominated by any other. The remaining terms are those of the recursion without constants. The constant term can therefore be handled separately. The mesh computes the recursion without constants, and the driver adds the constant term to $`\text{RE}_i`$ when block $`i`$'s chaining has a constant term or $`\text{RE}_{i-1}`$ contains the constant term ([Output Construction](Output%20Construction%20and%20Eligibility.md#output-construction)).

**A block with no chaining input.** If no $`\mathcal{C}_{i,b}`$ reads a bit of block $`i-1`$, each of them is a constant, 0 or 1, and $`d_i = 0`$. The power $`(\text{RE}_{i-1})^0`$ is then the empty product, and it stands for that constant: it contributes nothing when every chaining function is 0, and the constant term when some chaining function is the constant 1. So $`\text{RE}_i = \langle s_i \cdot 1 \rangle`$, together with the constant term in the second case. The code does not run the mesh with $`d_i = 0`$. A register in which some block after the source takes no input from upstream is handled entirely by the default algorithm ([Degree Extraction](The%20Iterator.md#degree-extraction)).

## Weight Vectors and Their Value

In weight-vector form, $`\langle s_j \cdot 1 \rangle`$ is the unit vector $`e_j`$ (weight 1 at block $`j`$ and 0 elsewhere), and a product of terms is a sum of vectors. Let $`T_j`$ be the set of term vectors of $`\text{RE}_j`$ expanded without removing any term, constants excluded. The recursion says

```math
T_0 = \{ e_0 \}, \qquad T_j = \{ e_j \} \cup \{\, x_1 + \cdots + x_{d_j} : x_1, \ldots, x_{d_j} \in T_{j-1} \,\} \quad (1 \le j \le m).
```

By fact (b) of [Terms and Dominance](The%20Nested%20Power%20Model.md#terms-and-dominance), $`T_m`$ has the same maximal terms as $`\text{RE}_m`$ computed with pruning at every step.

Set $`P_0 = 1`$ and $`P_j = d_1 d_2 \cdots d_j`$, and define the **value** of a vector as

```math
V(k) = \sum_{j=0}^{m} k_j P_j .
```

$`P_j`$ is the worth of one unit of weight at block $`j`$, measured in units at block 0: one unit at block $`j`$ is worth $`d_j`$ units at block $`j - 1`$, and so $`d_j d_{j-1} \cdots d_1`$ units at block 0. A **trade** at block $`j`$, for $`1 \le j \le m`$, exchanges one unit at block $`j`$ for $`d_j`$ units at block $`j - 1`$:

```math
k \;\longmapsto\; k - e_j + d_j\, e_{j-1}, \qquad \text{allowed when } k_j \ge 1.
```

A trade preserves value, since $`-P_j + d_j P_{j-1} = 0`$. In terms of the recursion, a unit at block $`j`$ stands for choosing the summand $`\langle s_j \cdot 1 \rangle`$ of $`\text{RE}_j`$. Trading it chooses the other summand, $`(\text{RE}_{j-1})^{d_j}`$, and the $`d_j`$ units it produces at block $`j - 1`$ stand for that power's $`d_j`$ factors, each of which is in turn kept or traded.

**Lemma 1.** Let $`R_j`$ be the set of vectors reachable from $`e_j`$ by trades at blocks $`1, \ldots, j`$. Then:

- (a) $`R_j = T_j`$;
- (b) every vector of $`R_j`$ has value $`P_j`$;
- (c) $`e_j`$ is the only vector of $`R_j`$ with $`k_j \ne 0`$.

*Proof.* (b) $`V(e_j) = P_j`$, and trades preserve value.

(c) Entries above $`j`$ are 0 in every vector of $`R_j`$, since a trade at a block $`i \le j`$ changes only blocks $`i`$ and $`i - 1`$. So a vector $`k \in R_j`$ with $`k_j \ge 1`$ has $`P_j = V(k) = k_j P_j + \sum_{i < j} k_i P_i`$. Every $`P_i`$ is positive because every $`d_i \ge 1`$, so $`k_j = 1`$ and $`k_i = 0`$ for $`i < j`$.

(a) A trade acts on one unit and does not depend on the other units present, so a run of trades on a sum of vectors can be split into runs on the summands; the induction below makes this precise. By induction on $`j`$. For $`j = 0`$ no trade is available, since trades happen at blocks $`1`$ and above, so $`R_0 = \{ e_0 \} = T_0`$. Let $`j \ge 1`$. From $`e_j`$ the only allowed trade is at block $`j`$, and it gives $`d_j e_{j-1}`$. After it, block $`j`$ is empty, and no trade refills it, since every allowed trade adds weight at a block below $`j`$. So $`R_j = \{ e_j \} \cup Q`$, where $`Q`$ is the set reachable from $`d_j e_{j-1}`$ by trades at blocks $`1, \ldots, j - 1`$. It remains to show that $`Q`$ is the set of sums of $`d_j`$ vectors of $`R_{j-1}`$; the induction hypothesis $`R_{j-1} = T_{j-1}`$ then gives $`R_j = T_j`$.

- *Every such sum lies in $`Q`$.* Write $`d_j e_{j-1}`$ as the sum of $`d_j`$ copies of $`e_{j-1}`$, apply the trades that turn the first copy into the first summand, then those for the second, and so on. Each trade is allowed: the entry it draws from is at least the corresponding entry of the summand being built, because the other summands are nonnegative, and that entry is at least 1.
- *Every vector of $`Q`$ is such a sum.* By induction on the number of trades. The vector $`d_j e_{j-1}`$ is the sum of $`d_j`$ copies of $`e_{j-1} \in R_{j-1}`$. Suppose $`y = x_1 + \cdots + x_{d_j}`$ with every $`x_r \in R_{j-1}`$, and a trade at block $`i`$ is allowed on $`y`$. Then $`y_i \ge 1`$, so some $`x_r`$ has $`(x_r)_i \ge 1`$. The trade is allowed on that $`x_r`$ and keeps it in $`R_{j-1}`$, and the traded $`y`$ is the sum with $`x_r`$ replaced by its traded form. $`\square`$

Read in terms of the recursion, the inductive step says two things. The power multiplies the value by the new exchange rate: a sum of $`d_j`$ vectors of value $`P_{j-1}`$ has value $`d_j P_{j-1} = P_j`$. And the new summand $`\langle s_j \cdot 1 \rangle`$ is the single unit $`e_j`$, whose value is the whole budget $`P_j`$, so it never appears together with any other weight.

## Worked Example

Take a CMPR with blocks of sizes $`[7, 5, 3]`$ and chaining degrees $`d_1 = d_2 = 3`$. The code's degree list is $`[1, 3, 3]`$; its first entry is the degree extracted for the source block, which is never used as a rate ([Tree Traversal](The%20Iterator.md#tree-traversal)). The recursion gives

```math
\text{RE}_1 = \langle 7 \cdot 1 \rangle^3 + \langle 5 \cdot 1 \rangle = \langle 7 \cdot 3 \rangle + \langle 5 \cdot 1 \rangle, \qquad \text{RE}_2 = \bigl( \langle 7 \cdot 3 \rangle + \langle 5 \cdot 1 \rangle \bigr)^3 + \langle 3 \cdot 1 \rangle .
```

Choosing $`\langle 7 \cdot 3 \rangle`$ for $`a`$ of the three factors and $`\langle 5 \cdot 1 \rangle`$ for the other $`3 - a`$ gives the term with vector $`(3a,\ 3 - a,\ 0)`$. This is the binomial expansion of the cube with its coefficients dropped: a root expression records which products can occur, not how many times. The mesh for block 2 enumerates:

| Weight vector | Root expression term |
|---|---|
| $`[0,\; 0,\; 1]`$ | $`\langle 3 \cdot 1 \rangle`$ |
| $`[0,\; 3,\; 0]`$ | $`\langle 5 \cdot 3 \rangle`$ |
| $`[3,\; 2,\; 0]`$ | $`\langle 7 \cdot 3 \rangle \times \langle 5 \cdot 2 \rangle`$ |
| $`[6,\; 1,\; 0]`$ | $`\langle 7 \cdot 6 \rangle \times \langle 5 \cdot 1 \rangle`$ |
| $`[9,\; 0,\; 0]`$ | $`\langle 7 \cdot 7 \rangle`$ |

The values are $`P = (1, 3, 9)`$, and every row satisfies $`k_0 + 3k_1 + 9k_2 = 9`$. The first row is $`e_2`$, the driven block's own $`\langle 3 \cdot 1 \rangle`$. The second is the trade at block 2, the case $`a = 0`$. The remaining rows trade one, two, and three of the units at block 1 to block 0, each for three units there: the cases $`a = 1, 2, 3`$. Weight in $`\mathbb{F}_{2^7}`$ saturates at 7, so $`[9, 0, 0]`$ maps to $`\langle 7 \cdot 7 \rangle`$, not $`\langle 7 \cdot 9 \rangle`$. The only two rows over the same fields, $`[3, 2, 0]`$ and $`[6, 1, 0]`$, have saturated weights $`(3, 2)`$ and $`(6, 1)`$, and neither dominates the other, so all five terms are maximal.

The weights in a row do not sum to at most $`d_2 = 3`$: the row $`[9, 0, 0]`$ has total weight 9. What every row has in common is its value.

## Why Root Expressions Need Pairwise Coprime Sizes

When two blocks' sizes share a factor, their fields share more than $`\mathbb{F}_2`$. In this case:

- **Cross-field independence breaks down.** Proposition 3 requires pairwise coprime field degrees, and sizes that merely differ but share a factor (such as 2 and 4) already break it, because the two fields share a subfield. Two blocks of the same size have their roots in one field, so the mesh's model, one coordinate per field with counts multiplying across coordinates (independent axes of the [coset region grid](../../../theory/conventions/Coset%20Regions.md)), does not describe their products. Those products add coset weights as in Proposition 2 only when both blocks are measured against the same primitive element, for example when they use the same polynomial with the default update. Otherwise their own roots are conjugates of different primitive elements. In $`\mathbb{F}_8`$, with $`\alpha`$ a root of $`x^3 + x + 1`$, a block on $`x^3 + x^2 + 1`$ has the root $`\alpha^3`$, with exponents $`\{3, 6, 5\}`$; adding these to the exponents $`\{1, 2, 4\}`$ of the first block's roots gives every residue modulo 7, so the products of the two blocks' own roots are all of $`\mathbb{F}_8^*`$, not $`\langle 3 \cdot 2 \rangle`$. Such registers take the default path. `test_upper_bound_holds_when_two_blocks_share_a_size_but_not_a_multiplier` checks, for sizes $`(3, 3, 5)`$ and $`(5, 3, 5)`$ with different polynomials for the repeated size, that on each bit of the last block the default path's upper value is at least the linear complexity Berlekamp–Massey measures.
- **The weight vector no longer has one coordinate per field.** The mesh gives each block its own coordinate and treats different coordinates as different fields, whose counts multiply. With shared sizes, two coordinates denote the same field, and the correct result requires tracking how same-field products interact through Jordan partitions (see [Root Multiplicities — Jordan Decomposition and Products](../../../theory/linear-complexity/Root%20Multiplicities%20and%20Jordan%20Decomposition.md#jordan-decomposition-and-products)).

Monomial profiles need no condition on sizes. Their coordinates are registers rather than fields, and Proposition 3 of [Monomial Profile Theory](../../../theory/linear-complexity/Monomial%20Profile%20Theory.md) multiplies counts across different registers whatever their sizes.

T-functions are excluded from the root-expression mesh by a different condition. Every block of a T-function uses the same polynomial $`(1 + x)`$ and has size 1, and repeated blocks of size 1 do not violate coprimality, since $`\gcd(1, 1) = 1`$; it is the one-bit condition of [Eligibility Conditions](Output%20Construction%20and%20Eligibility.md#eligibility-conditions) that excludes them. `TFunction` overrides both `root_expressions` and `monomial_profiles` in any case ([T-Functions](../../registers/TFunctions.md)).
