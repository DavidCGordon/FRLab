# Locked Blocks and Tests

The lemmas cited by number are Lemma 1, in [Weight Vectors and Their Value](The%20Recursion%20and%20Weight%20Vectors.md#weight-vectors-and-their-value), and Lemmas 2 to 5 and Theorem 1, with overfull blocks and the set $`W`$, in [Correctness of the Iterator](Correctness%20of%20the%20Iterator.md).

## Locked Blocks

`root_expressions(locked_list)` lets a falsy flag **lock** a block: the block's own roots are not added ([Root Expressions — Locked Blocks](../../../theory/linear-complexity/root-expressions-and-lc-estimation/Estimating%20Linear%20Complexity.md#locked-blocks)). Let $`L \subseteq \{0, \ldots, m\}`$ be the set of locked blocks and $`\mathcal{A}`$ the rest, the **active** blocks. Monomial profiles take no lock flags, so this section concerns root expressions only.

**The locked recursion.** The default path skips `extend` for a locked block, so it does not add the block's own $`\langle s_j \cdot 1 \rangle`$, and it still composes the block's chaining (`_re_default`). A locked source therefore gets the empty expression $`\emptyset`$, and $`\emptyset \cdot X = \emptyset`$ because `RootExpression.__mul__` forms products of pairs of terms and there are none. The recursion becomes

```math
\text{RE}^L_0 = \begin{cases} \langle s_0 \cdot 1 \rangle & 0 \in \mathcal{A} \\ \emptyset & 0 \in L \end{cases}, \qquad \text{RE}^L_j = (\text{RE}^L_{j-1})^{d_j} + \begin{cases} \langle s_j \cdot 1 \rangle & j \in \mathcal{A} \\ \text{nothing} & j \in L \end{cases},
```

with constants handled as in [Constants and Blocks Without Chaining Input](The%20Recursion%20and%20Weight%20Vectors.md#constants-and-blocks-without-chaining-input). Its unpruned term set $`T^L_j`$ satisfies $`T^L_0 = \{ e_0 \}`$ or $`\emptyset`$, and $`T^L_j`$ is the set of sums of $`d_j`$ vectors of $`T^L_{j-1}`$, together with $`e_j`$ when $`j \in \mathcal{A}`$. This is the inductive step of Lemma 1 with the own term left out at a locked block.

In the trade picture of [Weight Vectors and Their Value](The%20Recursion%20and%20Weight%20Vectors.md#weight-vectors-and-their-value), a unit left at block $`j`$ stands for choosing block $`j`$'s own term. Locking removes that choice. Lemma 6 shows that what remains is exactly the set of trade outcomes in which no unit is left in a locked block.

**Lemma 6** (locked terms). $`T^L_m = \{\, k \in R_m : k_j = 0 \text{ for every } j \in L \,\}`$.

*Proof.* By induction on $`j`$, the same statement holds for $`T^L_j`$, $`R_j`$ and the locked blocks up to $`j`$. For $`j = 0`$, $`R_0 = \{ e_0 \}`$, and $`e_0`$ vanishes on $`L`$ exactly when $`0 \in \mathcal{A}`$, which is when $`T^L_0 = \{ e_0 \}`$. For $`j \ge 1`$, the proof of Lemma 1(a) splits $`R_j`$ into $`e_j`$ and the sums of $`d_j`$ vectors of $`R_{j-1}`$, and $`e_j`$ is the only one of these with weight at block $`j`$ (Lemma 1(c)). So the vectors of $`R_j`$ that vanish on the locked blocks up to $`j`$ are $`e_j`$, when $`j \in \mathcal{A}`$, and the sums that vanish on the locked blocks below $`j`$. A sum of nonnegative vectors vanishes on a set of blocks exactly when every summand does, so by the induction hypothesis these sums are the sums of $`d_j`$ vectors of $`T^L_{j-1}`$. These are the two parts of $`T^L_j`$. $`\square`$

**What the mesh computes instead.** The mesh does not enumerate $`T^L_m`$; it runs on all of $`R_m`$. It receives the sizes $`s'_j = 0`$ for $`j \in L`$ and $`s'_j = s_j`$ for $`j \in \mathcal{A}`$ (`sizes *= locked_list`), so all of a locked block's weight counts as weight above its size. On output, `re_compute_single_mesh` drops every field of size 0 and skips a vector that is left with no field (`if not field: continue`), and the driver writes the empty expression for a locked source. So the output for a yielded vector $`y`$ is the term of its **restriction** $`\rho(y)`$, the vector of its entries at the blocks of $`\mathcal{A}`$, and nothing when $`\rho(y) = 0`$. Comparisons between restrictions use dominance on the blocks of $`\mathcal{A}`$ with their true sizes $`s_j`$; call it **$`\mathcal{A}`$-dominance**. A vector of $`T^L_m`$ is zero on $`L`$, so its restriction carries all its weight, and on $`T^L_m`$ $`\mathcal{A}`$-dominance is ordinary dominance.

Two things remain to be shown: the vectors of $`R_m`$ outside $`T^L_m`$, those with weight left in a locked block, add no term beyond those of $`T^L_m`$ (Lemma 7); and the pruning rules, run with the sizes $`s'`$, still yield every maximal term (Lemmas 8 and 9).

**Lemma 7** (weight left in a locked block is dominated). Every $`k \in R_m`$ with $`\rho(k) \ne 0`$ is $`\mathcal{A}`$-dominated by a vector of $`T^L_m`$. Consequently, the maximal terms of $`T^L_m`$ are exactly the maximal $`\mathcal{A}`$-terms among the vectors $`k \in R_m`$ with $`\rho(k) \ne 0`$.

The idea is the one behind step 3 of [The Recursion](The%20Recursion%20and%20Weight%20Vectors.md#the-recursion): in a sum of $`d_j`$ factors, replacing one factor by a copy of another adds no block and lowers no weight. A factor whose weight lies only in locked blocks contributes nothing to the restriction, so it can be replaced by a copy of a factor that does contribute.

*Proof.* By induction on $`j`$, the statement holds for $`R_j`$ and $`T^L_j`$, with $`\rho`$ restricted to the blocks of $`\mathcal{A}`$ up to $`j`$. For $`j = 0`$, $`\rho(e_0) \ne 0`$ means $`0 \in \mathcal{A}`$, so $`e_0 \in T^L_0`$. Let $`j \ge 1`$ and $`k \in R_j`$ with $`\rho(k) \ne 0`$. If $`k = e_j`$, then $`j \in \mathcal{A}`$ and $`e_j \in T^L_j`$. Otherwise $`k = x_1 + \cdots + x_{d_j}`$ with every $`x_r \in R_{j-1}`$ (proof of Lemma 1(a)). Let $`N`$ be the set of $`r`$ with $`\rho(x_r) \ne 0`$; it is nonempty, because $`\rho(k) = \sum_r \rho(x_r)`$. For $`r \in N`$, the induction hypothesis gives $`x_r^* \in T^L_{j-1}`$ that $`\mathcal{A}`$-dominates $`x_r`$. Fix $`r_0 \in N`$, and let $`k^*`$ be the sum of the $`x_r^*`$ for $`r \in N`$ and of a copy of $`x_{r_0}^*`$ for each $`r \notin N`$. It lies in $`T^L_j`$. Its blocks are the union of the supports of $`\rho(x_r)`$ for $`r \in N`$, which is the support of $`\rho(k)`$. At each block of $`\mathcal{A}`$, every summand of $`k^*`$ has saturated weight at least that of the summand of $`k`$ it replaced: for $`r \in N`$ by the induction hypothesis, and for $`r \notin N`$ because $`x_r`$ is 0 there. By the identity of [Terms and Dominance](The%20Nested%20Power%20Model.md#terms-and-dominance), the saturated weight of a sum at block $`i`$ is $`\min(s_i, \cdot)`$ applied to the sum of its summands' saturated weights there, so it does not decrease when none of theirs does. So $`k^*`$ $`\mathcal{A}`$-dominates $`k`$.

For the consequence: $`T^L_m \subseteq R_m`$, and its vectors have nonzero restriction. If a maximal term of $`T^L_m`$ were strictly $`\mathcal{A}`$-dominated by some $`x \in R_m`$, the vector of $`T^L_m`$ that $`\mathcal{A}`$-dominates $`x`$ would strictly dominate it. Conversely, a $`\mathcal{A}`$-maximal $`x \in R_m`$ with $`\rho(x) \ne 0`$ is $`\mathcal{A}`$-dominated by a vector of $`T^L_m`$, which by maximality describes the same term, and which is maximal in $`T^L_m`$ because $`T^L_m \subseteq R_m`$. $`\square`$

**The traversal with sizes $`s'`$.** With the sizes $`s'`$, call a block $`j \ge 1`$ overfull when $`t_j \ge 1`$ and $`k_j > s'_j`$, and let $`W'`$ be the vectors of $`R_m`$ with no overfull block. A locked block $`j \ge 1`$ is overfull exactly when it has traded and still holds weight. The jump rule's first trade out of a locked block passes its whole holding on, so the traversal gives a locked block either $`t_j = 0`$ or $`t_j = I`$, everything it received: it keeps all of it or none of it.

**Lemma 8** (Lemmas 3(a), 4 and 5 with the sizes $`s'`$).

- (a) The traversal visits each vector of $`W'`$ exactly once and no other vector.
- (b) Every vector of $`R_m`$ is $`\mathcal{A}`$-dominated by a vector of $`W'`$.
- (c) Let $`k \in W'`$ with leftmost nonzero block $`\ell`$. The fillable space rule rejects $`k`$ exactly when some block $`p`$ with $`0 < k_p < s'_p`$ satisfies $`(k_\ell - s'_\ell) P_\ell \ge P_p`$, and in that case $`k' = k - (P_p / P_\ell)\, e_\ell + e_p`$ lies in $`R_m`$ and strictly $`\mathcal{A}`$-dominates $`k`$.

The constructions are those of Lemmas 4 and 5, unchanged. What changes is how their results are compared with $`k`$: through $`\mathcal{A}`$-terms, in which the weight of a locked block does not show, just as weight above a block's size does not.

*Proof.* (a) The proof of Lemma 3(a) does not use $`s_j \ge 1`$.

(b) Run the construction of Lemma 4 with $`s'`$; the trades and the count of overfull blocks behave as before. At the overfull block $`j`$: if $`j \in \mathcal{A}`$, it ends with $`s_j \ge 1`$ units and the same saturated weight; if $`j \in L`$, it ends empty and does not appear in the $`\mathcal{A}`$-term. At $`\ell`$ the weight grows; if $`\ell \in L`$ it does not appear in the $`\mathcal{A}`$-term. Every other block keeps its weight.

(c) The proof of Lemma 5 goes through with $`s'`$: its bounds on the trade counts and $`k'_\ell \ge s'_\ell`$ do not use $`s'_\ell \ge 1`$. A block with $`s'_p = 0`$ is never partially filled, so $`p \in \mathcal{A}`$, and the gain $`k'_p = k_p + 1 \le s_p`$ shows in the $`\mathcal{A}`$-term. At $`\ell`$: if $`\ell \in \mathcal{A}`$, then $`k'_\ell \ge s_\ell \ge 1`$ and its saturated weight stays $`s_\ell`$; if $`\ell \in L`$, it does not appear in the $`\mathcal{A}`$-term. $`\square`$

Without locking, the leftmost saturation rule rejects nothing the traversal visits (Lemma 3(b)). With locking it can, because an empty locked block counts as saturated: its weight 0 is at least its size $`s' = 0`$.

**Lemma 9** (the leftmost saturation rule under locking). Let $`k \in W'`$ with $`k \ne e_m`$, and let $`\ell`$ be its leftmost nonzero block. The rule rejects $`k`$ exactly when $`k_\ell > s'_\ell`$ and some locked block lies to the left of $`\ell`$. In that case, let $`i^*`$ be the leftmost locked block, and trade the $`\Delta = k_\ell - s'_\ell`$ units above size at $`\ell`$ on down to block $`i^*`$. The result $`k''`$ lies in $`W'`$, describes the same $`\mathcal{A}`$-term as $`k`$, and is not rejected by the rule.

The rule keeps only placements in which weight above size sits at the leftmost saturated block. When locked blocks lie left of $`\ell`$, that block is the leftmost locked one, $`i^*`$, and weight placed there does not show in the $`\mathcal{A}`$-term.

*Proof.* Since $`k \ne e_m`$, Lemma 1(c) gives $`k_m = 0`$, so $`\ell < m`$. In $`W'`$, a block holding more than its size is the leftmost nonzero block (by Lemma 2(c), as for $`W`$), so the rule can reject $`k`$ only because $`k_\ell > s'_\ell`$ and some saturated block lies to the left of $`\ell`$. Those blocks are empty, and an empty block is saturated exactly when its size is 0, that is, when it is locked. Conversely, suppose $`k_\ell > s'_\ell`$ and a locked block lies to the left of $`\ell`$. That block is empty and saturated ($`0 \ge 0`$), so the leftmost saturated block lies to the left of $`\ell`$; and $`\ell`$ is saturated and holds more than its size, so the rule rejects $`k`$. This proves the first statement.

For the second, the trades at blocks $`\ell, \ell - 1, \ldots, i^* + 1`$ are allowed as in Lemma 4, so $`k'' \in R_m`$. It has $`k''_\ell = s'_\ell`$, the blocks strictly between $`i^*`$ and $`\ell`$ still empty, $`k''_{i^*} = \Delta P_\ell / P_{i^*}`$, and every other entry unchanged. The $`\mathcal{A}`$-term is unchanged: if $`\ell \in \mathcal{A}`$, its saturated weight was $`s_\ell`$, since $`k_\ell > s_\ell`$, and it still is; if $`\ell \in L`$, it does not appear; and $`i^*`$ is locked. No block of $`k''`$ is overfull: $`i^*`$ is now its leftmost nonzero block, which by Lemma 2(c) has not traded, the blocks from $`i^* + 1`$ to $`\ell`$ hold at most their sizes, and the blocks to the right of $`\ell`$ keep their weights. So $`k'' \in W'`$. Finally, the only block of $`k''`$ above its size is $`i^*`$, and every block to its left is empty and unlocked, hence of size at least 1 and not saturated. So $`i^*`$ is the leftmost saturated block, and the rule does not reject $`k''`$. $`\square`$

**Theorem 2.** For any set $`L`$ of locked blocks:

- (i) every output of `re_compute_single_mesh` (the term of $`\rho(y)`$ for a yielded $`y`$ with $`\rho(y) \ne 0`$) is dominated by a term of $`T^L_m`$;
- (ii) every maximal term of $`T^L_m`$ is an output.

Consequently the union of the outputs' root sets equals the union of the root sets of the terms of $`T^L_m`$.

*Proof.* (i) is Lemma 7, since every yielded vector lies in $`R_m`$.

(ii) Let $`x \in T^L_m`$ describe a maximal term. By Lemma 7, it is a maximal $`\mathcal{A}`$-term among the vectors of $`R_m`$ with nonzero restriction. Lemma 8(b) gives $`w \in W'`$ that $`\mathcal{A}`$-dominates $`x`$, and by maximality $`w`$ describes the same $`\mathcal{A}`$-term. If $`w = e_m`$, then $`\rho(e_m) \ne 0`$, so $`m \in \mathcal{A}`$, and $`e_m`$ is yielded at initialization. Otherwise, if the leftmost saturation rule rejects $`w`$, replace $`w`$ by the vector $`k''`$ of Lemma 9, which lies in $`W'`$, describes the same $`\mathcal{A}`$-term, and is not rejected by that rule. The traversal visits it (Lemma 8(a)). If the fillable space rule rejected it, Lemma 8(c) would give a vector of $`R_m`$ strictly $`\mathcal{A}`$-dominating it, contradicting maximality. So it is yielded, its restriction is nonzero, and its output is the term of $`x`$.

For the consequence: a dominated term's roots are among the dominating term's, so by (i) every output's roots lie in the union for $`T^L_m`$; and every term of $`T^L_m`$ is dominated by a maximal one, which by (ii) is an output. $`\square`$

Theorem 2 does not show that every output is maximal, or that no term is output twice, when blocks are locked. Neither affects the union of root sets, which is what `upper()` measures when field degrees are pairwise coprime (see the note after [Proposition 5](../../../theory/linear-complexity/root-expressions-and-lc-estimation/The%20Five%20Root-Expression%20Propositions.md)). Nor does either affect `lower()` (`RootExpression.lower`). It files each term under its tuple of fields, without splitting full classes, and measures, for each tuple, the union of origin-anchored boxes whose sides are the term's largest Jordan length and, for each field $`b`$ with weight $`c`$, the value `pessimistic_expected_value(b, c)`. For $`1 \le c \le b`$ that value is

```math
\frac{(2^b - 1)^2}{2^{2b}} \sum_{i=1}^{\min(c,\ b-1)} \binom{b}{i}
```

(`EvaluationFunctions.py` and `binsum` in `Combinatorics.py`), which does not decrease as $`c`$ grows. A dominated term has the same tuple of fields as the term dominating it, the same Jordan length 1 on both paths ([Output Construction](Output%20Construction%20and%20Eligibility.md#output-construction)), and weights no larger, so its box lies inside the other's. By Theorem 2, each tuple's union of boxes is then the same on both paths, and so is `lower()`, up to the order in which floating-point volumes are summed; that is the difference the 576-case probe below observed. Theorem 1 gives the same conclusion without locking.

**Example.** Take the [Pruning Example](The%20Iterator.md#pruning-example) with the source locked, so the iterator receives sizes $`s' = [0, 3, 2, 7]`$ (the values are still $`1, 2, 6, 12`$). By Lemma 6, $`T^L_3 = \{ (0,0,0,1), (0,0,2,0), (0,3,1,0), (0,6,0,0) \}`$, the vectors of the earlier table with $`k_0 = 0`$. Their terms $`\langle 7 \cdot 1 \rangle`$, $`\langle 2 \cdot 2 \rangle`$, $`\langle 3 \cdot 3 \rangle \times \langle 2 \cdot 1 \rangle`$ and $`\langle 3 \cdot 3 \rangle`$ use four different sets of fields, so all four are maximal. With $`s'_0 = 0`$, all of block 0's weight is above its size, and the run goes as follows.

- The iterator yields, in order, $`(0,0,0,1)`$, $`(0,0,2,0)`$, $`(0,3,1,0)`$, $`(6,3,0,0)`$ and $`(12,0,0,0)`$.
- The fillable space rule rejects $`(2,2,1,0)`$, whose 2 units at block 0 are worth $`2/P_1 = 1`$ unit at the partially filled block 1, and $`(4,1,1,0)`$, worth $`4/2 = 2`$ units there. It also rejects $`(6,0,1,0)`$: its 6 units are worth exactly $`6/6 = 1`$ unit at the partially filled block 2, and the code compares with $`\ge 1`$. Without locking this vector was kept, because only $`6 - 5 = 1`$ unit was above size, worth $`1/6`$. It rejects $`(8,2,0,0)`$ and $`(10,1,0,0)`$ as before.
- The leftmost saturation rule rejects $`(0,6,0,0)`$: block 0 is saturated ($`0 \ge 0`$) and block 1 holds $`6 > 3`$. Lemma 9's replacement, with $`i^* = 0`$ and $`\Delta = 3`$, trades the 3 units above size at block 1 down to block 0, giving $`(6,3,0,0)`$, which is yielded and has the same restriction term $`\langle 3 \cdot 3 \rangle`$.
- $`(12,0,0,0)`$ is yielded but produces no output: its only weight is in the locked block 0, so `re_compute_single_mesh` skips it (`if not field: continue`).

The five yields give four outputs, $`\langle 7 \cdot 1 \rangle`$, $`\langle 2 \cdot 2 \rangle`$, $`\langle 3 \cdot 3 \rangle \times \langle 2 \cdot 1 \rangle`$ and $`\langle 3 \cdot 3 \rangle`$, exactly the maximal terms of $`T^L_3`$. In this instance the outputs equal the maximal terms exactly; Theorem 2 claims less in general. This run was confirmed by executing `_re_mesh_iterator` during review.

## What the Tests Check

The theorems concern terms. The tests in `test/spec_tests/Tools/linear_complexity_test.py` compare counts.

- `test_mesh_path_agrees_with_the_default_path` checks that the mesh and default paths give the same `upper()` and `lower()` on every bit for registers of sizes $`(5, 3)`$, $`(7, 4, 3)`$, and $`(7, 5, 3, 2)`$.
- `test_mesh_path_agrees_with_the_default_path_under_locking` does the same for every pattern of locked blocks on sizes $`(7, 4, 3)`$, with chaining from `arman_template`. That template gives each bit's function a `CONST(1)` with probability 1/2 (`arman_function` in `arman_template.py`), which would hide a wrongly added constant term.
- `test_mesh_path_locking_without_chaining_constants` therefore repeats the comparison for all 8 lock patterns on sizes $`(7, 4, 3)`$ with hand-written chaining that has no constant.
- `test_mesh_path_requires_pairwise_coprime_sizes` checks that sizes $`(6, 4)`$ take the default path and sizes $`(5, 4)`$ the mesh.
- `test_mesh_path_on_a_block_without_chaining_input` checks that a register with no chaining gives the first bit of each block an upper value equal to the block's size on both `root_expressions()` and `monomial_profiles()`, the case in which the drivers fall back to the default path.
- `test_chaining_nonlinear_in_own_bits_is_rejected` checks that `root_expressions()`, `monomial_profiles()`, and `estimate_LC` raise `ValueError` on a $`(7, 4, 3)`$ register whose middle block's chaining multiplies an own bit by a source bit.
- `test_chaining_into_an_earlier_block_is_rejected` checks that the same three raise `ValueError` on a register whose first block reads a later block, and that the same register chained forward is accepted.
- `test_monomial_profile_mesh_path_agrees_with_the_default_path` and `test_monomial_profile_mesh_path_with_repeated_and_one_bit_blocks` check equal monomial-profile `upper()` values, the second with repeated sizes and a one-bit block.

A larger probe, run during review and not recorded as a test, compared the two paths over 576 combinations: registers of sizes $`(7, 5, 3, 2)`$, $`(9, 7, 5, 4)`$, $`(11, 9, 7, 5, 4)`$ and $`(7, 5, 4, 3, 2)`$, chaining from `arman_template` with `max_and` 2, 3, and 4, two seeds, and every lock pattern. The upper bounds agreed in all 576. The lower values agreed up to floating-point rounding: in 18 cases, with values of order $`10^6`$ to $`10^9`$, they differed only beyond the displayed digits, consistent with the rectangle volumes being summed in a different order.
