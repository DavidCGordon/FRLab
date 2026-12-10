# Estimating Linear Complexity

In what follows `C` is a CMPR, whose root expressions are built as in [How Root Expressions Are Propagated](How%20Root%20Expressions%20Are%20Propagated.md); Propositions 1 and 5 are in [The Five Root-Expression Propositions](The%20Five%20Root-Expression%20Propositions.md). The algorithm and its pessimistic estimate are those of [Gordon et al. 2025](../../Bibliography.md#gordonetal2025), Sections 5.3 and 5.4.

## The estimate_LC Algorithm

`C.estimate_LC(output_bit)` works as follows:

1. Call `C.root_expressions()` to get a root expression for every bit of the register, and take the root expression `re` of `output_bit`. A root expression for a function of several bits is obtained separately, by evaluating the function on these root expressions with `eval_ANF` (see the [API](#api) below).
2. Compute `upper = re.upper()` — the maximum number of roots the expression could represent.
3. Compute `lower = max(block_len, re.lower())` — a statistical lower estimate, floored at the size of the block the output bit lives in (since the block's own roots contribute). When that block is locked (see [Locked Blocks](#locked-blocks)) its own roots are not added and there is no floor.

The upper value is an integer. The lower value is in general not an integer, because of how `re.lower()` weights each class. For a class $`\langle b \cdot c \rangle`$, `lower()` uses `pessimistic_expected_value(b, c)` from `src/FRLab/Tools/RootCounting/EvaluationFunctions.py` in place of the count of Proposition 1:

```math
\left(\sum_{i=1}^{c'} \binom{b}{i}\right) \cdot \left(\frac{2^b - 1}{2^b}\right)^{2}, \qquad c' = \begin{cases} c - 1 & \text{if } c = b, \\ c & \text{otherwise.} \end{cases}
```

The squared factor and the cap $`c'`$ account for two kinds of cancellation, which the paper treats separately.

**Whole cosets cancel by chance.** The roots of one Frobenius orbit are present or absent together: the coefficients satisfy $`A_{\alpha^2} = A_\alpha^2`$ ([Root Expressions and Coset Classes](Root%20Expressions%20and%20Coset%20Classes.md)), so if one of them is zero all are. For an orbit of size $`d`$ the coefficient $`A_\alpha`$ lies in $`\mathbb{F}_{2^d}`$. Rueppel models the degeneracy of a filter generator by letting each irreducible factor of degree $`d`$, the minimal polynomial of an orbit of size $`d`$, vanish independently with probability $`1/2^d`$ ([Rueppel 1986](../../Bibliography.md#rueppel1986), as summarized in the paper's Section 5.4). That is the probability that a uniformly random element of $`\mathbb{F}_{2^d}`$ is zero. The paper applies the model twice: an orbit can vanish in the output of the chaining function, and, if it survives that, again while propagating through the next MPR. It therefore survives with probability $`\left((2^d - 1)/2^d\right)^2`$. The formula counts weights 1 to $`c' \leq b - 1`$, and when $`b`$ is prime, as every MPR size in the paper is, each coset of such a weight has exactly $`b`$ elements: a coset is an orbit under cyclic rotation of $`b`$-bit strings, its size divides $`b`$, and size 1 would need a string fixed by rotation, which is all zeros (not an exponent) or all ones (weight $`b`$). So the expected number of surviving roots in the class is its count times $`\left((2^b - 1)/2^b\right)^2`$, which is the formula above. The code applies the same factor for every $`b`$, prime or not.

**The identity cancels whole sequences.** The weight-$`b`$ coset of $`\mathbb{F}_{2^b}`$ is the single root $`1`$ (exponent $`2^b - 1`$, and $`\binom{b}{b} = 1`$). So the classes of weight up to $`b - 1`$ hold every nonzero element of $`\mathbb{F}_{2^b}`$ except $`1`$, and the full class $`\langle b \cdot b \rangle`$, whose weight equals its degree, is $`\langle b \cdot (b-1) \rangle`$ with the root $`1`$ added. The root $`1`$ lies in every field. For a product $`P`$ of classes over other fields, the roots of $`\langle b \cdot b \rangle P`$ whose $`\mathbb{F}_{2^b}`$ factor is $`1`$ are exactly the roots of $`P`$, so two terms of a root expression can contribute to the same roots, and their contributions can cancel there; Proposition 5 states exactly when two terms share roots. The paper notes that multiplication by the identity can cancel whole sequences, a far larger loss than the chance vanishing of one coset, and its pessimistic estimate "disregards any coset classes that have weight equal to their exponent, or any term containing such a coset class" (the paper's exponent of a class is its degree here). `lower()` implements the two clauses separately. The first is the cap $`c' = b - 1`$ in the formula above: weight $`b`$ adds only the root $`1`$, so the cap removes the root $`1`$ from the class and nothing else. The second concerns the roots of a term at which a full class contributes $`1`$: `upper()` counts them, filing them under the smaller set of fields where the factors differ from $`1`$, and `lower()`, which files each term once under all of its fields with every full class capped, does not ([Counting a Root Expression](#counting-a-root-expression)). Such a root is still counted by `lower()` when another term over the smaller set of fields contains it. In $`\langle 5 \cdot 5 \rangle\langle 7 \cdot 2 \rangle + \langle 7 \cdot 2 \rangle`$, the roots of the first term whose $`\mathbb{F}_{2^5}`$ factor is $`1`$ are the roots of $`\langle 7 \cdot 2 \rangle`$, and `lower()` counts them through the second term.

**Products of classes.** For a term with classes over several fields, `lower()` multiplies the per-class values, so the term's count is scaled by the product of the per-class factors. This is the model above applied to a product of sequences. Let $`s[t] = \sum_\alpha a_\alpha \alpha^t`$ have its roots in one field and $`u[t] = \sum_\beta b_\beta \beta^t`$ in another, of coprime degree. Their termwise product is

```math
s[t]\,u[t] = \sum_{\alpha, \beta} a_\alpha b_\beta\, (\alpha\beta)^t .
```

The products $`\alpha\beta`$ are pairwise distinct, by the injectivity shown in the proof of Proposition 3, so no two terms of the double sum fall on the same root: the coefficient of $`\alpha\beta`$ is exactly $`a_\alpha b_\beta`$, which is nonzero exactly when $`a_\alpha`$ and $`b_\beta`$ both are. The model lets the two coefficients, which belong to orbits in different fields, vanish independently, so $`\alpha\beta`$ survives with the product of their survival probabilities. Summing over the pairs $`(\alpha, \beta)`$, the expected count of the product is the product of the two classes' expected counts. The argument concerns one product $`s \cdot u`$. It does not cover a root whose coefficient is a sum of several such products, and that happens in two ways. A single term can collect several products: in the [worked example](#when-the-upper-bound-is-not-tight) below, the output block's chaining multiplies two bits of the 5-bit block, $`s_7 + s_5`$ and $`u_7 + u_5`$, where $`s_7, u_7`$ have their roots in $`\langle 7 \cdot 2 \rangle`$ and $`s_5, u_5`$ in $`\langle 5 \cdot 1 \rangle`$. The term $`\langle 7 \cdot 2 \rangle\langle 5 \cdot 1 \rangle`$ holds both cross products $`s_7 u_5`$ and $`s_5 u_7`$, whose coefficients add on the roots they share. And several terms over the same fields can overlap, so that their coefficients add on the shared roots. In both cases `lower()` applies the factors as if each root came from one product, and for overlapping terms it measures the union of the scaled boxes with `rectangle_solve`.

## Counting a Root Expression

A root expression is a sum of terms. Each term is a product of coset classes, one for each field in its set of fields, together with a set of Jordan lengths. A root of Jordan length $`m`$ adds $`m`$ to the linear complexity ([Root Multiplicities and Jordan Decomposition](../Root%20Multiplicities%20and%20Jordan%20Decomposition.md)). Both `RootExpression.upper()` and `RootExpression.lower()` file pieces of the terms by a set of fields, measure the pieces under each set together, and add the results over the sets.

**`upper()`.** A full class $`\langle e \cdot e \rangle`$ is the union of its elements other than $`1`$, which form $`\langle e \cdot (e-1) \rangle`$, and the root $`1`$. For every subset $`S`$ of a term's full fields, `upper()` forms the piece of the term in which the full classes of $`S`$ contribute their elements other than $`1`$ and the other full classes contribute $`1`$. A class that is not full does not contain $`1`$, so the elements of the piece differ from $`1`$ exactly on $`S`$ and the term's fields that are not full, and the piece is filed under that set. When the field degrees are pairwise coprime, pieces filed under different sets are disjoint: by the injectivity shown in the proof of Proposition 3, a product determines its factor in each field, and so the set of fields where that factor differs from $`1`$. Under one set, list the nonzero elements of each field in order of coset weight. Every class $`\langle e \cdot w \rangle`$ is then an initial segment of the list, of length $`|\langle e \cdot w \rangle|`$, and by the same injectivity a piece corresponds to a box anchored at the origin, with one side for each field and one more side, the term's largest Jordan length. `rectangle_solve` measures the union of these boxes. So `upper()` is the size of the union of the terms' root sets, each root counted once for every Jordan length up to the largest that a term covering it records.

**`lower()`.** Each term is filed once, under all of its fields, with each class $`\langle e \cdot w \rangle`$ measured by `pessimistic_expected_value(e, w)`, and `rectangle_solve` measures the union of the scaled boxes under each set. After the cap no class is full, so when the degrees are pairwise coprime, Proposition 5 shows that two capped terms over different sets of fields share no root: a field in one set and not the other would have to carry a full class. Adding the counts of the sets therefore counts no root twice. The constant term $`1`$ of `RootExpression.logical_one()`, over no fields, is counted by its Jordan length.

**Fields whose degrees are not coprime.** When the degrees filed under one set are not pairwise coprime, different tuples can give the same product, as the example after Proposition 3 shows, and the box overstates the term. For such a set `upper()` logs a warning and caps the count (`_capped_basis_count` in `src/FRLab/Tools/RootCounting/RootExpression.py`). The fields are grouped by joining any two whose degrees share a factor and taking connected components (`_coprime_groups`). Degrees in different groups are coprime, so products across groups are counted by Proposition 3. Within a group with degrees $`e_i`$ and $`L = \operatorname{lcm}_i e_i`$, every product lies in the subgroup of $`\mathbb{F}_{2^L}^\times`$ generated by the multiplicative groups $`\mathbb{F}_{2^{e_i}}^\times`$. Since $`\mathbb{F}_{2^L}^\times`$ is cyclic, and in a cyclic group the subgroup generated by subgroups of orders $`n_i`$ is the subgroup of order $`\operatorname{lcm}_i n_i`$, this subgroup has order $`\operatorname{lcm}_i (2^{e_i} - 1)`$. The count of the set is the least of three values:

- the union of the boxes, as in the coprime case;
- the sum over terms of the term's largest Jordan length times the product, over groups, of the smaller of the group's box and the group's order;
- the largest Jordan length of any term times the product of the groups' orders.

The first counts the tuples the terms are formed from, which is at least the number of their products. The second counts each term by at least the number of its products, since by Proposition 3 the products of a term are the products of its group products. The third counts every product the fields can form. So each is an upper bound, whatever primitive polynomials the fields come from. A tighter cap through exponent weights would need the fields' generators to be compatible across the embeddings, which the independently chosen blocks of a CMPR are not. On the example after Proposition 3, with degrees 2 and 4, the group's order is $`\operatorname{lcm}(3, 15) = 15`$ and the box is $`2 \cdot 10 = 20`$, so the cap gives the exact count, 15. `lower()` applies the same caps, with the order of each group treated as `pessimistic_expected_value` treats a class: the root $`1`$ is left out and the count is scaled by $`\left((2^L - 1)/2^L\right)^2`$ (`_group_room`). Each of its three values is at most the corresponding value for `upper()`, so on these sets the lower estimate does not exceed the upper bound.

Within `CMPR.root_expressions`, products over fields of different degrees first arise in the chaining input of the third block. The second block's chaining input is a function of the first block's bits, whose roots lie in one field; its own bits enter its update only linearly, as part of its update matrix. `test/spec_tests/Tools/test_root_expression_noncoprime.py` builds 20 CMPRs of three or four blocks whose first two sizes share a factor, checks that the root expression of a bit of the last block contains such a product, and checks that the linear complexity measured by Berlekamp–Massey does not exceed `upper()` and that `lower()` does not exceed `upper()`. It does not compare `lower()` with the measured value, and `lower()` is not a bound.

## When the Upper Bound is Not Tight

The upper bound is the linear complexity the sequence would have if every root in the expression were present. Cancellation of the two kinds above makes the true linear complexity smaller.

**A worked example.** The paper's Example 10 is a 15-bit CMPR with blocks of sizes 7, 5 and 3, each chaining function the AND of two bits of the preceding block. The output bit's root expression is

```math
\langle 7 \cdot 4 \rangle + \langle 7 \cdot 2 \rangle\langle 5 \cdot 1 \rangle + \langle 5 \cdot 2 \rangle + \langle 3 \cdot 1 \rangle .
```

No class is full, and the four terms are over four different sets of fields, so by Proposition 5 they are disjoint and the bound is the sum of their counts: $`98 + 28 \cdot 5 + 15 + 3 = 256`$. Berlekamp–Massey gives 253 from every initial state in which no block is in its zero state: one coset of three roots, from the 3-bit block, has degenerated.

**The paper's test.** The paper built 6400 CMPRs with randomly generated chaining, of total size below 20 so that Berlekamp–Massey ([Massey 1969](../../Bibliography.md#massey1969)) could be run on them: 400 for each of the 16 combinations of Mersenne exponents with sum below 20. For each it compared the linear complexity measured by Berlekamp–Massey with the range from the lower estimate to the upper bound. The measured value fell in the range in 99.547% of the tests:

| Sizes | (3,2) | (5,2) | (7,2) | (13,2) | (17,2) | (5,3) | (7,3) | (13,3) |
|---|---|---|---|---|---|---|---|---|
| In range | 1 | 0.995 | 1 | 1 | 1 | 0.9975 | 1 | 1 |

| Sizes | (7,5) | (13,5) | (5,3,2) | (7,3,2) | (13,3,2) | (7,5,2) | (7,5,3) | (7,5,3,2) |
|---|---|---|---|---|---|---|---|---|
| In range | 1 | 1 | 0.995 | 0.9925 | 0.9875 | 0.97 | 0.995 | 0.995 |

The paper also reports that the lower estimate is almost always far below the measured linear complexity: it is designed to be pessimistic.

These bounds are for the linear complexity of one bit's output sequence.

## Locked Blocks

The `locked_list` parameter of `root_expressions` and `estimate_LC` holds one flag per block. For a block whose flag is falsy, the default algorithm (`_re_default` in `src/FRLab/FeedbackFunctions/CMPR.py`) omits the `extend` step, so the block's root expression is that of its chaining input alone, without the block's own class $`\langle s \cdot 1 \rangle`$ and without the Jordan length that `extend` would record. This is the root expression of the register in which the locked block's next state is its chaining input, $`B[t+1] = \mathcal{C}(A[t])`$, the case $`U = 0`$ of the [resolvent](How%20Root%20Expressions%20Are%20Propagated.md#why-the-resolvent-justifies-propagation). Its transform is $`B(D) = B[0] + D\,\mathcal{C}(D)`$, whose denominator is that of $`\mathcal{C}(D)`$, so its roots and Jordan lengths are those of the chaining input. A locked source block, which has no chaining input, gets the empty root expression.

The tests in `test/spec_tests/Tools/linear_complexity_test.py` check that suppressing every block does not raise the upper bound, that the mesh and default algorithms agree for every pattern of locked blocks on a three-block register, and that locking a bit's own block removes the block-size floor. None of them compares a bound computed with a nontrivial `locked_list` against a measured linear complexity, so such bounds should be checked against measured values before they are relied on.

## T-Functions

`TFunction` (`src/FRLab/FeedbackFunctions/TFunction.py`) is a subclass of `CMPR` with one one-bit block per bit, but it overrides `root_expressions` with a closed form instead of running either algorithm. Counting bits from the least significant, bit $`i`$, which is register bit $`n - 1 - i`$ ([Notation and Terminology](../../conventions/Notation%20and%20Terminology.md#cmpr-block-ordering-and-t-functions)), gets the root expression with the single term `JordanSet({}, {1, ..., 2**i + 1})`: the root $`1`$ alone, with Jordan lengths up to $`2^i + 1`$. Both `upper()` and `lower()` of it are $`2^i + 1`$, and so is each value returned by `estimate_LC`, whose block-size floor is 1. The closed form depends only on $`i`$: it reads neither `locked_list` nor `fn_list`.

The closed form bounds every T-function of the form of [Period Doubling Through Chaining](../Root%20Multiplicities%20and%20Jordan%20Decomposition.md#period-doubling-through-chaining), $`b_0[t+1] = b_0[t] \oplus 1`$ and $`b_i[t+1] = b_i[t] \oplus f_i(b_0[t], \ldots, b_{i-1}[t])`$, the form the `TFunction` constructor builds. Write $`E`$ for the shift $`(Es)[t] = s[t+1]`$. The low $`i`$ bits evolve by a map of their own. It is invertible, since $`b_l[t] = b_l[t+1] \oplus f_l(b_0[t], \ldots, b_{l-1}[t])`$ recovers the state from the next one, lowest bit first, so every state lies on a cycle. Every cycle has a length that is a power of 2 and at most $`2^i`$, by induction on $`i`$. For $`i = 0`$ there is one state. If the low $`i`$ bits lie on a cycle of length $`p`$, then over $`p`$ clocks bit $`i`$ flips once for each step at which $`f_i = 1`$, so

```math
b_i[t + p] = b_i[t] \oplus c \quad \text{for all } t,
```

where $`c`$ is the parity of the number of those steps, and the cycles of the low $`i + 1`$ bits that project onto it have length $`p`$ if $`c = 0`$ and $`2p`$ if $`c = 1`$. The displayed relation says that $`(1 + E^p)\,b_i`$ is the constant sequence $`c`$, so $`(1+E)(1+E^p)\,b_i = 0`$, and because $`p`$ is a power of 2, $`(1+E)(1+E^p) = (1+E)^{p+1}`$. So $`b_i`$ has the root $`1`$ alone, with Jordan length at most $`p + 1 \leq 2^i + 1`$.

For the counter that the constructor builds, and for every single-cycle T-function of this form, the Jordan length is exactly $`2^i + 1`$ ([Root Multiplicities and Jordan Decomposition](../Root%20Multiplicities%20and%20Jordan%20Decomposition.md#period-doubling-through-chaining)), so both values are the linear complexity. For other T-functions the upper value is still a bound and the lower value need not be: with $`f_1 = b_0`$ and $`f_2 = b_1`$, the low two bits form one cycle of length 4, $`f_2`$ is 1 at two of its four states, and bit 2 has $`c = 0`$ and Jordan length at most 4, below the closed form's 5.

A T-function given to `CMPR` as a component of a larger register is merged into the register's blocks, one per bit, and its roots are computed by the general algorithm; its one-bit blocks rule out the [mesh optimization](../../../architecture/root-counting/Mesh%20Optimization.md), so this is `_re_default`.

## Runtime Complexity of Root Counting

Let $`n`$ be the total number of bits, $`k`$ the number of MPR blocks, and $`s_1 < s_2 < \cdots < s_k`$ the block sizes, distinct and at least 2 as in the paper. Let $`N`$ be the maximum number of terms in any root expression arising in the computation. Every cost below is expressed in terms of $`N`$, because it bounds how large the intermediate objects get. The operation counts follow the paper's analysis (Section 5.3).

**A bound on $`N`$.** With distinct sizes of at least 2, every Jordan length is 1: `extend` raises a Jordan length only when an existing term already covers the block's own class, which needs a term over the block's own field, and a block's chaining input involves only the fields of upstream blocks, which have other sizes. With every Jordan length 1, `RootExpression` keeps a term over a given set of fields only if no kept term over the same set has every weight at least as large, and it removes kept terms that the new one dominates (`__add__` and `__mul__` in `src/FRLab/Tools/RootCounting/RootExpression.py`). Terms over different sets of fields are never compared. So the terms over one set of fields are pairwise non-dominating, and that is all the count uses.

Fix a nonempty set $`F`$ of fields, write $`i \in F`$ for the field of degree $`s_i`$, and let $`s_j`$ be the largest degree in $`F`$. Two terms over $`F`$ whose weights agree on every field of $`F`$ except field $`j`$ are comparable, so of all the terms sharing those other weights at most one is kept. The number of terms over $`F`$ is therefore at most the number of weight choices on the other fields, each weight running from 1 to $`s_i`$: $`\prod_{i \in F,\, i \neq j} s_i`$. Summing over the sets $`F`$ whose largest degree is $`s_j`$, that is over the subsets $`G`$ of the smaller fields,

```math
\sum_{G \subseteq \{1, \ldots, j-1\}} \;\prod_{i \in G} s_i \;=\; \prod_{i < j} (1 + s_i),
```

since expanding the product chooses, for each smaller field, either to leave it out (the 1) or to include it with one of $`s_i`$ weights. Adding at most one term with no field, the constant root $`1`$ (`RootExpression.logical_one()`),

```math
N \;\leq\; 1 + \sum_{j=1}^{k} \prod_{i < j} (1 + s_i) \;\leq\; 2 \prod_{i < k} (1 + s_i).
```

For the second inequality write $`P_j = \prod_{i<j}(1 + s_i)`$. Each $`P_{j+1} = (1 + s_j)P_j`$ is at least $`2P_j`$, so $`\sum_{j=1}^{k} P_j \leq P_k\,(1 + \tfrac12 + \cdots + 2^{1-k}) = 2P_k - 2^{1-k}P_k`$, and the added 1 is at most $`2^{1-k}P_k`$ because $`P_k`$ is a product of $`k - 1`$ factors that are each at least 2. The first bound can be attained. For fields 5 and 7 it is $`1 + 1 + 6 = 8`$. Take a CMPR whose 5-bit block $`y`$ chains linearly from its 7-bit block $`x`$, say through one bit of $`x`$, so that each $`x_j`$ has the root expression $`\langle 7 \cdot 1 \rangle`$ and each $`y_j`$ has $`\langle 7 \cdot 1 \rangle + \langle 5 \cdot 1 \rangle`$. Evaluating $`1 \oplus y_0 y_1 y_2 y_3 y_4 \oplus x_0 x_1\, y_0 y_1 y_2 y_3 y_4`$ on these with `eval_ANF`, the product of the five $`y_j`$ has the terms $`\langle 7 \cdot a \rangle\langle 5 \cdot (5-a) \rangle`$ for $`0 \leq a \leq 5`$, a class of weight 0 standing for no factor from that field, and multiplying by $`x_0 x_1`$ raises each weight on $`\mathbb{F}_{2^7}`$ by 2. In the sum, every mixed term of the first product is dominated by one of the second, and $`\langle 7 \cdot 5 \rangle`$ by $`\langle 7 \cdot 7 \rangle`$, which leaves

```math
1 + \langle 5 \cdot 5 \rangle + \langle 7 \cdot 7 \rangle + \langle 7 \cdot 6 \rangle\langle 5 \cdot 1 \rangle + \langle 7 \cdot 5 \rangle\langle 5 \cdot 2 \rangle + \langle 7 \cdot 4 \rangle\langle 5 \cdot 3 \rangle + \langle 7 \cdot 3 \rangle\langle 5 \cdot 4 \rangle + \langle 7 \cdot 2 \rangle\langle 5 \cdot 5 \rangle ,
```

eight terms, the last five over the same pair of fields and pairwise non-dominating.

To express the bound in $`n`$ and $`k`$: the $`k - 1`$ factors $`1 + s_i`$, $`i < k`$, sum to $`(k - 1) + n - s_k`$, and $`s_k \geq n/k`$ because the largest size is at least the average, so the sum is at most $`(k-1)(1 + n/k)`$. By the inequality of arithmetic and geometric means their product is at most $`(1 + n/k)^{k-1}`$, and

```math
N \;\leq\; 2\left(1 + \frac{n}{k}\right)^{k-1}.
```

**Cost per operation.** One addition of root expressions costs $`O(kN^2)`$, and one multiplication costs $`O(kN^3)`$.

*Derivation:* Building the intermediate term list costs $`O(kN)`$ for addition, $`O(kN^2)`$ for multiplication (pairs of terms, each costing $`O(k)`$). Pruning to maximal elements requires comparing each intermediate term against the current maximal list (size $`\leq N`$), each comparison costing $`O(k)`$ — giving $`O(kN^2)`$ for the pruning pass after addition and $`O(kN^3)`$ for multiplication.

**Number of operations per block:** The default algorithm evaluates the chaining function's monomial profile, whose terms over one set of blocks are pruned the same way, so its number of terms obeys the same bound; each term is a product of at most $`n`$ variables. There are at most $`O(N)`$ additions and $`O(nN)`$ multiplications. Since multiplications dominate:

```math
\text{cost per block} = O(nN) \cdot O(kN^3) = O(knN^4)
```

**Total cost** (summed over $`k`$ blocks):

```math
O(nk^2 N^4) \;\subseteq\; O\!\left(nk^2 \left(1 + \frac{n}{k}\right)^{4k-4}\right).
```

For a fixed number of blocks $`k`$ this is $`O(n^{4k-3})`$: polynomial in $`n`$, with a degree that grows with $`k`$, as the paper concludes.

**Comparison to Berlekamp-Massey (BM).** BM needs at least $`2L`$ output bits, where $`L`$ is the linear complexity. With $`L \approx 2^n`$ its running time is therefore exponential in $`n`$.

The root counting algorithm is **polynomial in $`n`$** (for fixed $`k`$), while BM is exponential, so for large $`n`$ root counting is the cheaper of the two — even though the degree of the polynomial can be high (e.g., $`O(n^{29})`$ for $`k=8`$, from $`n^{4k - 3}`$). The dominant cost driver is $`k`$: each component added to a CMPR raises that degree by 4.

When block sizes are pairwise coprime and chaining is simple, the [mesh optimization](../../../architecture/root-counting/Mesh%20Optimization.md) bypasses gate-by-gate composition entirely by directly enumerating maximal weight distribution vectors: the terms of the nested expansion $`\text{RE}_i = (\text{RE}_{i-1})^{d_i} + \langle s_i \cdot 1 \rangle`$, where $`d_i`$ is block $`i`$'s chaining degree. It builds no intermediate expressions; [Work Done by Each Path](../../../architecture/root-counting/mesh-optimization/Output%20Construction%20and%20Eligibility.md#work-done-by-each-path) compares what each path computes.

## API

```python
lower, upper = C.estimate_LC(output_bit=0)
REs = C.root_expressions()                    # one RootExpression per bit
filtered_re = filter_fn.eval_ANF(REs)         # propagate through an output function
```

Berlekamp-Massey (for small enough sequences):
```python
from FRLab.Tools.RegisterSynthesis.lfsrSynthesis import berlekamp_massey, berlekamp_massey_iterator
lc, poly = berlekamp_massey(seq)              # full BM, requires len(seq) >= 2*lc
for lc, poly in berlekamp_massey_iterator(seq_generator, yield_rate=1000):
    pass  # get running lower bound from a streaming iterator
```

Note: `berlekamp_massey` outputs the **dual** polynomial (i.e. `convolve(poly, seq) = 0`), consistent with the Fibonacci/Galois LFSR constructor convention. See [Polynomial Conventions](../../conventions/Polynomial%20Conventions.md) for the primal/dual distinction.
