# Correctness of the Iterator

The trades, values $`P_j`$, sets $`R_j`$ and Lemma 1 used below are those of [Weight Vectors and Their Value](The%20Recursion%20and%20Weight%20Vectors.md#weight-vectors-and-their-value), and the three pruning rules are stated in [Pruning](The%20Iterator.md#pruning).

This part proves Theorem 1: when no block is locked, the vectors `_re_mesh_iterator` yields for the driven block $`m`$ represent exactly the maximal terms of $`T_m`$, each once. By fact (b) of [Terms and Dominance](The%20Nested%20Power%20Model.md#terms-and-dominance) these are the maximal terms of $`\text{RE}_m`$ other than the constant term, which the driver adds separately ([Constants and Blocks Without Chaining Input](The%20Recursion%20and%20Weight%20Vectors.md#constants-and-blocks-without-chaining-input)). [Locked Blocks](Locked%20Blocks%20and%20Tests.md#locked-blocks) then treats locking (Theorem 2).

Throughout, $`m \ge 1`$, every rate satisfies $`d_j \ge 1`$ for $`1 \le j \le m`$, and every size satisfies $`s_j \ge 1`$. Nothing else about the rates is used, so the results apply to the rates $`D_j`$ the iterator receives; the drivers guarantee $`D_j \ge 1`$ by falling back to the default path when a block has no upstream input. The sizes cover root expressions (sizes at least 2) and monomial profiles (sizes at least 1, repeats allowed). Each call of the iterator enumerates $`R_m`$ afresh rather than reusing the previous block's output, so the argument concerns a single call.

The proof rests on one piece of bookkeeping, and has one idea for each pruning rule that can remove a vector.

- A vector of $`R_m`$ is fixed by how many trades were made at each block, and the possible trade counts form a tree. The traversal is a depth-first walk of that tree (Lemmas 2 and 3).
- Weight above a block's size does not show in the term. The jump rule skips the vectors in which such weight sits anywhere other than the leftmost nonzero block, and moving it on to that block never makes the term smaller (Lemma 4).
- When the leftmost block's weight above its size is worth a whole unit at a partially filled block, moving that unit back makes the term strictly larger. The fillable space rule skips exactly these vectors (Lemma 5).

## Trade Counts

For $`k \in R_m`$, fix a sequence of trades from $`e_m`$ to $`k`$, let $`t_j`$ be the number of trades at block $`j`$ ($`1 \le j \le m`$), and set $`t_0 = 0`$. Each trade at block $`j`$ removes one unit from block $`j`$ and adds $`d_j`$ units to block $`j - 1`$, so

```math
k_m = 1 - t_m, \qquad k_j = d_{j+1}\, t_{j+1} - t_j \quad (0 \le j < m).
```

Counting value instead of units gives a second relation. A trade at block $`j`$ moves value $`P_j`$ out of block $`j`$ into block $`j - 1`$; a trade at a block below $`j`$ moves value from one block below $`j`$ to another; a trade above $`j`$ does not touch the blocks below $`j`$. Those blocks start empty, since the start is $`e_m`$. So the value held to the left of block $`j`$ is exactly the value the $`t_j`$ trades at block $`j`$ moved across:

```math
t_j P_j = \sum_{i < j} k_i P_i \qquad (1 \le j \le m).
```

Call this the **value identity**.

**Lemma 2** (trade counts).

- (a) The counts are determined by $`k`$: $`t_j = \frac{1}{P_j} \sum_{i<j} k_i P_i`$. They do not depend on the sequence of trades chosen.
- (b) $`k \mapsto t`$ is a bijection from $`R_m`$ onto the integer vectors $`t = (t_1, \ldots, t_m)`$ with $`t_m \in \{0, 1\}`$ and $`0 \le t_j \le d_{j+1} t_{j+1}`$ for $`1 \le j < m`$.
- (c) $`t_j \ge 1`$ exactly when some block to the left of $`j`$ is nonzero. So if $`\ell`$ is the leftmost nonzero block of $`k`$, then $`t_j = 0`$ for $`1 \le j \le \ell`$ and $`t_j \ge 1`$ for $`\ell < j \le m`$.

*Proof.* (a) is the value identity, since $`P_j > 0`$. (c) follows from it, because every $`P_i`$ is positive and every $`k_i`$ is nonnegative. For (b), the formulas for $`k`$ show that the map is injective, and that the stated bounds on $`t`$ say exactly that $`k`$ is nonnegative. Conversely, given such a $`t`$, perform $`t_m`$ trades at block $`m`$, then $`t_{m-1}`$ at block $`m - 1`$, and so on down to block 1. When the trades at block $`j`$ begin, block $`j`$ holds $`d_{j+1} t_{j+1} \ge t_j`$ units (1 unit when $`j = m`$), so each of them is allowed, and the result is a vector of $`R_m`$ with counts $`t`$. $`\square`$

Lemma 2(b) describes a tree. Choose $`t_m`$ first, then $`t_{m-1}`$ anywhere from 0 to $`d_m t_m`$, then $`t_{m-2}`$ from 0 to $`d_{m-1} t_{m-1}`$, and so on. A node at level $`j`$ fixes $`t_m, \ldots, t_j`$, takes every lower count to be 0, and stands for the vector those counts give. A child with $`t_j = 0`$ forces every lower count to be 0 as well, so it is the same vector as its parent. In the [Pruning Example](The%20Iterator.md#pruning-example), the vector $`[6, 3, 0, 0]`$ is the node $`t_3 = 1`$, $`t_2 = 2`$, $`t_1 = 3`$, and the value identity at $`j = 2`$ reads $`2 \cdot 6 = 6 \cdot 1 + 3 \cdot 2`$.

## What the Traversal Visits

Call a block $`j \ge 1`$ of $`k \in R_m`$ **overfull** if $`t_j \ge 1`$ and $`k_j > s_j`$. By Lemma 2(c), $`t_j \ge 1`$ says that some block to the left of $`j`$ is nonzero, so an overfull block is one that holds more than its size and is not the leftmost nonzero block. Let

```math
W = \{\, k \in R_m : k \text{ has no overfull block} \,\},
```

the vectors of $`R_m`$ in which no block holds more than its size except possibly the leftmost nonzero one.

**Lemma 3** (visited vectors).

- (a) The traversal visits each vector of $`W`$ exactly once and visits no other vector.
- (b) The leftmost saturation rule rejects no vector of $`W`$.

*Proof.* (a) The row at depth $`m - j`$ holds a node whose counts above $`j`$ are fixed and whose counts from $`j`$ down are 0. Block $`j`$ holds everything it has received, $`I = d_{j+1} t_{j+1}`$ units ($`I = 1`$ when $`j = m`$). Each pass trades $`\max(1, k_j - s_j)`$ units. If $`I > s_j`$, the first pass trades $`I - s_j`$ and leaves $`s_j`$, and every later pass trades 1; otherwise every pass trades 1. Passes stop when the block is empty. So the children produced are those with $`\max(1, I - s_j) \le t_j \le I`$. The children skipped, $`1 \le t_j < I - s_j`$, are those in which block $`j`$ has traded and still holds $`I - t_j > s_j`$ units, that is, those in which block $`j`$ is overfull. Trades below block $`j`$ do not change it, so every node below a skipped child has block $`j`$ overfull too, and skipping the whole subtree skips only vectors outside $`W`$. Each child produced is considered once, right after the pass that makes it, and the walk then descends into it; at block 0 nothing is traded. The child $`t_j = 0`$ is the parent itself and is not considered again. Every vector of $`W`$ is therefore considered once, at the level of its lowest nonzero trade count, or at initialization for $`e_m`$.

(b) The rule rejects $`k`$ only if some saturated block $`i`$ lies to the left of a block $`i'`$ with $`k_{i'} > s_{i'}`$. In $`W`$, such an $`i'`$ is the leftmost nonzero block, so $`k_i = 0`$. But a saturated block has $`k_i \ge s_i \ge 1`$. $`\square`$

## The Jump Rule Loses Nothing

**Lemma 4.** Every vector of $`R_m`$ is dominated by a vector of $`W`$.

*Proof.* Let block $`j`$ be overfull in $`k`$, let $`\ell`$ be the leftmost nonzero block, which lies to the left of $`j`$ by Lemma 2(c), and let $`\Delta = k_j - s_j`$. Block $`j`$ is not block $`m`$, because $`t_m \ge 1`$ forces $`k_m = 0`$. Trade $`\Delta`$ units out of block $`j`$, then the $`\Delta d_j`$ units this puts at block $`j - 1`$ out of that block, and so on, down to the trades at block $`\ell + 1`$, which put the weight at block $`\ell`$. Each of these trades is allowed, because block $`j`$ holds $`s_j + \Delta \ge \Delta`$ units and each block below it holds at least the units that have just arrived, so the result $`k'`$ is in $`R_m`$. It has $`k'_j = s_j`$, the same entries as $`k`$ at the blocks strictly between $`\ell`$ and $`j`$, and $`k'_\ell = k_\ell + \Delta P_j / P_\ell`$, since $`\Delta`$ units at block $`j`$ carry value $`\Delta P_j`$; everything else is unchanged.

$`k'`$ dominates $`k`$. It uses the same blocks: block $`j`$ still holds $`s_j \ge 1`$, and block $`\ell`$ was already nonzero. Its saturated weight at $`j`$ is $`s_j`$, as before; at $`\ell`$ it is no smaller; elsewhere it is unchanged.

$`k'`$ has one overfull block fewer than $`k`$. Block $`\ell`$ is still the leftmost nonzero block, so by Lemma 2(c) the blocks to its right still have positive trade counts. Block $`j`$ now holds its size and is not overfull. The blocks strictly between $`\ell`$ and $`j`$, and those to the right of $`j`$, keep their weights, so each is overfull in $`k'`$ exactly when it was in $`k`$. Block $`\ell`$ is the leftmost nonzero block and is not overfull. Repeating the construction reaches a vector of $`W`$, and dominance is transitive. $`\square`$

In the [Pruning Example](The%20Iterator.md#pruning-example), block 1 of $`[2, 5, 0, 0]`$ is overfull: it holds $`5 > 3`$, and block 0 is nonzero. Its 2 excess units become 4 units at block 0, giving $`[6, 3, 0, 0]`$, which the traversal visits. The vector $`[4, 4, 0, 0]`$ leads to the same one.

## The Fillable Space Rule Removes Only Dominated Vectors

**Lemma 5.** Let $`k \in W`$, with no locked block, and let $`\ell`$ be its leftmost nonzero block. The fillable space rule rejects $`k`$ exactly when some partially filled block $`p`$ satisfies

```math
(k_\ell - s_\ell)\, P_\ell \;\ge\; P_p ,
```

and in that case the vector $`k' = k - (P_p / P_\ell)\, e_\ell + e_p`$ lies in $`R_m`$ and strictly dominates $`k`$.

The vector $`k'`$ undoes one unit's worth of trading: $`P_p / P_\ell`$ units at block $`\ell`$, which carry the value of one unit at block $`p`$, go back up to block $`p`$ as one unit. The loss at $`\ell`$ comes out of its weight above $`s_\ell`$ and does not show in the term. The gain at $`p`$ does show, because $`p`$ was below its size.

*Proof.* In $`W`$ only block $`\ell`$ can hold more than its size, so the sum the rule computes has the single term $`\max(0, k_\ell - s_\ell)\, \texttt{values}[\ell]`$, and the quantity it compares with 1 at block $`p`$ is $`\max(0, k_\ell - s_\ell)\, P_\ell / P_p`$. This is at least 1 exactly when the displayed inequality holds.

Suppose it holds. Then $`k_\ell > s_\ell`$, so $`\ell`$ is not partially filled and $`p \ne \ell`$; since $`p`$ is nonzero and $`\ell`$ is the leftmost nonzero block, $`p > \ell`$. Also $`p < m`$: $`p = m`$ would give $`k_m = k_p \ge 1`$, hence $`k = e_m`$ by Lemma 1(c) and $`\ell = m = p`$, contradicting $`p > \ell`$.

In trade counts, $`k'`$ is $`k`$ with $`t_i`$ lowered by $`P_p / P_i = d_{i+1} \cdots d_p`$, an integer, for $`\ell < i \le p`$. Putting these counts into the formulas for $`k`$: at a block $`i`$ strictly between $`\ell`$ and $`p`$ the change is $`-d_{i+1} P_p / P_{i+1} + P_p / P_i = 0`$, at $`p`$ it is $`+1`$, and at $`\ell`$ it is $`-d_{\ell+1} P_p / P_{\ell+1} = -P_p / P_\ell`$. The lowered counts are nonnegative, because by the value identity $`t_i P_i \ge k_\ell P_\ell \ge (k_\ell - s_\ell) P_\ell \ge P_p`$ for $`\ell < i \le p`$. The count $`t_m`$ is unchanged, since $`p < m`$. The new entries are nonnegative, since $`k'_\ell = k_\ell - P_p / P_\ell \ge s_\ell`$. So $`k' \in R_m`$ by Lemma 2(b).

$`k'`$ uses the same blocks as $`k`$, since $`k'_\ell \ge s_\ell \ge 1`$ and $`k_p \ge 1`$. Its saturated weight at $`\ell`$ is $`s_\ell`$, as before, and at $`p`$ it is $`k_p + 1 \le s_p`$, one more than before; elsewhere it is unchanged. So $`k'`$ strictly dominates $`k`$. $`\square`$

In the [Pruning Example](The%20Iterator.md#pruning-example), $`[8, 2, 0, 0]`$ has 3 units above size at block 0, and $`3 \cdot P_0 \ge P_1 = 2`$. Moving 2 of them back up to block 1 as one unit gives $`[6, 3, 0, 0]`$, with saturated weights $`(5, 3)`$ against $`(5, 2)`$.

## Theorem 1

**Theorem 1.** Without locked blocks, the vectors `_re_mesh_iterator` yields represent pairwise different terms, and these terms are exactly the maximal terms of $`T_m`$.

*Proof.* By Lemma 1(a), $`T_m = R_m`$, so the maximal terms of $`T_m`$ are those of $`R_m`$. Every yielded vector lies in $`W`$, by Lemma 3(a). Two facts about a vector $`w \in W`$ with leftmost nonzero block $`\ell`$ carry the proof. Every block other than $`\ell`$ holds at most its size, so its entry equals its saturated weight and can be read off the term. And $`w`$ has value $`P_m`$ (Lemma 1(b)), so the entry at $`\ell`$ is then determined by $`w_\ell P_\ell = P_m - \sum_{j \ne \ell} w_j P_j`$.

*No term is yielded twice.* Lemma 3(a) visits each vector once, so two yields are two different vectors of $`W`$. Two vectors of $`W`$ that describe the same term have the same support, hence the same leftmost nonzero block, and by the two facts the same entries everywhere.

*Every yielded term is maximal.* Let $`w`$ be yielded, and suppose some vector of $`R_m`$ strictly dominates it. By Lemma 4 that vector is dominated by some $`\tilde w \in W`$, which therefore strictly dominates $`w`$. The two have the same support; let $`\ell`$ be its smallest block. At every other block both entries are saturated weights, so $`w_j \le \tilde w_j`$. Equal values give

```math
(w_\ell - \tilde w_\ell)\, P_\ell = \sum_{j \ne \ell} (\tilde w_j - w_j)\, P_j ,
```

where every term on the right is nonnegative. If all of them are 0, then $`w`$ and $`\tilde w`$ agree away from $`\ell`$, hence also at $`\ell`$, and describe the same term, contradicting strict dominance. Otherwise there is a block $`p`$ with $`\tilde w_p > w_p`$. It is partially filled in $`w`$, because $`0 < w_p < \tilde w_p \le s_p`$. The right-hand side is at least $`P_p > 0`$, so $`w_\ell > \tilde w_\ell`$. The saturated weight of $`\tilde w`$ at $`\ell`$ is at least that of $`w`$, so this forces $`\tilde w_\ell \ge s_\ell`$, and

```math
(w_\ell - s_\ell)\, P_\ell \;\ge\; (w_\ell - \tilde w_\ell)\, P_\ell \;\ge\; P_p .
```

By Lemma 5 the fillable space rule rejects $`w`$, a contradiction. In words: $`\tilde w`$ can exceed $`w`$ at a block to the right of $`\ell`$ only by holding more value there, and the only value $`w`$ has to spare is its weight above $`s_\ell`$ at $`\ell`$; when that is worth a unit at a partially filled block, the fillable space rule has already rejected $`w`$.

*Every maximal term is yielded.* Let $`k \in R_m`$ describe a maximal term. By Lemma 4, some $`w \in W`$ dominates $`k`$, and by maximality $`w`$ describes the same term. The traversal visits $`w`$ (Lemma 3(a)). The leftmost saturation rule does not reject it (Lemma 3(b)). If the fillable space rule rejected it, Lemma 5 would give a vector strictly dominating $`w`$, hence strictly dominating $`k`$, contradicting maximality. So $`w`$ is yielded. $`\square`$
