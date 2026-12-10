# The Five Root-Expression Propositions

Coset classes $`\langle e \cdot w \rangle`$ and root expressions are defined in [Root Expressions and Coset Classes](Root%20Expressions%20and%20Coset%20Classes.md#coset-classes).

The propositions below state the counting algebra used by root expressions. They are propositions about the upper-bound sets, not claims that every listed root survives in every concrete sequence. They are the propositions of [Gordon et al. 2025](../../Bibliography.md#gordonetal2025), Section 5.2, where the field degrees are distinct primes. Propositions 3 and 5 below need only that the degrees be pairwise coprime, and the examples after them show that this hypothesis cannot be dropped.

**Proposition 1** (Counting):

```math
|\langle e \cdot w \rangle| = \sum_{i=1}^{w} \binom{e}{i}
```

*Proof:* Each exponent in $`\mathbb{F}_{2^e}`$ can be written as an $`e`$-bit binary string. There are $`\binom{e}{i}`$ roots with exponents of coset weight exactly $`i`$. Summing over all weights up to $`w`$ gives the count. $`\square`$

**Proposition 2** (Same-field product): Let $`\langle e \cdot w_1 \rangle, \langle e \cdot w_2 \rangle, \ldots, \langle e \cdot w_k \rangle`$ be coset classes of common degree $`e`$. Then every product of one root from each class lies in the class whose weight is the sum:

```math
\prod_{i=1}^{k} \langle e \cdot w_i \rangle \subseteq \left\langle e \cdot \sum_{i=1}^{k} w_i \right\rangle
```

where the weight saturates at $`e`$ (since exponents are $`e`$-bit strings, coset weight cannot exceed $`e`$). Root-expression arithmetic uses the right-hand side as the product of the classes. It is an upper bound on the set of products, like every root expression.

*Proof:* When two sequences with roots from the same field are multiplied termwise, the product's root representation is:

```math
c[t] = a[t]\, b[t] = \left(\sum_{i} A_i (\alpha^i)^t\right)\left(\sum_{j} B_j (\alpha^j)^t\right) = \sum_{i}\sum_{j} A_i B_j\, (\alpha^{i+j})^t
```

New exponents $`i + j`$ (and new cosets) may be generated, but no resulting coset has weight greater than the sum of the weights of the two input cosets ([Key 1976](../../Bibliography.md#key1976)). Writing $`\text{wt}`$ for Hamming weight, the integer sum satisfies $`\text{wt}(i + j) \leq \text{wt}(i) + \text{wt}(j)`$, because carries only remove ones. If $`i + j \geq 2^e`$, write $`i + j = 2^e + r`$; reduction modulo $`2^e - 1`$ replaces it by $`r + 1`$, and $`\text{wt}(r + 1) \leq \text{wt}(r) + 1 = \text{wt}(2^e + r)`$. So the reduced exponent has weight at most $`\text{wt}(i) + \text{wt}(j)`$. This is the case $`k = 2`$; the general case follows by applying it $`k - 1`$ times. $`\square`$

**Proposition 3** (Cross-field product): Let $`\langle e_1 \cdot w_1 \rangle, \langle e_2 \cdot w_2 \rangle, \ldots, \langle e_k \cdot w_k \rangle`$ be coset classes whose degrees are pairwise coprime, $`\gcd(e_i, e_j) = 1`$ for $`i \neq j`$. Then:

```math
\left| \prod_{i=1}^{k} \langle e_i \cdot w_i \rangle \right| = \prod_{i=1}^{k} |\langle e_i \cdot w_i \rangle|
```

*Proof:* Take $`k = 2`$ first. Since $`\gcd(e_1, e_2) = 1`$, the fields meet only in the base field: $`\mathbb{F}_{2^{e_1}} \cap \mathbb{F}_{2^{e_2}} = \mathbb{F}_2`$. Suppose $`\beta_1 \beta_2 = \beta_1' \beta_2'`$ with $`\beta_1, \beta_1' \in \mathbb{F}_{2^{e_1}}`$ and $`\beta_2, \beta_2' \in \mathbb{F}_{2^{e_2}}`$ nonzero. Then $`\beta_1/\beta_1' = \beta_2'/\beta_2`$ lies in both fields, hence in $`\mathbb{F}_2`$, and being nonzero it is 1. So $`\beta_1 = \beta_1'`$ and $`\beta_2 = \beta_2'`$: the product map is injective, and the cardinalities multiply. For general $`k`$, induct: the products of the first $`k - 1`$ factors lie in $`\mathbb{F}_{2^L}`$ with $`L = \text{lcm}(e_1, \ldots, e_{k-1})`$, and $`\gcd(e_k, L) = 1`$, so the same argument applies to that set and the last class. $`\square`$

Coprimality is needed; distinct degrees are not enough. Take $`e = (2, 4)`$ and $`w = (1, 2)`$, with exponents written relative to a primitive element of $`\mathbb{F}_{2^4}`$. Then $`\langle 2 \cdot 1 \rangle = \{5, 10\}`$ and $`\langle 4 \cdot 2 \rangle = S = \{1, 2, 4, 8, 3, 6, 12, 9, 5, 10\}`$. Products add exponents modulo 15, and $`5 + 6 = 11 = 10 + 1`$, so two different pairs give the same product. The product set $`(S + 5) \cup (S + 10)`$ has 15 elements, not $`2 \cdot 10 = 20`$. Without coprimality the product of the counts is still an upper bound on the size of the product set, since every element of the product set comes from at least one tuple.

**Proposition 4** (Addition / XOR): Let sequences $`a`$ and $`b`$ have their roots in the root expressions $`E_1`$ and $`E_2`$, and write $`|E_1 + E_2|`$ for the number of roots of the termwise sum $`a \oplus b`$. Then

```math
|E_1 + E_2| \leq |E_1 \cup E_2| = |E_1| + |E_2| - |E_1 \cap E_2| .
```

Root-expression arithmetic takes the sum of two root expressions to be the union $`E_1 \cup E_2`$, the right-hand side.

*Proof:* Consider termwise addition in the root representation. For any root $`\alpha^i`$, the coefficient $`(A_i \oplus B_i)`$ is nonzero only if at least one of $`A_i`$ or $`B_i`$ is nonzero. Thus a root can only be present in the sum if it is present in one of the original sequences. The equality is inclusion-exclusion. $`\square`$

**Proposition 5** (Intersection of single products): Let $`E_1 = \prod_{i \in A} \langle e_i \cdot w_i \rangle`$ and $`E_2 = \prod_{i \in B} \langle e_i \cdot v_i \rangle`$ be single products of coset classes, where the degrees $`e_i`$ for $`i \in A \cup B`$ are pairwise coprime. Then $`E_1 \cap E_2`$ is nonempty exactly when $`w_i = e_i`$ for every $`i \in A \setminus B`$ and $`v_i = e_i`$ for every $`i \in B \setminus A`$, and in that case

```math
E_1 \cap E_2 = \prod_{i \in A \cap B} \langle e_i \cdot \min(w_i, v_i) \rangle ,
```

where the empty product is $`\{1\}`$.

*Proof:* By the argument of Proposition 3, applied to the fields indexed by $`A \cup B`$, the map $`(\beta_i)_{i \in A \cup B} \mapsto \prod_i \beta_i`$ on tuples of nonzero elements $`\beta_i \in \mathbb{F}_{2^{e_i}}`$ is injective. An element of $`E_1`$ is the image of a tuple with $`\beta_i \in \langle e_i \cdot w_i \rangle`$ for $`i \in A`$ and $`\beta_i = 1`$ for $`i \in B \setminus A`$; an element of $`E_2`$ is the image of a tuple with $`\beta_i \in \langle e_i \cdot v_i \rangle`$ for $`i \in B`$ and $`\beta_i = 1`$ for $`i \in A \setminus B`$. By injectivity, a common element is the image of a single tuple satisfying both descriptions. For $`i \in A \setminus B`$ that requires $`1 \in \langle e_i \cdot w_i \rangle`$; the exponent of $`1`$ is the all-ones string, of weight $`e_i`$, and $`w_i \le e_i`$, so this holds exactly when $`w_i = e_i`$. Symmetrically, $`v_i = e_i`$ for $`i \in B \setminus A`$. For $`i \in A \cap B`$ it requires $`\beta_i`$ in both classes, and since $`\langle e \cdot w \rangle \subseteq \langle e \cdot w' \rangle`$ for $`w \le w'`$, that is $`\beta_i \in \langle e_i \cdot \min(w_i, v_i) \rangle`$. Conversely, under these conditions every tuple with $`\beta_i \in \langle e_i \cdot \min(w_i, v_i) \rangle`$ for $`i \in A \cap B`$ and $`\beta_i = 1`$ elsewhere has its image in both products. $`\square`$

The full-class condition in the conclusion is needed: products over different fields can meet, because every full class $`\langle e \cdot e \rangle`$ contains $`1`$, so $`\langle 3 \cdot 3 \rangle \cap \langle 5 \cdot 5 \rangle = \{1\}`$. The coprimality hypothesis is needed: without it the minimum formula fails. With exponents written modulo 15 relative to a primitive element $`\alpha`$ of $`\mathbb{F}_{2^4}`$, the product $`\langle 2 \cdot 2 \rangle \times \langle 4 \cdot 1 \rangle`$ contains $`1 \cdot \alpha = \alpha`$, and $`\langle 2 \cdot 1 \rangle \times \langle 4 \cdot 2 \rangle`$ contains $`\alpha^{10} \cdot \alpha^{6} = \alpha`$, but $`\langle 2 \cdot 1 \rangle \times \langle 4 \cdot 1 \rangle`$ has exponents $`\{3, 6, 7, 9, 11, 12, 13, 14\}`$ and does not contain $`\alpha`$.

The monomial-profile Proposition 5 ([Monomial Profile Theory](../Monomial%20Profile%20Theory.md)) needs neither hypothesis: every monomial-profile pair draws at least one variable from its register, so no pair contains the empty monomial, which plays the role that $`1`$ plays here.

How `RootExpression.upper()` and `lower()` use these propositions to count a sum of terms, including terms over fields whose degrees are not coprime, is described in [Estimating Linear Complexity — Counting a Root Expression](Estimating%20Linear%20Complexity.md#counting-a-root-expression).

Monomial profiles obey five rules of the same form; [Monomial Profile Theory — Comparison with Root Expressions](../Monomial%20Profile%20Theory.md#comparison-with-root-expressions) sets out where the two differ. Root expressions also record a set of Jordan lengths with each term, which a product of terms combines through Jordan partitions; see [Root Multiplicities and Jordan Decomposition](../Root%20Multiplicities%20and%20Jordan%20Decomposition.md#jordan-decomposition-and-products).
