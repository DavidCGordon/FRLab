# Orders and Discrete Logarithms

The exponential form $`\alpha^{p/q}`$ of a field element has two parts to compute from its polynomial form: the period $`q`$, with the degree $`\text{Ord}(q)`$ of the least field that holds the element ([Period and Field Membership](The%20Algebraic%20Closure%20and%20the%20Exponential%20Representation.md#period-and-field-membership)), and the exponent $`p`$, a discrete logarithm (the last conversion in [the analogy with the complex numbers](Exponential%20and%20Polynomial%20Forms.md#the-analogy)). This page gives the algorithms the library uses for each, with the proofs that they return what they claim. The code is `order` and `get_field` in [NumberTheory.py](../../../../src/FRLab/Tools/AlgClosure/NumberTheory.py), and `discrete_logarithm` in [DLP.py](../../../../src/FRLab/Tools/AlgClosure/DLP.py).

## The order of an element

Let $`a`$ be an element of a finite group and $`k`$ its **order**, the least $`k \geq 1`$ with $`a^k = 1`$.

**Lemma 1.** $`a^e = 1`$ exactly when $`k`$ divides $`e`$.

*Proof.* Write $`e = uk + r`$ with $`0 \leq r < k`$. Then $`a^e = (a^k)^u a^r = a^r`$, so $`a^e = 1`$ exactly when $`a^r = 1`$, and as $`r < k`$ that is exactly when $`r = 0`$. $`\square`$

So any exponent $`e`$ with $`a^e = 1`$ is $`e = kc`$ for an integer $`c`$, and the order is found by stripping the cofactor $`c`$ from $`e`$.

**Lemma 2.** Let $`e = kc`$ and let $`\ell`$ be a prime dividing $`e`$. Then $`a^{e/\ell} = 1`$ exactly when $`\ell`$ divides $`c`$.

*Proof.* By Lemma 1, $`a^{e/\ell} = 1`$ exactly when $`k \mid kc/\ell`$, that is, when $`c/\ell`$ is an integer. $`\square`$

**Algorithm** (`order`). Start from an exponent $`e`$ with $`a^e = 1`$. For each prime $`\ell`$ dividing $`e`$: while $`\ell \mid e`$ and $`a^{e/\ell} = 1`$, replace $`e`$ by $`e/\ell`$. Return $`e`$.

*Correctness.* Each replacement keeps $`a^e = 1`$, so $`e = kc`$ throughout, and by Lemma 2 each one divides $`c`$ by $`\ell`$. The loop for $`\ell`$ stops when $`\ell \nmid e`$ (so $`\ell \nmid c`$, as $`c \mid e`$) or $`a^{e/\ell} \neq 1`$ (so $`\ell \nmid c`$ by Lemma 2), and the loops for other primes leave the power of $`\ell`$ in $`c`$ alone. At the end no prime divides $`c`$, so $`c = 1`$ and $`e = k`$. $`\square`$

The cost is at most one modular power for each prime factor of the starting exponent, counted with multiplicity, and one more for each distinct prime, plus the factorization of that exponent; counting through $`a, a^2, a^3, \ldots`$ until $`1`$ appears costs $`k`$ multiplications.

**The starting exponent.** For a unit $`a`$ modulo $`m`$, `order` starts from Carmichael's $`\lambda(m)`$, the least exponent that sends every unit to $`1`$ ([the Carmichael function](Properties%20of%20Roots.md#arithmetic-in-exponential-form)). That costs the factorization of $`m`$, to compute $`\lambda(m)`$, and then of $`\lambda(m)`$ itself. A caller who knows some exponent that sends $`a`$ to $`1`$ can pass it instead (`multiple=`), and then only that exponent is factored. The order of $`2`$ modulo the prime $`2^{521} - 1`$ is a case in point: $`\lambda = 2^{521} - 2`$ is out of reach of the factorization the library uses, but $`2^{521} \equiv 1`$ is immediate, and `order(2, 2**521 - 1, multiple=521)` strips $`521`$ (a prime) down to itself in one power.

**Special cases.**

- $`m = 1`$: every integer is a unit and $`\lambda(1) = 1`$; the order is $`1`$.
- $`m = 2`$: the one unit is $`1`$, $`\lambda(2) = 1`$. $`m = 3`$ is the only prime $`p`$ with $`p - 1`$ prime; then $`\lambda = 2`$, a single prime, and the loop checks $`a^1`$ once. A prime starting exponent is no special case for the algorithm: it has one factor and the loop runs once.
- $`a`$ sharing a factor with $`m`$: no power of $`a`$ is $`1`$, since every power keeps that factor. `order` raises `ValueError` rather than loop; `get_field` of an even period fails this way, as no power of $`2`$ is $`1`$ modulo an even number.
- A prime $`m`$ around $`10^{40}`$: the time is the factorization of $`m - 1`$ (about 60 ms with `sympy` for the prime after $`10^{40}`$); for larger $`m`$ it grows with the hardness of that factorization, which `multiple=` sidesteps when the caller has an exponent.

**The field of a period** (`get_field`). $`\text{Ord}(q)`$ is the order of $`2`$ modulo $`q`$, but for a period that fills most of its field (such as $`q = 2^n - 1`$, or a large factor of it) the order is at most a few times the bit length of $`q`$: $`2^n \equiv 1 \pmod q`$ requires $`2^n > q`$, so $`n`$ is at least the bit length, and the periods the library meets have $`n`$ within a small multiple of it. `get_field` therefore steps $`2, 4, 8, \ldots \pmod q`$ through degrees up to $`16`$ times the bit length before it calls `order`. For $`q = 2^{521} - 1`$ the stepping returns $`521`$ after $`521`$ doublings, and `order` is never called; its factorization of $`q - 1`$ would not finish. For a period such as $`1\,000\,003`$ (a prime with $`2`$ a generator, so $`\text{Ord} = 1\,000\,002`$) the stepping fails and `order` takes over.

## Discrete logarithms in $`\mathbb{F}_{2^n}`$

Fix a field $`\mathbb{F}_{2^n} = \mathbb{F}_2[x] / \langle P \rangle`$ with $`P`$ irreducible, a base $`g \neq 0`$ of multiplicative order $`N`$, and an element $`h`$. The **discrete logarithm** of $`h`$ to the base $`g`$ is the exponent $`i`$, $`0 \leq i < N`$, with $`g^i = h`$. It exists exactly when $`h^N = 1`$: the multiplicative group is cyclic ([Period and Field Membership](The%20Algebraic%20Closure%20and%20the%20Exponential%20Representation.md#period-and-field-membership)), so the elements satisfying $`h^N = 1`$ form its one subgroup of order $`N`$, which is the subgroup $`\langle g \rangle`$. `discrete_logarithm` checks $`h^N`$ first and returns `None` when it is not $`1`$.

The library computes $`i`$ in three layers, each a standard method: the reduction to prime-order groups of [Pohlig and Hellman 1978](../../Bibliography.md#pohlighellman1978), the baby-step giant-step search of [Shanks 1971](../../Bibliography.md#shanks1971), and for fields of at most $`63`$ bits the index calculus of the survey [Odlyzko 1985](../../Bibliography.md#odlyzko1985), which uses the polynomial structure of $`\mathbb{F}_{2^n}`$ and not only its multiplication.

### Reduction to prime powers

Let $`N = \prod_j \ell_j^{e_j}`$. Since $`i`$ is wanted modulo $`N`$, by the Chinese remainder theorem it suffices to know $`i \bmod \ell_j^{e_j}`$ for each $`j`$.

**Lemma 3.** Let $`N = \ell^e M`$ with $`\ell \nmid M`$, and put $`g_\ell = g^M`$, $`h_\ell = h^M`$. Then $`g_\ell`$ has order $`\ell^e`$, and $`h_\ell = g_\ell^{\,i \bmod \ell^e}`$.

*Proof.* $`g_\ell^{\,t} = g^{Mt} = 1`$ exactly when $`N \mid Mt`$ (Lemma 1), that is, when $`\ell^e \mid t`$; so the order of $`g_\ell`$ is $`\ell^e`$. And $`h_\ell = (g^i)^M = g_\ell^{\,i}`$, which depends on $`i`$ only modulo the order $`\ell^e`$. $`\square`$

So $`i \bmod \ell^e`$ is a logarithm in the cyclic group $`\langle g_\ell \rangle`$ of order $`\ell^e`$. Write it in base $`\ell`$: $`i \equiv d_0 + d_1 \ell + \cdots + d_{e-1} \ell^{e-1} \pmod{\ell^e}`$ with $`0 \leq d_t < \ell`$, and let $`\gamma = g_\ell^{\,\ell^{e-1}}`$, of order $`\ell`$.

**Lemma 4.** Suppose $`d_0, \ldots, d_{t-1}`$ are known and $`r = d_0 + d_1 \ell + \cdots + d_{t-1}\ell^{t-1}`$. Then

```math
\bigl(h_\ell\, g_\ell^{-r}\bigr)^{\ell^{e-1-t}} = \gamma^{d_t}.
```

*Proof.* $`h_\ell g_\ell^{-r} = g_\ell^{\,\ell^t (d_t + d_{t+1}\ell + \cdots)}`$. Raising to $`\ell^{e-1-t}`$ gives $`g_\ell^{\,\ell^{e-1} d_t + \ell^e(\cdots)} = g_\ell^{\,\ell^{e-1} d_t} = \gamma^{d_t}`$, since $`g_\ell^{\,\ell^e} = 1`$. $`\square`$

Each digit is therefore a logarithm to the base $`\gamma`$ in a group of prime order $`\ell`$, and the whole computation costs $`e`$ such logarithms per prime power, plus the modular powers above. The cost is set by the largest prime factor of $`N`$, not by $`N`$. When $`N`$ is itself prime (as for $`g = x`$ in $`\mathbb{F}_{2^{61}}`$, where $`2^{61} - 1`$ is prime) the reduction does nothing, and everything rests on the prime-order search.

### A group of prime order: baby steps and giant steps

Let $`\gamma`$ have prime order $`\ell`$, $`\delta = \gamma^d`$ with $`0 \leq d < \ell`$ unknown, and let $`c = \lceil \sqrt{\ell} \rceil`$. Write $`d = uc + v`$ with $`0 \leq v < c`$ and $`0 \leq u < c`$ (possible since $`d < \ell \leq c^2`$). Then $`\gamma^v = \delta\, \gamma^{-uc}`$. The **baby steps** are the table of $`\gamma^v`$ for $`v = 0, \ldots, c-1`$, computed once for the base; a **giant step** multiplies by $`\gamma^{-c}`$, and the search computes $`\delta, \delta\gamma^{-c}, \delta\gamma^{-2c}, \ldots`$ until one of them is in the table, at some $`u`$; then $`d = uc + v`$. Since $`\gamma^{-c} = \gamma^{\ell - c}`$, no inverse is computed. The table is a hash table keyed by the element, so each giant step is one multiplication and one lookup, and the search takes at most $`c`$ giant steps. In the library a multiplication by a fixed element is a table lookup per byte of the state ([`_times_table`](../../../../src/FRLab/Tools/AlgClosure/DLP.py)), since multiplication by a fixed $`\gamma`$ is linear over $`\mathbb{F}_2`$.

The baby steps cost $`c`$ stored elements, so this method is limited by memory to primes up to about $`2^{44}`$ (the `limit` argument, $`2^{22}`$ steps by default). In a field of more than $`63`$ bits whose group order has a larger prime factor, `discrete_logarithm` raises `ValueError` naming the prime: $`2^{89} - 1`$ and $`2^{127} - 1`$ are prime, so $`\mathbb{F}_{2^{89}}`$ and $`\mathbb{F}_{2^{127}}`$ are out of reach with the base $`x`$.

### A group of prime order: index calculus, for $`n \leq 63`$

For a prime $`\ell > 2^{32}`$ in a field of at most $`63`$ bits, where an element is one machine word, the library uses the polynomials. Let $`w`$ be a generator of $`\mathbb{F}_{2^n}^\times`$ and write $`\log`$ for logarithms to the base $`w`$, which are defined modulo $`2^n - 1`$.

**Lemma 5.** If $`\ell`$ divides the order $`N`$ of $`g`$ and $`\ell^2 \nmid 2^n - 1`$, then $`\log g`$ is invertible modulo $`\ell`$.

*Proof.* Let $`L = \log g`$, so $`g = w^L`$. By Lemma 1 the order of $`g`$ is $`N = (2^n - 1)/\gcd(L, 2^n - 1)`$. If $`\ell \mid L`$ then, as $`\ell \mid 2^n - 1`$, $`\ell`$ divides the gcd, and since $`\ell^2 \nmid 2^n - 1`$ the quotient $`N`$ is not divisible by $`\ell`$, against the hypothesis. So $`\ell \nmid L`$, and $`L`$ has an inverse modulo the prime $`\ell`$. $`\square`$

The condition holds whenever index calculus is used: $`\ell > 2^{32}`$ and $`2^n - 1 < 2^{63}`$ give $`\ell^2 > 2^n - 1`$.

**The factor base** is the set of irreducible polynomials $`p_1, \ldots, p_r`$ of degree at most a bound $`B`$, as elements of the field. An element is **smooth** when it is a product of them. A smooth power of $`g`$,

```math
g^{k} = \prod_j p_j^{\,f_j} \quad\text{in } \mathbb{F}_{2^n},
```

gives, on taking $`\log`$ and dividing by $`\log g`$ (Lemma 5), the linear equation

```math
k \equiv \sum_j f_j X_j \pmod{\ell}, \qquad X_j = \frac{\log p_j}{\log g} \bmod \ell,
```

in the $`r`$ unknowns $`X_j`$, which are the logarithms of the factor base to the base $`g`$, modulo $`\ell`$. Enough equations determine the $`X_j`$ by Gaussian elimination modulo $`\ell`$ (`_solve_modulo`, on Python integers since $`\ell`$ may have $`63`$ bits). Then for the element $`h = g^i`$, a $`k`$ at which $`h g^k`$ is smooth, $`h g^k = \prod_j p_j^{\,f_j}`$, gives $`i + k \equiv \sum_j f_j X_j`$, so $`i \bmod \ell`$ is read off in one more sum. The equations collected for the base are reused for every $`h`$.

Two details make this fast enough.

- **Half-degree fractions.** An element $`c`$ of degree near $`n`$ is rarely smooth. Running the extended Euclidean algorithm on $`P`$ and $`c`$ produces remainders $`r_t`$ of falling degree with $`r_t \equiv s_t c \pmod P`$, where $`\deg s_{t+1} = n - \deg r_t`$; stopping at the first remainder of degree at most $`n/2`$ writes $`c = r / s`$ with $`\deg r \leq n/2`$ and $`\deg s < n/2`$ (`_as_fraction`). The element is used when both $`r`$ and $`s`$ are smooth, the factors of $`s`$ entering with negative exponents. In $`\mathbb{F}_{2^{61}}`$ with $`B = 9`$ ($`r = 127`$ polynomials), one element in about $`1\,100`$ is smooth as a fraction, against one in about $`78\,000`$ whole.
- **A walk with a fixed stride.** The powers tried are $`g^{s}, g^{2s}, g^{3s}, \ldots`$ for a fixed $`s`$ not divisible by $`\ell`$, each one multiplication by $`g^s`$. Consecutive powers of $`x`$ itself are shifts of one another and are smooth together, so $`g = x`$ with $`s = 1`$ would produce dependent equations; a stride spreads the walk over the field.

The bound $`B`$ balances the two halves of the work: more polynomials make an element smooth more often and the elimination larger. The library uses $`B = \lfloor \sqrt{n \log_2 n} / 2 \rfloor`$, chosen by timing $`n = 59`$ and $`61`$, where it gives $`B = 9`$: preparing the base takes about $`0.75`$ s and a logarithm then about $`4`$ ms; $`B = 10`$ halves the logarithm and triples the preparation.

### Sizes reached

With the base $`x`$ and the library's measured times (8 logarithms, after preparation): $`\mathbb{F}_{2^{17}}`$ in $`0.2`$ ms where counting takes $`55`$ ms for one; $`\mathbb{F}_{2^{31}}`$ (prime order, baby steps) $`3`$ ms; $`\mathbb{F}_{2^{59}}`$ (a $`42`$-bit prime by index calculus and the rest by steps) $`13`$ ms; $`\mathbb{F}_{2^{61}}`$ (prime order, index calculus) $`34`$ ms; $`\mathbb{F}_{2^{64}}`$ and $`\mathbb{F}_{2^{96}}`$ (two words, small primes) $`4`$ and $`14`$ ms. `test/spec_tests/Tools/test_discrete_logarithm.py` checks every logarithm of sampled fields up to $`\mathbb{F}_{2^8}`$ against a listing of the powers, the register-clocking definition in $`\mathbb{F}_{2^9}`$, and known exponents in each of the fields above.
