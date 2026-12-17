# Algebraic Attacks — Mathematical Foundations

This document covers the shared mathematical framework underlying the three algebraic attacks implemented in FRLab: the Naive Algebraic Attack (NAA), the Reduced Algebraic Attack (RAA), and the Fast Algebraic Attack (FAA). It also covers the cube attack, which derives its equations differently but solves them with the same stores and solvers.

The document assumes the [Algebraic Normal Form](../boolean-functions/Algebraic%20Normal%20Form.md) of a Boolean function. For implementation details (offline/online phases, output dict keys, code paths), see [Components Architecture](../../architecture/cryptanalysis/Components_Architecture.md) and [Attack Compatibilities](../../architecture/cryptanalysis/Attack_Compatibilities.md).

## Core Idea

All three algebraic attacks recover the initial state $`s_0`$ of an $`n`$-bit feedback register by generating a system of polynomial equations over $`\mathbb{F}_2`$ that relate the unknown state variables to the observed keystream, then solving that system.

At clock cycle $`t`$, the register is in state $`s_t`$, which is a deterministic polynomial function of $`s_0`$ (determined entirely by the feedback function). Writing $`f`$ for the output function of the register, the output at time $`t`$ is:

```math
k_t = f(s_t)
```

Expanding $`f(s_t)`$ as a polynomial in $`s_0`$, each clock cycle produces one equation in the initial-state variables.

## Attack Hierarchy

### NAA — Direct Approach

The Naive Algebraic Attack uses $`f`$ directly. How many monomials (unknowns) the system has depends on the state update.

When the state update is linear, as in an LFSR or a filter generator built on a single MPR, each coordinate of $`s_t`$ is a linear function of $`s_0`$. Then $`f(s_t)`$ has degree at most $`\deg(f)`$ in $`s_0`$, and the number of monomials is at most $`\sum_{k \leq \deg(f)} \binom{n}{k}`$, the number of monomials of degree at most $`\deg(f)`$ in $`n`$ variables.

For a nonlinear update this bound fails. Take $`f = x_0`$ and an update with $`(s_{t+1})_0 = (s_t)_1 (s_t)_2`$: then $`\deg(f) = 1`$, but $`k_1 = (s_0)_1 (s_0)_2`$ has degree 2. For CMPRs the monomial set is bounded instead by the monomial profile ([Monomial Profile Theory](../linear-complexity/Monomial%20Profile%20Theory.md)).

### RAA — Degree Reduction via Annihilators

The Reduced Algebraic Attack works with a **low-degree pair** $`(g, h)`$ satisfying $`f \cdot g = h`$, where both $`g`$ and $`h`$ have lower degree than $`f`$. Evaluating $`f \cdot g = h`$ at $`s_t`$ and substituting $`f(s_t) = k_t`$ gives the identity $`h(s_t) = k_t \cdot g(s_t)`$, which allows combining the equations for $`g`$ and $`h`$ at each clock cycle using the observed keystream.

When $`h = 0`$ ($`g`$ is a true annihilator of $`f`$), the identity reads $`0 = k_t \cdot g(s_t)`$. A clock cycle with $`k_t = 1`$ gives the equation $`g(s_t) = 0`$; a clock cycle with $`k_t = 0`$ gives $`0 = 0`$ and no equation. The attack still runs, but equations are produced only when $`k_t = 1`$.

See [Monomial Profile Theory](../linear-complexity/Monomial%20Profile%20Theory.md) and [Root Expressions and LC Estimation](../linear-complexity/Root%20Expressions%20and%20LC%20Estimation.md) for how the degree reduction affects the monomial space and linear complexity bounds.

### FAA — Linear Recurrence Exploitation

The Fast Algebraic Attack, introduced by [Courtois 2003](../Bibliography.md#courtois2003), starts from a pair $`(g, h)`$ with $`f \cdot g = h`$, as RAA does, but eliminates $`h`$ from the equations instead of keeping the monomials of $`h(s_t)`$ as unknowns. The implementation (`src/FRLab/Cryptanalysis/Attacks/fast_algebraic_attack.py`) places no degree condition on $`h`$; what matters about $`h`$ is the linear complexity of its output sequence.

**The linear relation.** The **linear complexity** of a binary sequence $`(z_t)`$ is the length $`L`$ of the shortest linear recurrence it satisfies: the least $`L`$ for which there are $`r_0, \ldots, r_L \in \mathbb{F}_2`$ with $`r_L = 1`$ and

```math
\bigoplus_{i=0}^{L} r_i \, z_{t+i} = 0 \qquad \text{for every } t \geq 0.
```

The offline phase runs the Berlekamp–Massey algorithm ([Massey 1969](../Bibliography.md#massey1969)) on the sequence $`h(s_t)`$ from a randomly chosen initial state and keeps the resulting $`L`$ and $`r_0, \ldots, r_L`$. The derivation below needs this relation to hold for the sequence $`h(s_t)`$ from the target's initial state as well.

**Checking the relation.** It need not hold there: the sequences of $`h`$ from different initial states can have different linear complexities. On a 10-bit CMPR(M7, M3) with arman chaining, the 127 states on cycles of length 127 gave linear complexity 99, and the 889 states on the cycle of length 889 gave 189; the relation fitted to a 127-cycle state does not hold for the target's sequence when the target's state is on the long cycle, and the online equations contradict each other. So, unless the first state's relation is long enough to be kept at once (below), the offline phase fits the relation to many states together. It draws 512 initial states uniformly at random (`RELATION_STATES`), the first among them, and keeps their *joint* relation: the shortest relation that the sequence of $`h`$ from every one of them satisfies. Written as the polynomial $`r(x) = \sum_i r_i x^i`$ above, with $`r_L = 1`$, a relation says $`r(E)\,z = 0`$ for the shift $`E`$, which takes $`(z_t)`$ to $`(z_{t+1})`$. The polynomials $`r`$ with $`r(E)\,z = 0`$ form an ideal of $`\mathbb{F}_2[x]`$, generated by the minimal relation of $`z`$; the polynomials that every one of the sequences satisfies form the intersection of these ideals, which is generated by the least common multiple of the minimal relations. So that least common multiple is the joint relation, and no relation of lower degree is satisfied by all the sequences. A power of $`x`$ dividing a minimal relation accounts for a sequence's pre-period, and the least common multiple keeps the largest power. Berlekamp–Massey fits the 512 sequences together, bit-sliced, each with exactly the result it would have alone ([Bijective Register Synthesis](../../architecture/registers/Bijective%20Register%20Synthesis.md#several-sequences-at-once)).

The joint relation rests on each fit being its sequence's minimal relation; with profiles it is, since Berlekamp–Massey is given $`2\,\mathrm{upper} + 256`$ terms of each sequence and no sequence's linear complexity exceeds the profile's bound (shown below). Call a state *full* if every state's sequence satisfies its minimal relation. If one of the 512 states is full, its minimal relation is among those whose least common multiple is taken, and every state's sequence satisfies that multiple of it. So the kept relation fails to hold for some state only if none of the 512 states is full. If a fraction $`p`$ of the states are not full, that has probability at most $`p^{512}`$; for the register above, $`p = 135/1024`$ and $`p^{512} \approx 3 \times 10^{-451}`$. (The offline phase used to fit one state and check further states one at a time until three in a row satisfied the relation, which bounded the failure by $`p^4 \approx 3 \times 10^{-4}`$ for this register.)

With monomial profiles, the first state's relation is kept without fitting further states when its length $`L`$ equals the profile's upper bound $`|M|`$ for $`h`$, the number of monomials $`M`$ of the starting bits $`y`$ that $`h(s_t)`$ can contain at any time $`t`$. Then every state's sequence satisfies it:

1. For every $`t`$, $`h(s_t) = \sum_{m \in M} c_m(t)\, m(y)`$ with coefficients $`c_m(t) \in \mathbb{F}_2`$ that do not depend on $`y`$, so the sequence $`z(y)`$ of $`h`$ from the state $`y`$ lies in the span $`V`$ of the $`|M|`$ sequences $`(c_m(t))_t`$, and $`\dim V \leq |M|`$.
2. The span $`W`$ of every state's sequence lies in $`V`$, and $`E`$ maps it to itself: $`E\,z(y) = z(F(y))`$, where $`F`$ is the register's update.
3. So $`E`$ restricted to $`W`$ has a minimal polynomial $`U`$ of degree at most $`\dim W \leq |M|`$, which every state's sequence satisfies, and the minimal relation of each $`z(y)`$ divides $`U`$. In particular no sequence's linear complexity exceeds $`|M|`$.
4. If one state's minimal relation has degree $`|M|`$, it divides $`U`$ and has $`U`$'s degree or more, so it is $`U`$, and every state's sequence satisfies it.

This needs the profiles to bound every bit's monomials for every $`t`$, which is what a monomial profile is ([Monomial Profile Theory](../linear-complexity/Monomial%20Profile%20Theory.md)); it does not need the blocks' sizes to be distinct. Without profiles nothing bounds $`L`$ in advance, so the number of terms to fit is not known either: the 512 sequences are fitted on 1,024 and on 2,048 terms, then on twice as many each time, until the joint relation of one length is that of the next (`FIRST_RELATION_LENGTH`), or until a fit has been made on at least $`2^{n+1}`$ terms for a register of $`n`$ bits, which is then kept. A fit on that many terms is each sequence's minimal relation: the states from any initial state are eventually periodic, with a pre-period $`\rho`$ and a period $`\pi`$ where $`\rho + \pi \leq 2^n`$, so the sequence of $`h`$ satisfies $`x^\rho (x^\pi + 1)`$ and its linear complexity is at most $`2^n`$, and Berlekamp–Massey returns the minimal relation of a sequence of linear complexity $`L`$ from $`2L`$ of its terms ([Massey 1969](../Bibliography.md#massey1969)). A register of at most 9 bits is therefore fitted once, on 1,024 terms. On fewer than $`2^{n+1}`$ terms, a relation that also holds on twice the terms it was fitted to is likely the minimal one, but not proved so: a sequence can satisfy a shorter relation on every term drawn and break it on a later one, which only a bound on its linear complexity, such as the profile's, rules out. A contradiction among the online equations is a failure of the attack; the error says that a relation that does not hold for the target's state is its likeliest cause.

**The combined equations.** At every clock cycle $`k_\tau \, g(s_\tau) = f(s_\tau) \, g(s_\tau) = h(s_\tau)`$, so for every $`t \geq 0`$

```math
\bigoplus_{i=0}^{L} r_i \, k_{t+i} \, g(s_{t+i}) \;=\; \bigoplus_{i=0}^{L} r_i \, h(s_{t+i}) \;=\; 0.
```

On the left the keystream bits $`k_{t+i}`$ are known numbers and each $`g(s_{t+i})`$ is a polynomial in $`s_0`$, so the left side is a linear equation in the monomials of the polynomials $`g(s_\tau)`$ only: the monomials of $`h(s_\tau)`$ do not occur. Each combined equation uses the $`L + 1`$ consecutive keystream bits $`k_t, \ldots, k_{t+L}`$.

#### Keystream Needed, Compared with RAA

Write $`M_g`$ for the set of monomials occurring in the polynomials $`g(s_\tau)`$, and $`M_{g,h}`$ for the set occurring in $`g(s_\tau)`$ or $`h(s_\tau)`$, so that $`M_g \subseteq M_{g,h}`$. The comparison counts these monomials, the ones that actually occur. RAA forms one equation $`h(s_t) = k_t \, g(s_t)`$ per keystream bit in the unknowns $`M_{g,h}`$, so it needs about $`|M_{g,h}|`$ keystream bits. FAA has $`|M_g|`$ unknowns and so needs about $`|M_g|`$ combined equations; its offline phase records the equation $`g(s_\tau)`$ at about $`|M_g| + L`$ consecutive clock times, and the online phase reads about that many keystream bits. Both attacks also generate a margin of extra equations, left out of these counts.

These counts assume $`h \neq 0`$. When $`h = 0`$, only the clock cycles with $`k_t = 1`$ give equations ([RAA](#raa--degree-reduction-via-annihilators)), so RAA needs about $`2|M_g|`$ keystream bits when ones make up about half the keystream; FAA, with $`L = 0`$, is in the same position, since its combined equation is then $`k_t \, g(s_t) = 0`$.

On the path that uses monomial profiles, both attacks index a larger set of unknowns than the monomials that occur: FAA the index $`M`$ of the [next section](#rank-deficit-of-the-faa-system), and RAA the set built from the monomial profile of whichever of $`g`$ and $`h`$ has the higher degree ($`g`$ on a tie). Their generators then run for that many clock times plus the margin, and FAA's for $`L`$ more, $`|M| + \text{margin} + L`$ in all.

On the counts of occurring monomials, FAA needs fewer keystream bits than RAA roughly when

```math
L < |M_{g,h}| - |M_g|,
```

that is, when the linear complexity of $`h`$ is smaller than the number of monomials that $`h(s_\tau)`$ contributes beyond those of $`g(s_\tau)`$. When $`L`$ is larger FAA needs more keystream than RAA, and what it still reduces is the number of unknowns in the linear system to be solved: $`|M_g|`$ instead of $`|M_{g,h}|`$.

#### Rank Deficit of the FAA System

**Equal-or-better pairs.** A pair $`(g', h')`$ is **equal or better** than $`(g, h)`$ when $`f \cdot g' = h'`$, $`\deg g' \leq \deg g`$ and $`\deg h' \leq \deg h`$. Since $`h' = f g'`$ is determined by $`g'`$, write $`W`$ for the set of functions $`g'`$ that occur in such pairs.

**Lemma.** $`W`$ is an $`\mathbb{F}_2`$-subspace of the Boolean functions on $`\mathbb{F}_2^n`$, and it contains $`g`$.

*Proof.* $`0 \in W`$, and $`g \in W`$ through the pair $`(g, h)`$ itself. For $`g'_1, g'_2 \in W`$, distributivity gives $`f(g'_1 \oplus g'_2) = f g'_1 \oplus f g'_2`$, and the degree of a sum is at most the larger of the two degrees, so both degree bounds hold for $`g'_1 \oplus g'_2`$. $`\square`$

**The matrices.** Index columns by the offline phase's monomial index $`M`$. It contains $`M_g`$ and can be larger. On both paths it includes every single state variable from the start. On the path that uses monomial profiles it also contains every subset of a monomial that the profile of $`g`$ allows, the constant among them (`get_var_map` in `CubeEqGenerator.py`, with its defaults `include_variables=True` and `include_constant=True`). For an initial state $`y \in \mathbb{F}_2^n`$, write $`s_\tau(y)`$ for the state at clock cycle $`\tau`$ and $`X(y) \in \mathbb{F}_2^{M}`$ for the vector of values of the monomials in $`M`$ at $`y`$; the unknown is $`X(s_0)`$.

- $`G`$ is the $`N \times |M|`$ matrix whose row $`\tau`$ holds the coefficients of $`g(s_\tau)`$ as a polynomial in the initial state, for the $`N`$ clock times the offline phase records. For every initial state $`y`$, $`(G\,X(y))_\tau = g(s_\tau(y))`$.
- $`R_k`$ is the **FAA convolution**: the $`T \times N`$ matrix with $`(R_k)_{t,\tau} = r_{\tau - t} \, k_\tau`$ when $`0 \leq \tau - t \leq L`$ and $`0`$ otherwise, where $`T \leq N - L`$ is the number of combined equations. It sends a sequence $`z`$ to $`\bigl(\bigoplus_i r_i \, k_{t+i} \, z_{t+i}\bigr)_t`$: weight by the keystream, then apply the relation $`r`$.
- $`A = R_k G`$ is the **FAA equation matrix**. Its row $`t`$ is the coefficient vector of the combined equation at $`t`$, so the system is $`A\,X = 0`$, and $`X(s_0)`$ satisfies it.

**The kernel of the convolution.** For a Boolean function $`g'`$, let $`\varepsilon(g') = \bigl(g'(s_\tau)\bigr)_{\tau < N}`$ be its sequence from the target's initial state. Since $`k_\tau = f(s_\tau)`$,

```math
\bigl(R_k\,\varepsilon(g')\bigr)_t = \bigoplus_i r_i \, (f g')(s_{t+i}),
```

so $`R_k`$ sends the sequence of $`g'`$ to zero exactly when the sequence of $`h' = f g'`$ satisfies the relation $`r`$ measured for $`h`$. For $`g`$ this is the assumption stated with the linear relation above: the relation measured for $`h`$ also holds for the sequence of $`h`$ from the target's initial state, on the windows $`t < T`$. And $`\varepsilon(g) = G\,X(s_0)`$.

**The column hypothesis.** Observed by the library's author and not proved, for the attack's target state $`s_0`$, the one $`\varepsilon`$ is defined from: the column combinations that the FAA convolution sends to zero are exactly the sequences of the equal-or-better pairs, one for each pair. Writing $`\operatorname{Col}(G)`$ for the column space of $`G`$,

```math
\operatorname{Col}(G) \cap \ker R_k = \varepsilon(W), \qquad \varepsilon \text{ injective on } W.
```

By the computation above, the inclusion $`\supseteq`$ says two things: every $`h' = f g'`$ with $`g' \in W`$ satisfies the relation measured for $`h`$, and the sequence of every $`g' \in W`$ is a combination of the columns of $`G`$. The hypothesis cannot hold for every initial state: from the all-zero state of an MPR every sequence $`\varepsilon(g')`$ is constant, so $`\varepsilon`$ is not injective once $`\dim W \geq 2`$.

**The rank loss.** The rank loss of the system is $`|M| - \operatorname{rank} A = \dim \ker A`$. Since $`A = R_k G`$, a vector $`v`$ lies in $`\ker A`$ exactly when $`G v \in \ker R_k`$. The linear map $`v \mapsto G v`$ on $`\ker A`$ has kernel $`\ker G`$ and image $`\operatorname{Col}(G) \cap \ker R_k`$, so rank–nullity gives

```math
\dim \ker A = \dim \ker G + \dim\bigl(\operatorname{Col}(G) \cap \ker R_k\bigr) = \dim \ker G + \dim W,
```

the second equality by the hypothesis. When the columns of $`G`$ are linearly independent, $`\ker G = 0`$ and

```math
\operatorname{rank} A = |M| - \dim W;
```

when $`M`$ contains monomials whose coefficient sequences are dependent, such as a monomial of the index that never occurs in any $`g(s_\tau)`$ and so has a zero column (for instance a single state variable the index includes by default but no $`g(s_\tau)`$ contains), the loss is $`\dim \ker G`$ more. $`W`$ is defined by degrees alone, so for every target state where the hypothesis holds the loss is $`\dim \ker G + \dim W`$, whatever the keystream. The pair $`(g, h)`$ accounts for one dimension of $`\ker A`$, the solution $`X(s_0)`$. Each further independent equal-or-better pair doubles the number of solutions of the linear system, and the guess-and-prune step of [Equation Solving](#equation-solving) has to choose among them using further keystream.

### Cube Attack — Superpolys over Tweakable Bits

The cube attack ([Dinur and Shamir 2009](../Bibliography.md#dinurshamir2009)) applies when some bits of $`s_0`$ are **tweakable**: set freely by the attacker, as an initialization vector (IV) is. Split the state bits into the known bits $`K`$ (every tweakable bit, at its public value) and the unknown bits $`U`$, and write $`p_t`$ for the output at keystream position $`t`$ as a polynomial in $`s_0`$.

For a **cube** $`I`$ of tweakable bits, sum $`p_t`$ over the $`2^{|I|}`$ assignments of the bits in $`I`$, holding every other bit fixed. A monomial $`x^m`$ of $`p_t`$ contributes $`x^{m \setminus I} \cdot \bigoplus_{v} \prod_{i \in m \cap I} v_i`$, and that inner sum counts the assignments with $`v_i = 1`$ on $`m \cap I`$: there are $`2^{|I| - |m \cap I|}`$, odd exactly when $`m \supseteq I`$. So the sum is

```math
S_{I,t} = \bigoplus_{m \supseteq I} x^{m \setminus I} = P_{I,t}(x),
```

the **superpoly** of $`I`$ in the [cube identity](Cube%20Equation%20Generation.md#background-the-cube-attack-identity) $`p_t = T_I \cdot P_{I,t} + Q_t`$, evaluated at the non-cube bits. With the known bits at their values, $`P_{I,t}`$ is a polynomial in $`x_U`$ alone. The offline phase computes it on a simulated register; the online phase measures $`S_{I,t}`$ on the target; each $`(I, t)`$ whose $`P_{I,t}`$ is not constant gives the equation $`P_{I,t}(x_U) = S_{I,t}`$. The known bits enter the system as the equations $`x_i = v_i`$, so the solver recovers the whole state.

**Degree bound from the monomial profile.** A profile term with per-block counts $`c`$ covers monomials drawing at most $`c_b`$ variables from block $`b`$ ([Monomial Profile Theory](../linear-complexity/Monomial%20Profile%20Theory.md#what-is-a-monomial-profile)). Let a cube draw $`k_b`$ variables from block $`b`$. A monomial of the term can contain $`T_I`$ only if $`c_b \geq k_b`$ in every block, and then $`x^{m \setminus I}`$ draws at most $`c_b - k_b`$ variables from block $`b`$. So the term contributes superpoly monomials of degree at most its **excess** $`e = \sum_b (c_b - k_b)`$, over the blocks where $`c_b > k_b`$, and the superpoly's degree is at most the largest excess among the terms containing the cube. `MonomialProfile.get_cube_candidates` forms candidates by removing one variable from one block of a profile term and returns this bound, and those blocks, with each. The comparison ranges over every block either side mentions: a containing term with variables in a block the candidate does not use contributes those variables too. A comparison restricted to the candidate's own blocks would drop $`c_b`$ for those other blocks and so understate the degree bound. The recovery described next, run over the points $`|s| \leq d`$ with too small a $`d`$, would then omit nonzero coefficients and return a wrong superpoly.

**Exact recovery up to the bound.** Evaluating $`P`$ at the indicator $`e_s`$ of a set $`s`$ of unknown bits (all other unknown bits $`0`$) sums the coefficients of the monomials inside $`s`$: $`P(e_s) = \bigoplus_{u \subseteq s} \mathrm{coef}(u)`$. [Möbius inversion](../boolean-functions/Moebius%20Inversion%20on%20the%20Bit-Subset%20Lattice.md) inverts this exactly for every $`s`$: $`\mathrm{coef}(s) = \bigoplus_{u \subseteq s} P(e_u)`$, each $`P(e_u)`$ being one cube sum. The degree bound $`d`$ is what makes the points $`|s| \leq d`$ over the target blocks' unknown bits sufficient: every coefficient outside them is zero, so the recovered coefficients are all of $`P`$.

**One-to-next chaining.** In one-to-next chaining, each block's chaining function takes its inputs from the single block immediately upstream of it; this is the arrangement `arman_template` produces, except where the upstream block is a single bit, a case the template handles separately. On CMPRs chained by `arman_template` (block sizes 7/5/3, 7/5/3/2 and 13/7/5/3, four seeds each) no candidate's cube lies outside every block its superpoly involves, at any degree. A cube taken over blocks of tweakable (IV) bits in $`K`$ therefore yields no equation on a separate block of unknown (key) bits in $`U`$. The explanation the computation suggests is the trading of degree into the next block, defined in [Weight Vectors and Their Value](../../architecture/root-counting/mesh-optimization/The%20Recursion%20and%20Weight%20Vectors.md#weight-vectors-and-their-value); the computation does not show that this is the cause. Linear candidates do occur, but their cube shares a block with its own superpoly. The library's author conjectures, from that trading of degree, that the same holds for one-to-next chaining in general: no cube lies outside every block its superpoly involves. This has not been proved; what is established is the computation on the `arman_template` configurations listed above.

## Equation Generation

Three generators produce equations from register clocking:

- **`CubeEqGenerator`** computes coefficients by a Numba-JIT cube-sum algorithm. It requires the monomial profiles in advance. Its cost per equation depends on the output's monomials and not on the internal ANFs, so the coefficient-flip model of [Cube Equation Generation](Cube%20Equation%20Generation.md#what-the-model-predicts) favors it over symbolic composition where the internal ANFs are large, as chaining makes them in a CMPR.
- **`SubstitutionEqGenerator`** composes the current per-bit equations with the feedback functions, keeping only the bits the output function uses, and discovers monomials dynamically.
- **`SymbolicEqGenerator`** composes in the opposite direction, the feedback functions with the current equations, and supports partial initialization: symbolic starting expressions, for instance when part of the key is known.

See [Components Architecture](../../architecture/cryptanalysis/Components_Architecture.md) §4 for the generator taxonomy and store compatibility.

## Equation Solving

Once enough independent equations are collected, the system is solved via:

1. **Reduction** — LU back-substitution, Gaussian elimination (RREF), or Groebner basis computation.
2. **Guess-and-prune** — Exhaustive search over unpivoted variables, pruned by checking partial solutions against additional keystream.

See [Components Architecture](../../architecture/cryptanalysis/Components_Architecture.md) §5 for the solver taxonomy and [Attack Compatibilities](../../architecture/cryptanalysis/Attack_Compatibilities.md) for per-attack solver constraints.
