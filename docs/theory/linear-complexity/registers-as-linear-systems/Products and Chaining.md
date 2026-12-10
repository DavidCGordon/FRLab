# Products and Chaining

Part of [Registers as Linear Systems](../Registers%20as%20Linear%20Systems.md). It continues from [The Fourier Transform](The%20Fourier%20Transform.md).

A linear register alone has linear complexity at most its size. Nonlinear generators get more by multiplying sequences: a filter function ANDs state bits, and a CMPR feeds an AND of one block's bits into the next block. This part follows the poles through both operations. It is the theory behind root expressions, set out in full in [Root Expressions and LC Estimation](../Root%20Expressions%20and%20LC%20Estimation.md).

## Products Multiply Poles

Let $`a[t] = \sum_\alpha A_\alpha \alpha^t`$ and $`b[t] = \sum_\gamma B_\gamma \gamma^t`$. Their termwise product is

```math
(ab)[t] = \sum_{\alpha, \gamma} A_\alpha B_\gamma\, (\alpha\gamma)^t,
```

so **the poles of $`ab`$ lie among the products $`\alpha\gamma`$**. Under $`\Theta`$, $`e^{2\pi i r_1 t}\, e^{2\pi i r_2 t} = e^{2\pi i (r_1 + r_2) t}`$: multiplying two tones gives a tone at the sum frequency. Since $`\Theta`$ is a group isomorphism, the correspondence is exact as to which frequencies can appear. If $`a`$ and $`b`$ have period dividing an odd $`N`$, writing both in the basis $`\beta^{jt}`$ and collecting the terms of $`\beta^{lt}`$ gives the convolution theorem

```math
\widehat{ab}[l] = \sum_{j + k \equiv l \ (\mathrm{mod}\ N)} \hat a[j]\, \hat b[k],
```

without the factor $`1/N`$ of the complex version, since $`1/N = 1`$ here. When $`a`$ and $`b`$ have simple poles, so does $`ab`$, and $`L(ab) \leq L(a)\,L(b)`$, because there are at most that many products $`\alpha\gamma`$.

A product pole $`\delta`$ has amplitude $`\sum_{\alpha\gamma = \delta} A_\alpha B_\gamma`$, which can vanish. Two shifts of the running example show both outcomes. Let $`a`$ be the running example, with poles $`\alpha^1, \alpha^2, \alpha^4`$ and every amplitude 1, and let $`b[t] = a[t+1]`$, whose amplitudes are $`B_{\alpha^i} = \alpha^i`$. The candidate pole $`\alpha^3`$ arises from $`(\alpha, \alpha^2)`$ and $`(\alpha^2, \alpha)`$, with amplitude $`A_{\alpha}B_{\alpha^2} + A_{\alpha^2}B_{\alpha} = \alpha^2 + \alpha = \alpha^4 \neq 0`$. Directly, $`a[t]\,a[t+1]`$ is the period-7 sequence $`0,0,0,0,0,1,1`$. Its period polynomial $`D^5(1 + D)`$ vanishes at no 7th root of unity other than 1, so by Blahut's theorem its linear complexity is 6, with poles $`\alpha^1, \alpha^2, \alpha^4, \alpha^3, \alpha^5, \alpha^6`$. For $`a \cdot a`$ every cross term cancels instead; [Where the Analogy Stops](Where%20the%20Analogy%20Stops.md#sums-do-not-carry-over) works that case.

## Coset Weight Counts Factors

Let $`a`$ be an m-sequence of degree $`n`$. Its poles are the orbit $`\alpha^{2^i}`$, $`0 \leq i < n`$, of a primitive element $`\alpha`$ of $`\mathbb{F}_{2^n}`$; call them the fundamentals. Write every nonzero element of $`\mathbb{F}_{2^n}`$ as $`\alpha^k`$ with $`k \in \{1, \ldots, 2^n - 1\}`$, as [Coset Classes](../root-expressions-and-lc-estimation/Root%20Expressions%20and%20Coset%20Classes.md#coset-classes) does, so that the pole $`1 = \alpha^{2^n - 1}`$ has weight $`n`$. The fundamentals are the exponents of binary weight 1.

A shift of $`a`$ has the same poles with different amplitudes, so a product of $`d`$ shifts has its poles among the $`\alpha^k`$ with $`k`$ a sum of $`d`$ powers of 2, reduced mod $`2^n - 1`$. Such a $`k`$ has binary weight at most $`d`$, because carries and the reduction only remove ones ([The Five Root-Expression Propositions](../root-expressions-and-lc-estimation/The%20Five%20Root-Expression%20Propositions.md), Proposition 2, after [Key 1976](../../Bibliography.md#key1976)). Conversely, an exponent of weight $`w`$ is the sum of its $`w`$ binary digits, so its pole is a product of $`w`$ distinct fundamentals. So **the coset weight of a pole is the least number of fundamentals whose product is that pole**, over nonempty products: the number of tones that had to be multiplied to produce it.

Apply a filter function of degree $`d < n`$ with no constant term to the state $`a[t], \ldots, a[t+n-1]`$ of a Fibonacci register. Its output is an XOR of products of at most $`d`$ shifts. The poles of an XOR lie among those of its terms (Proposition 4 on the same page), so the output's poles have weight at most $`d`$, and counting the exponents of weight $`1, \ldots, d`$ (Proposition 1) gives Key's bound

```math
L \leq \sum_{i=1}^{d} \binom{n}{i},
```

which [Massey and Serconek 1994](../../Bibliography.md#masseyserconek1994) reprove with the DFT. The product $`a[t]\,a[t+1]`$ above attains it for $`n = 3`$ and $`d = 2`$: $`\binom{3}{1} + \binom{3}{2} = 6`$.

## Chained Registers

A CMPR block is a linear register driven by an input: $`x_{t+1} = U x_t + c_t`$, where the chaining input $`c_t`$ is a Boolean function of upstream bits. Taking transforms ([Resolvent Analysis](../Resolvent%20Analysis.md)),

```math
B(D) = (I + UD)^{-1}\bigl(D\, C(D) + x_0\bigr).
```

Its denominators are $`\det(I + UD)`$ and those of $`C(D)`$, so **a block's output poles lie among its own eigenvalues and the poles of its input**. This is the fact from linear systems that a filter's output contains only its input's frequencies and its own modes. [How Root Expressions Are Propagated](../root-expressions-and-lc-estimation/How%20Root%20Expressions%20Are%20Propagated.md) applies it block by block.

New poles therefore come only from the chaining function. Its AND gates multiply upstream sequences, so the candidate poles of a block's input are products of upstream poles. In each field, a product of $`d`$ bits has coset weight at most $`d`$ times the largest weight in that field among the bits multiplied, saturating at the field degree (Proposition 2). Upstream bits carry weight-1 poles only at the second block; further down a chain the weights compound, as in the worked example of [Estimating Linear Complexity](../root-expressions-and-lc-estimation/Estimating%20Linear%20Complexity.md). When block sizes are pairwise coprime, products of poles from different blocks are pairwise distinct, so the numbers of candidates multiply (Proposition 3). A root expression records the candidate set, and the upper value of `estimate_LC` counts it, with Jordan lengths, and capped where field degrees share a factor. That is the linear complexity if no candidate's amplitude vanishes. How often amplitudes vanish is where a register differs most from a real system; [Where the Analogy Stops](Where%20the%20Analogy%20Stops.md) takes it up, together with what happens when a block is driven at one of its own poles.
