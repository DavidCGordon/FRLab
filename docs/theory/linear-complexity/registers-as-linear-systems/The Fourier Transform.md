# The Fourier Transform

Part of [Registers as Linear Systems](../Registers%20as%20Linear%20Systems.md). It continues from [Linear Complexity and Berlekamp–Massey](Linear%20Complexity%20and%20Berlekamp-Massey.md) and uses the map $`\Theta`$ of [Poles as Frequencies](Poles.md#poles-as-frequencies).

A sequence of period $`N`$ can only have poles that are $`N`$-th roots of unity, since its denominator divides $`1 + D^N`$. For odd $`N`$ the discrete Fourier transform evaluates the amplitude at each of them, so it shows at once which poles are present. Counting them gives the linear complexity, which is Blahut's theorem.

## Definition and Inversion

Let $`s`$ be purely periodic with period dividing an **odd** $`N`$. Let $`m`$ be such that $`N \mid 2^m - 1`$; the smallest such $`m`$ is $`\text{Ord}(N)`$, the multiplicative order of 2 modulo $`N`$. Because $`\mathbb{F}_{2^m}^\times`$ is cyclic of order $`2^m - 1`$, it contains an element $`\beta`$ of multiplicative order exactly $`N`$; in the hierarchy's labels, $`\beta = \alpha^{1/N}`$. With the period polynomial $`F(D) = \sum_{t < N} s[t] D^t`$, the **spectrum** of $`s`$ is

```math
\hat s[j] = \sum_{t=0}^{N-1} s[t]\, \beta^{-jt} = F(\beta^{-j}), \qquad j = 0, \ldots, N-1.
```

Under $`\Theta`$ the kernel $`\beta^{-jt}`$ maps to $`e^{-2\pi i jt/N}`$, the kernel of the usual DFT. Inversion is the usual orthogonality computation:

```math
\sum_{j=0}^{N-1} \hat s[j]\, \beta^{jt} = \sum_{u=0}^{N-1} s[u] \sum_{j=0}^{N-1} \beta^{j(t-u)} = N\, s[t] = s[t].
```

The inner sum is $`N`$ when $`t = u`$. For $`t \neq u`$ it is a geometric series $`(\beta^{(t-u)N} - 1)/(\beta^{t-u} - 1) = 0`$, because $`\beta^{t-u} \neq 1`$. And $`N \cdot 1 = 1`$ in $`\mathbb{F}_2`$ because $`N`$ is odd. So $`s[t] = \sum_j \hat s[j]\, \beta^{jt}`$: **the spectrum is the list of Binet amplitudes** $`\hat s[j] = A_{\beta^j}`$ over the $`N`$ candidate poles $`\beta^0, \ldots, \beta^{N-1}`$.

[Massey and Serconek](../../Bibliography.md#masseyserconek1996) evaluate at $`\beta^{j}`$ rather than $`\beta^{-j}`$. That replaces the index $`j`$ by $`-j`$ and changes nothing below about which entries are zero.

The field $`\mathbb{F}_{2^m}`$ can be much larger than the fields that hold the poles of the registers a sequence comes from. For a period $`N = \text{lcm}(2^{s_1} - 1, 2^{s_2} - 1)`$, the [LCM rule](../../foundations/roots-and-the-algebraic-closure/Properties%20of%20Roots.md#arithmetic-in-exponential-form) gives $`m = \text{Ord}(N) = \text{lcm}(s_1, s_2)`$, which is $`s_1 s_2`$ when $`s_1`$ and $`s_2`$ are coprime, while the poles of registers of sizes $`s_1`$ and $`s_2`$ lie in $`\mathbb{F}_{2^{s_1}}`$ and $`\mathbb{F}_{2^{s_2}}`$.

## Conjugate Symmetry

$`\hat s[2j] = \hat s[j]^2`$, with indices mod $`N`$. Squaring is additive in characteristic 2 and $`s[t]^2 = s[t]`$, so $`\hat s[j]^2 = \sum_t s[t]\, \beta^{-2jt} = \hat s[2j]`$. This is the Frobenius orbit rule of [Poles Come in Frobenius Orbits](Poles.md#poles-come-in-frobenius-orbits) in spectral form, the counterpart of the symmetry $`X[-k] = \overline{X[k]}`$ of a real signal's DFT. The entry $`\hat s[0] = F(1)`$ is the parity of one period, the amplitude of the constant mode.

## Blahut's Theorem

**Theorem** (Blahut; see [Massey and Serconek 1994](../../Bibliography.md#masseyserconek1994) and [1996](../../Bibliography.md#masseyserconek1996), Section 4). The linear complexity of $`s`$ equals the number of nonzero entries of $`\hat s`$, the Hamming weight of the spectrum.

There are two derivations, one from each of the earlier parts:

- *From the modes.* Since $`N`$ is odd, $`s`$ is a sum of exponentials $`\beta^{jt}`$ with distinct poles and amplitudes $`\hat s[j]`$. By [Root Expressions and Coset Classes](../root-expressions-and-lc-estimation/Root%20Expressions%20and%20Coset%20Classes.md), the linear complexity of such a sum is the number of nonzero amplitudes.
- *From cancellation.* $`S = F/(1 + D^N)`$, and $`1 + D^N = \prod_{j}(1 + \beta^j D)`$ is a product of $`N`$ distinct linear factors. The factor $`1 + \beta^j D`$ cancels against $`F`$ exactly when $`F(\beta^{-j}) = \hat s[j] = 0`$. The factors that survive form the denominator in lowest terms, whose degree is $`L(s)`$ by [Linear Complexity](Linear%20Complexity%20and%20Berlekamp-Massey.md#linear-complexity). The cancellation takes place in $`\mathbb{F}_{2^m}[D]`$, but the degree of the reduced denominator is the same as over $`\mathbb{F}_2`$: Euclid's algorithm computes $`\gcd(F, 1 + D^N)`$ inside $`\mathbb{F}_2[D]`$, so enlarging the field does not change it.

The second is the zero-counting argument of [Massey and Serconek 1996](../../Bibliography.md#masseyserconek1996), their Lemma 1 and Proposition 2. Neither derivation uses characteristic 2 beyond $`N \cdot 1 \neq 0`$; over $`\mathbb{C}`$, with $`\beta = e^{2\pi i/N}`$, the same theorem holds for complex sequences of period $`N`$.

**In the running example**, $`N = 7`$, $`\beta = \alpha`$ and $`F = 1 + D^3 + D^5 + D^6`$. Then $`\hat s[0] = F(1) = 0`$, and, with exponents reduced mod 7 and the powers of $`\alpha`$ listed in [The Running Example](Poles.md#the-running-example),

```math
\begin{aligned}
\hat s[1] &= F(\alpha^6) = 1 + \alpha^{4} + \alpha^{2} + \alpha = 1, \\
\hat s[3] &= F(\alpha^4) = 1 + \alpha^{5} + \alpha^{6} + \alpha^{3} = 0.
\end{aligned}
```

Conjugate symmetry fills in the rest: $`\hat s = (0, 1, 1, 0, 1, 0, 0)`$, of weight $`3 = L(s)`$, supported on $`\{1, 2, 4\}`$, the poles $`\alpha, \alpha^2, \alpha^4`$ that partial fractions found.

## Even Periods

Every element of $`\overline{\mathbb{F}_2}^\times`$ has odd order, so for even $`N`$ there is no $`\beta`$ of order $`N`$ and the transform above does not exist. Write $`N = n\, 2^v`$ with $`n`$ odd and let $`\beta`$ have order $`n`$. In characteristic 2,

```math
1 + D^N = (1 + D^n)^{2^v} = \prod_{j=0}^{n-1} (1 + \beta^j D)^{2^v},
```

so every candidate pole has multiplicity $`2^v`$. (Conversely, a sequence of odd period has only simple poles, since $`P \mid 1 + D^N`$ and the factors of $`1 + D^N`$ are then distinct; a repeated pole forces an even period.) Let $`\mu_j`$ be the multiplicity of $`\beta^{-j}`$ as a zero of $`F`$, that is, the largest power of $`1 + \beta^j D`$ dividing $`F`$. Then $`\gcd(F, 1 + D^N) = \prod_j (1 + \beta^j D)^{\min(\mu_j, 2^v)}`$, and the denominator of $`S = F/(1 + D^N)`$ in lowest terms has degree

```math
L(s) = \sum_{j=0}^{n-1} \bigl(2^v - \min(\mu_j,\, 2^v)\bigr),
```

where, as for odd $`N`$, the gcd and so the count are the same over $`\mathbb{F}_2`$ as over $`\mathbb{F}_{2^m}`$. For odd $`N`$ ($`v = 0`$) the summand is 1 when $`\hat s[j] \neq 0`$ and 0 otherwise, which is Blahut's theorem. [Massey and Serconek 1996](../../Bibliography.md#masseyserconek1996) read $`\mu_j`$ off Hasse derivatives, $`F^{[k]}(D) = \sum_i \binom{i}{k} f_i D^{i-k}`$ for $`F = \sum_i f_i D^i`$ (their Theorem 3), and assemble their values at the $`n`$-th roots of unity into a generalized DFT. Their Günther weight of that transform (Definition 8) is the sum above, and its equality with $`L(s)`$ is their Theorem 9, the Günther–Blahut theorem. They use the case $`N = 2^v`$, where $`n = 1`$ and the only candidate pole is 1, to prove the Games–Chan algorithm. For example, $`1, 1, 0, 0`$ has $`N = 4`$ and $`F = 1 + D`$, so $`\mu_0 = 1`$ and $`L = 4 - 1 = 3`$.

The next part, [Products and Chaining](Products%20and%20Chaining.md), multiplies sequences, which on spectra is a convolution.
