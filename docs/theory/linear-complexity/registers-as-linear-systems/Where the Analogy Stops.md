# Where the Analogy Stops

Part of [Registers as Linear Systems](../Registers%20as%20Linear%20Systems.md). It uses all the earlier parts.

Transfer functions, partial fractions, minimal realizations, Berlekamp–Massey and Blahut's theorem hold for a register with the same statements and proofs as for a real system. What differs comes from three properties of $`\mathbb{F}_2`$: it is finite, so it has no notion of size; $`1 + 1 = 0`$; and a binary sequence's poles lie in an extension field, whose symmetries are not those of $`\mathbb{C}`$ over $`\mathbb{R}`$. This part takes the consequences in turn.

## No Magnitude

Suppose $`|\cdot|`$ assigns a nonnegative real number to each element of $`\overline{\mathbb{F}_2}`$, with $`|xy| = |x|\,|y|`$ and $`|x| = 0`$ only for $`x = 0`$. Each nonzero $`x`$ lies in some $`\mathbb{F}_{2^n}`$, where $`x^{2^n - 1} = 1`$, so $`|x|^{2^n-1} = 1`$ and $`|x| = 1`$. Every nonzero element has absolute value 1.

A real pole's distance from the unit circle sets how fast its mode decays or grows. Here that distance is always 0, and with it go stability, damping, gain, magnitude response and bandwidth. Boundedness holds automatically, since a binary sequence takes two values.

## Repeated Poles Lengthen the Period

Over $`\mathbb{C}`$ the modes of a pole $`p`$ of multiplicity $`m`$ are usually written $`t^k p^t`$ for $`k < m`$. They span the same space as the modes $`\binom{t+k}{k} p^t`$ of [Repeated Poles](Poles.md#repeated-poles), because $`\binom{t+k}{k}`$ is a polynomial in $`t`$ of degree $`k`$ with leading coefficient $`1/k!`$. Passing between the two needs $`1/k!`$, which does not exist mod 2. Indeed $`t^k \equiv t \pmod 2`$ for $`k \geq 1`$, so over $`\mathbb{F}_2`$ the functions $`t^k \alpha^t`$ span only two dimensions however large $`m`$ is. The binomial modes are the ones that survive.

They are periodic. By Lucas' theorem ([Lucas 1878](../../Bibliography.md#lucas1878)), $`\binom{t}{r} \equiv \prod_b \binom{t_b}{r_b} \pmod 2`$ over the binary digits $`t_b`$ and $`r_b`$. If $`r < 2^k`$, then $`r_b = 0`$ for $`b \geq k`$ and those factors are $`\binom{t_b}{0} = 1`$, so the value depends only on $`t \bmod 2^k`$; [Algebraic Normal Form](../../boolean-functions/Algebraic%20Normal%20Form.md#monomials-are-binomial-coefficients-mod-2) works through the mechanism. So a pole of period $`q`$ and multiplicity $`m \leq 2^k`$ yields modes of period dividing $`2^k q`$. Where a repeated pole on the unit circle makes a real system's output grow, here it multiplies the period by a power of 2. The smallest cases have $`\alpha = 1`$. Because $`(1 + D)^2 = 1 + D^2`$,

```math
\frac{1}{(1+D)^2} = \frac{1}{1 + D^2} = 1 + D^2 + D^4 + \cdots,
\qquad
\frac{1}{(1+D)^3} = \frac{1+D}{1 + D^4} = 1 + D + D^4 + D^5 + \cdots,
```

that is, $`1,0,1,0,\ldots`$ with period 2 and $`1,1,0,0,\ldots`$ with period 4, where $`1/(1-D)^2`$ and $`1/(1-D)^3`$ over $`\mathbb{R}`$ give $`t + 1`$ and $`(t+1)(t+2)/2`$. For the pole 1 with exact multiplicity $`m`$ the period is $`2^{\lceil \log_2 m \rceil}`$ ([Root Multiplicities — Multiplicity Brackets and the Period Staircase](../Root%20Multiplicities%20and%20Jordan%20Decomposition.md#multiplicity-brackets-and-the-period-staircase)).

The same happens when a system is driven at one of its own poles. Over $`\mathbb{R}`$, feeding an accumulator $`1/(1 - D)`$ an input with a pole of order $`m`$ at 1 gives a pole of order $`m + 1`$: a step becomes a ramp. Over $`\mathbb{F}_2`$, take a one-bit block, $`U = (1)`$, whose chaining input has only the pole 1, with exact Jordan length $`m`$. The output then has exact Jordan length $`m + 1`$ ([Root Multiplicities — The Resolvent Pushes Past the Ceiling](../Root%20Multiplicities%20and%20Jordan%20Decomposition.md#the-resolvent-pushes-past-the-ceiling)), so its period goes from $`2^{\lceil \log_2 m \rceil}`$ to $`2^{\lceil \log_2 (m+1) \rceil}`$. The two differ exactly when $`m`$ is a power of 2, and then the period doubles. The smallest case: a constant input 1 into a one-bit block started at 0 gives $`B = D/(1+D)^2 = D/(1+D^2)`$, the sequence $`0, 1, 0, 1, \ldots`$, where the real accumulator gives $`0, 1, 2, 3, \ldots`$. The increment of exactly 1 is specific to one-bit blocks: the same section shows that a block with $`U = J_2(1)`$ can add 2.

## Conjugation Is Doubling

[Poles Come in Frobenius Orbits](Poles.md#poles-come-in-frobenius-orbits) derived complex-conjugate pairs and Frobenius orbits from one argument. The correspondence is between the two symmetries; $`\Theta`$ does not carry one to the other. On the unit circle, conjugation is inversion, $`\bar p = p^{-1}`$, which negates a frequency, $`r \mapsto -r`$. Frobenius squares, and $`\Theta(\alpha^{2r}) = e^{2\pi i \cdot 2r}`$, so it doubles a frequency, $`r \mapsto 2r`$. A real signal's frequencies are closed under negation, and a binary sequence's under doubling.

In the running example the poles have labels $`\{1/7, 2/7, 4/7\}`$. Their negatives $`\{6/7, 5/7, 3/7\}`$ form the other orbit and are absent, so $`\Theta`$ carries the pole set to a set of complex tones that no real signal has. A doubling orbit $`\{2^i p/q\}`$ with $`\gcd(p, q) = 1`$ contains $`-p/q`$ exactly when $`-1 \equiv 2^i \pmod q`$ for some $`i`$, and it is then closed under negation, since negation commutes with doubling. That happens for $`q = 5`$, where $`2^2 \equiv -1`$, and not for $`q = 7`$, where the powers of 2 are $`1, 2, 4`$.

## Sums Do Not Carry Over

$`\Theta`$ preserves multiplication only. In $`\mathbb{F}_2`$, $`1 + 1 = 0`$, while $`\Theta(1) + \Theta(1) = 2`$. Which label the sum of two elements has depends on the hierarchy, as the example under [The Choice of Roots](../../foundations/roots-and-the-algebraic-closure/Exponential%20and%20Polynomial%20Forms.md#the-choice-of-roots) shows. So statements about which poles are present, and how poles multiply, transfer through $`\Theta`$; statements about amplitudes, which are added, do not.

Squaring shows the difference. Over $`\mathbb{C}`$,

```math
\bigl(e^{i\omega_1 t} + e^{i\omega_2 t}\bigr)^2 = e^{2i\omega_1 t} + 2\,e^{i(\omega_1 + \omega_2)t} + e^{2i\omega_2 t},
```

with a cross term at the sum frequency and harmonics at the doubled ones. Over $`\mathbb{F}_2`$, take the running example $`a`$, with poles $`\alpha^1, \alpha^2, \alpha^4`$ and all amplitudes 1. In $`a \cdot a`$ each candidate pole $`\alpha^{i+j}`$ with $`i \neq j`$ arises from both $`(i, j)`$ and $`(j, i)`$, so its amplitude is $`2A_iA_j = 0`$. The terms with $`i = j`$ give $`\alpha^{2i}`$, a conjugate already present. So $`a^2`$ has the poles of $`a`$, as it must, since $`a[t]^2 = a[t]`$: **squaring creates no new frequencies**. The same identity $`x^2 = x`$ on $`\mathbb{F}_2`$ is why the algebraic normal form of a Boolean function has no squared variables. New poles need products of different sequences, such as the shifts multiplied in [Products Multiply Poles](Products%20and%20Chaining.md#products-multiply-poles).

## Cancellation Is Likely

On both sides a pole leaves a sequence only when its amplitude is exactly zero, by uniqueness of the exponential form. What differs is how likely that is. For a real system whose parameters are drawn from a continuous distribution, an amplitude is exactly zero with probability 0. Over $`\mathbb{F}_2`$, a pole $`\alpha`$ whose Frobenius orbit has size $`d`$ has $`A_\alpha^{2^d} = A_{\alpha^{2^d}} = A_\alpha`$, so $`A_\alpha \in \mathbb{F}_{2^d}`$, and if $`A_\alpha`$ were uniform on that field it would be zero with probability $`2^{-d}`$: $`1/2`$ for the pole 1, $`1/4`$ for an orbit of size 2.

FRLab's lower estimate of linear complexity uses this model, after [Rueppel 1986](../../Bibliography.md#rueppel1986), as [Estimating Linear Complexity — The estimate_LC Algorithm](../root-expressions-and-lc-estimation/Estimating%20Linear%20Complexity.md#the-estimate_lc-algorithm) describes. It applies the model twice, once in the output of the chaining function and once more while the input propagates through the next block, so in the model an orbit of size $`d`$ survives with probability $`\bigl((2^d - 1)/2^d\bigr)^2`$ and is absent with probability $`1 - (1 - 2^{-d})^2 = 2^{1-d} - 2^{-2d}`$, about $`2^{1-d}`$. The code applies the factor with the class's field degree $`b`$ in place of the orbit size, which agrees when the orbit has $`b`$ elements, and multiplies the factors of a term over several fields. Full coset classes are not given even that chance: `lower()` removes the pole 1 from them through the cap $`c' = b - 1`$ (the constant term, which is the pole 1 alone, it still counts), following the observation of [Gordon et al. 2025](../../Bibliography.md#gordonetal2025) that multiplication by the identity can cancel whole sequences. These are assumptions of the estimate, not consequences of the theory above. The upper value of `estimate_LC` is a bound on the linear complexity; the lower value is not.
