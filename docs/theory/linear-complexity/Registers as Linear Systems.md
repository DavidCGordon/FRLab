# Registers as Linear Systems

A linear feedback register is a linear time-invariant system whose signals take values in $`\mathbb{F}_2`$. Much of what a reader knows from signals and control carries over with the same proofs: the transfer function, its poles, the expansion of a response into exponential modes, the order of a minimal realization, and the discrete Fourier transform. Linear complexity is the order of a minimal realization, the Berlekamp–Massey algorithm finds that realization from a prefix of the sequence, and Blahut's theorem reads it off the Fourier transform. Where the analogy stops holding, it does so because $`\mathbb{F}_2`$ has no notion of size, because $`1 + 1 = 0`$, and because a binary sequence's poles lie in an extension field.

The parts follow that order, and each one uses the ones before it. One example runs through all of them: the 3-bit Fibonacci register with connection polynomial $`1 + D^2 + D^3`$ and seed $`1, 0, 0`$, whose output $`1, 0, 0, 1, 0, 1, 1`$ repeats with period 7.

The parts assume the D-transform and the primal/dual distinction of [Polynomial Conventions](../conventions/Polynomial%20Conventions.md#the-primaldual-framework), and the algebraic closure $`\overline{\mathbb{F}_2}`$, exponential labels and Frobenius conjugates of [Roots and the Algebraic Closure](../foundations/Roots%20and%20the%20Algebraic%20Closure.md). The later parts link into [Root Multiplicities and Jordan Decomposition](Root%20Multiplicities%20and%20Jordan%20Decomposition.md) and [Root Expressions and LC Estimation](Root%20Expressions%20and%20LC%20Estimation.md).

## Parts

<!-- toctree -->
- [Transfer Functions](registers-as-linear-systems/Transfer%20Functions.md):
  the D-transform, a register's output as $`R/P`$, the seed as an input burst, and the state-space form.
- [Poles](registers-as-linear-systems/Poles.md):
  the poles as roots of the primal polynomial, partial fractions as the Binet formula, Frobenius orbits as the counterpart of conjugate pairs, repeated poles, why every pole is a root of unity, and the map $`\Theta`$ from poles to frequencies.
- [Linear Complexity and Berlekamp–Massey](registers-as-linear-systems/Linear%20Complexity%20and%20Berlekamp-Massey.md):
  linear complexity as the number of poles left after cancellation and the order of a minimal realization; why $`2L`$ bits determine a sequence.
- [The Fourier Transform](registers-as-linear-systems/The%20Fourier%20Transform.md):
  the DFT over $`\mathbb{F}_{2^m}`$, its spectrum as the list of amplitudes, Blahut's theorem, and the count for even periods.
- [Products and Chaining](registers-as-linear-systems/Products%20and%20Chaining.md):
  how products of sequences multiply poles, coset weight and Key's bound, and the poles of a chained register.
- [Where the Analogy Stops](registers-as-linear-systems/Where%20the%20Analogy%20Stops.md):
  no magnitude; repeated poles lengthen the period instead of growing; conjugation is doubling; sums do not carry over; cancellation is likely.
