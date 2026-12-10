# Linear complexity

The first page reads a linear register as a discrete-time linear system and
defines linear complexity in those terms. The rest show how the library bounds
the linear complexity of a CMPR's output, and the monomials in its ANF, without
running the register.

<!-- toctree -->
- [Registers as Linear Systems](Registers%20as%20Linear%20Systems.md): a linear
  register as a discrete-time linear system over $`\mathbb{F}_2`$: poles and the
  exponential representation, linear complexity as the order of a minimal
  realization, the finite-field Fourier transform, and where the analogy with
  real-valued systems stops holding.
- [Root Expressions and Linear Complexity Estimation](Root%20Expressions%20and%20LC%20Estimation.md):
  root expressions and coset classes, the five propositions that govern their
  arithmetic, their propagation through the blocks of a CMPR, and
  `estimate_LC`.
- [Root Multiplicities and Jordan Decomposition](Root%20Multiplicities%20and%20Jordan%20Decomposition.md):
  repeated roots in Jordan blocks, and the multiplicity data `JordanSet`
  stores.
- [Monomial Profile Theory](Monomial%20Profile%20Theory.md): upper bounds on the
  monomials in the ANF of a CMPR signal, and a statistical model of how many
  survive.
- [Resolvent Analysis](Resolvent%20Analysis.md): the resolvent matrix of a
  chained block in the D- and Z-transform conventions, and the propagation
  matrix.
