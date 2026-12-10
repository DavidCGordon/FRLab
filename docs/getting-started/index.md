# Getting Started

These pages teach FRLab by building its main pieces by hand first, in plain
Python, and then showing the library's version of the same thing. Each page
reuses what the earlier ones built, so read them in order and run the code in
one Python session. Every code block is run by the test suite
(`test/spec_tests/test_getting_started.py`), and a `#` line in a block is the
output it prints. Installation is in the [README](../../README.md#setup).

## The basics

From a single Boolean function to a chained register and an estimate of its
linear complexity.

<!-- toctree -->
- [Boolean Functions](basics/Boolean%20Functions.md): a function as Python
  code and as a graph of gates, its algebraic normal form and degree, and the
  code generated from it.
- [A Register by Hand](basics/A%20Register%20by%20Hand.md): clocking a 4-bit
  shift register by hand, then with `FeedbackFunction` and `FeedbackRegister`.
- [Working with State](basics/Working%20with%20State.md): reading, setting,
  seeding and copying the state, and continuing a run.
- [Finding the Period](basics/Finding%20the%20Period.md): the period and
  preperiod by hand, then with `period`, and when the faster unsafe search
  applies.
- [Compiling the Update](basics/Compiling%20the%20Update.md): the code behind
  the update, compiling it, what that saves, and how the update is optimized.
- [Linear Registers](basics/Linear%20Registers.md): registers built from
  polynomials: Fibonacci and Galois shift registers, and multiplication
  registers (MPRs).
- [Recovering a Register](basics/Recovering%20a%20Register.md): finding a
  register from its output by search, then with Berlekamp–Massey, and linear
  complexity.
- [Chaining Registers](basics/Chaining%20Registers.md): a CMPR by hand and with
  FRLab, its period, and estimating the linear complexity of its output.
- [Output and Saving](basics/Output%20and%20Saving.md): controlling what FRLab
  prints, and saving and loading objects.

## Cryptanalysis

Recovering a register's secret state from its output. This series builds on
the basics and uses objects from them.

<!-- toctree -->
- [Equations from a Register](cryptanalysis/Equations%20from%20a%20Register.md):
  a filter generator, and its keystream as equations in the unknown starting
  bits.
- [Solving by Linearization](cryptanalysis/Solving%20by%20Linearization.md):
  solving the equations by hand with Gaussian elimination, then with the naive
  algebraic attack.
- [Attacking a CMPR](cryptanalysis/Attacking%20a%20CMPR.md): the attack on a
  chained register, and predicting its unknowns with monomial profiles.

## Package layout

| Package | Contents |
|---------|----------|
| [`FRLab.FeedbackRegister`](../../src/FRLab/FeedbackRegister.py) | `FeedbackRegister`: seeding, clocking, running, period finding |
| [`FRLab.FeedbackFunctions`](../../src/FRLab/FeedbackFunctions/__init__.py) | `FeedbackFunction`, `MPR`, `CMPR`, `Fibonacci`, `Galois`, `FCSR`, `CrossJoin`, `TFunction` |
| [`FRLab.BooleanLogic`](../../src/FRLab/BooleanLogic/__init__.py) | Boolean functions, gates, ANF, SAT encoding, LaTeX output, chaining templates |
| [`FRLab.Tools`](../../src/FRLab/Tools/__init__.py) | Linear-complexity estimation, register synthesis, resolvents, number theory |
| [`FRLab.Cryptanalysis`](../../src/FRLab/Cryptanalysis/__init__.py) | Algebraic and cube attacks, and the equation generators, stores, annihilators and solvers they are built from |
