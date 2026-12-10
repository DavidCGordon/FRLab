# FCSR Implementation

A feedback-with-carry shift register (FCSR) emits, one bit per clock, the 2-adic
expansion of a fraction $`p/q`$ with $`q`$ odd: $`q`$ is the register's **connection
integer**, and $`p`$ is fixed by its initial state. This document describes how
`FeedbackFunctions/FCSR.py` realizes such a fraction as a shift register: the
cell layout, why the carries are stored explicitly, how the connection integer
becomes tap positions, and which bit pattern corresponds to which fraction.

For the arithmetic this implements — the shift on numerators, which fractions
give purely periodic sequences, and the cycle structure — see
[2-adic Sequences](../../theory/2-adic-sequences/index.md).
That document is assumed here; this one describes only the realization.

<!-- toctree -->
- [Register Structure](fcsr-implementation/Register%20Structure.md): why the
  carries are stored as cells, the interleaved cell layout, how the connection
  integer becomes tap positions, what each cell computes, and the closed and
  open loop regimes.
- [The State as a Numerator](fcsr-implementation/The%20State%20as%20a%20Numerator.md):
  how a state is read as an integer $`r`$ whose negation is the numerator $`p`$,
  the one-clock identity that proves it, the top cell as a sign bit in the open
  loop, and the range of representable numerators.
- [Encoding a Fraction](fcsr-implementation/Encoding%20a%20Fraction.md): how
  `state_from_frac` builds a state from $`p/q`$, with the sizing and split for
  each sign of $`p`$, why the fraction is not reduced, and the two special cases.

## API

The class exposes one constructor, two ways of recovering a register from
observed output, the fraction-to-state encoding, and two views of the cell
functions:

```python
FCSR(diadic_complexity, q)          # d value cells, d-1 carry cells, width 2d-1
FCSR.from_seq(seq)                   # -> (state, register)
FCSR.from_reg(F, bit, num_iters)      # -> (state, register), observing one bit
FCSR.state_from_frac(num, den)      # -> (d, state)
fcsr.carries                        # the d-1 carry functions
fcsr.values                         # the paired value functions
```

`state_from_frac` takes the fraction as it is: `num` carries its own sign and
`den` is the positive connection integer. `from_seq` runs `BM_FCSR` to recover
$`p/q`$ from the observation, builds the state from it, then constructs the
register from $`q`$. `from_reg` records bit `bit` of a running `FeedbackRegister`
for `num_iters` clocks, `2*F.size + 4` when `num_iters` is not given, and
passes the recorded sequence to `from_seq`.

## Source

| | |
|---|---|
| `FeedbackFunctions/FCSR.py` | `__init__`, `state_from_frac`, `from_seq`, `from_reg`, `carries`, `values` |
| `Tools/RegisterSynthesis/fcsrSynthesis.py` | `BM_FCSR`, `FCSR_size` |
