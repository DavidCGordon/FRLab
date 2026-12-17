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

## The discrepancy of `BM_FCSR`

`BM_FCSR` keeps a fraction `num/den` whose 2-adic expansion agrees with the
terms read so far, and repairs it when a term breaks the agreement. Write
$`a_i = \sum_{j \le i} s_j 2^j`$ for the integer of the terms through $`s_i`$.
The fraction is right through term $`i`$ exactly when

```math
R(\mathrm{num}, \mathrm{den}) = a_i \,\mathrm{den} - \mathrm{num} \equiv 0 \pmod{2^{i+1}},
```

since `den` is odd and so invertible modulo $`2^{i+1}`$. It is odd throughout:
it starts at 1, and each repair, written out below, adds to an odd multiple
of the current denominator an even multiple of the previous one, $`i - m`$
being at least 1 (the loop starts at term $`m + 1`$, and $`m`$ is set to $`i`$
only at the end of step $`i`$).

There are two repairs, and `BM_FCSR` chooses between them by the sizes of the
fractions: the first when
$`\Phi(\mathrm{num}_{\mathrm{curr}}, \mathrm{den}_{\mathrm{curr}}) < 2^{i-m}\,\Phi(\mathrm{num}_{\mathrm{prev}}, \mathrm{den}_{\mathrm{prev}})`$,
the second otherwise
([Two Measures of Size](../../theory/2-adic-sequences/Two%20Measures%20of%20Size.md)).
Only the first replaces the *previous* fraction, by the current fraction as it
stood before the repair; $`m`$ is the term of the last repair of that kind, or
the position of the first 1 of the sequence if there has been none, when the
previous fraction is $`0/1`$.

Computing $`R`$ afresh is a product of an $`(i+1)`$-bit integer with `den` at
every term. The loop instead carries two quotients of it, for the current
fraction and for the previous one:

```math
r_{\mathrm{curr}} = R(\mathrm{num}_{\mathrm{curr}}, \mathrm{den}_{\mathrm{curr}}) / 2^i,
\qquad
r_{\mathrm{prev}} = R(\mathrm{num}_{\mathrm{prev}}, \mathrm{den}_{\mathrm{prev}}) / 2^m .
```

Both divisions are exact. The current fraction was right through term
$`i - 1`$, so its $`R`$ before term $`i`$ is read is a multiple of $`2^i`$. The
previous fraction was right through term $`m - 1`$ and wrong at term $`m`$, so
its $`R`$ is an odd multiple of $`2^m`$, and stays one as later terms add
multiples of $`2^{m+1}`$. Reading term $`s_i`$ adds $`s_i 2^i\,\mathrm{den}`$ to
each $`R`$, so

```math
r_{\mathrm{curr}} \leftarrow r_{\mathrm{curr}}/2 + s_i\,\mathrm{den}_{\mathrm{curr}},
\qquad
r_{\mathrm{prev}} \leftarrow r_{\mathrm{prev}} + s_i\,2^{i-m}\,\mathrm{den}_{\mathrm{prev}},
```

where $`r_{\mathrm{curr}}`$ is even before the halving, being the quotient by
$`2^{i-1}`$ of a multiple of $`2^i`$. The discrepancy at term $`i`$ is the parity
of the new $`r_{\mathrm{curr}}`$.

$`R`$ is linear in the pair (num, den), so a repair acts on the quotients as it
acts on the pair. The repair
$`(\mathrm{num}, \mathrm{den}) \leftarrow d\,(\mathrm{num}_{\mathrm{curr}}, \mathrm{den}_{\mathrm{curr}}) + 2^{i-m} (\mathrm{num}_{\mathrm{prev}}, \mathrm{den}_{\mathrm{prev}})`$
gives $`R / 2^i = d\,r_{\mathrm{curr}} + r_{\mathrm{prev}}`$, and the other repair,
$`(\mathrm{num}_{\mathrm{curr}}, \mathrm{den}_{\mathrm{curr}}) + d\,2^{i-m} (\mathrm{num}_{\mathrm{prev}}, \mathrm{den}_{\mathrm{prev}})`$,
gives $`r_{\mathrm{curr}} + d\,r_{\mathrm{prev}}`$. In both, $`d`$ is odd (`odd_round`)
and the two quotients are odd at a discrepancy, so the result is even: the
repaired fraction is right through term $`i`$. The first repair also makes the
old current fraction the previous one, with $`m = i`$ and
$`r_{\mathrm{prev}}`$ the old $`r_{\mathrm{curr}}`$.

The integers are Python's, exact at any size: on a random sequence of $`N`$
bits `num` and `den` grow to about $`N/2`$ bits each. So the register's size
and state are computed from them in integers too, by `FCSR_size` and
`state_from_frac`: a float holds an integer exactly only below $`2^{53}`$, and
a denominator of 62 bits was already enough for the float split of the
numerator, $`\lfloor |\mathrm{num}| / 3 \rfloor`$, to give a state whose output
differed from the sequence. For an integer $`x \ge 1`$,
$`\lceil \log_2 x \rceil`$ is `(x - 1).bit_length()`, and
$`\lceil \log_2(|\mathrm{num}|/3 + 1) \rceil`$ is the least $`s`$ with
$`3 \cdot 2^s \ge |\mathrm{num}| + 3`$, which is the bit length of
$`\lceil (|\mathrm{num}| + 3)/3 \rceil - 1`$.

## Source

| | |
|---|---|
| `FeedbackFunctions/FCSR.py` | `__init__`, `state_from_frac`, `from_seq`, `from_reg`, `carries`, `values` |
| `Tools/RegisterSynthesis/fcsrSynthesis.py` | `BM_FCSR`, `FCSR_size` |
