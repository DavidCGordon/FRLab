# Recovering a Register

This page uses `bits` and `g` from [Boolean Functions](Boolean%20Functions.md),
and `out`, `lin`, `Fibonacci` and `mpr` from
[Linear Registers](Linear%20Registers.md): `out` is 30 bits of output of the
linear shift register `lin`.

[Linear Registers](Linear%20Registers.md) went from a polynomial to a register
and its output. This page goes back: given only the output, find a register
that produces it.

## By hand

A 4-bit linear shift register is `Fibonacci(4, c)` for a coefficient list
`c = [1, c1, c2, c3, c4]`, and there are only 16 choices of `c1` to `c4`. A
shift register outputs its bits in order, so whatever `c` is, the starting
state that could have produced `out` is its first 4 bits. Build each candidate
register from that state and keep the ones whose output is `out`:

```python
matches = []
for k in range(16):
    c = [1] + bits(k, 4)
    candidate = FeedbackRegister(out[:4], Fibonacci(4, c))
    if [int(r[0]) for r in candidate.run(30, compiled=False)] == out:
        matches.append(c)
print(matches)
# [[1, 0, 0, 1, 1]]
```

Only the polynomial of `lin` fits.

This search tries $`2^n`$ rules for an $`n`$-bit register, which is already
65536 for the register `big`, and it needs $`n`$ given in advance.

## With FRLab

The Berlekamp–Massey algorithm (Massey, 1969) finds the shortest rule
directly, in time proportional to the square of the length of the sequence.
[`berlekamp_massey`](../../../src/FRLab/Tools/RegisterSynthesis/lfsrSynthesis.py)
returns the rule's length and its coefficients:

```python
from FRLab.Tools.RegisterSynthesis.lfsrSynthesis import berlekamp_massey

length, coefficients = berlekamp_massey(out)
print(length, [int(c) for c in coefficients])
# 4 [1, 0, 0, 1, 1]
```

The length of the shortest rule is the sequence's *linear complexity* $`L`$:
the size of the smallest linear shift register that outputs it. Once the
sequence has at least $`2L`$ bits, the shortest rule is unique, and
Berlekamp–Massey finds it. Here that is 8 bits, and 7 are not enough:

```python
print([int(c) for c in berlekamp_massey(out[:8])[1]])
# [1, 0, 0, 1, 1]
print([int(c) for c in berlekamp_massey(out[:7])[1]])
# [1, 0, 0, 0, 1]
```

`Fibonacci.from_seq` runs the algorithm and builds the register, returning the
starting state and the register together:

```python
seed, recovered = Fibonacci.from_seq(out)
print(recovered.primitive_polynomial)
# [1, 0, 0, 1, 1]
print([int(r[0]) for r in FeedbackRegister(seed, recovered).run(30, compiled=False)] == out)
# True
```

The output of an MPR is recovered the same way. For `mpr`, multiplication by
$`x`$ modulo $`P = 1 + x^3 + x^5`$, the rule is $`1 + x^2 + x^5`$, the
polynomial $`P`$ with its coefficients reversed; the reason is set out in
[Polynomial Conventions](../../theory/conventions/Polynomial%20Conventions.md):

```python
mpr_out = [int(r[0]) for r in FeedbackRegister(1, mpr).run(100, compiled=False)]
length, coefficients = berlekamp_massey(mpr_out)
print(length, [int(c) for c in coefficients])
# 5 [1, 0, 1, 0, 0, 1]
```

## Nonlinear output

Every periodic sequence has a linear complexity, including the output of a
nonlinear function. Feeding the bits 0, 1 and 2 of `mpr` into `g` gives a
sequence whose shortest linear register has 15 bits, three times the size of
the register that made it:

```python
filtered = [g.eval(r) for r in FeedbackRegister(1, mpr).run(100, compiled=False)]
print(berlekamp_massey(filtered)[0])
# 15
```

A sequence of linear complexity $`L`$ can be reproduced from $`2L`$ of its
bits, so a keystream generator needs a high one, and a nonlinear function can
raise it far above the size of the register it reads. Predicting the linear complexity of a
nonlinear construction without generating it is the subject of
[Chaining Registers](Chaining%20Registers.md#how-complex-is-the-output).

`Fibonacci.from_seq(seq, nonlinear=True)` fits a shift register with nonlinear
feedback instead, and
[`FCSR.from_seq`](../../../src/FRLab/FeedbackFunctions/FCSR.py) fits a feedback
with carry shift register.

Next: [Chaining Registers](Chaining%20Registers.md) connects MPRs into one
larger register.
