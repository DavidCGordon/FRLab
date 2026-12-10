# Chaining Registers

This page uses `times_x` and `MPR` from [Linear Registers](Linear%20Registers.md)
and `berlekamp_massey` from [Recovering a Register](Recovering%20a%20Register.md).

A single linear register is easy to recover from its output. A CMPR (composite
Mersenne product register) makes a larger register out of several MPRs, called
its *blocks*, and adds nonlinear *chaining*: functions of one block's bits that
are XORed into the update of another block.

## By hand

This register has 8 bits. Bits 3 to 7 are a 5-bit MPR with
$`P = 1 + x^3 + x^5`$, the one on the earlier pages. Bits 0 to 2 are a 3-bit
MPR with $`1 + x + x^3`$. The chaining XORs the product $`s_3 s_4`$ of the two
lowest bits of the 5-bit block into the new bit 0.

Each block's update comes from `times_x`. The 3-bit block keeps bits 0 to 2,
so its three functions are used as they are. The 5-bit block moves up to
bits 3 to 7, so each of its functions has to read bits 3 places higher:
`shift_indices(3)` returns a copy of a function with every `VAR(i)` replaced by
`VAR(i + 3)`. The chaining is one more XOR on the new bit 0:

```python
low = times_x([1, 1, 0, 1])
high = times_x([1, 0, 0, 1, 0, 1])
chained_by_hand = FeedbackFunction(
    [XOR(low[0], AND(VAR(3), VAR(4))), low[1], low[2]]
    + [f.shift_indices(3) for f in high]
)
```

`low[0]` is entry 0 of the feedback function `low`, the function computing its
new bit 0.

## With FRLab

[`CMPR`](../../../src/FRLab/FeedbackFunctions/CMPR.py) takes the blocks from
the highest bits down: the first MPR in the list gets the highest bits.
`generate_chaining` takes a function that receives the CMPR and returns the
chaining, as a dictionary from a bit to the function XORed into its update:

```python
from FRLab.FeedbackFunctions import CMPR

chained = CMPR([MPR(5, [1, 0, 0, 1, 0, 1]), MPR(3, [1, 1, 0, 1])])
chained.generate_chaining(lambda cmpr: {0: AND(VAR(3), VAR(4))})
print(chained.blocks)
# [[3, 4, 5, 6, 7], [0, 1, 2]]
```

`blocks` lists each block's bits in the same order, first block first. From
every one of the 256 states, the CMPR and the register built by hand go
through the same states:

```python
agree = all(
    [int(r) for r in FeedbackRegister(start, chained).run(40, compiled=False)]
    == [int(r) for r in FeedbackRegister(start, chained_by_hand).run(40, compiled=False)]
    for start in range(256)
)
print(agree)
# True
```

CMPR chaining is meant to flow one way: from a block to the blocks after it in
`blocks`, never back. Here the 5-bit block drives the 3-bit block, and nothing
reads the 3-bit block except itself.
[Notation and Terminology](../../theory/conventions/Notation%20and%20Terminology.md#cmpr-block-ordering-and-t-functions)
states the convention. `generate_chaining` does not check it, but the estimate
below does: given chaining from a later block into an earlier one, it raises a
`ValueError`.

Writing chaining by hand suits small examples. The templates in
[`ChainingGeneration`](../../../src/FRLab/BooleanLogic/ChainingGeneration/__init__.py)
build random chaining of a chosen shape, for example
`chained.generate_chaining(arman_template(max_and=2))`. They draw from both
`random` and `numpy.random`, so seed both to repeat a result.

## The period

The 5-bit block ignores the 3-bit block and repeats every 31 clocks. On its own
the 3-bit block would repeat every 7. From the state `0b10100101`, the chained
register repeats every $`217 = 31 \times 7`$ clocks:

```python
reg = FeedbackRegister(0b10100101, chained, compile=True)
print(reg.period())
# (217, 0)
```

That is not true of every state. Counting how many of the 256 states have each
period:

```python
from collections import Counter

periods = Counter(FeedbackRegister(start, chained, compile=True).period() for start in range(256))
print(sorted(periods.items()))
# [((1, 0), 1), ((7, 0), 7), ((31, 0), 31), ((217, 0), 217)]
```

Every preperiod is 0, and a cycle of length $`k`$ holds $`k`$ states of period
$`k`$, so the 256 states form exactly four cycles, of lengths 217, 31, 7 and 1.
The state 0 is the cycle of length 1. While the 5-bit block is 0, the product
$`s_3 s_4`$ is 0 and the 3-bit block runs on its own, which gives the cycle of
length 7. The other 248 states split into a cycle of 217 and one of 31.

## How complex is the output

The output of bit 0 has linear complexity 18, more than twice the register's
8 bits:

```python
out0 = [int(r[0]) for r in FeedbackRegister(0b10100101, chained, compile=True).run(200)]
print(berlekamp_massey(out0)[0])
# 18
```

Measuring it needed 200 bits of output. `estimate_LC` predicts it from the
structure alone, without running the register, which is what makes it usable on
registers far too large to run through a cycle:

```python
print(chained.estimate_LC(0))
# (16.3740234375, 18)
```

The second number, 18, is an upper bound: it counts the roots the output can
contain, the 3 roots of the 3-bit block's own polynomial and at most 15 more
brought in by the product $`s_3 s_4`$. The first is a statistical estimate,
not a bound
([Estimating Linear Complexity](../../theory/linear-complexity/root-expressions-and-lc-estimation/Estimating%20Linear%20Complexity.md#the-estimate_lc-algorithm)
describes it). [Root Expressions and LC Estimation](../../theory/linear-complexity/Root%20Expressions%20and%20LC%20Estimation.md)
explains both. The bits of the 5-bit block are untouched by the chaining, and
their estimate is that block's size:

```python
print(chained.estimate_LC(3))
# (5, 5)
```

Next: [Output and Saving](Output%20and%20Saving.md) shows what FRLab reports
while it works, and how to save a register.
