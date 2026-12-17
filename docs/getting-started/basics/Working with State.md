# Working with State

This page uses `fn` from [A Register by Hand](A%20Register%20by%20Hand.md): the
4-bit shift register with feedback $`s_0 s_1 \oplus s_2`$.

## Reading the state

A register prints as a binary number, with the highest bit first, and converts
to the integer it was seeded with:

```python
reg = FeedbackRegister(6, fn)
print(reg, int(reg), len(reg))
# 0110 6 4
```

That is the reverse of the list order used so far. The list `[0, 1, 1, 0]`
starts with bit 0 and the string `0110` ends with it; for this state the two
read the same, but for the state 11, the list is `[1, 1, 0, 1]` and the string
is `1011`.

Indexing reads single bits or slices. A single bit is a Python `int`. A
slice is a NumPy array, and it is a copy, so changing it does not change the
register:

```python
print(reg[0], reg[1], reg[1:3])
# 0 1 [1 1]
```

## Setting the state

`reg[i] = v` sets one bit, and `set_state` replaces the whole state. Both take
the same forms as the constructor: an integer, or a list of bits with bit 0
first.

```python
reg[3] = 1
print(reg)
# 1110
reg.set_state([1, 0, 1, 1])
print(reg)
# 1101
```

A register also remembers a *seed*: the state it was created with, which
`reset` restores. `seed` changes what is remembered without changing the
current state:

```python
reg.reset()
print(reg)
# 0110
reg.seed(9)
print(reg)
# 0110
reg.reset()
print(reg)
# 1001
```

A state that does not fit is an error:

```python
try:
    reg.set_state(16)
except ValueError as error:
    print(error)
# State 16 outside register capacity
```

## Continuing a run

`run(n)` yields the states at $`t = 0`$ to $`n - 1`$ and leaves the register at
$`t = n`$, which it did not yield. A second `run` starts from there, so two runs
of 3 cover the same states as one run of 6, with none repeated or missed:

```python
reg.set_state(6)
print([str(r) for r in reg.run(3, compiled=False)])
# ['0110', '1011', '1101']
print([str(r) for r in reg.run(3, compiled=False)])
# ['1110', '1111', '0111']
print(reg)
# 0011
```

These are the states of [A Register by Hand](A%20Register%20by%20Hand.md),
written high bit first.

## Copies

Every value `run` yields is the same register object, changed in place. To keep
a state, convert it (`str(r)`, `int(r)`) or copy the register. `copy` makes an
independent register, with its own state and its own copy of the feedback
function:

```python
saved = reg.copy()
reg.clock(compiled=False)
print(reg, saved)
# 1001 0011
```

Next: [Finding the Period](Finding%20the%20Period.md) asks when the states start
to repeat.
