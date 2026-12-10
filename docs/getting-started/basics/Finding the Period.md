# Finding the Period

This page uses `fn`, the 4-bit register of
[A Register by Hand](A%20Register%20by%20Hand.md), and the parts of
`FeedbackRegister` shown in [Working with State](Working%20with%20State.md).

A 4-bit register has $`2^4 = 16`$ states, so among the states at
$`t = 0, 1, \ldots, 16`$ two must be equal. Each state determines the next, so
once a state comes back, everything after it repeats. The states before the
first repeated one are the *preperiod*, and the repeating stretch is the
*period*.

## By hand

Clock a copy of the register, record the time at which each state is first
seen, and stop when a state is seen twice. `int(reg)` is the state as an
integer, which serves as a dictionary key:

```python
def period_by_hand(reg):
    reg = reg.copy()
    seen = {}
    t = 0
    while int(reg) not in seen:
        seen[int(reg)] = t
        reg.clock(compiled=False)
        t += 1
    first = seen[int(reg)]
    return t - first, first

print(period_by_hand(FeedbackRegister(6, fn)))
# (2, 9)
```

The state 6 reaches a cycle of 2 states after 9 clocks: the state at $`t = 9`$
comes back at $`t = 11`$. Working on a copy leaves the register passed in
unchanged.

## With FRLab

`period` returns the same pair, `(period, preperiod)`, and leaves the register's
state as it was:

```python
reg = FeedbackRegister(6, fn)
print(reg.period(compiled=False))
# (2, 9)
print(reg)
# 0110
```

`period` is this function made cheaper. `period_by_hand` stores every state
it sees, so its memory grows with the length of the cycle. `period` uses
Brent's cycle-finding algorithm
([Brent 1980](../../theory/Bibliography.md#brent1980)), which keeps only two
states and finds both numbers by clocking.

## Bijective registers

The register here has a preperiod because two different states can have the
same successor: the states 0 and 1 (`[0, 0, 0, 0]` and `[1, 0, 0, 0]`) both
clock to 0. The old bit 0 enters the new state only through $`s_0 s_1`$, which
is 0 whenever $`s_1 = 0`$.

A register in which no two states have the same successor is *bijective*. In a bijective register every state lies on a cycle: if the
states at times $`i < j`$ are equal, then so are those at $`i - 1`$ and
$`j - 1`$, because no two states have the same successor, and stepping back
$`i`$ times shows that the starting state comes back at time $`j - i`$. So the
preperiod is always 0, and there is a cheaper test: clock until the starting
state comes back. `safe=False` does that. On a register with a preperiod, the
starting state never comes back, and the search gives up when it reaches its
limit:

```python
print(reg.period(compiled=False, safe=False, limit=100))
# None
```

With the default `safe=True`, `period` never fails that way. Each combination of
`compiled` and `safe` has a default limit on the number of clocks, chosen to
keep the search under about a minute, and returns `None` if it is reached; pass
`limit` to change it. The limits are listed in the API reference for
[`FeedbackRegister.period`](../../../src/FRLab/FeedbackRegister.py).

Next: [Compiling the Update](Compiling%20the%20Update.md) makes clocking, and so
period finding, much faster.
