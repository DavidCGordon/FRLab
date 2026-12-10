# A Register by Hand

This page uses `bits`, `VAR` and `g` from
[Boolean Functions](Boolean%20Functions.md).

A feedback register holds a fixed number of bits, its *state*. On each
*clock* every bit is replaced, all at once, by a Boolean function of the old
state. The register on this page has 4 bits. Bits 0, 1 and 2 take the old
values of bits 1, 2 and 3, so the contents move down one place, and bit 3 takes
the value of $`g`$ on the old bits 0, 1 and 2:

```math
s_0' = s_1, \qquad s_1' = s_2, \qquad s_2' = s_3, \qquad s_3' = s_0 s_1 \oplus s_2
```

A primed bit is the bit after the clock. A register whose bits move down one
place like this, with only the top bit computed, is a *shift register*, and the
function that computes the top bit is its *feedback*.

## By hand

Each new bit is a Boolean function of the old state, so the update is a list
of four functions, built from the nodes of the previous page: `VAR(1)` returns
the old bit 1, and so on, and the last entry is `g`. One clock evaluates every
function on the old state:

```python
update = [VAR(1), VAR(2), VAR(3), g]

def clock_by_hand(s):
    return [f.eval(s) for f in update]
```

The new state is a new list, and every function reads the old one. Writing the
bits back into `s` one at a time would go wrong: once `s[0]` had been
overwritten with `s[1]`, `g` would read the new bit 0 where it needs the old
one.

Starting from the state 6, which `bits` splits into `[0, 1, 1, 0]`, the first
six states are:

```python
state = bits(6, 4)
for t in range(6):
    print(t, state)
    state = clock_by_hand(state)
# 0 [0, 1, 1, 0]
# 1 [1, 1, 0, 1]
# 2 [1, 0, 1, 1]
# 3 [0, 1, 1, 1]
# 4 [1, 1, 1, 1]
# 5 [1, 1, 1, 0]
```

At $`t = 1`$, bits 0 to 2 are the old bits 1 to 3, `[1, 1, 0]`, and bit 3 is
$`g(0, 1, 1) = 0 \cdot 1 \oplus 1 = 1`$.

## With FRLab

The library keeps the same two pieces apart. A
[`FeedbackFunction`](../../../src/FRLab/FeedbackFunctions/FeedbackFunction.py)
is the list `update`, where entry `i` computes the new bit `i`. A
[`FeedbackRegister`](../../../src/FRLab/FeedbackRegister.py) pairs a feedback
function with a state, and its `clock` does what `clock_by_hand` does:

```python
from FRLab import FeedbackRegister
from FRLab.FeedbackFunctions import FeedbackFunction

fn = FeedbackFunction(update)
reg = FeedbackRegister(6, fn)
```

The register's size, 4, is the length of the list, and the 6 is the starting
state, split into bits the same way `bits` does it.

`reg.run(n)` clocks the register and yields it once per state, for the states
at $`t = 0`$ to $`n - 1`$. Iterating over the register gives its bits:

```python
for t, r in enumerate(reg.run(6, compiled=False)):
    print(t, [int(b) for b in r])
# 0 [0, 1, 1, 0]
# 1 [1, 1, 0, 1]
# 2 [1, 0, 1, 1]
# 3 [0, 1, 1, 1]
# 4 [1, 1, 1, 1]
# 5 [1, 1, 1, 0]
```

These are the states computed by hand. `compiled=False` makes the register
evaluate each function in `fn` directly, as `clock_by_hand` does.
[Compiling the Update](Compiling%20the%20Update.md) covers the faster path that
is the default.

The two agree for as long as you run them:

```python
state = bits(6, 4)
reg = FeedbackRegister(6, fn)
agree = True
for r in reg.run(50, compiled=False):
    agree = agree and [int(b) for b in r] == state
    state = clock_by_hand(state)
print(agree)
# True
```

`reg.clock(compiled=False)` advances the register by one clock without
yielding anything.

Next: [Working with State](Working%20with%20State.md) reads, sets and copies the
register's state.
