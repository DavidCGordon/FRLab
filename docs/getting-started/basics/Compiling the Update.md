# Compiling the Update

This page uses `fn`, the 4-bit register of
[A Register by Hand](A%20Register%20by%20Hand.md).

Every example so far passed `compiled=False`, which makes the register evaluate
each function in its feedback function node by node, in Python. That is slow.
The default path runs the update as machine code instead, and this page shows
how that code is made.

## The code behind the update

[Boolean Functions](Boolean%20Functions.md#generating-code) showed one function
written out as Python. A feedback function writes out its whole update the
same way:

```python
print("\n".join(fn.generate_python()))
# next_state[3] = ((curr_state[0] & curr_state[1]) ^ curr_state[2])
# next_state[2] = curr_state[3]
# next_state[1] = curr_state[2]
# next_state[0] = curr_state[1]
```

This is `clock_by_hand`, written by the library: every line reads the old
state, `curr_state`, and writes the new one, `next_state`, so the order of the
lines does not matter.

## Compiling

The compiled path needs that code turned into machine code first. Until then
it refuses:

```python
reg = FeedbackRegister(6, fn)
try:
    reg.clock()
except ValueError as error:
    print(error)
# Register Feedback Function is not compiled! Either set compiled = False, or compile the function
```

`fn.compile()` translates the same update, gate by gate, into the input
language of [LLVM](https://llvm.org/), the compiler framework behind clang, and
LLVM turns it into machine code for your processor. After that, `clock`, `run`
and `period` can be called without `compiled=False`:

```python
fn.compile()
print(reg.period())
# (2, 9)
reg.clock()
print(reg)
# 1011
```

The compiled update is stored on `fn`, so every register that uses `fn` can
use it. `FeedbackRegister(seed, fn, compile=True)` compiles `fn` when the
register is made, which is the usual way to write it.

## What it saves

The difference shows on a register with a long cycle. This one has 16 bits,
shifts down like `fn`, and computes its top bit as
$`s_0 \oplus s_2 \oplus s_3 \oplus s_5`$:

```python
big = FeedbackFunction([VAR(i + 1) for i in range(15)] + [XOR(VAR(0), VAR(2), VAR(3), VAR(5))])
reg = FeedbackRegister(1, big, compile=True)
print(reg.period())
# (65535, 0)
```

The taps 0, 2, 3 and 5 are chosen so that the register passes through all
$`2^{16} - 1 = 65535`$ nonzero states before it repeats;
[Linear Registers](Linear%20Registers.md) explains how such taps are found.
Without compilation the same search stops at its default limit of $`2^{14}`$
clocks and finds nothing, and with a higher limit it succeeds:

```python
print(reg.period(compiled=False))
# None
print(reg.period(compiled=False, limit=2**17))
# (65535, 0)
```

When these pages were checked, the compiled search took about 4 milliseconds
and the uncompiled one with the higher limit about 2 seconds.

`period` runs entirely in compiled code. A `for` loop over `reg.run(n)` does
not: the update is compiled, but the loop body is Python and runs once per
state, so it gains much less. Passing a buffer, as in
`reg.run(n, buffer=1024)`, makes such a loop cheaper per state without
changing the states it yields: they are then computed 1024 at a time.
[Compiled Evaluation](../../architecture/registers/Compiled%20Evaluation.md)
measures where the time goes on each path.

## In your own Numba code

When the work done at each state is your own, the loop can be compiled too,
with [Numba](https://numba.pydata.org/), a compiler for numerical Python that
FRLab already uses. Numba's decorator for this is `numba.njit`, and
`FRLab.njit` is that decorator with one compiler pass added (below): it takes
the same arguments and returns the same compiled function, so Numba's
documentation and its error messages apply to what you write. A function
decorated with either can take a register whose update is compiled, and use
`run`, `clock` and `reg[i]` on it as Python does. This function counts how
often bit 0 is 1 over a whole period of `big`:

```python
import numpy as np

import FRLab

@FRLab.njit
def ones_in_bit_0(reg, clocks):
    total = 0
    for r in reg.run(clocks):
        total += r[0]
    return total

print(ones_in_bit_0(reg, 65535))
# 32768
```

Over its period the register passes through every nonzero 16-bit state once,
and $`2^{15} = 32768`$ of those have bit 0 set. Numba compiles
`ones_in_bit_0` the first time it is called; after that, each clock costs a
few nanoseconds, where a Python loop over `reg.run(n)` spends tens of
nanoseconds per state before doing any work of its own. When the function
returns, the register holds the state the loop left it in, as it would after
the same loop in Python: here, after a whole period, its starting state.

```python
print(reg)
# 0000000000000001
```

A loop that adds something up is clearer as one expression. Numba does not
compile a generator expression, and this is the pass `FRLab.njit` adds: one
handed to `sum`, `any`, `all`, `min`, `max` or `next`, among others, is
compiled as the loop it stands for.

```python
@FRLab.njit
def ones_in_bit_0_as_a_sum(reg, clocks):
    return sum(r[0] for r in reg.run(clocks))

print(ones_in_bit_0_as_a_sum(reg, 65535))
# 32768
```

In the library's benchmarks it ran as fast as the loop above. List comprehensions work as in Python,
and `np.array([...])` over `run` fills an array directly.

`compile()` also returns the compiled update itself, which Numba code can call
on a `uint8` array of bits: `F(a, out=b)` writes the state after `a` into `b`.

```python
@FRLab.njit
def ones_in_bit_0_by_hand(F, start, clocks):
    a = start.copy()
    b = np.empty_like(a)
    total = 0
    for _ in range(clocks):
        F(a, out=b)
        a, b = b, a
        total += a[0]
    return total

F = big.compile()
print(ones_in_bit_0_by_hand(F, reg._state, 65535))
# 32768
```

The two measured about equally fast.

A Boolean function can be passed into Numba code too, and read there with
`eval`, as in Python, on a register or a state `run` yields. The register's
output at each clock, its keystream, is then one comprehension, the same one
that computes it in Python:

```python
output = XOR(VAR(0), AND(VAR(3), VAR(9)))

@FRLab.njit
def keystream(reg, f, n):
    return np.array([f.eval(r) for r in reg.run(n)], dtype=np.uint8)

in_python = [output.eval(r) for r in reg.copy().run(1000)]
print(keystream(reg, output, 1000).tolist() == in_python)
# True
```

The function is compiled as it enters Numba. Its compiled form,
`f = output.compile()`, is called the same way, `f(r)`, and on a register
holding many states at once it gives the output on every one of them, an
array of one byte per state.

The register's other methods work in Numba code as in Python: `reset()`,
`set_state()`, `int(reg)` and `period()`, which gives `(period, preperiod)`,
or None if the state does not repeat within its limit. Here, the period from
each of the first three states:

```python
@FRLab.njit
def periods_from(reg, count):
    periods = []
    for state in range(1, count + 1):
        reg.set_state(state)
        periods.append(reg.period()[0])
    return periods

print(periods_from(reg.copy(), 3))
# [65535, 65535, 65535]
```

[User Code in Numba](../../architecture/compilation/compilation-design/User%20Code%20in%20Numba.md)
describes every way to use registers, compiled updates and compiled functions
from Numba, and what `FRLab.njit` adds to `numba.njit`.

## Optimization

`compile` also simplifies the update before compiling it. Here two `AND` nodes
are built separately, so they are two different objects that happen to compute
the same thing, and the plain code computes the product twice:

```python
twice = FeedbackFunction([
    XOR(AND(VAR(0), VAR(1)), VAR(2)),
    XOR(AND(VAR(0), VAR(1)), VAR(3)),
    VAR(3),
    VAR(0),
])
print("\n".join(twice.generate_python()))
# next_state[3] = curr_state[0]
# next_state[2] = curr_state[3]
# next_state[1] = ((curr_state[0] & curr_state[1]) ^ curr_state[3])
# next_state[0] = ((curr_state[0] & curr_state[1]) ^ curr_state[2])
print("\n".join(twice.generate_python(optimize=True)))
# next_state[3] = curr_state[0]
# next_state[2] = curr_state[3]
# t0 = (curr_state[0] & curr_state[1])
# next_state[1] = (t0 ^ curr_state[3])
# next_state[0] = (t0 ^ curr_state[2])
```

The optimized code computes the product once, as `t0`. `compile()` compiles
the optimized update; `compile(optimize=False)` compiles the plain one. The
optimization changes only the generated code, never `twice.fn_list`.
[Logic Optimization](../../architecture/boolean-logic/Logic%20Optimization.md)
lists what it does.

Next: [Linear Registers](Linear%20Registers.md) builds registers from
polynomials.
