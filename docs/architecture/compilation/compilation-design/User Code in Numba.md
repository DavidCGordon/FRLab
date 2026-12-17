# User Code in Numba

This part of [Compilation Design](../Compilation%20Design.md) describes how a
user's own numba code calls FRLab's compiled kernels, so that an experiment's
analysis of each clock runs as compiled code rather than in Python. The
handles' numba types are **implemented**, in `Compilation/NumbaTypes.py`, and
so is the register's, in `Compilation/NumbaRegister.py`; both work under
plain `numba.njit`. Generator expressions are **implemented** in
`Compilation/NumbaComprehensions.py`, as a compiler pass that
[`FRLab.njit`](#the-decorator), numba's decorator with that pass added, runs.
The helpers below are **proposed**, pending the author's sign-off, and not
built. It uses the handles of
[Interface Changes](Interface%20Changes.md) and Table 3 of
[Measurements](Measurements.md#calling-an-llvmlite-kernel-from-numba).

## The goal

In the author's words, the aim is to make it easy to get nearly anything
written with a combination of Python, FRLab, galois and numpy competitive with
decently written C, and better than naive C.

The slow part of many experiments is not the clocking but Python looking at
each clock. A Python loop over `run()` costs 50 to 66 ns per state with an
empty body ([Compiled Evaluation](../../registers/Compiled%20Evaluation.md)
§2), and every operation of analysis in its body adds Python's cost. A numba
loop that clocks `cmpr_61`, swaps the two buffers and adds one cell of each
state to a counter runs at 13.7 ns per clock (below), with the analysis
included. Buffered `run()` makes each return to Python cheaper
([Interface Changes](Interface%20Changes.md#returning-to-python-less-often));
this part removes the return.

## What numba compiles

`numba.njit` compiles a Python function in **nopython mode**: numba infers a
**numba type** for every value the function touches (an integer of a given
width, a float, a numpy array of a given element type and number of
dimensions, a tuple of typed values, ...) and generates machine code that
handles only values of those types, with no Python object in between. Only
values it can type can enter such a function: numpy arrays, numbers, tuples,
and numba's own typed list and dictionary (`numba.typed.List`,
`numba.typed.Dict`), among others, but not arbitrary Python objects. A type for
a new kind of object can be added through numba's public extension API,
`numba.extending`.

The examples on this page are written with `FRLab.njit`
([The decorator](#the-decorator)). Every one that has no generator
expression in it compiles under `numba.njit` as well.

## Handles inside numba

**Implemented.** The handles `CompiledUpdate` and `CompiledFunction` each have
a numba type, built with numba's public extension API: registered with
`typeof_impl`, so that numba recognizes a handle passed as an argument; a data
model holding the kernel's address and the length of the states it reads,
copied from the Python object at the call; and typing and lowering for
calling the handle, with and without `out=`, under the shape rule of
[Interface Changes](Interface%20Changes.md#calls-by-array-shape). A user passes
`fn._compiled`, or a `BooleanFunction`'s `_compiled`, into their own
`@numba.njit` function and calls it there. Inside numba the call goes straight
to the kernel's machine code through its address, with no Python in between.
The calls make the checks Python's calls make: a state of the wrong length, an
`out` of the wrong shape or overlapping the input raises `ValueError`, and an
array of another dtype is rejected when the user's function compiles. A batch
given as a two-dimensional array is evaluated row by row with the byte
kernel; a batch register is evaluated on its blocks with the bit-sliced
kernel, which the handle carries in
([A function of a register](#a-function-of-a-register)).

For example, counting the ones in cell 0 of every state:

```python
import numpy as np

import FRLab

@FRLab.njit
def ones_in_cell_0(F, start, clocks):
    a = start.copy()
    b = np.empty_like(a)
    total = 0
    for _ in range(clocks):
        F(a, out=b)          # one clock, written into b
        a, b = b, a
        total += a[0]        # the analysis of each state
    return total

ones_in_cell_0(fn._compiled, reg._state, 10**8)
```

**What it costs.** This loop on `cmpr_61` ran at 13.7 ns per clock, against
13.4 ns for the same loop calling the kernel by hand through `Drivers`'
intrinsic, and 13.5 ns for the probe of
[Table 3](Measurements.md#calling-an-llvmlite-kernel-from-numba), where the
kernel was a constant of the function. That parity depends on how the call on
one state is compiled. Written as a numba function and called from the user's,
it cost 26.6 to 30 ns per clock, even marked for inlining: numba increments
and decrements the reference counts of the arrays passed to a function it
compiles separately, two atomic operations each per call. So that call is
emitted straight into the user's function as a few comparisons and the call
through the address, and only the calls that allocate a result or loop over a
batch, where that cost is outweighed, are numba functions. The benchmark
`registers.user_njit_loop` measures this loop on five registers, at 2.9 ns
(`fibonacci_32`) to 13.7 ns (`cmpr_61`) per state on the machine of
[Measurements](Measurements.md), measured 2026-12-11.

One compiled user function serves every handle, since the address is data and
not part of the compiled code; a function compiled with `cache=True` was
loaded from numba's cache, and gave the right result, in a later process with
a different register.

## Registers inside numba

**Implemented.** A `FeedbackRegister` whose feedback function is compiled can
be passed into an njit function, and used there as in Python: `reg.clock()`,
`for r in reg.run(n)` and `reg.run()` (until the loop breaks), `reg[i]` and
`reg[i] = v` for an integer `i` (negative counting from the end),
`for bit in reg`, `len(reg)` and `reg.size`, and the methods `period()`, `reset()`, `set_state()` and
`int(reg)` ([below](#the-registers-methods)); a batch is passed in as well
([below](#a-batch-inside-numba)). The same loop as above:

```python
@FRLab.njit
def ones_in_cell_0(reg, clocks):
    total = 0
    for r in reg.run(clocks):
        total += r[0]
    return total
```

When the function returns, the Python register holds the state the numba code
left it in, as if Python had made the same calls; `run(n)` yields `n` states
and clocks `n` times, and breaking out after `k` states has clocked `k - 1`
times, both as in Python. Returning the register returns the object passed in.

**A bit is an integer.** `reg[i]`, and each bit `for bit in reg` yields, is a
Python `int` in Python and an `int64` inside numba, not the `uint8` the state
is stored as. Arithmetic on bits therefore gives the same values in both, and
the values of arithmetic on integers: the sum of 300 cells that hold 1 is 300,
and `reg[0] - reg[1]` is $`-1`$ when the cells hold 0 and 1. On `uint8` values
NumPy keeps the width, so the first is 44 in Python; numba subtracts two
`uint8` values as unsigned 64-bit integers, so the second is
$`2^{64} - 1`$ there. A value read back from the function is an `int` either
way, since numba returns its integers as Python's. Iterating reads the cells
as the loop reaches them, where Python's `for bit in reg` reads the state as
it was when the loop began; the two differ only for a loop that writes or
clocks the register it is iterating. On a batch, `for state in reg` yields
each state as a `uint8` array, a copy, as `reg[j]` is.

In Python the change makes reads faster: `reg[i]` takes 56.8 ns as an `int`
against 59.8 ns as a `uint8` scalar, `a ^ b & c` on three bits 18.1 against
35.6 ns, the sum of 64 bits 168 against 866 ns, and iterating 64 bits 333
against 1,120 ns (Python 3.15, numpy 2; 2026-12-13). Inside numba it costs
nothing where a bit is used or stored into a `uint8` array, since the bit is
held in a machine register either way: the benchmarks of
[What it costs](#a-function-of-a-register) measured the same before and after.
It costs where the bits themselves are collected without naming a type: a
list comprehension of bits holds 8 bytes for each, and took 13.1 ns per item
against 8.7 ns as `uint8`; `np.array([...])` of them took 2.64 ns per item,
against 1.94 ns with `dtype=np.uint8`, which is the form to write for a
keystream.

**How the state gets back.** A register clocks by writing the next state into
its spare buffer and swapping the two
([Compiled Evaluation](../../registers/Compiled%20Evaluation.md) §2). numba
cannot change the attributes of a Python object it was passed, so inside numba
the register holds both arrays and a one-byte flag saying which of them holds
the current state; a clock writes into the other one and flips the flag. As
the call returns, numba runs a `reflect` step for each argument (the step
with which it writes a list's changes back), and there, if the flag is set,
the Python register's `_state` and `_prev_state` references are swapped, as
its own `clock()` swaps them, and the flag cleared. This also runs when the
function raises. The flag is allocated rather than kept on the stack, so that
nothing copied from the register can outlive it.

**What it costs.** Nothing measurable beyond the kernel. Copying the next state
back into one array, the simpler design, measured 8.8 ns per clock against
2.9 ns for swapping buffers on `fibonacci_32`, and 25.3 against 13.7 ns on
`cmpr_61`. `run` yields a *view* of the register, the same pointers held
without reference counts: yielding the register itself made numba count the
references of its arrays on every state, about 20 ns per state. The iterator
holds the register, and with it the memory the view points into, until the
loop ends; a view cannot be returned to Python. The benchmarks
`registers.njit_register_clock` and `registers.njit_register_run` run the loop
of `registers.user_njit_loop`, which calls the byte kernel through a handle,
through the register. On the registers held as bytes they measured the same as
it: 53.0 and 53.2 ms for 10,000,000 states of `cmpr_23` against 53.2 ms, and
86.2 and 89.1 ms of `fcsr_24` against 86.6 ms. The registers held packed
([below](#how-the-state-is-held)) were faster: 10.6 ms against 28.2 ms on
`fibonacci_32`, 10.6 and 10.8 ms against 114.5 ms on `tfunction_32`, and 123.1
and 124.0 ms against 132.8 ms on `cmpr_61` (2026-12-13).

**What is checked.** Passing the register in checks, in Python, that its
feedback function is compiled and that both of its arrays are contiguous
`uint8` arrays of the size the update was compiled for, so no call inside
needs a check of its own. `reg[i]` checks `i` against the size.

**Limits.** A register cannot be used in a numba generator function, and doing
so raises when it compiles: the generator outlives the call that creates it,
and the swap would be made before it had clocked. A generator that only passes
the register on to another function is not caught. A register passed twice to
one call becomes two registers inside: held as bytes, they share the same
arrays, each with a flag of its own; held packed
([below](#how-the-state-is-held)), each holds a copy, and the Python register
is left with the state of the one handed back last. `reg.copy()` and
`str(reg)` are not available inside numba.

### How the state is held

**Implemented.** Most families report facts about their update, from which
`Compilation/Packed.py` builds the update on the *packed layout*: a state of
$`n`$ bits is $`\lceil n/64 \rceil`$ words, cell $`i`$ at bit $`i \bmod 64`$
of word $`\lfloor i/64 \rfloor`$, and a clock computes the words from the
facts and XORs in a residue of gates for the bits the facts leave out
([Strategies for Linear Registers](Strategies%20for%20Linear%20Registers.md#facts-and-the-residue)).
Python's `period()` already searches on it. Inside numba, a register of one
state is held packed when its packed kernel clocks faster than its byte
kernel, and as bytes otherwise. The two compute the same states, so the
choice decides only the speed, and `numba.typeof` names it:
`FeedbackRegister(packed)` or `FeedbackRegister`.

The choice is measured, once for each compiled update, the first time a
register of it enters numba (`CompiledUpdate.clocks_packed`). Both kernels
are called through their addresses, as a user's loop calls them, for 4,096
clocks from the same random state, and the faster of the best of three runs
wins. That took 17 to 31 ms. It is measured because an estimate from counts,
the gates of the residue against the bytes of a state, did not predict which
was faster: on the CMPRs of the benchmarks the two layouts are within 15% of
each other, the packed one slower on `cmpr_23` (6.10 against 5.36 ns per
clock) and faster on `cmpr_61`.

Held packed, the state is packed into words of its own as the register is
passed in. On return, if numba clocked or wrote it, it is unpacked back into
the Python register's bytes, with the state before the last clock in
`_prev_state`, as a clock in Python leaves it. `reg[i]` reads and writes bit
$`i \bmod 64`$ of word $`\lfloor i/64 \rfloor`$. A compiled Boolean function
reads a packed state with a kernel of its own, compiled from the same lowered
program with each input loaded from its word
(`Backends/LLVM.packed_function_ir`); a function compiled with the numba
backend has none, and copies the state's bits out into bytes to read it.

The packing is code emitted into the step that takes the register in, and the
unpacking into the step that hands it back, with the two buffers of words
allocated beside the flag. Done instead by Python calls, packing and
unpacking had added 1.8 to 4 µs to every call of the user's function, which
then cost 3.5 to 5.8 µs to enter and leave on `fibonacci_32` and `cmpr_61`,
against 1.7 to 1.9 µs held as bytes. Emitted, a register held packed costs
what one held as bytes costs to pass in, 1.7 to 1.8 µs.

**What it costs.** On `fibonacci_32` and `tfunction_32` a clock packed costs
1.06 ns (`registers.njit_register_run`), against 2.8 and 11.4 ns for the same
loop on bytes (`registers.user_njit_loop`): the shift is one word shifted, and
the counter one word incremented, where bytes need a carry passed along the
cells.

### The register's methods

**Implemented.** `reset()`, `set_state(state)`,
`period(compiled=True, safe=True, limit=None)` and `int(reg)` are Python's,
with Python's results, on a register or a state `run` yields:

- `period()` runs the searches Python's `period()` runs, on a copy of the
  current state: Brent's when `safe`, the first return otherwise, on the
  packed form when the update has one and on bytes when not, and on the
  blocks for a batch. The limit defaults as in Python: $`2^{25}`$ when safe
  and $`2^{26}`$ when not, $`2^{14}`$ and $`2^{16}`$ with `compiled=False`,
  and $`2^{25}`$ (or $`2^{14}`$) for a batch. Inside numba the search is
  compiled either way, so `compiled` chooses only that default. The result
  is None, or `(period, preperiod)` as two `int64`s. The register is left
  where it was.
- `set_state(state)` takes an integer, whose bit $`i`$ is cell $`i`$, or a
  one-dimensional array or list of bits of any integer or bool type, for one
  state; and a two-dimensional array, one state per row, for a batch. As in
  Python, an integer outside $`[0, 2^n)`$ or bits of another length raise
  `ValueError`, and the state is left as it was.
- `reset()` sets the state to the seed. The register carries its seed into
  numba as bytes, one state or a batch's states one per row.
- `int(reg)` is the state as an `int64`, cell $`i`$ the bit of $`2^i`$, as
  Python's `int(reg)` reads it.

Some of what Python allows changes the register's numba type, which is fixed
when the user's function compiles, and so is left to Python: `set_state` with
a batch on a register of one state, or with another number of states on a
batch, and `reset()` to a seed of another shape, raise `ValueError` (or fail
to compile, where the types alone show it). numba's integers have 64 bits, so
`int(reg)` raises `OverflowError` on a register of more than 63 bits; Python's
`int` has no bound. On a batch, `int(reg)` fails to compile, as Python's
raises `TypeError`.

`period()` returns an optional tuple, and its natural use is `p[0]` once `p`
is known not to be None. numba types an index of an optional tuple as an
index of the tuple, but has no code for it, and fails while compiling. FRLab
adds that code: the optional is unwrapped as numba unwraps one everywhere
else, raising `TypeError` if it is None, and then indexed. Only an index
numba could not compile before reaches it.

**What it costs.** `int(r)` on a packed state is word 0 with the bits past
the size masked off, and costs nothing measurable: a loop adding up `int(r)`
over `run` on `fibonacci_32` and `tfunction_32` took 1.23 to 1.24 ns per
state, the same as one adding up `r[0]`. On bytes it gathers eight cells at a
time: with byte $`j`$ of a word holding cell $`j`$, multiplying by
$`\sum_{j=0}^{7} 2^{56-7j}`$ moves cell $`j`$ to bit $`56+j`$, and no two
other partial products meet or carry into bits 56 to 63, so the top byte holds
the eight cells. That cost 4.4 ns more than reading a cell on `cmpr_23` (23
bits), against 9.0 ns more for a loop over the cells, and 8.4 ns more on
`fcsr_24` (47 bits). `set_state` and `reset` cost a pass over the state.
`period()` costs Python's search without Python's call: 2,000 searches of at
most 1,000 clocks, each from a state set with `set_state`, took 3.3 to 49.0
ms on the five registers of `registers.user_njit_loop` in a numba loop
(`registers.njit_short_periods`), against 7.8 to 55.4 ms for the same loop in
Python (`registers.short_periods_python`): 2.0 to 3.2 µs less per search, which
halves the loop's time on `fibonacci_32` and `tfunction_32` (2026-12-13).

### A batch inside numba

**Implemented.** A register holding a batch
([Interface Changes](Interface%20Changes.md#a-register-holding-a-batch)) is
passed in the same way and has a numba type of its own, so a function that is
passed both kinds is compiled once for each. Its calls are Python's on a
batch: `reg.clock()` and `run` clock every state, `reg[j, i]` and
`reg[j, i] = v` are bit `i` of state `j`, `reg[j]` is a copy of state `j` and
`reg[j] = bits` sets it, `len(reg)` is the number of states and `reg.size`
the bits of each. Both indices may be negative, and each is checked against
its bound.

```python
@FRLab.njit
def weight_of_cell_0(reg, clocks):
    total = 0
    for r in reg.run(clocks):
        for j in range(len(r)):
            total += r[j, 0]
    return total
```

The states stay bit-sliced throughout. Inside numba the register holds the
two arrays of blocks, the address of the update's bit-sliced kernel, and the
batch's shape: its number of states, of groups, and of words per block. A
clock calls the kernel once per group, on that group's blocks, and flips the
flag as for one state. `reg[j, i]` reads one bit out of the blocks: state
$`j`$ is lane $`r = j \bmod 64W`$ of group $`\lfloor j / 64W \rfloor`$, and
its bit $`i`$ is bit $`r \bmod 64`$ of word $`\lfloor r / 64 \rfloor`$ of block
$`i`$ of the group ([Layouts and Observation](Layouts%20and%20Observation.md#conversions)).
$`W`$ is a power of two (`slice_words`), so the division is a shift and the
remainder a mask. A division instruction made each read four times slower.
The flag has a second bit, set by a clock or a write. When the function
returns, the states are told that their blocks changed, so that Python
converts them to the matrix again when they are next read.

Passing the batch in also checks, in Python, that the update has a bit-sliced
kernel. Only the llvm backend makes one, so a batch whose update was compiled
with the numba backend raises `ValueError` there.

**What it costs.** A clock costs what Python's `run` costs on a batch, minus
Python's cost per clock, about 300 ns. That cost matters for a small batch.
For one group, 512 states on the machine of [Measurements](Measurements.md),
a numba loop of clocks costs 0.013 to 0.038 ns per state on the four
registers of `registers.batch_cube_sum`, against 0.61 to 0.65 ns for Python's
`for r in reg.run(n)` with an empty body. For 65,536 states the kernel
dominates, and numba is 10 to 14% faster (0.024 to 0.076 ns against 0.027 to
0.088 ns per state). The benchmark `registers.njit_batch_run` clocks 512
states 20,000 times and reads cell 0 of every state at every clock. That is
10,240,000 reads, and it takes 2.8 to 3.3 ms. Python's `run` with an empty
body (`registers.batch_run_small`) takes 6.5 to 6.9 ms for the same clocks
(2026-12-11).

`period()`, `reset()` and `set_state` are Python's on a batch too
([The register's methods](#the-registers-methods)).

### A function of a register

**Implemented.** Inside numba, as in Python, a compiled Boolean function takes
a register, or a state `run` yields, in place of the register's state. On one
state `f(r)` is its value there, an integer as a bit of a register is
([above](#registers-inside-numba)). On a batch it is a `uint8` array
of one value per state, or `out=`, an array of one byte per state, written
in place. With it, a keystream is a loop over `run`. A batch's keystreams, or
a cube sum, which adds up each time's values over the batch, are the same
loop over a batch register:

```python
@FRLab.njit
def keystream(reg, f, n):
    values = np.empty(n, np.uint8)
    for t, r in enumerate(reg.run(n)):
        values[t] = f(r)
    return values


@FRLab.njit
def cube_sums(reg, f, n):
    # reg holds the assignments of the cube's bits, as a batch
    values = np.empty(len(reg), np.uint8)
    return [f(r, out=values).sum() & 1 for r in reg.run(n)]
```

The `BooleanFunction` itself can be passed in instead, and read as in Python,
`f.eval(r)`, on a register, a state `run` yields, or one state as a
one-dimensional array or list of bits of any integer or bool type. Inside
numba a `BooleanFunction` is its compiled function, compiled as it is passed
in if it has none, and `eval` is that function's call; so a function changed
since it was last passed in, which discards its compiled function, is
compiled again, and `eval` reads the change as it does in Python. `eval`
reads one state, as in Python: on a batch register it raises when the user's
function compiles, and a batch's values are the compiled function's call,
`f.compile()(r)`. An array of bytes is read in place; any other array or list
is copied into one, a state's worth of bytes.

Either loop can be written as a comprehension or a generator expression,
which compiles to the same code
([below](#comprehensions-and-generator-expressions)).

On one state the call is emitted into the user's function, as on an array
([Handles inside numba](#handles-inside-numba)): a check that the state is as
long as the function reads, and the kernel call on the register's current
buffer. On a batch, the function's bit-sliced kernel runs once per group, on
the group's blocks, and its one block of values is converted to a byte per
state, as Python's call on a batch converts it. The handle carries the
bit-sliced kernel's address into numba, and compiles that kernel the first
time it is passed in: 2 to 3 ms for an output of a dozen monomials, 87 ms
for a circuit of 400 gates, about as long as its byte kernel took. A function
compiled with the numba backend has no bit-sliced kernel, and reads a batch
a state at a time with its byte kernel.

**What it costs.** On one register, `keystream` above
(`registers.njit_keystream`) takes 2.4 to 13.8 ns per value on the five
registers of `registers.user_njit_loop`, 0.7 to 1.6 ns more than the loop of
`registers.njit_register_run`, which reads a cell and calls no function. On a
batch of 65,536 states, 500 cube sums take 3.1 to 6.7 ms
(`registers.njit_cube_sum`), against 4.6 to 8.1 ms for the same loop in Python
(`registers.batch_cube_sum`); 2026-12-13. A
`keystream` method and a `keystream_sum`, compiled drivers for the same
work, were removed for these loops
([Alternatives](Alternatives%20and%20Deferred%20Work.md#a-keystream-method)).

## Comprehensions and generator expressions

**Implemented.** A loop over a register reads best as a comprehension, and
Python's reductions take a generator expression. Both compile, to the loop a
user would write by hand:

```python
@FRLab.njit
def weight(reg, f, n):
    return sum(f.eval(r) for r in reg.run(n))


@FRLab.njit
def keystream(reg, f, n):
    return np.array([f.eval(r) for r in reg.run(n)], dtype=np.uint8)


@FRLab.njit
def first_one(reg, f, limit):
    return next((t for t, r in enumerate(reg.run(limit)) if f.eval(r)), -1)
```

What compiles, over any iterable numba can loop over and not only a
register, and which decorator it needs:

| Form | Compiles | Does not | Needs |
|---|---|---|---|
| A generator expression handed to a function | `sum`, `any`, `all`, `min`, `max`, `list`, `set`, `dict`, `sorted`, `next`, `math.prod`, with `start`, `default`, `key` (of `min` and `max`) and `reverse` | `tuple(...)`; `sorted(..., key=...)`; any other function, such as `enumerate(...)` or the user's own | `FRLab.njit` |
| `for x in (generator expression)` | with `break`, `continue` and `else` | | `FRLab.njit` |
| A generator expression inside another, or inside a nested `def` | each handed to one of the above; the nested function's default values and keyword arguments as in Python | inside a function compiled with `inline="always"` | `FRLab.njit` |
| A generator expression assigned to a name | when the name is read once | when it is read twice | `FRLab.njit` |
| `[... for ...]`, `{k: v for ...}` | over every iterable | `{x for ...}`, which numba misreads (reason 3 below); `set(x for ...)` takes its place | either |
| `np.array([... for ...])`, filling the array without a list | over `range`, an array, a list, a tuple, `reg.run(n)`, a register, and `enumerate` and `zip` of them; with a condition, through a list | over `reg.run()` with no count, which raises `ValueError` | either |
| `any(xs)`, `all(xs)` of an iterable; `sum(reg)` of a register's bits | numba has no `any` or `all` of its own | | either |

A generator expression in the third column fails when the function compiles,
with an error from the pass that names its line and the forms that do
compile. Under `numba.njit` every generator expression fails, with numba's
error, "The use of yield in a closure is unsupported".

**Three of these forms numba does not compile as it stands**, for separate
reasons:

1. It rejects every generator expression, over `range` as over a register. It
   compiles a closure by inlining it where it is called, and a closure that
   yields cannot be inlined as a call ("The use of yield in a closure is
   unsupported").
2. It rewrites `np.array([... for x in xs])` into a loop that fills an array
   only when it can compute the iterator's length before the loop, which it
   can for ranges, arrays, lists and tuples; for any other iterable the
   rewritten function fails to type.
3. A set comprehension adds to the set with the instruction `SET_ADD i`, the
   set being `i` entries down the stack. numba reads the top of the stack
   whatever `i` is, and inside a comprehension that is the iterator.

**The fusion.** A generator expression is used once, by what it is handed to,
so it can be compiled as part of that use and need never exist as a
generator. `NumbaComprehensions.compile_generator_expressions` does it in two
steps, on numba's intermediate representation of the user's function, before
numba types it:

1. *The consumer becomes a loop.* A call of one of the functions in the
   table, on a generator expression, is replaced by that function written as
   a Python `for` loop over its argument, placed at the call by numba's own
   inliner. `sum`, for example, is
   `total = start`, then `for value in iterable: total = total + value`.
2. *The loop is joined to the generator.* For a `for` loop over a generator
   expression, the user's or one from step 1, the generator's body is placed
   where the loop asked for its iterator. Its `yield` passes the value to the
   loop's body; each jump of the body back to the loop's head is redirected
   to the statement after the `yield`; the generator's return jumps to the
   loop's exit.

Nothing that yields is left, the generator's variables and the loop's are
variables of one function, and LLVM compiles the result as it compiles the
hand-written loop. The order of evaluation is Python's, since each value is
computed when the consumer's loop asks for the next one: `any` stops at the
first true value, and `next` reads an endless `reg.run()`.

A generator expression nested in another is inside the outer one's code, and
so is one inside a nested `def`. numba's inliner reads the function it
inlines with its closure pass, which rejects the inner generator expression
there, so the pass reads the function itself: by numba's frontend, then the
two steps above on what it read, then numba's closure pass, and it places
the result with numba's `InlineWorker.inline_ir`, which takes a function
already read. A nested `def` that has a generator expression in it is
inlined the same way at each of its calls, with the arguments the call
leaves out filled from the variables that hold the function's default
values.

`sorted` with a `key` is refused although a loop could take its place:
numba's sort is not stable, so values with equal keys would come out in a
different order from Python's. `tuple` is refused because the length of a
numba tuple is part of its type, and the number of values is not known when
the function compiles.

**Where each part lives.** Nothing inside numba is replaced. Each of the
three reasons is met, or not, through an interface numba provides:

- *Generator expressions (reason 1)* are a compiler pass,
  `FuseGeneratorExpressions`, in a pipeline of FRLab's own. numba's types,
  overloads and intrinsics act once the function is typed, by which time the
  closure has been rejected, and a rewrite registered with
  `register_rewrite('before-inference')` runs in a pass after the closure
  inliner; what numba provides for a pass that must run earlier is a subclass
  of its compiler, named in the call, `numba.njit(pipeline_class=...)`.
  `FRLab.NumbaPipeline` is numba's default compiler with the pass added after
  the one that lifts `with` blocks out and before the one that inlines
  closures, and `FRLab.njit` is `numba.njit` with that pipeline named
  ([The decorator](#the-decorator)). The pass acts on the functions compiled
  with it and on no others.
- *Array comprehensions (reason 2)* need no pass. The lengths of
  `reg.run(n)`, a register's bits or states, `enumerate` and `zip` are added
  to numba's `length_of_iterator` with `numba.extending.overload`, as a new
  type is added to `len`, when FRLab is imported; `any`, `all` and `sum` of
  a register are added the same way. These apply under `numba.njit` too.
- *Set comprehensions (reason 3)* fail in numba's reading of the bytecode,
  which has no extension point, and are not compiled: `{x for x in xs}` fails
  with numba's typing error, and `set(x for x in xs)` under `FRLab.njit`
  builds the same set.

In object mode (`forceobj=True`), whose lowering cannot take the fused loop,
`NumbaPipeline` is numba's pipeline unchanged, and a generator expression is
rejected there by numba as it is without FRLab. A function compiled with
`inline="always"` is read, when it is inlined, by numba's default pipeline
whatever its own, so a generator expression in one fails with numba's error.

The pass uses numba's intermediate representation and its inliner
(`inline_closure_call`, `InlineWorker`, `run_frontend`), which are below
numba's documented extension API and can change between releases, like the
extension points the registers' types rest on. If the fusion fails with
anything but a numba error, the function is not compiled another way: the
pass raises an error that names the function, says that the fault is
FRLab's, and gives the failure. `test_numba_comprehensions.py` compares
every form with the same function run by Python, so a numba release that
changed what the pass builds fails there.

Two designs that replaced functions inside numba, so that plain `numba.njit`
compiled a generator expression, were built and removed
([Alternatives](Alternatives%20and%20Deferred%20Work.md#wrapping-numbas-internals)).

On Python 3.14 and later the interpreter itself inlines `any`, `all`,
`tuple`, `list` and `set` of a generator expression: it compiles
`any(<genexpr>)` as a test, `any is <the builtin>`, with the loop on one
branch and the call on the other. numba mistranslates the inlined branch, so
the fusion resolves the test to the branch with the call, which computes the
same value, and treats it as on earlier versions.

Where the iterator of a generator expression `(... for x in xs)` is made also
depends on the version. Python 3.12 and 3.14 call `iter(xs)` before they call
the generator, 3.15 calls it inside the generator, at its loop, and 3.13 does
both. It matters where `xs` is itself a generator expression, whose `iter`
then stands apart from the loop it is to be fused with. `iter` of a generator
is that generator, so the fusion moves the outer call to the loop, or drops
it where the loop makes its own, and reads the three forms alike.

**What it costs.** Nothing beyond the hand-written loop. For 10,000,000
states (2026-12-13):

| Benchmark | `fibonacci_32` | `cmpr_23` | `cmpr_61` | `tfunction_32` | `fcsr_24` |
|---|---|---|---|---|---|
| `registers.njit_keystream`, the loop | 23.7 ms | 60.6 ms | 138.3 ms | 26.8 ms | 100.9 ms |
| `registers.njit_keystream_comprehension`, `np.array([...], dtype=np.uint8)` | 23.7 ms | 63.0 ms | 138.6 ms | 26.9 ms | 101.1 ms |
| `registers.njit_sum_generator`, `sum(f.eval(r) for r in reg.run(n))` | 17.6 ms | 53.3 ms | 127.2 ms | 16.8 ms | 89.6 ms |

Both keystreams pass the `BooleanFunction` in and read it with `eval`. On
`fibonacci_32`, for 1,000,000 states, a hand-written loop summing one cell
took 1.83 ns per state and `sum` of the generator expression 1.82 ns; `any`
took 1.01 ns, `all` 2.12 ns, `max` 1.28 ns, and a `for` loop over a
generator expression 1.81 ns. `np.array([...])` took 2.64 ns per item as
`int64` and 1.94 ns with `dtype=np.uint8`, 2.86 ns over `enumerate` and 2.74
ns over `zip`. With a condition it took 7.95 ns: the number of items is not
known before the loop, so numba builds a list first.

The library's own loops of this shape are written this way:
`fast_algebraic_attack._sequence` and `cube_attacks._keystream` as
`np.array` of a comprehension, and `GuessSolver._reads` as `all` of a
generator expression. Each measured the same as the loop it replaced, within
3% on `fibonacci_32` and `cmpr_23`. They are decorated with `FRLab.njit`, as
a user's would be; the library's kernels on plain arrays keep `numba.njit`.

## The decorator

**Decided by the author** (2026-12-13). `FRLab.njit` is `numba.njit` called
with `pipeline_class=FRLab.NumbaPipeline`, and nothing else:

```python
@FRLab.njit                      # or: @numba.njit(pipeline_class=FRLab.NumbaPipeline)
def weight(reg, f, n):
    return sum(f.eval(r) for r in reg.run(n))
```

It exists because numba offers no other supported place for the pass that
compiles generator expressions
([above](#comprehensions-and-generator-expressions)), and it is kept
transparent so that what the user is running is visibly numba:

- It takes numba's arguments, in numba's three forms (a bare decorator, with
  options, with signatures), and passes them on unchanged.
- It sets no option of its own. `cache=True`, which stores the compiled
  machine code on disk so that a later process reuses it, `nogil=True`,
  which releases Python's global interpreter lock while the function runs,
  and `parallel=True` are the user's to choose, as with `numba.njit`.
- It returns numba's dispatcher, the object `numba.njit` returns, so numba's
  documentation and its error messages apply to the function as they stand.
- A function compiled with it calls, and is called by, functions compiled
  with `numba.njit`.
- A `pipeline_class` the caller names is used in place of `NumbaPipeline`; a
  subclass of `NumbaPipeline` keeps the pass.

FRLab's objects do not depend on it: registers, handles, Boolean functions
and ANFs have numba types registered when FRLab is imported, and pass into a
`numba.njit` function. The one thing `numba.njit` does not compile is a
generator expression, and the error there is numba's, which cannot name
`FRLab.njit`. The documentation uses `FRLab.njit` throughout, written
qualified (`@FRLab.njit`, not `from FRLab import njit`), so that the name in
a user's file is never numba's `njit` with a different meaning. The
library's own functions written in this style, the attacks' loops over a
register, use it too, imported from `FRLab.Compilation`.

An earlier decorator, `@frlab.jit`, was proposed and dropped: it added no
pass and only chose `cache=True` and `nogil=True` by default
([Alternatives](Alternatives%20and%20Deferred%20Work.md#a-decorator-that-only-set-options)).

numba caches a user's function by its own source file, so a cached function
that calls a handle keeps the code of the call compiled when it was cached;
after FRLab is upgraded, the cache is refreshed by numba only when the user's
file changes. This is how numba treats every library it compiles into a
user's function.

## Helpers callable from numba

**Proposed, not built.** Functions that a user's njit code can call, each written once in
`Compilation` from the identities of the strategy parts:

- multiplication in $`\mathbb{F}_{2^n}`$, for $`n \le 64`$, by one carry-less
  multiplication and the reduction modulo $`P`$ of
  [Strategies for Linear Registers](Strategies%20for%20Linear%20Registers.md#mpr-by-carry-less-multiplication);
- parity and population count of a word
  ([the instructions](Strategies%20for%20Linear%20Registers.md#the-instructions));
- the bit-slicing transposes of
  [Layouts and Observation](Layouts%20and%20Observation.md#conversions).

Cube sums and keystreams were on this list, and are the user's loops instead
([A function of a register](#a-function-of-a-register)).

Where they sit in the package layout of
[Architecture](Architecture.md#package-layout) is not yet decided.

## Inlining kernels into user code

numba compiles through LLVM by way of llvmlite, the same LLVM that FRLab's
backend uses. FRLab could therefore hand numba a kernel's LLVM IR to be linked
into the module of the user's function, where LLVM could inline the kernel into
the loop that calls it. This depends on numba's internals, the way it links its
code libraries, rather than on its public API, so it is **deferred**. The plain
call already measured 13.5 ns per clock, with the stand-in analysis of Table 3
included.

## Limits

- **Most symbolic objects stay outside.** A `BooleanFunction` enters an njit
  function as its compiled function, read by `eval`
  ([above](#a-function-of-a-register)), not as its DAG: its nodes cannot be
  walked or changed there. A `BooleanANF` enters with a numba type of its own
  ([Graded ANF](../../boolean-logic/Graded%20ANF.md#3-booleananf-on-bitsets)).
  The equation stores and the Gröbner solvers are arbitrary Python objects and
  cannot enter; they need native versions of their own, as Gaussian
  elimination already has in `GaussElim`, which is written in numba.
- **galois arrays.** A galois `FieldArray` is a subclass of numpy's `ndarray`,
  and numba types it as a plain integer array: `numba.typeof` gives
  `array(uint8, 1d, C)` for an array over $`\mathbb{F}_{2^8}`$. Field
  arithmetic written on it inside an njit function is therefore silently
  integer arithmetic: for elements of $`\mathbb{F}_{2^8}`$ represented by 200
  and 100, `a * b` inside njit gave 32, the integer product modulo $`2^8`$,
  where galois gives 79 (galois 0.4.13, numba 0.68.1). FRLab's numba-callable
  field multiplication, proposed above and not built, would be the safe
  route.
- **A handle is the update as compiled.** Changing a compiled function
  discards `fn._compiled`
  ([Compiled Evaluation](../../registers/Compiled%20Evaluation.md#changing-a-compiled-update-discards-it)),
  and passing `None` into the user's function then fails as it compiles. A
  handle the user kept, `h = fn._compiled`, is not changed with it: it still
  computes the update as it was when compiled, and stays valid, since it keeps
  its machine code alive.
- **First-call compilation.** A user's own njit function still compiles on its
  first call. `cache=True` pays that in the first process that calls it, not
  in every process, for as long as the function's source is unchanged.

## Checking "competitive"

Two kinds of benchmark measure it: the hand-written C reference kernels the
overview plans ([Order of work](../Compilation%20Design.md#order-of-work)),
not yet written, and `registers.user_njit_loop`, the example above on five
registers, which exists, so that the figure of Table 3 is one each release
holds or loses.
