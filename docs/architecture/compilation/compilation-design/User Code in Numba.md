# User Code in Numba

This part of [Compilation Design](../Compilation%20Design.md) describes how a
user's own numba code calls FRLab's compiled kernels, so that an experiment's
analysis of each clock runs as compiled code rather than in Python. The
handles' numba types are **implemented**, in `Compilation/NumbaTypes.py`, and
so is the register's, in `Compilation/NumbaRegister.py`; a user's code needs
nothing but plain `numba.njit`; the helpers below are
**proposed**, pending the author's sign-off. It uses the handles of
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
included. Buffered `run()` and the array APIs
([Interface Changes](Interface%20Changes.md#returning-to-python-less-often))
make each return to Python cheaper or rarer; this part removes the return.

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
is evaluated row by row with the byte kernel: the bit-sliced kernel is
compiled lazily from Python and is not reached from numba.

For example, counting the ones in cell 0 of every state:

```python
import numba
import numpy as np

@numba.njit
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
`reg[i] = v` for an integer `i` (negative counting from the end), `len(reg)`
and `reg.size`; a batch is passed in as well ([below](#a-batch-inside-numba)).
The same loop as above:

```python
@numba.njit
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
of `registers.user_njit_loop` through the register, and measured the same as
it on all five registers (28.6 to 138.3 ms for 10,000,000 states, against 29.1
to 138.3 ms; 2026-12-11).

**What is checked.** Passing the register in checks, in Python, that its
feedback function is compiled and that both of its arrays are contiguous
`uint8` arrays of the size the update was compiled for, so no call inside
needs a check of its own. `reg[i]` checks `i` against the size.

**Limits.** A register cannot be used in a numba generator function, and doing
so raises when it compiles: the generator outlives the call that creates it,
and the swap would be made before it had clocked. A generator that only passes
the register on to another function is not caught. A register passed twice to
one call becomes two registers inside sharing the same arrays, each with a
flag of its own. `period()` is not available inside numba yet.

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
@numba.njit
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

**Not yet.** A compiled function cannot yet be called on a batch inside
numba: a handle's numba type holds only its byte kernel
([Handles inside numba](#handles-inside-numba)), so `f(reg)` is not available
there, and nor is `period()`.

## No decorator of FRLab's own

**Decided by the author.** The interface is plain `numba.njit`: importing FRLab
registers the handles' types, and that applies to every njit function. numba's
own options are the user's to choose, such as `cache=True`, which stores the
compiled machine code on disk so that a later process reuses it, and
`nogil=True`, which releases Python's global interpreter lock while the
function runs. A decorator `@frlab.jit` choosing those two by default was
proposed and dropped
([Alternatives](Alternatives%20and%20Deferred%20Work.md#a-decorator-of-frlabs-own)).

numba caches a user's function by its own source file, so a cached function
that calls a handle keeps the code of the call compiled when it was cached;
after FRLab is upgraded, the cache is refreshed by numba only when the user's
file changes. This is how numba treats every library it compiles into a
user's function.

## Helpers callable from numba

**Proposed.** Functions that a user's njit code can call, each written once in
`Compilation` from the identities of the strategy parts:

- multiplication in $`\mathbb{F}_{2^n}`$, for $`n \le 64`$, by one carry-less
  multiplication and the reduction modulo $`P`$ of
  [Strategies for Linear Registers](Strategies%20for%20Linear%20Registers.md#mpr-by-carry-less-multiplication);
- parity and population count of a word
  ([the instructions](Strategies%20for%20Linear%20Registers.md#the-instructions));
- the bit-slicing transposes of
  [Layouts and Observation](Layouts%20and%20Observation.md#conversions);
- cube sums: the XOR of an output function over all $`2^d`$ assignments of a
  chosen set of $`d`$ input variables, the quantity a cube attack computes;
- keystream drivers.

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

- **Symbolic objects stay outside.** FRLab's symbolic objects, the
  `BooleanFunction` DAG, `BooleanANF`, the equation stores and the Gröbner
  solvers, are arbitrary Python objects and cannot enter an njit function; only
  compiled handles and arrays can. The symbolic parts need native versions of
  their own, as Gaussian elimination already has in `GaussElim`, which is
  written in numba.
- **galois arrays.** A galois `FieldArray` is a subclass of numpy's `ndarray`,
  and numba types it as a plain integer array: `numba.typeof` gives
  `array(uint8, 1d, C)` for an array over $`\mathbb{F}_{2^8}`$. Field
  arithmetic written on it inside an njit function is therefore silently
  integer arithmetic: for elements of $`\mathbb{F}_{2^8}`$ represented by 200
  and 100, `a * b` inside njit gave 32, the integer product modulo $`2^8`$,
  where galois gives 79 (galois 0.4.13, numba 0.68.1). FRLab's numba-callable
  field multiplication (above) is the safe route.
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
overview plans ([Order of work](../Compilation%20Design.md#order-of-work)), and
`registers.user_njit_loop`, the example above on five registers, so that the
figure of Table 3 is one each release holds or loses.
