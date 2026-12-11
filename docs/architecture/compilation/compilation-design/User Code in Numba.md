# User Code in Numba

This part of [Compilation Design](../Compilation%20Design.md) describes how a
user's own numba code calls FRLab's compiled kernels, so that an experiment's
analysis of each clock runs as compiled code rather than in Python. The
direction is **decided**; the details below are **proposed**, pending the
author's sign-off. It uses the handles of
[Interface Changes](Interface%20Changes.md) and Table 3 of
[Measurements](Measurements.md#calling-an-llvmlite-kernel-from-numba).

## The goal

In the author's words, the aim is to make it easy to get nearly anything
written with a combination of Python, FRLab, galois and numpy competitive with
decently written C, and better than naive C.

The slow part of many experiments is not the clocking but Python looking at
each clock. A Python loop over `run()` costs about 2 µs per clock
([Compiled Evaluation](../../registers/Compiled%20Evaluation.md) §2). In the
probe of Table 3, a numba loop that clocked `cmpr_61`, swapped the two buffers
and added one cell of each state to a counter ran at 13.5 ns per clock, about
150 times less. Buffered `run()` and the array APIs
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

**Proposed.** The handles `CompiledUpdate` and `CompiledFunction` get a numba
type through `numba.extending`: a numba type class for each, registered with
`typeof_impl` so that numba recognizes a handle passed as an argument, a data
model carrying the kernel's address, and lowering for calling the handle,
with and without `out=`, under the shape rule of
[Interface Changes](Interface%20Changes.md#calls-by-array-shape). A user then
passes `fn._compiled`, or a `BooleanFunction`'s `_compiled`, into their own
`@numba.njit` function and calls it there. Inside numba the call goes straight
to the kernel's machine code through its address, with no Python in between.

A sketch of the intended use; it does not run against today's code:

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

**What this rests on.** Table 3 showed that numba can call an llvmlite kernel
in nopython mode, through a ctypes function object, and that a loop of this
shape cost 13.5 ns per clock. There the kernel was a global constant, fixed
when the njit function compiled. Passing the handle in as an argument, which
needs the numba type above, was not tried. The same numba type is what Python's
calls go through
([Interface Changes](Interface%20Changes.md#the-call-path-from-python)), so
building it is step 1 of the overview's
[order of work](../Compilation%20Design.md#order-of-work).

## A decorator, `@frlab.jit`

**Proposed, name included.** `@frlab.jit` is `numba.njit` with FRLab's numba
types registered and two defaults chosen:

- `cache=True`, which stores the compiled machine code on disk so that a later
  process reuses it instead of compiling again;
- `nogil=True`, which releases Python's global interpreter lock while the
  function runs, so that several threads can run compiled code at once.

Registration through `typeof_impl` applies to every njit function once
`FRLab.Compilation` is imported, so a plain `numba.njit` accepts handles as
well; the decorator's own contribution, at first, is the defaults. numba is understood not
to cache a function that holds a ctypes function as a global, since its address
differs between processes; that was not verified here. A handle passed as an
argument carries its address as data, at run time, so caching does not depend
on it.

Later, the decorator could accept `FeedbackRegister` objects directly, by
unpacking each into its state array and its handle before the call. numba's
`structref`, which would let a register's fields be passed as one typed object,
is in `numba.experimental` and is experimental API.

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
- **galois arrays.** A galois `FieldArray` is a subclass of numpy's `ndarray`.
  It is believed, not verified, that numba types it as a plain integer array.
  If so, field arithmetic written on it inside an njit function would silently
  be integer arithmetic: `a * b` would multiply the integers that represent the
  field elements, not the elements. This is to be tested early. FRLab's
  numba-callable field multiplication (above) is the safe route.
- **First-call compilation.** A user's own njit function still compiles on its
  first call. `cache=True` pays that in the first process that calls it, not
  in every process, for as long as the function's source is unchanged.

## Checking "competitive"

Two kinds of benchmark measure it: the hand-written C reference kernels the
overview plans ([Order of work](../Compilation%20Design.md#order-of-work)), and
a benchmark of a user-style numba loop over a compiled handle, such as the
sketch above, so that the figure of Table 3 becomes one each release holds or
loses.
