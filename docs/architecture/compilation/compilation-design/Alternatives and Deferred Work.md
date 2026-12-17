# Alternatives and Deferred Work

This part of [Compilation Design](../Compilation%20Design.md) records the
alternatives considered and why the design does not take them, and the work
deferred past 0.2.0; the plans themselves are in the other parts. It refers to
the measurements of [Measurements](Measurements.md), the backends of
[Architecture](Architecture.md#backends), the interfaces of
[Interface Changes](Interface%20Changes.md), and
[User Code in Numba](User%20Code%20in%20Numba.md).

## C, C++, Rust or Zig for the generated code

Generating code while a program runs needs a compiler on the user's machine at
that moment. The one every FRLab installation already has is the LLVM inside
llvmlite. Most Windows machines have no C compiler; the development machine
had none on its `PATH`.

Clang compiles C to LLVM IR and then runs LLVM's pipeline, so llvmlite, given
equivalent IR, the same pipeline and the same target processor, is expected to
produce the same machine code as clang. The aim is therefore to match C compiled
by clang, not to beat it. That expectation was not tested; as in
[Compiled Evaluation](../../registers/Compiled%20Evaluation.md) §4, no C build
was timed. What the llvmlite route has that shipped C does not:

- **Exact targeting of the host processor**, like clang's `-march=native`. A
  binary shipped to users must target a baseline processor, or carry several
  builds and choose among them.
- **Specialization to each register.** Every constant of the update is built
  into its kernel. Precompiled C would have to walk the DAG, or a table derived
  from it, at run time.

Where C could still come out ahead:

- a system clang may carry a newer LLVM than llvmlite bundles;
- GCC is a different compiler and may allocate registers or order instructions
  differently on this code; that was not measured;
- an expert's hand-written C can beat both by choosing a better layout. That is
  a choice the generator can also make, and making it is the purpose of the
  design.

## Languages for a future native core

If parts of the library other than the Boolean-function path move to native
code, GF(2) elimination or cube summation for example, they need a language.
Four were compared with the author. Two terms recur. An **ABI** (application binary
interface) is the set of rules by which compiled code passes arguments and
returns values on a given operating system and processor; every language can
call a function that follows C's, which is why C is the common interface.
Python's **stable ABI** is a subset of CPython's C interface whose binary form
does not change between Python versions, so that one compiled wheel per
platform serves all of them.

| Language | For | Against |
|---|---|---|
| C | every language can call it; the simplest build; `generate_c` exists already | no generics; MSVC's departures from the standard; not memory-safe; scales poorly as a code base grows |
| C++ | templates suit a lane type as a parameter; the Highway library gives portable SIMD with a choice of instruction set at run time | many pitfalls; slow builds; still needs a C interface; hard for occasional contributors |
| Rust | memory safety for a growing core with few maintainers; cargo and maturin make wheels easy (one per platform with the stable ABI); Cranelift, a code generator written in Rust for fast compilation, is available for a fast JIT tier | the hardest to learn; portable SIMD possibly still only in nightly builds (not verified) |
| Zig, pinned to a release | the best C interoperability and cross-compilation; SIMD vectors and compile-time generics built in; the toolchain installs with pip (`ziglang`) | before 1.0, so the pin means absorbing every upgrade's breaking changes; a small ecosystem; Python bindings written by hand |

The conclusion: the C-source export of
[Architecture](Architecture.md#backends), planned and not yet written, targets
C. For a native core, Rust if
it grows past a few loops, C if it stays thin. No native core is needed for
0.2.0.

## A machine-code generator of our own

Generating x86-64 and ARM64 machine code directly from the DAG was considered.

For it:

- compile time expected to be linear in the kernel's size, of the order of a
  microsecond per operation at any size, where LLVM's grows faster than linearly
  ([Measurements](Measurements.md#compile-time-against-kernel-size));
- no exposure to llvmlite's interface changes;
- exact knowledge of which values are live, from the DAG.

Against it:

- at least two instruction sets, and three calling conventions (the part of an
  ABI that governs calls): Windows x64, System V x86-64 and ARM64;
- several SIMD levels, chosen at run time;
- executable memory, which each operating system grants under its own rules,
  and macOS on Apple Silicon under rules of its own for JIT compilers;
- an encoding mistake gives silently wrong answers;
- one maintainer.

Off-the-shelf small JIT libraries, asmjit, Cranelift or MIR, would remove much
of the second list but need a native build, which ends the pure-Python wheel of
decision 1.

The design takes a middle route: the knowledge of the DAG goes into what LLVM is
given (instruction ordering, chunking, the choice of passes;
[Architecture](Architecture.md#passes)); of these, only the optimization
level is chosen so far, and instruction ordering and chunking are planned. A generator of our own is to be
revisited only if measurements show LLVM's code generation to be the
bottleneck at sizes in actual use, and then as a fast tier beside LLVM, not a
replacement for it.

## An algebraic period for linear registers

For an MPR whose polynomial $`P`$ is primitive, $`\mathbb{F}_2[x]/P`$ is a field,
so for a nonzero $`U`$ a nonzero state $`s`$ satisfies $`U^k s = s`$ exactly when
$`U^k = 1`$ (multiply by $`s^{-1}`$), and the period of every nonzero state is the
multiplicative order of $`U`$. `period()`
could compute that order instead of clocking. The author declined this for
`period()`: it keeps simulating with whatever `compile()` produced (decision 4
of the overview).

## A named method for batches

A batch could be evaluated by a method of its own, such as `f.map(states)`, or
`evaluate_many(states)` and `handle.batch(states)` as an earlier draft of this
design had it. That is explicit, but it is one more name to learn. The author
chose numpy-style shapes instead, with a register that holds a batch: an array
of two dimensions is a batch, and a `FeedbackRegister` built on one has the
methods of a single register
([Interface Changes](Interface%20Changes.md#calls-by-array-shape)).

## Buffered `run()` by default

`run()` could buffer by default, with the register's methods that write the
state discarding the buffer, as they do under the opt-in buffer. It was not
chosen because a write made directly into `_state` in the middle of a run
cannot be detected, and with a buffer on by default it would leave the run
silently yielding stale states, computed from the state before the write. Being
opt-in, the buffer is chosen by a user who knows that condition
([Interface Changes](Interface%20Changes.md#buffered-run)).

## Calling kernels through ctypes

The prototype called its kernels through ctypes, which needs nothing beyond the
standard library. Rejected for calls from Python once per clock: in Table 3 of
[Measurements](Measurements.md#calling-an-llvmlite-kernel-from-numba) a call
through ctypes cost 1,414.5 ns, against 165.6 ns through a numba wrapper.

## A decorator that only set options

`@frlab.jit`, `numba.njit` with `cache=True` and `nogil=True` chosen by
default, was proposed for user code that calls the handles, and dropped: the
handles' types are registered with numba when FRLab is imported, so the
decorator would only have chosen two of numba's options, which a user can
pass to `numba.njit` directly. `FRLab.njit`, adopted later, sets no option
and adds a compiler pass, which `numba.njit` cannot be given another way
([User Code in Numba](User%20Code%20in%20Numba.md#the-decorator)).

## Wrapping numba's internals

Generator expressions in a user's function need a rewrite that runs before
numba's closure inliner
([User Code in Numba](User%20Code%20in%20Numba.md#comprehensions-and-generator-expressions)).
So that plain `numba.njit` compiled them, with no decorator of FRLab's own,
importing FRLab at first replaced functions inside numba by wrappers that
called them: `InlineClosureCallPass.run`, the one entry to closure inlining,
which ran the fusion first; `TraceRunner.op_SET_ADD`, whose reading of the
wrong stack entry is why numba compiles no set comprehension; and
`inline_closurecall.length_of_iterator`, until `numba.extending.overload`
was found to add to it without replacing it. It worked. With numba's
functions restored and with the wrappers, a nopython generator function, a
closure, a list, a dictionary and an array comprehension, `prange`, five
uses of a generator expression in object mode, and galois's field arithmetic
gave the same results and the same errors, and a small function took the
same 31 to 32 ms to compile (2026-12-13).

It was removed, by the author's decision, for what it is and not for a
measured fault: the wrappers acted on every function numba compiled in the
process, other libraries' included; `numba.njit` compiled programs with
FRLab imported that it rejects without, under numba's own name; and the
functions replaced are not an interface numba keeps. Publishing the wrappers
as a package of their own, a dependency with its own range of numba
versions, was considered: it would have named the patch on installation and
let a new numba be met by a release of the small package, and it would not
have changed what happens when the program runs. The pipeline of
`FRLab.njit` uses the same fusion through `pipeline_class`, the interface
numba provides, and acts only on the functions that name it. What was given
up is `{x for x in xs}`, which numba misreads as it translates the bytecode,
before the pass runs, and a generator expression inside a function compiled
with `inline="always"`.

What numba as shipped compiles with no pass is the list comprehension:
`sum([f.eval(r) for r in reg.run(n)])` builds the list and then adds it up,
12.9 ns per state against the loop's 1.8 ns on `fibonacci_32`, and `any` of
a list reads every state before it answers (2026-12-13).

Two other routes do not reach the problem. A rewrite registered with numba's
`register_rewrite('before-inference')` runs in the pass after the closure
inliner, which has already rejected the function. Writing the generator as a
named numba generator function, which numba does compile, is a different
program from the one the user wrote, and a register cannot be used in one
([User Code in Numba](User%20Code%20in%20Numba.md#registers-inside-numba)).

## Inlining kernels into user numba code

Handing numba a kernel's LLVM IR to link into a user's njit function, where LLVM
could inline it, depends on numba's internals and is deferred; the plain call
through a handle measured 13.7 ns per clock
([User Code in Numba](User%20Code%20in%20Numba.md#inlining-kernels-into-user-code)).

## A keystream method

`reg.keystream(n, f, skip=0)`, the value of `f` on each of the register's
`n` states after `skip` clocks, and `reg.keystream_sum(n, f, skip=0)`, the sum
over $`\mathbb{F}_2`$ of those values over the states of a batch at each time
(a cube sum), were built as compiled drivers and then removed, on the author's
decision of 2026-12-13, for decision 10 of the overview: `f(r)` called in the
user's own numba loop. The author's reason: a library that ships fast code
for particular tasks leaves its users unable to write fast code for theirs,
and one whose pieces are fast inside the user's loop does not, so the attacks
are written as such loops, as an example of what the library makes possible.

Measured in one process before the removal, 2026-12-13, on the machine of
[Measurements](Measurements.md):

- **One register**, 10,000,000 values on the five registers of
  `registers.user_njit_loop` with an output of 12 monomials: the loop
  `for t, r in enumerate(reg.run(n)): values[t] = f(r)` took 3.5 to 14.4 ns
  per value, and `keystream` 3.6 to 14.5 ns, the loop the faster by 1 to 4% on
  each register.
- **A batch** of 65,536 states, 500 clocks: the loop writing each time's
  values with `f(r, out=values[t])` took 5.1 to 7.8 ms, and `keystream` 12.0
  to 14.4 ms. Cube sums, `f(r, out=values).sum() & 1` at each time, took 3.4
  to 6.2 ms, and `keystream_sum` 1.2 to 3.0 ms: it added the values while
  they were still words of the bit-sliced layout, where the loop converts
  them to a byte per state first, 0.027 ns per value, and adds the bytes,
  0.014 ns per value. That factor of 2 to 3 on cube sums is the cost of
  removing it.

## Array methods for states

`reg.states(n)`, the next `n` states as a `uint8` array of `n` rows, and
`reg.blocks(n, size=65536)`, the same states yielded as arrays of at most
`size` rows to bound the memory, were proposed so that Python could work on
whole arrays, and were dropped by the author as redundant, as the `keystream`
method was (above). The array is a loop in the user's own function:

```python
@FRLab.njit
def states(reg, n):
    out = np.empty((n, reg.size), np.uint8)
    for t, r in enumerate(reg.run(n)):
        for i, bit in enumerate(r):
            out[t, i] = bit
    return out
```

It wrote 1,000,000 states in 12.9 ns per state on `fibonacci_32`, 11.0 ns on
`cmpr_23` and 34.3 ns on `cmpr_61`, which is 0.40 to 0.56 ns per cell
written, where collecting `r._state.copy()` in a Python loop over `run` took
342 to 419 ns per state (2026-12-13). `blocks` is the same loop called on
`size` states at a time.

## Two ways to return to Python less

The design has two ways to cut the cost of Python looking at each clock, and
they are layers rather than rivals:

- **Buffering** (`run(n, buffer=K)`) keeps the per-clock interface of `run`,
  a Python loop body seeing one state at a time, and makes each step cheaper:
  the cost of a Python generator's yield, in place of a resumption of numba's
  generator ([Interface Changes](Interface%20Changes.md#buffered-run)). The
  loop body still runs in Python at every clock.
- **Moving the analysis into numba** ([User Code in Numba](User%20Code%20in%20Numba.md))
  removes the return altogether, at 13.5 ns per clock in the probe of Table 3,
  but the analysis must be written in the subset of Python that numba compiles.

## GPU

Not in 0.2.0. The design keeps the option of a GPU as one more backend: the
bit-sliced IR lowered to 32-bit lanes, with a batch driver that generates its
inputs and reduces its outputs on the device
([Architecture](Architecture.md#backends)). The reasons for deferring it:

- **Transfer.** Data crosses PCIe, the bus between the processor's memory and
  the GPU's, at a cost that only pays if inputs are generated and outputs reduced
  on the device.
- **Registers per thread.** A GPU thread can use a limited number of
  registers, about 255 32-bit registers on current NVIDIA GPUs, which a state of
  many bits plus the temporaries of its update would have to fit.
- **Amdahl's law.** If a fraction $`f`$ of a computation's time is made $`S`$
  times faster, the whole becomes $`1 / ((1 - f) + f/S)`$ times faster, which is
  less than $`1/(1 - f)`$ however large $`S`$ is. Building equations, Gaussian
  elimination and SAT solving stay on the processor, and bound the gain of an
  attack accordingly.
- **Vendors.** CUDA runs only on NVIDIA hardware.
- **Testing.** GitHub's CI runners have no GPU, so a GPU path could not run in
  CI, where the whole test suite runs on every pull request.
- **Sequential work.** Clocking one register follows one state, each clock
  depending on the one before, so it does not spread across a GPU's threads.
  Only a linear register's jump-ahead
  ([Strategies for Linear Registers](Strategies%20for%20Linear%20Registers.md#jump-ahead))
  splits such a run into independent pieces.
- **The bar is already high.** AVX-512 bit-slicing across all of a processor's
  cores is the comparison a GPU would have to beat.
