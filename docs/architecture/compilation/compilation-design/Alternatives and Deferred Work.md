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
[Architecture](Architecture.md#backends) targets C. For a native core, Rust if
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
[Architecture](Architecture.md#passes)). A generator of our own is to be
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

## A decorator of FRLab's own

`@frlab.jit`, `numba.njit` with `cache=True` and `nogil=True` chosen by
default, was proposed for user code that calls the handles. The author chose
plain `numba.njit` instead: the handles' types are registered with numba when
FRLab is imported, so the decorator would only have chosen two of numba's
options, which a user can pass to `numba.njit` directly
([User Code in Numba](User%20Code%20in%20Numba.md#no-decorator-of-frlabs-own)).

## Inlining kernels into user numba code

Handing numba a kernel's LLVM IR to link into a user's njit function, where LLVM
could inline it, depends on numba's internals and is deferred; the plain call
through a handle measured 13.7 ns per clock
([User Code in Numba](User%20Code%20in%20Numba.md#inlining-kernels-into-user-code)).

## Three ways to return to Python less

The design has three ways to cut the cost of Python looking at each clock, and
they are layers rather than rivals:

- **Arrays and blocks** (`states`, `keystream`, `blocks`; proposed) amortize the
  return to Python over many clocks, and suit analysis that numpy can do on
  whole arrays. They cost memory, which `blocks` bounds.
- **Buffering** (`run(n, buffer=K)`; decided) keeps the per-clock interface of
  `run`, a Python loop body seeing one state at a time, and makes each step
  cheaper: about the cost of a generator's yield instead of a resumption of
  numba's generator, an estimated 100 ns against about 2 µs, not measured. The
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
