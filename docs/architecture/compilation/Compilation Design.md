# Compilation Design

This is the design of the compiler for Boolean feedback functions planned for
FRLab 0.2.0. None of it is implemented yet. It records the decisions the
author has made, the measurements behind them, and the design they lead to;
the parts marked **proposed** wait on the author's sign-off, which comes before
any code is written. As parts of the design land, these pages will be revised to
describe the code rather than the plan.

The compiled path as it stands, in which `FeedbackFunction.compile()` hands the
update to numba and `FeedbackRegister` clocks with the result, is described in
[Compiled Evaluation](../registers/Compiled%20Evaluation.md), together with what
each path costs. These pages assume it and do not repeat it.

## Goal

FRLab should be competitive in speed with any other way of writing the same
experiments and simulations, such as hand-written C or Rust, while staying
easier to use through its Python interface. Two kinds of workload must both be
efficient:

- **one register clocked many times**, as in `period()` and `run()`;
- **many independent states clocked together**, as in cube sums, the
  verification of guessed states in `GuessSolver`, and keystreams from many
  initial states.

A different backend is not expected to achieve this by itself. numba already
compiles through LLVM, the backend clang uses, and
[Compiled Evaluation](../registers/Compiled%20Evaluation.md) §4 found the gap to
the machine's limit in the design of the compiled code, not in the compiler. A
31-bit Fibonacci LFSR clocked at 46.4 ns per clock through the library's loop,
at 6.5 ns with the update inlined and 6.6 ns with the state packed into one
word, and at 0.098 ns per register when 64 registers were bit-sliced into
64-bit words. The design therefore adds a layer above LLVM that makes the
decisions an experienced cryptographic engineer makes before handing code to a
compiler: how the state is laid out in memory, whether to bit-slice, and which
hardware instruction realizes which algebraic operation. LLVM keeps the rest:
choosing machine instructions for each operation, assigning values to the
processor's registers, and ordering the instructions.

The premise, which is the author's and which the prototype did not test, is
that LLVM does not make the first kind of decision itself. It will not turn a
network of XOR gates into one carry-less multiplication, choose to bit-slice a
batch, or recognize a ripple-carry counter as one integer addition. These pages
describe each as a layout or a strategy, and write down the algebraic identity
each strategy rests on.

## Terms

The systems vocabulary these pages use, for a reader without a compiler
background:

- **LLVM** is a compiler backend, a library that takes a program in its own
  intermediate language and produces machine code; clang, the Rust compiler and
  numba all use it.
- **LLVM IR** is that intermediate language: functions made of typed
  instructions (`and`, `xor`, `add`, `load`, `store`, `call`, …) that do not
  depend on the processor. A **basic block** is a run of instructions entered
  only at its first and left only after its last.
- **Passes, optimization levels, code generation.** LLVM improves IR by running
  a sequence of rewriting passes; level O0 runs none and O3 the most.
  **Code generation** then turns the IR into machine code: **instruction
  selection** picks machine instructions, **register allocation** assigns
  values to the processor's registers, and **scheduling** orders the
  instructions.
- **llvmlite** is the Python binding to LLVM that numba is built on. It is
  installed with numba, and llvmlite 0.50 bundles LLVM 22.
- **JIT** (just-in-time) compilation compiles code at run time, inside the
  running process and into its memory, rather than ahead of time into a file.
- An **intrinsic** is a named function in LLVM IR that LLVM translates into a
  particular machine instruction or short sequence of them, such as
  `llvm.ctpop`, which counts the 1 bits of a word.
- **SIMD vectors and lanes.** A SIMD (single instruction, multiple data)
  instruction acts on a vector register holding several values of one width,
  applying the same operation to each; each value is a **lane**. A 512-bit
  AVX-512 register holds eight 64-bit lanes, or 512 one-bit lanes for bitwise
  operations.
- **Bit-slicing** stores bit $`i`$ of many independent states together, one
  state per bit position of a word, so that one bitwise instruction applies one
  gate to all of them.
- A **kernel** is the compiled code for one clock of an update, or for one
  evaluation of a Boolean function. A **driver** is compiled code that applies a
  kernel many times: the period search, `run`, batch evaluation. **Inlining**
  copies the kernel's body into the driver in place of a call to it; it removes
  the call, and costs a compilation of the driver for every kernel.
- numba's **dispatcher** is the object `numba.njit` returns. Calling it from
  Python converts the arguments, numpy arrays included, and calls the compiled
  code. **ctypes** is the standard-library module for calling native code by
  its address.
- A **layout** is how a state is stored while a kernel works on it: one byte per
  bit, packed into words, or bit-sliced
  ([Layouts and Observation](compilation-design/Layouts%20and%20Observation.md)).
  A **strategy** is how one clock is computed: gate by gate, or by an
  identity specific to a register family, such as one carry-less multiplication
  for an MPR. The **planner** chooses a strategy and a layout for each update and
  workload ([Architecture](compilation-design/Architecture.md)).

## Decisions

These are decided.

1. **Keep the Python front end, and generate LLVM IR through llvmlite.** The
   `BooleanFunction` DAG, `FeedbackFunction` and `FeedbackRegister` stay as they
   are. Behind them, kernels and drivers are generated as LLVM IR and compiled
   in-process at run time through llvmlite, so a user needs no C compiler, and
   FRLab stays a pure-Python wheel: one wheel for every platform, with no
   per-platform build. numba remains a dependency for the rest of the library
   (`GaussElim`, `LU_Solver`, `LUEqStore`, `JordanPartition`,
   `MeshOptimization`, `lfsrSynthesis` and others); the decision removes it from
   compiling Boolean functions only. The compiled kernels are still called
   through numba, from Python and from users' numba code (decision 9).
2. **Bit-slicing and the other layouts stay internal.** `compile()` may expose a
   few flags. The candidates, none of them final, are `opt_level` (compile
   speed against code speed), `backend` (`"llvm"` or `"numba"`, for the
   transition only), and possibly `simd` (by default the widest the CPU
   supports, overridable so that benchmarks are reproducible across machines).
3. **Both workloads must be efficient**: one register clocked many times, and
   batches of independent states.
4. **`period()` keeps simulating.** It does not switch to an algebraic
   computation for linear registers, such as the multiplicative order of an
   MPR's update polynomial
   ([Alternatives and Deferred Work](compilation-design/Alternatives%20and%20Deferred%20Work.md#an-algebraic-period-for-linear-registers)).
   It uses whatever `compile()` produced. A driver may inline the kernel, and
   whether to inline is the planner's choice per register and per layout. In
   the prototype, inlining was level with a call through a pointer for two
   CMPRs, and slower for the 64-bit Fibonacci LFSR (1.9 times) and for
   TFunction(32) (4.1 times)
   ([Measurements](compilation-design/Measurements.md#the-period-loop)); and it
   compiles each driver once per register, one of the costs that got inlining
   rejected under numba
   ([Compiled Evaluation](../registers/Compiled%20Evaluation.md) §3).
5. **One subpackage, `FRLab.Compilation`, holds all compilation**, and every
   other place reads from it, so no compilation technique is written twice. It
   is named for what it does rather than for JIT compilation, because it will
   also export C source ahead of time.
6. **No GPU in 0.2.0.** The design keeps a GPU possible as one more backend; the
   reasons for deferring it are in
   [Alternatives and Deferred Work](compilation-design/Alternatives%20and%20Deferred%20Work.md#gpu).
7. **Batches are passed by array shape, and a register can hold a batch.** A
   `uint8` array of one dimension is one state and one of two dimensions,
   $`m \times n`$ for a register of $`n`$ cells, is $`m`$ states. Called on it, a
   compiled Boolean function `f` returns $`m`$ bits and a compiled update `F`
   the $`m`$ next states, each call with an optional `out=`; and
   `FeedbackRegister(states, fn)` holds $`m`$ states with the methods of a single
   register, `period()` returning one result per state
   ([Interface Changes](compilation-design/Interface%20Changes.md#calls-by-array-shape)).
   No new method names; a named method was the alternative
   ([Alternatives and Deferred Work](compilation-design/Alternatives%20and%20Deferred%20Work.md#a-named-method-for-batches)).
8. **`run()` gets an opt-in buffer**, `run(n, buffer=K)`: compiled code fills
   $`K`$ states ahead and the generator hands them out one at a time. Without
   `buffer`, `run` behaves as today
   ([Interface Changes](compilation-design/Interface%20Changes.md#buffered-run)).
9. **User code in numba calls FRLab's kernels.** The handles get a numba type,
   so that a user's own `@numba.njit` function can take a compiled update or
   Boolean function as an argument and call it with no return to Python. The
   direction is decided; the details are proposed
   ([User Code in Numba](compilation-design/User%20Code%20in%20Numba.md)).

## Approved

- **The interface changes** to `FeedbackFunction._compiled`,
  `_compiled_inplace` and `BooleanFunction._compiled`, which become handles,
  with `F(state, out=buf)` in place of `_compiled_inplace` and no separate
  `step_into`; and the removal of the numba function types in their callers. A
  single register's `_state` and `_prev_state` do not change; a batch
  register's are $`m \times n`$ `uint8` arrays. The condition is that the public
  API does not change: `FeedbackRegister`'s methods (`clock`, `run`, `period`)
  stay the way to run a register and use the compiled update whenever
  `compile()` has been called, and the drivers behind them are internal to
  `Compilation`. [Interface Changes](compilation-design/Interface%20Changes.md)
  lists every current reader.
- **`llvmlite` as a direct dependency** in `pyproject.toml`
  ([Architecture](compilation-design/Architecture.md#repository-work-that-comes-with-the-package)).
- **Work in one branch**, each step of the order of work below a commit of its
  own, tested before it is committed and measured with the benchmark suites it
  touches.

## Proposed, pending the author's sign-off

- **The batch register's `period()`**, returning two arrays, periods and
  preperiods, with $`-1`$ where no repeat was found within the limit
  ([Interface Changes](compilation-design/Interface%20Changes.md#a-register-holding-a-batch)).
- **The package layout** of `FRLab.Compilation` and the facts each register
  family reports to it
  ([Architecture](compilation-design/Architecture.md#package-layout)). How
  `BooleanFunction.compile` reaches it without breaking the dependency order is
  settled: by an import inside the method, or by attaching the method from
  `Compilation` over a placeholder that raises
  ([Architecture](compilation-design/Architecture.md#dependency-order)).
- **Array APIs** that compute natively and return arrays: `reg.states(n)`,
  `reg.keystream(n, f)` and `reg.blocks(n, size=65536)`, names included
  ([Interface Changes](compilation-design/Interface%20Changes.md#array-apis)).
  They and buffered `run()` are the
  [run-into-buffer driver](compilation-design/Layouts%20and%20Observation.md#a-run-into-buffer-driver)
  called from Python.
- **The details of user code in numba**: the handles' numba type through
  `numba.extending`, a decorator `@frlab.jit` (`numba.njit` with
  `cache=True` and `nogil=True`), and helpers callable from numba
  ([User Code in Numba](compilation-design/User%20Code%20in%20Numba.md)).
- **Two safeguards added in writing the design up**, not yet discussed with the
  author: each fact a register family reports is checked against `fn_list`
  before a strategy uses it
  ([Strategies for Linear Registers](compilation-design/Strategies%20for%20Linear%20Registers.md#facts-and-the-check-against-the-update)),
  and the disk cache's key includes the target processor, the optimization
  level and the LLVM version as well as the IR
  ([Architecture](compilation-design/Architecture.md#the-cache)).

## Order of work

1. **One path end to end.** The intermediate representation with only the
   generic strategy (the update evaluated gate by gate); the byte and
   bit-sliced layouts; the llvmlite backend; the handles, with their numba
   type, which is also the call path from Python, and the calls by array shape
   (decision 7); the period and run drivers; `FeedbackRegister` and the current
   readers of the compiled functions switched over; the numba backend kept for
   the transition; benchmarked against the numba path and against hand-written
   reference kernels.
2. **Leaving Python less**: the register holding a batch (decision 7), the
   opt-in buffered `run()` (decision 8), the array APIs, `@frlab.jit` and the
   helpers callable from numba.
3. **The family strategies, one at a time**, each with its identity written
   down in these pages, a spec test comparing it with the uncompiled evaluation
   on random states, and the author's review of the mathematics: packed Galois
   and Fibonacci LFSRs, MPR by carry-less multiplication, the TFunction counter
   by addition, FCSR arithmetic on the numerator, and the CMPR split into
   linear blocks and chaining.
4. **The planner**, once there are two strategies to choose between.
5. **Tiered compilation, chunking and the cache**, in the order the
   compile-time measurements call for
   ([Measurements](compilation-design/Measurements.md#compile-time-against-kernel-size)).

**Status.** Step 1 is implemented, except for two parts moved to step 2: the
handles' numba type, so the risk below about passing a handle into numba code
is still open, and the C reference kernels. Calls from Python go through
drivers compiled once with declared signatures, which take the kernel's
address as an integer (`Compilation/Drivers.py`). Against the numba path, on
the targeted benchmarks of 2026-12-11: `period()` 30 to 70% faster,
`compile()` 74 to 99% faster, cube equation generation 75% faster and the
fast algebraic attack 82% faster, with `clock()` and `run()` level within 12%.

Alongside these, hand-optimized reference implementations (a packed Galois
LFSR, an MPR by carry-less multiplication, a bit-sliced batch, and the FCSR
numerator step) are written in C and added to the benchmarks, compiled in the
Benchmark workflow, so that "competitive" is a number each release holds or
loses. A benchmark of a user-style numba loop over a compiled handle, which
clocks and looks at every state, is added with them
([User Code in Numba](compilation-design/User%20Code%20in%20Numba.md#checking-competitive)).
Like every benchmark they check their own results, here against FRLab's
uncompiled evaluation; and changing what one does means renaming it
([Benchmarks](../../contributing/Benchmarks.md)).

## Risks

- **llvmlite's interface changes.** llvmlite follows numba's releases, and its
  API changes between them: the prototype already met one change,
  `create_pipeline_tuning_options` no longer accepting `size_level`. Every
  call into llvmlite therefore goes through one adapter module,
  `Backends/LLVM.py`.
- **LLVM's compile time grows faster than linearly** on one large
  straight-line function. Code generation at O3 took 0.09 s for an unrolled
  update of 1,665 operations and 11.1 s for one of 26,362
  ([Measurements](compilation-design/Measurements.md#compile-time-against-kernel-size)).
  Tiered compilation, chunking and caching are the mitigations; only the first
  has a measurement behind it.
- **Passing a handle into numba code is untried.** The call path itself is
  measured: an llvmlite-compiled kernel called through a one-line `@njit`
  wrapper cost 165.6 ns per call from Python, level with today's compiled
  update at 161.1 ns, against 1,414.5 ns through ctypes, and 13.5 ns per clock
  inside a numba loop
  ([Measurements](compilation-design/Measurements.md#calling-an-llvmlite-kernel-from-numba)).
  There the kernel was a constant of each njit function. Passing a handle as an
  argument needs a numba type for it, built with `numba.extending`; that was
  not tried, and step 1 has to establish it. If it fails, a wrapper compiled
  per kernel, as in the probe, still serves calls from Python.
- **galois arrays inside numba may be silently wrong.** A galois `FieldArray` is
  a numpy array subclass, and it is believed, not verified, that numba types it
  as a plain integer array, so that field arithmetic written on it in a user's
  njit function would be integer arithmetic
  ([User Code in Numba](compilation-design/User%20Code%20in%20Numba.md#limits)).
  To be tested early.
- **Code outside the compiler reads the state as bytes.** The cube attacks
  pass `state._state`, a `uint8` array with one byte per bit, straight to
  compiled functions, and users' code can do the same, so that form is part of
  the public surface in practice. The proposal leaves a single register's
  `_state` unchanged
  ([Interface Changes](compilation-design/Interface%20Changes.md)).
- **A strategy that is wrong is silently wrong.** A family strategy replaces the
  gate-by-gate evaluation with an identity; an identity applied in the wrong bit
  order produces plausible states. Each strategy gets a spec test against the
  uncompiled evaluation, and the facts it relies on are checked against
  `fn_list` before use
  ([Strategies for Linear Registers](compilation-design/Strategies%20for%20Linear%20Registers.md#facts-and-the-check-against-the-update)).

## Parts

Reading this design means reading every part, in order; each relies on the
parts before it. Where a part mentions something a later part works out, such
as the list of strategies that keep the cells exact in the first part, it links
ahead to it, and the mention can be read without the link.

<!-- toctree -->
- [Layouts and Observation](compilation-design/Layouts%20and%20Observation.md):
  the byte, packed and bit-sliced layouts, the conversions between them, which
  strategies keep the register's cells exact, and the rule for methods that
  expose the state at every clock.
- [Measurements](compilation-design/Measurements.md): the prototype, its period
  loop against numba's, bit-sliced throughput, compile time against kernel
  size, and calling an llvmlite kernel from numba, with the conditions of each.
- [Strategies for Linear Registers](compilation-design/Strategies%20for%20Linear%20Registers.md):
  the hardware instructions, and the identities behind packed Galois and
  Fibonacci LFSRs, an MPR by carry-less multiplication with its reduction,
  jump-ahead by square-and-multiply with what it is for (skipping, decimation,
  one long run as a batch), many output bits per step, and the CMPR split.
- [Strategies for Arithmetic Registers](compilation-design/Strategies%20for%20Arithmetic%20Registers.md):
  the TFunction counter as one addition, and the FCSR computed on its
  numerator, one bit or many bits at a time, with what that does not give.
- [Architecture](compilation-design/Architecture.md): the layers from the DAG to
  machine code, the planner, the backends and drivers, the proposed package
  layout and dependency order, and what moves into it.
- [Interface Changes](compilation-design/Interface%20Changes.md): calls by
  array shape, the proposed handles that replace the compiled functions, the
  register holding a batch, buffered `run()` and the array APIs, the call path
  from Python, and every current reader of the attributes that change.
- [User Code in Numba](compilation-design/User%20Code%20in%20Numba.md): the
  handles' numba type, `@frlab.jit`, helpers callable from numba, deferred
  inlining into user code, and the limits of what numba compiles.
- [Alternatives and Deferred Work](compilation-design/Alternatives%20and%20Deferred%20Work.md):
  other languages for generated code and for a native core, a machine-code
  generator of our own, the algebraic period, a named method for batches,
  buffered `run()` by default, ctypes, inlining into user code, how the three
  ways of returning to Python less compare, and the GPU.
