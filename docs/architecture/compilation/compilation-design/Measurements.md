# Measurements

This part of [Compilation Design](../Compilation%20Design.md) records what was
measured before the design was settled: a prototype's period loop against
numba's, the throughput of bit-sliced updates, how compile time grows with the
size of a kernel, and what it costs to call an llvmlite-compiled kernel from
numba; and, measured after it was built, the period search on the packed
layout. The layouts are those of
[Layouts and Observation](Layouts%20and%20Observation.md).

## Conditions

Tables 1 to 3 were measured on 2026-12-11, and Table 4 on 2026-12-12 (its
section gives its conditions), on one Windows 11 machine with an AMD
Zen 5 processor (llvmlite reports it as `znver5`; AVX-512 is available), under
Python 3.15.2, numba 0.68.1, and llvmlite 0.50.0 with LLVM 22.1.0. Each figure
is the minimum over 3 runs. On this kind of machine run-to-run noise is about
±7%, and speed has drifted by a factor of two between sessions
([Compiled Evaluation](../../registers/Compiled%20Evaluation.md)), so compare
figures within one table, not across tables.

Tables 1 and 2 ran in a Python whose installed FRLab was a stale, non-editable
copy of 0.1.3. That copy was compared with `dev` afterwards: they differ only in
docstrings, a `yield from` refactor in `FeedbackRegister.run`, and a CMPR
validation method, and the compile, period and optimizer code is identical, so
the tables stand. The installation has since been replaced by an editable one.
Table 3 ran in the repository's `.venv`, against the source tree on `dev`.

The registers are those of `benchmarks/targets.py`, under the names the
benchmark suites give them: `fibonacci_64` is `fibonacci(64)`, `cmpr_61` is
`cmpr("cmpr61")` (blocks of 31, 17 and 13 bits), `cmpr_28_cubic` is
`cmpr("cmpr28", max_and=3)` (blocks of 13, 7, 5 and 3 bits, chaining products
of up to three factors), and `tfunction_32` is `tfunction(32)`.

## The prototype

A throwaway script, not in the repository, lowered `optimize(fn.fn_list)`
([Logic Optimization](../../boolean-logic/Logic%20Optimization.md)) straight to
LLVM IR text: one byte load per state bit, one instruction per two-input gate
(gates with more inputs folded from the left), and NOT as XOR with 1 in the byte
layout or with all ones in the sliced layout. The kernel's signature was

```text
void step(const T* noalias in, T* noalias out)
```

where `T` is a byte, a 64-bit word, or a vector of eight 64-bit words, and
`noalias` promises LLVM that the two pointers never refer to overlapping
memory, which lets it reorder loads and stores freely. The IR was optimized
with llvmlite's new pass manager at O3 for the host CPU, compiled to machine
code in memory by MCJIT (LLVM's JIT engine as llvmlite exposes it), and called
from Python through ctypes.

## The period loop

Table 1 gives nanoseconds per clock actually run in an unsafe period loop (one
that compares each state with the start state), from the all-ones start state
with a limit of 20 million clocks.

- **numba** is `FeedbackRegister.period(safe=False)` after warm-up: the library's
  code at the time, before `Compilation`.
- **Pointer call** is the kernel compiled in a module of its own, marked
  `noinline`, and called through a function-pointer argument from a loop written
  in LLVM IR, in the byte layout, comparing states byte by byte and stopping at
  the first difference, as `_same_state` does.
- **Inlined** is the same loop with the kernel marked `alwaysinline` in the
  same module.
- **64 lanes** and **512 lanes** are a loop of 2 million clocks over random
  states in the bit-sliced layout, kernel inlined, with 64-bit words and with
  vectors of eight 64-bit words. The figure is time divided by clocks times
  lanes: nanoseconds per register per clock.
- **Compile** is parsing, O3 and code generation for the kernel and the loop
  together.

| Register | Compile (llvmlite) | numba | Pointer call | Inlined | 64 lanes | 512 lanes |
|---|---:|---:|---:|---:|---:|---:|
| `fibonacci_64` | 29.7 ms | 23.7 | 5.5 | 10.6 | 0.134 | 0.0398 |
| `cmpr_61` | 30.7 ms | 31.0 | 18.5 | 19.0 | 0.207 | 0.0427 |
| `cmpr_28_cubic` | 21.7 ms | 23.0 | 12.2 | 12.1 | 0.106 | 0.0114 |
| `tfunction_32` | 23.5 ms | 20.6 | 11.3 | 46.3 | 0.157 | 0.0255 |

A fifth case, the 8-bit CMPR unrolled 4 clocks, is left out: its period from the
all-ones state is short, so its figure per clock is mostly the fixed cost of
calling the loop.

numba's compile times for the same updates, from a separate run and measured as
`compile()` plus the first clock, were 0.17 s for `fibonacci_64`, 0.31 s for
`cmpr_61`, 0.17 s for `cmpr_28_cubic`, 0.23 s for `tfunction_32`, and 0.08 s for
the unrolled 8-bit CMPR.

### What the table shows

- **Compile time.** llvmlite compiled kernel and loop 5.7 to 10 times faster than
  numba compiled the update (29.7 ms against 0.17 s for `fibonacci_64`, 30.7 ms
  against 0.31 s for `cmpr_61`). The two measure slightly different things:
  numba's figure includes its first call, and its period loop was compiled
  already, when the module was imported.
- **The byte layout with a lean signature.** The pointer-call loop ran 1.7 to
  4.3 times faster than numba's loop (18.5 against 31.0 ns for `cmpr_61`, 5.5
  against 23.7 ns for `fibonacci_64`). Both call the update through a pointer
  once per clock. One difference between them is how the arrays are passed: the
  prototype passes two bare pointers, where numba passes each array as a record
  carrying its data pointer together with its length, element size and strides.
  That this difference accounts for the per-call cost measured in
  [Compiled Evaluation](../../registers/Compiled%20Evaluation.md) §3 (an update
  that does nothing cost 18.9 ns per clock through numba's pointer) is an
  inference; the two loops differ in other ways too, and nothing isolated it.
- **Inlining.** Inlining the kernel was level with the pointer call for the two
  CMPRs, made `fibonacci_64` 1.9 times slower (10.6 against 5.5 ns), and made
  `tfunction_32` 4.1 times slower (46.3 against 11.3 ns). The causes were not
  investigated. This is why inlining is a per-register choice for the planner
  (decision 4 of the overview), not a rule. With no planner built, the period
  searches on the byte layout call the kernel, and those on the packed layout
  inline it when its residue is small ([Table 4](#the-period-on-the-packed-layout)).
- **Bit-slicing.** At 512 lanes one register cost 0.011 to 0.043 ns per clock:
  about 140 to 1,070 times less than the pointer-call loop clocking one
  register, and about 600 to 2,000 times less than numba's. This helps batch
  workloads, which clock many independent states, and not `period`, which
  follows one state. It agrees
  with [Compiled Evaluation](../../registers/Compiled%20Evaluation.md) §4, which
  found the gap to the machine's limit in the design of the compiled code, not
  in the compiler.

## Compile time against kernel size

Table 2 compiles one update unrolled to several depths: `cmpr_61` composed with
itself $`d`$ times (`fn.iterator(d)`), optimized once with
`Optimization.optimize`, and the same optimized DAG given to both compilers.
The operation count after optimization grows linearly with $`d`$: 1,665 at
$`d = 16`$, 6,605 at $`d = 64`$, 26,362 at $`d = 256`$.

- **numba**: the straight-line program (`FeedbackFunction._straight_line_program`)
  wrapped in a function and compiled with `numba.njit`, timed as its first call
  (compile and run), each depth in a fresh process.
- **llvmlite**, its stages timed separately: the optimization pipeline ("opt")
  and code generation ("cg") at each level. At O0 no optimization passes run and
  code generation is at its lowest level.
- **call**: the mean time of one kernel call from Python over 1,000 calls,
  through numba's dispatcher for numba, and through ctypes for llvmlite.

Every kernel was checked against $`d`$ uncompiled clocks. Parsing the IR took at
most 0.05 s, and generating its text at most 0.01 s, at every size. The run at
$`d = 1024`$ was interrupted before it finished.

| Operations | numba compile | O0 opt + cg | O1 opt / cg | O3 opt / cg | numba call | O0 call | O1 call | O3 call |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,665 | 2.04 s | 0.00 / 0.01 s | 0.10 / 0.08 s | 0.10 / 0.09 s | 379 ns | 2,409 ns | 1,783 ns | 1,797 ns |
| 6,605 | 5.76 s | 0.00 / 0.02 s | 0.51 / 0.56 s | 0.52 / 0.81 s | 1,678 ns | 4,971 ns | 2,814 ns | 2,869 ns |
| 26,362 | 27.69 s | 0.00 / 0.09 s | 2.58 / 6.55 s | 2.62 / 11.12 s | 7,272 ns | 15,025 ns | 7,412 ns | 7,345 ns |

### What the table shows

- **Code generation grows faster than the kernel.** Each row has about four
  times the operations of the row before (3.97 and 3.99 times), while code
  generation at O3 grew 9 and then 14 times (0.09, 0.81, 11.12 s). Skipping
  numba's own front end therefore does not remove the growth: counting opt and
  cg together, llvmlite at O3 compiled about 11 times faster than numba at
  1,665 operations (0.19 against 2.04 s) and about 2 times faster at 26,362
  (13.7 against 27.7 s).
- **O0 stays small.** At O0 the time stayed under 0.1 s at every size, but its
  code ran about 2 times slower than O3's at the largest size (15,025 against
  7,345 ns per call).
- **The call path.** The totals per call through ctypes exceeded numba's by
  1,418 ns at 1,665 operations and 1,191 ns at 6,605, and by only 73 ns at
  26,362. If the two kernels took equal time, the difference would be the cost
  of the call path alone and would not shrink with size; it does shrink, so the
  kernels' own times differ at the larger sizes, and this table does not
  separate the two costs. What it does show is that for kernels of up to 6,605
  operations a call through ctypes cost 1.2 to 1.4 µs more in total than one
  through numba's dispatcher. That is more than a whole clock of any register in
  Table 1, so calls from Python once per clock must not go through ctypes.
  Table 3 (last section) separates the call from the kernel.
- **Not measured.** Which LLVM pass or stage of code generation dominates the
  growth was not measured.

Three mitigations for compile time were considered. The table supports the
first; the other two are untested:

- **Tiered compilation.** Compile at O0 at once and at O3 later, for a run long
  enough to repay it. The table supports it: O0 compiled in under 0.1 s at every
  size, at the cost of code about half as fast. This is close to the "design
  between the two" of
  [Compiled Evaluation](../../registers/Compiled%20Evaluation.md) §3, which
  starts a period search in a shared loop and moves to a specialized one only if
  the search runs long, and which the library does not implement. Of it, only
  a threshold is built: with `opt_level=None`, a kernel of more than
  `Runtime.FAST_COMPILE_ABOVE` (8,000) gates is compiled at O0 and never
  recompiled at O3.
- **Chunking.** Split a very large kernel into pieces of about 2,000 operations.
  LLVM's instruction selection works on one basic block at a time, so bounding
  the size of what it is given at once should bound its cost. Untested and not
  built, and since the dominant stage was not measured, it is not known that
  instruction selection is where the time goes.
- **A disk cache** of compiled kernels, so that a kernel compiled once is not
  compiled again. Untested and not built.

## Calling an llvmlite kernel from numba

Table 3 tests the call path the design relies on: a kernel compiled by
llvmlite, called from Python and from inside numba-compiled code.

The kernel was `cmpr_61`'s update, optimized with `Optimization.optimize` and
lowered to LLVM IR exactly as in [the prototype](#the-prototype), in the byte
layout, with the signature `void k(ptr noalias in, ptr noalias out)`; it was
optimized at O3 and compiled by MCJIT. Its address was wrapped as a ctypes
function object, `CFUNCTYPE(None, c_void_p, c_void_p)(address)`, which numba
can call in nopython mode (the mode `numba.njit` compiles in, where every value
has a numba type and no Python object is touched). Inside a `@numba.njit`
function it was called as `kernel(a.ctypes, b.ctypes)`, passing the two arrays'
data pointers. The kernel was correct on one clock, and on 1,000 clocks inside
the njit loop, each equal to the uncompiled clock. Each figure is the minimum of
3 runs; the per-call figures are over 1,000,000 calls, and the loop figure over
20,000,000 clocks.

| Path | ns |
|---|---:|
| the ctypes function object, called from Python | 1,414.5 per call |
| a one-line `@njit` wrapper that calls the kernel, called from Python | 165.6 per call |
| the numba-compiled update of the time (`fn.compile()`, then `_compiled_inplace(a, b)`, both since replaced by the handle), called from Python | 161.1 per call |
| inside a user-style `@njit` loop: clock, swap the two buffers, add `a[0]` to a counter (a stand-in for analysing each state) | 13.5 per clock |

### What the table shows

- **Calls from Python.** Through a numba wrapper the llvmlite kernel cost
  165.6 ns per call, level with the numba-compiled update at 161.1 ns (within the
  ±7% noise), so `clock()` need not get slower under the design. Through ctypes
  it cost 1,414.5 ns, about 8.5 times more, which rules ctypes out for calls
  once per clock, as the reading of Table 2 had estimated.
- **Where the time of a call from Python goes.** Inside numba the same kernel,
  together with the swap and the counter, took 13.5 ns per clock, so the kernel
  itself takes at most that, and at least 152 ns of each 165.6 ns call from
  Python is the cost of entering compiled code from Python. That is an inference
  from the two rows, which come from different loops; nothing isolated it.
- **Analysis inside numba.** Code in numba that clocks and looks at every state
  ran at 13.5 ns per clock. A Python loop over `run()` with an empty body costs
  50 to 66 ns per state in the `registers.run_compiled` benchmarks
  ([Compiled Evaluation](../../registers/Compiled%20Evaluation.md) §2), and any
  analysis written in its body adds Python's cost per operation. The 13.5 ns is
  also below the numba period loop of the time for the
  same register, 31.0 ns in [Table 1](#the-period-loop); Table 1 was a different
  run on the same day, so that comparison is to be taken with care.
- **What was not tried here.** In this probe the kernel was a global constant
  of each njit function, fixed when that function compiled, so each kernel
  needs njit functions of its own. Passing a handle into a user's njit function
  as an argument, so that one compiled function serves every kernel, needs a
  numba type for the handle; that was built afterwards, and the same loop
  through it measured 13.7 ns per clock
  ([User Code in Numba](User%20Code%20in%20Numba.md#handles-inside-numba)).
  No compile time is recorded for the wrapper.

## The period on the packed layout

Table 4 compares the period search on the packed layout
([Facts, and the residue](Strategies%20for%20Linear%20Registers.md#facts-and-the-residue))
with the same search on the byte layout, in the `registers.period_compiled`
and `registers.period_compiled_unsafe` benchmarks, run on 2026-12-12 on the
machine of [Conditions](#conditions), with a budget of 3 s each: the median of
its repetitions. The byte-layout figures were taken the day before, at the
commit before the packed form, by the same benchmarks with the same budget.
Per clock is the unsafe search's time over its count of clocks, the period.

**Table 4.** Period searches, packed against bytes.

| Register | Facts and residue | Brent's search, bytes → packed | Unsafe search, bytes → packed | Per clock, packed |
|---|---|---|---|---|
| `fibonacci_23` | a `Shift`, no residue | 119.4 → 19.2 ms | 47.6 → 7.4 ms | 0.88 ns |
| `galois_23` | a `Shift`, no residue | 119.6 → 13.7 ms | | |
| `mpr_23` | a `Product`, no residue | 113.0 → 14.4 ms | | |
| `tfunction_24` | an `Increment`, no residue | 415.2 → 53.8 ms | 138.6 → 17.8 ms | 1.06 ns |
| `cmpr_23` | three `Product`s, 34 residue gates | 225.6 → 135.0 ms | 90.4 → 44.2 ms | 5.5 ns |
| `crossjoin_23` | a `Shift`, 13 residue gates | 135.2 → 71.0 ms | | |
| `fcsr_24` | none, so bytes in both | 378.2 → 386.8 ms | | |

### What the table shows

- **A register its facts describe exactly** finds its period 6 to 8 times
  faster: the state stays in a machine register for the whole search, and a
  clock is a few instructions. The Fibonacci LFSR's clock is a shift, an AND, a
  parity and an OR, at 0.88 ns; the counter's is a count of leading zeros, a
  shift, a negation and two logical operations, at 1.06 ns.
- **A residue** costs about two instructions a gate beyond the gate itself, to
  read its bits out of the word and put its result back, so the CMPR and the
  CrossJoin gain 1.9 to 2 times. Their residues are compiled on single bits;
  computing the chaining on whole words is not tried.
- **Compiling the packed form** is left to the first `period()`: planning (the
  ANF of every bit) took 1 to 3 ms for the registers above, and compiling the
  kernel with its searches 15 ms for `mpr_61` and 16 ms for `cmpr_23`. Inlining
  an update of more than 16 residue gates into the five calls of the searches
  took 71 ms for `cmpr_23` and 102 ms for `cmpr_61`, against 16 and 23 ms
  calling it, for a 5% slower search, so such updates are called
  (`Backends.LLVM.INLINE_RESIDUE_GATES`).

