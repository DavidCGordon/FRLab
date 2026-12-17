# Architecture

This part of [Compilation Design](../Compilation%20Design.md) describes the
layers between a feedback function and machine code, the package that holds
them, and what moves into it from elsewhere in the library. It uses the
layouts of [Layouts and Observation](Layouts%20and%20Observation.md), the
measurements of [Measurements](Measurements.md), and the strategies of the two
strategy parts. The package layout below was **proposed**, pending the
author's sign-off; the package now exists, and where the modules built differ
from the proposal is listed under it. The dependency order is implemented.

## The layers

1. **Front end**: the `BooleanFunction` DAG of each bit, as today, together with
   facts the register family reports about its update.
2. **The intermediate representation** (IR), FRLab's own: a straight-line
   program over one lane type (`Compilation/IR.py`).
3. **Passes** over the DAG and the IR: logic optimization, structure detection,
   lowering to a strategy, unrolling, instruction ordering, chunking. Logic
   optimization and lowering are built; the others are planned.
4. **The planner**, which chooses a strategy, a layout, whether to inline, and
   an optimization level for each update and workload. Not built.
5. **Backends**, which turn the IR into LLVM IR and machine code, or into C
   source. The LLVM backend is built, and a numba backend beside it; the C
   source export is planned.
6. **Drivers**: the period search, runs, batch evaluation, cube sums and
   keystreams, generated the same way as kernels. As built, the drivers are
   numba functions that call a kernel by address (`Compilation/Drivers.py`),
   except the period searches on the packed layout, emitted in LLVM IR with
   the kernel; cube sums and keystreams are the user's loops (decision 10 of
   the overview).
7. **The Python API**: `compile()` and a few flags (`optimize`, `backend`,
   `opt_level`). Layouts and strategies stay internal.

## Facts from the register families

A family class does not generate code. It reports facts about blocks of its
update, by overriding `FeedbackFunction.compilation_facts`, with the fact
classes of `Compilation/Facts.py`: an MPR reports `Product` ("multiply by $`U`$
modulo $`P`$ over these bits"), from the polynomials it already stores; a
Galois LFSR, a `Shift` with its tap word; a Fibonacci LFSR and a CrossJoin, a
`Shift` with the bits its top bit XORs; a `TFunction`, an `Increment` with the
top bit least significant; a CMPR, one `Product` per MPR block. An FCSR reports
nothing yet, nor does a Galois or Fibonacci LFSR after `invert()`.
Compilation never imports `FeedbackFunctions`, and a family is an
extension of it rather than a part: the families import the fact classes, as a
family outside the library would.

A fact computes its block's next value with a few word operators (`^ & | + -`,
shifts, `parity`, `reverse`, `highest_bit`; `Facts.Word`), which the LLVM
backend writes as instructions and `Facts.PythonWords` computes on Python
integers. A new kind of fact is therefore a class with a `step` written in
those operators, and an ANF where it is not linear; no backend changes. The
instructions themselves (when a product becomes CLMUL, a parity `POPCNT`) are
the backend's choice. As built, the backend emits one LLVM instruction per
operator, and a parity, a reversal and a highest bit as the generic
intrinsics `llvm.ctpop`, `llvm.bitreverse` and `llvm.ctlz`; no product becomes
CLMUL yet. Nothing a fact says is trusted: whatever its ANF does not
account for in `fn_list` is compiled beside it, gate by gate, as a residue
([Strategies for Linear Registers](Strategies%20for%20Linear%20Registers.md#facts-and-the-residue)).

**Node classes beyond the basic gates.** The logic optimizer carries a node it
does not recognize through unchanged as an *atom*
([Logic Optimization](../../boolean-logic/Logic%20Optimization.md) §1), and
today's generated code asks every node for its own text through its
`_generate_python` hook
([BooleanFunction Traversal and Code Generation](../../boolean-logic/BooleanFunction%20Traversal%20and%20Code%20Generation.md)
§2). The fusion nodes of `BooleanLogic/SAT.py` compile this way today, and a
test checks it (`test_a_dag_with_a_fusion_node_compiles`). The generic
lowering therefore needs either a hook through which a node class produces IR,
or a rule that expands such nodes into basic gates first. Which of the two is
not yet decided. As built, neither: the lowering raises on such a node
(`Lowering.Unsupported`), and the whole function or update is compiled from
its generated Python by the numba backend instead.

## The intermediate representation

A kernel in the IR is a **straight-line program**, a sequence of operations with
no branches, each reading earlier results or the input state and producing one
value. The operations:

- bitwise AND, OR, XOR and NOT; shifts and rotations;
- population count and parity;
- integer addition;
- carry-less multiplication, and multiplication modulo a fixed polynomial
  $`P`$;
- bit gather and scatter (`PEXT`, `PDEP`) and bit reversal;
- application of a fixed bit matrix.

Every value has a **lane type**: byte per bit, a packed word, or a bit-sliced
word or vector ([Layouts and Observation](Layouts%20and%20Observation.md#three-layouts)).
The operations are those the strategies need, at the level the strategies are
stated; LLVM IR has no "multiply modulo $`P`$" or "apply a bit matrix", and the
passes that choose between strategies work before those operations are broken
into instructions. The same IR is what the C backend lowers, and what a GPU
backend would lower later.

**As built**, `IR.Program` has only the operations of the gate-by-gate
strategy: reading a state bit, the constants 0 and 1, NOT, and two-input AND,
OR and XOR. Every value is one bit of a lane, and the backend gives the lane
its type: a byte on the byte layout, a word or vector on the bit-sliced
layout. The word operations of the packed strategy (shifts, addition and
subtraction, parity, bit reversal, the highest set bit) are not IR
operations: a fact's word program (`Facts.Word`) writes them into LLVM IR
directly ([Facts from the register families](#facts-from-the-register-families)).
Carry-less multiplication, `PEXT` and `PDEP`, and bit matrices are not
implemented.

## Passes

- **Logic optimization.** `BooleanLogic/Optimization.py`, unchanged: a rewrite
  of the DAG into a DAG with fewer two-input operations
  ([Logic Optimization](../../boolean-logic/Logic%20Optimization.md)).
  Implemented: `Lowering.choose_functions` uses the rewrite when it has fewer
  operations.
- **Structure detection** (planned) on a DAG for which no family reports facts: which bits
  are only a shift of another bit, the linear part of the update
  (`FeedbackFunction.is_linear` already decides whether the whole update is
  linear, from each bit's ANF), and whether a linear map is a polynomial
  multiplication. How the last is decided for a DAG with no facts is not worked
  out; the facts cover the library's own classes.
- **Lowering** the DAG to the IR of the chosen strategy. Implemented for the
  gate-by-gate strategy (`Compilation/Lowering.py`); the packed strategy
  lowers only its residue this way (`Compilation/Packed.py`).
- **Unrolling and jump-ahead** (planned). Unrolling composes the update with itself
  (`FeedbackFunction.iterator`) and optimizes the result; for `cmpr_61` the
  operation count after optimizing grew linearly with the depth
  ([Measurements](Measurements.md#compile-time-against-kernel-size)). Jump-ahead
  is the linear strategies' precomputed power
  ([Strategies for Linear Registers](Strategies%20for%20Linear%20Registers.md#jump-ahead)).
  The period driver compares every state, so it would gain from an unrolled
  kernel only by comparing each intermediate state as well; that is not
  planned.
- **Instruction ordering** (planned). For a given order of a straight-line program, the
  values live at each point (computed and not yet used for the last time) are
  known exactly from the DAG, so a pass can choose orders that keep that number
  small, and with it the values LLVM has to keep in memory rather than in
  registers. The pass is a heuristic; no order is claimed to be the best. The
  current code generator's layout choices were measured with the same concern
  ([Logic Optimization](../../boolean-logic/Logic%20Optimization.md) §6).
- **Chunking** (planned). A kernel of more than about 2,000 operations is split into
  pieces, compiled as separate functions that pass intermediate values through
  memory, to bound LLVM's compile time; untested and not built
  ([Measurements](Measurements.md#compile-time-against-kernel-size)).

## The planner

The planner chooses, for one update and one workload, a strategy, a layout,
whether the driver inlines the kernel, and an optimization level. Its inputs:

- the update: its DAG and the facts that passed their check;
- the workload: one register clocked many times or a batch; the observation
  pattern, which by the
  [observation rule](Layouts%20and%20Observation.md#the-observation-rule)
  excludes strategies that are not cell-exact whenever cells are exposed or
  compared; and the expected number of clocks, where it is known;
- the processor's features.

It decides by a cost model, or, for long runs, by timing the candidates at
compile time and keeping the fastest. That is the approach of FFTW, a C library
for Fourier transforms, which times candidate algorithms for a transform of a
given size on the machine it runs on and keeps the fastest. The choice is
cached. Inlining is one of the choices, not a rule: under numba it made the
unsafe period loop of small registers about 4 times faster
([Compiled Evaluation](../../registers/Compiled%20Evaluation.md) §3), while in
the prototype it was level for two registers and slower for two others
([Measurements](Measurements.md#the-period-loop)). The planner is built once
there are two strategies to choose between (step 4 of the overview's order of
work).

**Not built.** There are now two strategies, gate by gate and packed, and the
choices between them are made without a planner, each where it arises:

- whether an update has a packed form: `Packed.plan` builds one from the
  family's facts, and drops it when its residue needs more gates than the byte
  kernel's gates plus one per cell; only `period()` uses it;
- whether a period search on the packed layout inlines the update: when its
  residue has at most `Backends.LLVM.INLINE_RESIDUE_GATES` gates
  ([Measurements](Measurements.md#the-period-on-the-packed-layout));
- whether a register inside a user's numba code is held packed: by timing both
  kernels once, the FFTW-like approach above (`CompiledUpdate.clocks_packed`;
  [User Code in Numba](User%20Code%20in%20Numba.md#how-the-state-is-held));
- whether a call on an array of states is bit-sliced: when the batch has at
  least 64 rows and the kernel's gates outnumber the bits it reads and writes
  (`Runtime`);
- the optimization level: with `opt_level=None`, O0 above
  `Runtime.FAST_COMPILE_ABOVE` gates and O3 otherwise.

## Backends

- **`Backends/LLVM.py`** turns the IR into LLVM IR, selects intrinsics from the
  processor's features (llvmlite reports the host processor's name and feature
  list), and compiles in tiers: O0 at once, O3 when a run is long enough to
  repay it ([Measurements](Measurements.md#compile-time-against-kernel-size)).
  It is the only module of `Compilation` that calls llvmlite's binding to
  LLVM, so that a change in that interface touches one file. As built, it
  compiles for the host processor with MCJIT; the processor's features choose
  only the width of a bit-sliced block (`slice_words`), the intrinsics it
  emits are generic, and there are no tiers, only the fixed threshold of
  [the planner](#the-planner) above.
- **A C backend** (planned, not written) exports C source from the same IR,
  for users who embed a register in their own C, Rust or Zig. It is separate
  from `generate_c` and `generate_python`, which stay as human-readable
  generators of one function's code
  ([BooleanFunction Traversal and Code Generation](../../boolean-logic/BooleanFunction%20Traversal%20and%20Code%20Generation.md)
  §3).
- **`Backends/Numba.py`** is the earlier path, compiling generated Python with
  numba, kept while the transition lasts (`backend="numba"`), then deleted. As
  built, it is also where a function or update holding a node class the
  lowering does not know is compiled.

A GPU would be one more backend: the bit-sliced IR lowered to 32-bit lanes, and
a batch driver that generates its inputs and reduces its outputs on the device
([Alternatives and Deferred Work](Alternatives%20and%20Deferred%20Work.md#gpu)).

## Drivers

The drivers are the period search (the unsafe loop and Brent's cycle detection,
[Compiled Evaluation](../../registers/Compiled%20Evaluation.md) §3), the run
into a buffer, batch evaluation, cube sums and keystreams. Each is written
once, over the IR, and emitted the same way as a kernel, calling the kernel or
inlining it as the planner chose. They replace the numba loops that took a
compiled update as an argument before `Compilation`: `FeedbackRegister`'s
`_period_compiled_unsafe_`, `_period_compiled_safe_`, `_run_compiled_` and
`_same_state`, and `CubeEqGenerator`'s `update_states` and `update_evals`.
`CubeEqGenerator` clocks one state per monomial of its variable map, so its
states are a batch, the workload bit-slicing serves.

**As built**, those loops are replaced, differently. The drivers in
`Compilation/Drivers.py` are numba functions with declared signatures,
compiled once and cached by numba, that take the kernel's address as an
integer and call it: one clock, a batch's rows or bit-sliced groups, `run`,
the run into a buffer behind `run(n, buffer=K)` (`run_into`), and the two
period searches, on bytes and on a batch's blocks. Only the period
searches on the packed layout are emitted in LLVM IR beside their kernel
(`Backends.LLVM.packed_ir`), inlining it as [the planner](#the-planner)
section describes. `CubeEqGenerator` holds its states in a batch register and
evaluates its outputs on the register's blocks. Cube sums and keystreams are
the user's loops (decision 10 of the overview).

## The cache

**Not built.** In the design, compiled kernels are cached on disk, keyed by a
hash of the IR; as built, kernels are compiled again in every process, and
only the drivers, being numba functions, are cached on disk, by numba.
**Proposed addition:** the key also includes what the machine code depends on besides the
IR, namely the target processor and features it was compiled for, the
optimization level, and the LLVM version. Without them, a cache shared between
machines, such as one in a network home directory, could hand a kernel that
uses AVX-512 to a processor without it.

## Package layout

**Proposed.**

```text
src/FRLab/Compilation/
├── __init__.py          # public surface: compile_update(), compile_function(), the handles
├── IR.py                # mid-level IR: operations, lane types
├── Facts.py             # the facts families report, and the word operators they compute with
├── Packed.py            # facts plus a residue of gates: the packed strategy (implemented)
├── Lowering.py          # DAG -> IR (the generic strategy)
├── Structure.py         # detection on generic DAGs: shift runs, linear part, polynomial multiply (not built)
├── Strategies/          # one module per family strategy: Packed, CLMUL, Arithmetic, Split (not built)
├── Planner.py           # choose (strategy, layout, inline or not) per workload (not built)
├── Drivers.py           # period (unsafe and Brent), run-to-buffer, batch evaluate, cube sums
├── Backends/
│   ├── LLVM.py          # IR -> LLVM IR, CPU feature detection, O0/O3 tiers
│   ├── C.py             # C source export (not built)
│   └── Numba.py         # the earlier numba path, kept for the transition, then deleted
├── Runtime.py           # handles, kernel lifetime, the call path from Python
├── NumbaTypes.py        # the handles' numba types, for calls from a user's numba code
└── Cache.py             # on-disk cache keyed by a hash of the IR and the target (not built)
```

**As built**, `src/FRLab/Compilation/` has `__init__.py`, `IR.py`, `Facts.py`,
`Packed.py`, `Lowering.py`, `Drivers.py`, `Backends/LLVM.py`,
`Backends/Numba.py`, `Runtime.py` and `NumbaTypes.py`, each with the role
above except where the sections before say otherwise, and three modules the
proposal did not have:

- `Sliced.py`, the bit-sliced layout's conversions and `SlicedStates`, the
  form in which a batch register holds its states
  ([Layouts and Observation](Layouts%20and%20Observation.md#conversions));
- `NumbaRegister.py`, the numba type of `FeedbackRegister`
  ([User Code in Numba](User%20Code%20in%20Numba.md#registers-inside-numba));
- `NumbaComprehensions.py`, `FRLab.njit` and the pass that compiles generator
  expressions
  ([User Code in Numba](User%20Code%20in%20Numba.md#comprehensions-and-generator-expressions)).

The packed strategy is the one module `Packed.py`, for every family, rather
than a module per family under `Strategies/`.

## Dependency order

**Implemented.** `Compilation` sits just above `BooleanLogic`. It imports
`BooleanLogic` (the DAG and `Optimization.py`) and nothing from
`FeedbackFunctions`, `FeedbackRegister`, `Tools` or `Cryptanalysis` when it is
imported; one function, which lets a handle take a register in place of its
state, imports `FeedbackRegister` when it is called (`Runtime`), and
`FeedbackRegister` hands its class to `NumbaRegister` to be given a numba
type. The register families import its `Facts` module to state their facts,
and `FeedbackRegister` and the attacks use its handles and drivers.

One method does not fit: `BooleanFunction.compile` lives in `BooleanLogic`,
below `Compilation`, and making it a wrapper means `BooleanLogic` calling up
into `Compilation`. The author has accepted either of two ways that keep the
method and its callers as they are; the first is implemented:

- import `Compilation` inside the method's body, when it is called, so that
  importing `BooleanLogic` never imports `Compilation`;
- attach the method from above, the way `BooleanANF.py` attaches
  `BooleanFunction.translate_ANF` and `SAT.py` attaches
  `BooleanFunction.tseytin`: `BooleanFunction` defines `compile` as a
  placeholder that raises `NotImplementedError`, and `Compilation` assigns the
  real method to the class when it is imported. Importing any part of `FRLab`
  runs `FRLab/__init__.py`, which imports `FeedbackRegister` and so, under this
  design, `Compilation`; the placeholder is then replaced before any user code
  can call it.

Either way the method depends at run time on a layer above it, and nothing in
`BooleanLogic` imports `Compilation` at import time. Removing the method in
favour of `Compilation.compile_function(fn)` was the other option considered;
it would change every caller of `BooleanFunction.compile`
([Interface Changes](Interface%20Changes.md#every-current-reader)).

Imports are grouped by layer in `[tool.ruff.lint.isort]`, so `Compilation` needs
a section of its own there, between `boolean-logic` and `registers`; without one
it would fall into the catch-all first-party group. The section exists.

## What moves

All of this has moved, except as noted.

- `FeedbackFunction.compile` and `BooleanFunction.compile` become thin wrappers
  over `Compilation` (with the caveat above for the second).
- `FeedbackRegister`'s compiled loops move to `Drivers.py`, and
  `CubeEqGenerator`'s two loops become the batch driver. As built, they became
  a batch register ([Drivers](#drivers)).
- `cube_attacks`, `GuessSolver`, `fast_algebraic_attack` and `ResolventSolving`
  use the handles ([Interface Changes](Interface%20Changes.md)).
- `BooleanLogic/Optimization.py` stays where it is. It is a rewrite of DAGs with
  users outside compilation, `FeedbackFunction.optimize()` among them, and
  `Compilation` imports it.
- `generate_c` and `generate_python` stay.

## Repository work that comes with the package

- The isort section above. Done.
- `llvmlite` declared in `pyproject.toml` as a direct dependency, since FRLab
  imports it itself; before, it arrived only as numba's dependency. Done.
- `test/spec_tests/Compilation/`, mirroring the package, including one spec test
  per strategy against the uncompiled evaluation. Done; the packed strategy's
  is `test_the_packed_kernel_matches_eval` in `test_packed.py`, run on each
  family.
- This documentation group, and the `Theory_Map` entries for the new modules.
- The pages that described the numba path as current, revised as the parts
  land: [Compiled Evaluation](../../registers/Compiled%20Evaluation.md) and
  the tutorial page
  [Compiling the Update](../../../getting-started/basics/Compiling%20the%20Update.md),
  whose code blocks `test/spec_tests/test_getting_started.py` runs, now
  describe the LLVM path;
  [Logic Optimization](../../boolean-logic/Logic%20Optimization.md) §6 to §7
  keep their measurements of the numba path, dated 2026-10-01.
- The reference C kernels in the benchmarks (overview,
  [Order of work](../Compilation%20Design.md#order-of-work)). Not written.
