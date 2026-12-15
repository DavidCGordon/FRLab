# Compiled Evaluation

This document describes how a `FeedbackFunction` becomes machine code, how
`FeedbackRegister` clocks with it, what each path costs, and why the compiled
loops are written the way they are. That last part includes a design
alternative, inlining the update into the loops, which was measured and
rejected. Source: `FeedbackFunction.compile` in
`src/FRLab/FeedbackFunctions/FeedbackFunction.py`, the package
`src/FRLab/Compilation/` (lowering, backends, handles), and the loops in
`src/FRLab/Compilation/Drivers.py`. The design of that package, and the work
still to come in it, is in
[Compilation Design](../compilation/Compilation%20Design.md).

Unless a figure says otherwise, the timings here were measured 2026-10-01, on
the numba implementation that `Compilation` replaced, on one Windows 11
development machine, and are minima over repeated, interleaved runs. That machine's run-to-run noise
is about ±7% at these durations, and its speed drifted by a factor of two or
more between sessions, so compare figures within a table, not across tables.

## 1. From `fn_list` to a compiled update

`FeedbackFunction.compile()` lowers `fn_list` to a straight-line program of
two-input operations (`Compilation.Lowering`), emits it as LLVM IR, and
compiles that for the host processor with llvmlite (`Compilation.Backends.LLVM`).
The update compiled is the one `generate_python(optimize=True)` would write:
the optimized form when it saves operations
([Logic Optimization](../boolean-logic/Logic%20Optimization.md) §6), and
otherwise each bit as it stands in `fn_list`. The result is a `CompiledUpdate`
handle, stored as `_compiled`:

- `_compiled(state)` returns the next state as a new array;
- `_compiled(state, out=buffer)` writes it into `buffer`, which must not
  overlap `state`;
- `_compiled(states)`, on a two-dimensional array with one state per row,
  returns the next state of every row (section 4).

The state is one `uint8` per bit. Compilation happens in `compile()` itself,
except for two forms compiled on first use: the packed form `period()` runs
on (section 3), at the first `period()`, and the bit-sliced kernel, at the
first batch that uses it.
An update holding a node class other than the built-in gates, `VAR` and a 0/1
`CONST` cannot be lowered, and is compiled from the statements of
`generate_python` with numba instead (`Compilation.Backends.Numba`), behind the
same handle; `compile(backend="numba")` chooses that path for any update.

`BooleanFunction.compile()` does the same for a single function, giving a
`CompiledFunction`: `_compiled(array)` returns one bit as an `int`, and on a
two-dimensional array one bit per row.

### Changing a compiled update discards it

Machine code cannot follow a change to the nodes it was compiled from, so a
change discards it, and `_compiled` goes back to `None` (a `BooleanFunction`
loses the attribute). A register clocking the function then raises the error
asking for `compile()`, rather than running the update as it was. The changes
seen are those made through the public API:

- assigning `fn_list` or `fn[i]`, and `flip`, `invert`, `CMPR.update_MPR`,
  which do one of those;
- changing `fn_list` itself: `compile()` replaces it with a `list` subclass
  (`_UpdateList`) whose mutating methods report the change;
- changing a node under `fn_list` through the node's methods: `add_arguments`,
  `remove_arguments`, and `remap_indices`, `remap_constants`, `shift_indices`,
  `condense_idxs`, `compose` and `merge_redundant` with `in_place=True`.

Assigning a node's `args` (or a leaf's `index` or `value`) directly is not
seen. The cached properties derived from `fn_list` (`update_matrix`, CMPR's
matrices) are discarded with the compiled update, by the same method,
`FeedbackFunction._invalidate`.

Nodes are shared, between the bits of one update and between updates, and so
the record of who compiled what is kept outside them, in
`BooleanLogic/Dependents.py`: `compile()` records each node under `fn_list`
against the function and its handle, and a changing method passes the nodes it
is about to change to `invalidate_compiled`. Every entry is a weak reference,
so the record keeps nothing alive, and an entry for a handle the function no
longer holds is ignored: a function recompiled from new nodes keeps its update
when one of its old nodes changes. The method that changes a node walks the
nodes below it only when something is compiled, so the record costs nothing
until the first `compile()`.

A copy shares the handle
([Interface Changes](../compilation/compilation-design/Interface%20Changes.md#copying-and-serialization))
and is recorded against its own nodes, so changing the copy discards only the
copy's update. Machine code does not pickle: a pickled handle holds what it was
compiled from (the lowered program, or the numba source) and compiles it again
when unpickled, and the unpickled function is recorded like a new one.

## 2. How a register clocks

`FeedbackRegister` keeps two buffers, `_state` and `_prev_state`, and the
update always reads one and writes the other. The kernel writes bits before it
has finished reading, so the two must be distinct arrays. `clock()` calls the
kernel to write the successor into `_prev_state` and then swaps the two
references, so a call that raises leaves the state as it was; `run` keeps the
arrays in place, copying the current state into `_prev_state` and writing its
successor back into `_state`, so the arrays a caller holds stay the register's
current and previous states at every yield.

The kernel reads and writes raw memory, with no bounds of its own. Every driver
in `Compilation/Drivers.py` is therefore passed the length the kernel was
compiled for (a `CompiledUpdate`'s `size`, a `CompiledFunction`'s `width`), and
checks the arrays against it before the first call: an update recompiled for
another length raises a `ValueError` instead of running past the state. `run`
holds the handle it started with until it ends, so a change or recompile during
a run takes effect at the next call to `run`, and the machine code the run is
calling stays alive.

| Method | What runs | Cost per clock |
|--------|-----------|----------------|
| `clock()` | A Python call into `Drivers.step`, which checks the lengths and calls the kernel by address | Dominated by the Python call: 220 to 235 ns, in the `registers.clock_calls` benchmarks (200,000 clocks in 43.6 to 46.9 ms) |
| `run(n)` | A compiled generator (`Drivers.run`) that clocks and yields to Python each cycle | 50 to 66 ns per state for an empty loop body, in the `registers.run_compiled` benchmarks |
| `run(n, buffer=K)` | One call into `Drivers.run_into` per `K` states, which writes them into the rows of an array; a Python generator points `_state` at each row in turn ([Interface Changes](../compilation/compilation-design/Interface%20Changes.md#buffered-run)) | A Python generator's yield per state, with the call into compiled code shared among `K` states: less than `run(n)` for `K` of 64 or more |
| `period()` | A loop compiled as a whole (section 3), on the packed layout when the update's family reports facts (`Compilation/Packed.py`) | Tens of nanoseconds on bytes in the measurements of section 3; 0.88 to 5.5 ns on the packed layout in the `registers.period_compiled_unsafe` benchmarks ([Measurements](../compilation/compilation-design/Measurements.md#the-period-on-the-packed-layout), 2026-12-12) |
| `reg.clock()`, `reg.run(n)` inside a user's `numba.njit` function | The kernel call, emitted into the user's code, on the packed layout where that clocks faster ([User Code in Numba](../compilation/compilation-design/User%20Code%20in%20Numba.md#registers-inside-numba)) | The update's own cost: 1.06 to 12.4 ns per state in the `registers.njit_register_*` benchmarks (2026-12-13); held as bytes, the same as a hand-written loop over two buffers, and held packed, 1.06 ns on `fibonacci_32` and `tfunction_32` against 2.8 and 11.4 ns for that loop |

The `clock()` and `run(n)` figures were measured 2026-12-11 on the development machine
of [Measurements](../compilation/compilation-design/Measurements.md); the
numba implementation measured the same within 12% on both.

`run` hands control back to Python once per clock, which costs several times
what the update does. Nothing about the update's code changes
that. A buffer, `run(n, buffer=K)`, makes each return cheaper, by computing
`K` states per call, but the loop body still runs in Python at every state.

`Drivers.run` clocks the two arrays it was given for the whole run, and a
loop body can leave the state in another array: `set_state` and `reset` make
the register hold a new one, and `clock()` swaps the two. So after each state
`_run_compiled` checks that `_state` is still the array being clocked, and if
it is not, copies the state it finds back into that array before the next
clock. The states that follow a write are therefore computed from the state
the write left, as in an uncompiled run. If the write made the register hold
a batch, the rest of the run is the batch's. A batch's run reads `_state` at
every clock, so it follows a write without a check of that kind; if the write
left one state, or a batch sliced another way than the one the run started
with, the handle clocks it from then on in place of the bit-sliced kernel. Work that needs many clocks without Python seeing each state belongs in a
compiled loop of its own, as `period` is.

## 3. The compiled loops

`Drivers.period_unsafe`, `Drivers.period_safe` and `Drivers.run` are
`@numba.njit` functions that take the address of the register's kernel as an
integer, and call through it with an intrinsic (`_call_into`) that converts
the integer to a function pointer. Each is declared with an explicit
signature and cached on disk, so it is compiled once, not per register, and
that one compiled loop serves every register: the update arrives as a pointer
to a function, and each clock is a call through it. Before `Compilation`, the
loops were in `FeedbackRegister.py` and took the numba-compiled update as an
argument of type `FunctionType(void(uint8[:], uint8[:]))`; the design, and the
measurements below, are of that form.

When the update has a packed form, `period()` does not use these loops but
`Drivers.period_packed`, which packs the state and calls the same two
searches emitted in LLVM IR beside the packed kernel
(`Compilation.Runtime.PackedKernel`, `Compilation.Backends.LLVM.packed_ir`).
Those searches are compiled with each packed kernel, and inline the update
when its residue has at most `INLINE_RESIDUE_GATES` gates
([Measurements](../compilation/compilation-design/Measurements.md#the-period-on-the-packed-layout)).
The rejection below is of inlining into the numba loops, which serve every
update.

### The state comparison does not allocate

Both period loops compare two states on every clock. The direct way to write
that, `np.all(a == b)`, builds a temporary boolean array each time. Measured in
isolation that costs 77 ns for 20 bytes and 123 ns for 61 bytes, several times
the update itself. The loops call `_same_state(a, b)` instead, which returns
the same truth value from a loop that stops at the first differing bit: 6 ns
and 17 ns in the same test, where the states differed halfway along. Two
different states of a register usually differ much earlier. Using `_same_state`
in place of `np.all` costs nothing at first use and made every period loop 2.2
to 2.8× faster (the "Original" and "Comparison only" columns below).

### Why the update is not inlined into the loops

The call through a pointer is not free: an update that does nothing measured
18.9 ns per clock in such a loop, against 23.8 ns for a whole 31-bit MPR. It
can be removed without writing any loop twice. Declared with a bare
`@numba.njit` and no signature, a loop has its argument types inferred at the
first call, and a compiled function passed as an argument has a type of its
own. numba then compiles the loop again for each update function it is given,
the call inside it is to a known function, and LLVM can inline it.

That design was implemented and measured, and the library does not use it. The
table gives nanoseconds per clock in `period` for three versions of the loops:
with `np.all` and the signatures ("Original"), with `_same_state` and the
signatures (the current code), and with `_same_state` and the signatures
removed:

| Register | Loop | Original | Comparison only (current) | Comparison and inlining | Inlining alone |
|----------|------|---------:|--------------------------:|------------------------:|---------------:|
| Fibonacci 20 | unsafe | 117.0 | 41.6 | 9.5 | 4.4× |
| MPR 19 | unsafe | 118.5 | 44.6 | 10.4 | 4.3× |
| TFunction(20) | unsafe | 103.7 | 39.4 | 35.9 | 1.10× |
| Fibonacci 20 | safe | 128.4 | 58.6 | 49.0 | 1.20× |
| MPR 19 | safe | 130.5 | 48.8 | 42.9 | 1.14× |
| TFunction(20) | safe | 118.5 | 51.0 | 46.3 | 1.10× |

For the safe rows the figure is time divided by twice the period, which
understates the clocks actually run (see the end of this section), so read
those rows as ratios.

The reasons for rejecting it:

- **It does not happen for larger updates.** The gain is the call, and LLVM
  inlines a small body but not a large one. The 20-bit LFSR and MPR gained
  about 32 ns per clock in the unsafe loop; TFunction(20), whose update is
  larger, gained 3.5 ns. A register big enough for its update to dominate the
  clock is exactly the one that gets nothing.
- **It is less than the headline figure where it counts.** A bare loop with
  nothing but the update showed 6×. In the safe loop, which is the default, it
  was 1.1 to 1.2×: forcing numba to inline (`inline="always"`) measured the
  same, so the call is not what remains there.
- **It competes with compile time.** Each loop is compiled again for every
  feedback function, on first use: 0.5 to 0.9 s more for the safe loop and
  0.16 to 0.28 s for the unsafe loop, across four registers. A register is
  usually asked for its period once, so the saving has to repay that within
  one call. From the table, the safe loop saves at best about 19 ns per state on
  the cycle (the Fibonacci row; the MPR and TFunction rows give about 12 and
  9), which repays 0.5 to 0.9 s at a period of 26 to 47 million; the
  default limit for that loop is $`2^{25} \approx 33.5`$ million. So within its
  default limit the safe loop roughly breaks even at best. The unsafe loop on
  a small register repays at 5 to 9 million clocks and saves about 2 s at its
  $`2^{26}`$ limit; that is the one case that wins.
- **`run` pays and gains nothing.** It returns to Python every clock
  (section 2), so the update's call is a hundredth of its cost, yet it would
  still compile a loop per register.
- **It makes the types harder to pin down.** With no signature the loop's
  types are whatever the first caller passes. In the measured implementation
  the limit had to be converted to `np.uint64` at each call site so that a
  plain Python `int` did not change how the arithmetic in the loop was typed,
  and the annotations had to admit that type. A typing mistake would surface
  at the first call for some register instead of when the module is imported.
- **Memory.** Every compiled copy is kept for as long as the loop exists: one
  per loop per compiled feedback function. This is linear and was not the
  deciding factor.

A design between the two is possible, and the library does not implement it:
start in the shared loop and, if the
period has not been found after a few million clocks, continue from that state
in a loop specialized for the register. Only long searches would then pay for
the compilation, and only they would benefit. It would require the unsafe loop
to be resumable.

The safe loop is Brent's cycle detection (`Brent1980`), and it clocks the
register more than once per state. With no preperiod and period $`\lambda`$, the
first phase tries windows of 1, 2, 4, … clocks and succeeds in the first window
of size $`P \ge \lambda`$, after $`\lambda`$ clocks of it. The failed windows before
it total $`P - 1`$ clocks, and $`\lambda \le P < 2\lambda`$, so the first phase
takes between $`2\lambda - 1`$ and $`3\lambda`$ clocks. The second phase advances
one pointer $`\lambda`$ clocks. The safe loop therefore runs between $`3\lambda`$
and $`4\lambda`$ clocks, against $`\lambda`$ for the unsafe loop, and compares
states on each of them.

## 4. How close this is to the machine's limit

The compiled loops of the numba implementation measured here were not close to
that limit, and the gap is in the design, not the compiler. numba compiles
through LLVM, the backend clang uses, so the same program written in C is
expected to produce much the same machine code; that expectation was not
tested, and no C build was timed. The table compares four ways of
clocking a 31-bit Fibonacci LFSR, each variant checked to give the same output
stream:

| Variant | ns per clock |
|---------|-------------:|
| Update called through a pointer once per clock, as the library's loops did | 46.4 |
| The same byte-per-bit update inlined in the loop | 6.5 |
| The whole state packed into one 64-bit word, parity by shifts | 6.6 |
| Bit-sliced: each array element a 64-bit word carrying 64 registers | 6.3, or 0.098 per register |

The possible improvements are these:

- **Bit-slicing.** Implemented for batches. A program of `&`, `^` and `|` works
  unchanged if each operand is a word holding one bit from each of many
  independent states, with NOT written as XOR with the all-ones word. The
  LLVM backend compiles such a kernel over blocks of $`64 W`$ states, $`W`$
  being the number of 64-bit words in the processor's widest vector register,
  and a `CompiledUpdate` or `CompiledFunction` called on a two-dimensional
  array uses it when the batch fills a block and the kernel's gate count
  exceeds the number of bits it reads and writes, since the transposition into
  and out of the sliced layout costs about one operation per bit moved. It
  helps workloads that clock many states (cube sums, guess verification) and
  not `period`, which follows one. A register built on a two-dimensional seed
  keeps its states in the sliced layout between clocks, as a `SlicedStates`
  (`src/FRLab/Compilation/Sliced.py`), and converts them only when they are read, so
  the transposition is not paid at every clock: on 65,536 states, a clock costs
  0.04 to 0.15 ns per state against 1.8 to 14 ns for a call on rows of bytes,
  and 500 cube sums of a two-term output take 4.5 to 8.3 ms against 111 to
  531 ms (`registers.batch_cube_sum` and `registers.rows_cube_sum`).
- **Packed state.** One word per register removes the per-bit loads and
  stores. The measurement above used a shift-based parity and came out level
  with the inlined byte version; a population-count instruction would do
  better, but that was not measured. Implemented for `period()` and for a
  register inside a user's numba code: a family reports facts about its
  update, compiled on the packed layout with the parity as `llvm.ctpop`
  (`Compilation/Facts.py`, `Compilation/Packed.py`); the period search of a
  23-bit Fibonacci LFSR measured 0.88 ns per clock there
  ([Measurements](../compilation/compilation-design/Measurements.md#the-period-on-the-packed-layout)).
- **Inlining the update into the loops.** Measured and rejected; see section 3.
- **The cube equation generator's loops.** Done:
  `Cryptanalysis/Components/EquationGenerators/CubeEqGenerator.py` holds its
  states in a batch register, clocks them all with one call per clock, and
  evaluates each output function on the register's bit-sliced blocks. The
  `equations.generate_cube_equations` benchmark went from 199.9 ms to 49.7 ms
  when it first clocked the batch with one call, and to 22.8 ms with the
  batch register.

Cache layout is not a factor at these sizes: a register's state is tens of
bytes and stays in the first-level cache.
