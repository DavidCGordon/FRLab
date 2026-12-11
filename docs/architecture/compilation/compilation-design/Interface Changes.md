# Interface Changes

This part of [Compilation Design](../Compilation%20Design.md) describes what
the compiled functions held on `FeedbackFunction` and `BooleanFunction` become,
how batches of states are passed to them, how `FeedbackRegister` returns to
Python less often, how Python calls into a kernel, and every place in the
library that reads the compiled functions today. The author has
**approved** the handles that replace the compiled functions, the removal of
`_compiled_inplace`, and the two-dimensional state of a register holding a
batch, on one condition: the public API does not change. `FeedbackRegister`'s
own methods (`clock`, `run`, `period` and the rest) stay the way a user runs a
register, and use the compiled update whenever `compile()` has been called; the
drivers behind them are internal to `Compilation`. Batches passed as arrays of a
second dimension and an opt-in buffer for `run()` are **decided**. What is
still **proposed** is marked where it occurs. It uses the layouts and the observation
rule of [Layouts and Observation](Layouts%20and%20Observation.md), the
call-path figures of [Measurements](Measurements.md), and the drivers and
runtime of [Architecture](Architecture.md).

## What does not change

- **A single register's `_state` and `_prev_state`** stay numpy `uint8` arrays
  of one dimension, holding one cell per byte. A packed or bit-sliced strategy
  converts once at the start and once at the end of a driver call, never per
  clock unless the driver exposes the state at every clock
  ([the observation rule](Layouts%20and%20Observation.md#the-observation-rule)).
  Code outside the compiler reads `_state` in this form: the cube attacks pass
  `state._state` to compiled output functions at every clock. A register that
  holds a batch is new ([below](#a-register-holding-a-batch)).
- **`compile()` still returns a callable**, now the handle described below, so
  code that calls what `compile()` returned keeps working, such as
  `multiple_compiled(r._state)` in `fast_algebraic_attack`.
- **"Not compiled" is still `_compiled is None`**, so the existing checks
  `getattr(fn, "_compiled", None) is None` keep their meaning.

## Calls by array shape

**Decided.** A batch is passed the way numpy passes one, by the shape of the
array, with no new method names. A `uint8` array of one dimension and length
$`n`$ is one state; an array of two dimensions, $`m \times n`$, is $`m`$ states,
one per row. Write `F` for the handle of a compiled `FeedbackFunction` and `f`
for that of a compiled `BooleanFunction`:

| Call | Returns |
|---|---|
| `F(state)` | the next state, a new array of length $`n`$ |
| `F(states)` | the $`m`$ next states, a new $`m \times n`$ array, row $`j`$ the successor of row $`j`$ |
| `f(state)` | one bit |
| `f(states)` | $`m`$ bits, a new array of length $`m`$, entry $`j`$ the value on row $`j`$ |

Each call also accepts an optional `out=` array of the result's shape, which it
writes instead of allocating. For two dimensions the batch is bit-sliced inside
the call ([Layouts and Observation](Layouts%20and%20Observation.md#three-layouts))
and converted back before it returns, so the caller sees only the byte layout.

## `FeedbackFunction._compiled`

**Approved.** `_compiled` and `_compiled_inplace` merge into one attribute,
`_compiled`, which holds a `CompiledUpdate` handle, or `None` when the function
is not compiled.

| Call | What it does | Today's equivalent |
|---|---|---|
| `F(state)`, `F(states)` | the next state or states, as above | `_compiled(state)`; `CubeEqGenerator.update_states` for a batch |
| `F(state, out=buf)` | writes the next state into `buf` | `_compiled_inplace(state, buf)` |

The handle has no `period` or `run` of its own. Those stay methods of
`FeedbackRegister`, which checks whether its function has been compiled, as
it does today, and if so passes the handle to the internal drivers in
`Compilation` (today's `_period_compiled_unsafe_`, `_period_compiled_safe_` and
`_run_compiled_`).

`out=` serves for the second row, so the handle has no separate method such as
`step_into(state, out)` for it, one name fewer: today's
`_compiled_inplace(prev, state)` becomes `F(prev, out=state)`.

## `BooleanFunction._compiled`

**Approved.** `_compiled` holds a `CompiledFunction` handle. `f(state)` returns
one bit, as calling the compiled function does now, and `f(states)` returns one
bit per row, both with the optional `out=` above.

## A register holding a batch

**Decided:** `FeedbackRegister(states, fn)`, with `states` an $`m \times n`$
array, is a register holding $`m`$ states, with the same methods as a single
register: it is the same class, and whether a register holds one state or a
batch is decided by the number of dimensions of the state it is given, in
`__init__`, `seed`, `set_state` and `reset`. `clock()` clocks all $`m`$;
`run(...)` yields the register at every clock, as it does now, with all $`m`$
states advanced. Before this, `seed()` accepted an array of any shape whose
length is $`n`$, so an $`n \times n`$ array passed its check.

**Implemented** in `src/FRLab/FeedbackRegister.py`. A batch is held bit-sliced
by a `SlicedStates` (`src/FRLab/Compilation/Sliced.py`,
[Layouts and Observation](Layouts%20and%20Observation.md#conversions)), which
is the register's `_state` and `_prev_state` and is swapped on a clock as a
single register's two arrays are. A compiled clock applies the update's
bit-sliced kernel to the blocks with no conversion, and the states are
converted to rows of bytes only when read. Converting costs more than a clock
(about 0.15 to 0.2 ns per bit each way, against 0.04 to 0.15 ns per state for
a clock of the registers in the `registers.batch_cube_sum` benchmark), so a
batch clocked many times between reads stays sliced between them. An update
compiled with the numba backend has no bit-sliced kernel; with it a batch is
clocked on the rows of bytes, converted at every clock. A single register's
`clock()` checks which it holds by the exact type of `_state`, which costs it
about 7 ns of its 227.

**Decided: the state of a batch register.** `_state` and `_prev_state` read as
$`m \times n`$ `uint8` matrices, row $`j`$ holding state $`j`$ one cell per
byte, so that `_state[j]` is a state in the usual form. A `SlicedStates` is not
an `ndarray`: indexing, iterating, `len`, `shape`, `tolist`, numpy functions
(through `__array__`), arithmetic operators and the rest of the array
interface see the matrix, which is converted from the blocks when first read
and kept until they change. `reg[j, i] = v`, `_state[j, i] = v` and
`set_state` write through to the blocks; the converted matrix itself is
read-only, since a write into it would not reach them.

**Decided: evaluating on a batch.** A compiled function called on a batch's
state, `f(reg._state)`, or on the register, `f(reg)`, evaluates its bit-sliced
kernel on the blocks and converts only its one output bit per state; a
compiled update called on it, `F(reg._state)`, returns the next states as a
`SlicedStates`, never converted unless read. For a cube sum this is 20 to 76
times faster than calls on rows of bytes (`registers.batch_cube_sum` against
`registers.rows_cube_sum`). `f(reg)` and `F(reg)` work for a single register
too, as `f(reg._state)`.

**Decided: a batch's `period()`.** The batch's own period: `(period,
preperiod)` for the sequence of the tuple of its states, which repeats once
every state's sequence has. So the period is the least common multiple of the
states' periods and the preperiod the largest of their preperiods, or `None`
if no repeat is found within `limit`, as for a single register. It is found by
the same searches as a single register's, Brent's or the first return to the
start, run on the whole bit-sliced state (`Drivers.period_blocks_safe` and
`period_blocks_unsafe`). The lanes past the last state of the last group are
padding, zero states that are clocked with the rest; the comparisons ignore
them, since their cycle is not the batch's.

**The other methods.** `len(reg)` is the number of states and iterating gives
them, as a single register's `len` is its number of bits and iterating gives
the bits; `reg[j]` is state $`j`$, `reg[j, i]` its bit $`i`$, `reg.size` the bits
of each state; a read is a copy. `str(reg)` is one line per state, as a single
register prints it. `int(reg)` raises `TypeError`, since $`m`$ states have no
single integer. `clock(compiled=False)`, JSON, pickling and copying work as
for a single register, on every state; JSON and pickling store the matrix,
since the blocks' width depends on the processor. A batch can be passed
into a `numba.njit` function and clocked, run and read there, its states
bit-sliced throughout
([User Code in Numba](User%20Code%20in%20Numba.md#a-batch-inside-numba)).

## Returning to Python less often

A Python loop over `run()` costs about 2 µs per clock, almost all of it Python
resuming the generator
([Compiled Evaluation](../../registers/Compiled%20Evaluation.md) §2), against
13.5 ns per clock for a loop of the same kind inside numba
([Measurements](Measurements.md#calling-an-llvmlite-kernel-from-numba)). Two
changes cut the cost of coming back to Python; the third way, not coming back
at all, is [User Code in Numba](User%20Code%20in%20Numba.md). How the three
compare is recorded in
[Alternatives and Deferred Work](Alternatives%20and%20Deferred%20Work.md#three-ways-to-return-to-python-less).

### Buffered `run()`

**Decided.** `run(n, buffer=K)`, with `n` the `limit` that `run` takes today, is
opt-in. Compiled code fills a buffer with the next $`K`$ states, using the
[run-into-buffer driver](Layouts%20and%20Observation.md#a-run-into-buffer-driver);
the generator hands them out one per iteration, refilling the buffer when it is
used up, and `_state` holds each state in turn while the caller's loop body
runs. Whether that is done by copying each row into `_state` or by pointing
`_state` at the row is settled at implementation, by measurement. Without
`buffer`, `run` behaves as it does today.

The expected cost per clock is that of a plain Python generator's yield, around
100 ns, against about 2 µs now. That figure is an estimate; it was not measured.

**Writes during a buffered run.** The buffer holds states computed ahead from
the state the run started with, so a write to the state makes it stale. The
methods of `FeedbackRegister` that change the state, `__setitem__`,
`set_state` and `reset`, discard the buffer, so that the states that follow
are computed from the state they leave. `seed()` changes only the stored seed `_seed`, not `_state`,
so it does not. `clock()` also moves the state; treating it like the three
writes is proposed. A write made directly into the array `_state` (for example
`reg._state[3] = 1`) cannot be detected, and is documented as unsupported during
a buffered run.

### Array APIs

**Proposed, names included.** Methods that compute natively and return arrays,
so that the Python side works on whole arrays at once:

- `reg.states(n)`: the next `n` states as a `uint8` array of `n` rows and
  `reg.size` columns, row $`t`$ the state after $`t`$ clocks, counting the
  current state as row 0 as `run(n)` does;
- `reg.keystream(n, f)`: `n` output bits of the compiled output function `f`,
  one per state;
- `reg.blocks(n, size=65536)`: the same $`n`$ states, yielded as arrays of at most
  `size` rows, which bounds memory. A run of $`10^8`$ states of a 64-bit
  register is 6.4 GB one byte per cell and about 800 MB packed into 64-bit words.

All three are the run-into-buffer driver called from Python. Writing states
needs a cell-exact strategy and writing output bits does not, by
[the observation rule](Layouts%20and%20Observation.md#the-observation-rule).

## The numba function types go

`FeedbackRegister` declares its loops with the numba type
`FunctionType(void(uint8[:], uint8[:]))` for the update (`update_type`), and
`CubeEqGenerator` declares `feedback_function_type` and `output_function_type`
for the compiled functions it is passed. Those types exist so that numba loops
can take a compiled function as an argument. The loops move into
`Compilation`'s drivers ([Architecture](Architecture.md#drivers)), and a handle
passed into numba code has a numba type of its own
([User Code in Numba](User%20Code%20in%20Numba.md#handles-inside-numba)), so the
three types are no longer needed.

## The call path from Python

Calls from Python into a kernel, `clock()` once per clock above all, go through
numba, not through ctypes, so that `clock()` does not get slower. Table 3 of
[Measurements](Measurements.md#calling-an-llvmlite-kernel-from-numba) measured
it: an llvmlite-compiled kernel called through a one-line `@njit` wrapper cost
165.6 ns per call from Python, level with today's compiled update at 161.1 ns,
and through ctypes 1,414.5 ns.

In that probe the wrapper held the kernel as a global constant, so each kernel
needs a wrapper compiled for it. The implemented path takes the kernel's
address as an integer argument instead: the drivers in `Compilation/Drivers.py`
are numba functions compiled once, with declared signatures, and one of them
serves every kernel of the same signature. The handles' numba types
([User Code in Numba](User%20Code%20in%20Numba.md#handles-inside-numba)) are
for calls from a user's numba code; calls from Python do not go through them.

## Copying and serialization

`FeedbackFunction.__deepcopy__` shares the compiled functions between a
function and its copy, since they are generated from a `fn_list` the copy
reproduces exactly; it shares the handle the same way. Serialization drops the
compiled functions and drops the handle. The handle keeps the compiled code it
calls alive for as long as the handle exists (`Runtime.py`).

**Implemented.** The copy shares the handle until either side changes: changing
a compiled update discards it from the function that changed only
([Compiled Evaluation](../../registers/Compiled%20Evaluation.md#changing-a-compiled-update-discards-it)).
A numba dispatcher pickles, and so a compiled function pickled before; a handle
pickles what it was compiled from, the `Program` or the numba backend's source,
and unpickling compiles it again.

## Every current reader

Found by searching `src/` and `test/` for `_compiled` and for calls of
`.compile()`. Line numbers are as of this writing.

| Where | What it does now | Under the proposal |
|---|---|---|
| `FeedbackFunction.__init__` (`FeedbackFunction.py` 35–36) | sets `_compiled` and `_compiled_inplace` to `None` | sets `_compiled` only |
| `FeedbackFunction.__deepcopy__` (56) | shares both functions with the copy | shares the handle |
| `FeedbackFunction._generate_JSON_entry` (200–203) | drops both | drops the handle |
| `FeedbackFunction.compile` (513–551) | builds both with `numba.njit`, returns `_compiled` | builds the handle and returns it |
| `FeedbackRegister.__init__` with `compile=True` (`FeedbackRegister.py` 40–46) | calls `fn.compile()`, then `period(limit=1)`, `clock()` and `run(1)` to pay numba's compile costs at construction | unchanged |
| `FeedbackRegister.clock`, `run`, `period` (151, 220, 355) | raise if `_compiled` is `None` | unchanged |
| `FeedbackRegister._clock_compiled` (173) | `fn._compiled_inplace(prev, state)` | `F(prev, out=state)`; as implemented, `clock()` calls the step driver itself and `_clock_compiled` is gone, which saved a method call per clock |
| `FeedbackRegister._run_compiled` (265–269) | passes `_compiled_inplace` to `_run_compiled_` | passes the handle to the run driver in `Compilation` |
| `FeedbackRegister._period_compiled_unsafe`, `_period_compiled_safe` (396–400, 417–421) | pass `_compiled_inplace` to the numba loops | pass the handle to the period drivers in `Compilation` |
| `BooleanFunction.compile` (`BooleanFunction.py` 1170–1198) | builds `_compiled` with `njit(parallel=True)` and returns it | builds a `CompiledFunction` handle and returns it |
| `BooleanFunction._generate_JSON_entry` (1632–1633) | drops `_compiled` | drops the handle |
| `cube_attacks.access_fns` (`cube_attacks.py` 76–79, 85, 99, 123, 137) | compiles the register's function and the output function if `_compiled` is `None`, then calls `output_fn._compiled(state._state)` at every state of `register.run` | calls the handle; `reg.keystream` (proposed above) could replace the loop |
| `CubeEqGenerator` (`CubeEqGenerator.py` 153–154, 193–256) | passes what `compile()` returns into the numba loops `update_states` and `update_evals`, typed by the function types above | `F(states)` and `f(states)` on $`m \times n`$ arrays |
| `keystream_verifier` (`GuessSolver.py` 73) | chooses `run(compiled=…)` by whether `_compiled` is `None`; evaluates the output with the uncompiled `eval` at every state | unchanged |
| `FAA_offline` (`fast_algebraic_attack.py` 228–244, 300) | calls `feedback_fn.compile()`, and calls what `multiple.compile()` returned on `r._state` at every state | unchanged |
| `generate_resolvent_example` (`ResolventSolving.py` 112–118) | compiles the XOR of each bit's chaining terms and calls it on `state._state` at every state, after `cmpr.fn.compile()` | unchanged |
| `DLP_brute_force` (`AlgClosure/DLP.py` 21), `NumberTheory.py` 197 | call `M.compile()` on an MPR, then `run` | unchanged |
| `test_optimization.py` 254 | `fn._compiled(state)` | unchanged: the handle is callable |
| `test_feedback_function.py` 39 | `C._compiled is not None` | unchanged |
| `test_gate_encodings.py` 77, 86; `test_tseytin_fusion.py` 258 | call what `BooleanFunction.compile()` returned | unchanged |
| [Compiling the Update](../../../getting-started/basics/Compiling%20the%20Update.md) | says `fn.compile()` compiles with numba | text revised when the backend changes |

## Still proposed

- The array APIs and their names.

Approved: the handle classes and their calls, as in the tables above; merging
`_compiled_inplace` into `_compiled`, with `out=` in place of a separate
`step_into`; the batch register's two-dimensional `_state` and `_prev_state`;
removing the numba function types from the callers, all on the condition that
the public API does not change. Decided: calls by array shape, the register
holding a batch, and the opt-in buffered `run()`. How `BooleanFunction.compile` reaches `Compilation` is settled
too ([Architecture](Architecture.md#dependency-order)).
