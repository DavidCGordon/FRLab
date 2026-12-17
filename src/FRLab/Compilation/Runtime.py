"""The handles a compiled update or function is held by, and the compile entry points.

`compile_update` and `compile_function` lower the functions to a `Program`
(`Lowering`), compile it with a backend, and return a handle holding the
machine code and its address. `FeedbackFunction.compile` and
`BooleanFunction.compile` store the handle as `_compiled` and return it.

A handle is called the way numpy passes data, by the shape of the array
(docs/architecture/compilation/compilation-design/Interface Changes.md): a
one-dimensional `uint8` array is one state, and a two-dimensional one is a
batch, one state per row. A batch is evaluated bit-sliced when that is
estimated to be cheaper than one kernel call per row, and the caller sees only
the byte layout. A batch already held bit-sliced, a `SlicedStates` such as a
batch register's `_state`, is computed on its blocks with no conversion, and
a register stands for its state: `f(reg)` is `f(reg._state)`.

The handle keeps the machine code it calls alive for as long as it exists.
A handle can also be passed into a `numba.njit` function and called there the
same way, with no return to Python (`NumbaTypes`). Machine code belongs to
the process that compiled it, so a pickled handle carries what it was compiled
from instead, and unpickling it compiles that again.
"""
import ctypes
import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from FRLab.Reporting import get_logger

from FRLab.BooleanLogic import VAR, BooleanFunction

from FRLab.Compilation import IR, Drivers, Lowering, Packed, Sliced
from FRLab.Compilation.Backends import LLVM
from FRLab.Compilation.Backends import Numba as NumbaBackend
from FRLab.Compilation.Facts import Fact
from FRLab.Compilation.Sliced import SlicedStates

log = get_logger(__name__)

BACKENDS = ("llvm", "numba")

# Above this many gates, `opt_level=None` compiles without optimization passes:
# LLVM's code generation at O3 grows faster than linearly in a kernel's size
# (Measurements.md, Table 2: 0.81 s at 6,605 operations, 11.1 s at 26,362),
# while O0 stayed under 0.1 s and its code ran about 2 times slower.
FAST_COMPILE_ABOVE = 8000

_U8 = np.dtype(np.uint8)


def _opt_level(
    program: IR.Program,
    opt_level: int | None
) -> int:
    if opt_level is None:
        return 0 if program.gate_count > FAST_COMPILE_ABOVE else 3

    if opt_level not in (0, 1, 2, 3):
        raise ValueError(f"opt_level must be 0, 1, 2 or 3, not {opt_level!r}")
    return opt_level


def _as_byte_array(
    data: Any,
    name: str
) -> np.ndarray:
    array = np.ascontiguousarray(data, dtype=np.uint8)
    if array.ndim not in (1, 2):
        raise ValueError(
            f"{name} must be one state (one dimension) or a batch of states, "
            f"one per row (two dimensions), not an array of {array.ndim}"
        )
    return array


def _check_out(
    out: Any,
    shape: tuple[int, ...],
    source: np.ndarray
) -> np.ndarray:
    if not isinstance(out, np.ndarray) or out.dtype != _U8 or not out.flags.c_contiguous:
        raise ValueError("out must be a C-contiguous uint8 numpy array")
    if out.shape != shape:
        raise ValueError(f"out has shape {out.shape}, and the result has shape {shape}")
    if np.shares_memory(out, source):
        raise ValueError("out must not overlap the input: the kernel writes before it has read every bit")
    return out


def _register_state(value: Any) -> Any:
    """The state of a `FeedbackRegister`, or None when `value` is not one."""
    # imported here: FeedbackRegister imports this package
    from FRLab.FeedbackRegister import FeedbackRegister
    return value._state if isinstance(value, FeedbackRegister) else None


class _Sliced:
    """The bit-sliced form of a program, compiled on the first batch that uses it."""

    def __init__(self,
        program: IR.Program,
        opt_level: int
    ):
        self.words = LLVM.slice_words()
        self._engine, addresses = LLVM.compile_ir(
            [LLVM.sliced_ir(program, "sliced", self.words)], ["sliced"], opt_level)
        self.address = addresses["sliced"]


_STEP = ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_void_p)


class PackedKernel:
    """The packed form of an update (`Packed`), compiled with the drivers that inline it.

    The period searches are called through `Drivers.period_packed`, which
    packs the state and calls the search by address; one clock, which only
    tests use, through ctypes.

    :ivar program: What was compiled.
    :vartype program: Packed.PackedProgram
    """

    def __init__(self, program: Packed.PackedProgram):
        self.program = program
        names = ["packed_step", "packed_period_unsafe", "packed_period_safe"]
        self._engine, addresses = LLVM.compile_ir([LLVM.packed_ir(program)], names, 3)

        # one clock, `void packed_step(const u64 *in, u64 *out)`: what a register
        # clocks with in numba
        self.step_address = addresses["packed_step"]
        self._step = _STEP(self.step_address)
        self._period_unsafe = addresses["packed_period_unsafe"]
        self._period_safe = addresses["packed_period_safe"]

    def pack(self, state: np.ndarray) -> np.ndarray:
        """A state of bytes as the words of the packed layout: cell `i` at bit `i mod 64` of word `i // 64`.

        :param state: One cell per byte, 0 or 1.
        :type state: np.ndarray
        :return: The words.
        :rtype: np.ndarray
        """
        size = self.program.size
        if state.shape != (size,):
            raise ValueError(f"a state of {size} bits was expected, not one of shape {state.shape}")

        words = np.zeros(8 * self.program.words, dtype=np.uint8)
        packed = np.packbits(state.astype(np.bool_), bitorder="little")
        words[:packed.size] = packed
        return words.view("<u8")

    def unpack(self, words: np.ndarray) -> np.ndarray:
        """The inverse of `pack`.

        :param words: A state in the packed layout.
        :type words: np.ndarray
        :return: One cell per byte.
        :rtype: np.ndarray
        """
        return np.unpackbits(words.view(np.uint8), bitorder="little")[:self.program.size].copy()

    def step(self, state: np.ndarray) -> np.ndarray:
        """The next state, computed on the packed layout.

        :param state: One cell per byte.
        :type state: np.ndarray
        :return: The next state, one cell per byte.
        :rtype: np.ndarray
        """
        words = self.pack(state)
        out = np.empty_like(words)
        self._step(words.ctypes.data, out.ctypes.data)
        return self.unpack(out)

    def period(self,
        state: np.ndarray,
        limit: int,
        safe: bool
    ) -> tuple[int, int] | None:
        """The period from `state`, as `Drivers.period_safe` and `period_unsafe` find it.

        :param state: The starting state, one cell per byte.
        :type state: np.ndarray
        :param limit: The most clocks to search.
        :type limit: int
        :param safe: Brent's search, which finds the preperiod too, or the
            search for the starting state's first return.
        :type safe: bool
        :return: `(period, preperiod)`, or None if the search gave up.
        :rtype: tuple[int, int] | None
        """
        address = self._period_safe if safe else self._period_unsafe
        return Drivers.period_packed(
            np.ascontiguousarray(state), address, self.program.size,
            self.program.words, limit, safe
        )


class _Compiled:
    """What both handles hold: the program, the kernel and how a batch is run."""

    def __init__(self,
        program: IR.Program | None,
        backend: str,
        opt_level: int,
        keep_alive: Any,
        address: int,
        python_lines: list[str] | None = None
    ):
        self.program = program
        self.backend = backend
        self.opt_level = opt_level
        self._keep_alive = keep_alive
        self._address = address
        self._python_lines = python_lines
        self._sliced: _Sliced | None = None

    def _use_sliced(self, rows: int) -> bool:
        """Whether to evaluate a batch bit-sliced.

        Slicing costs a transpose of every input and output bit of every row,
        about one operation each, and saves all but one in `64 * words` of the
        kernel's gates. It is used when the kernel's gates outnumber the bits
        moved, and the batch fills at least one block's worth of lanes.
        """
        program = self.program
        if program is None or self.backend != "llvm" or rows < 64:
            return False
        return program.gate_count > program.width + len(program.outputs)

    def _sliced_address(self) -> tuple[int, int]:
        if self._sliced is None:
            assert self.program is not None
            self._sliced = _Sliced(self.program, self.opt_level)
        return self._sliced.address, self._sliced.words

    def _sliced_kernel_for(self, states: SlicedStates) -> int:
        """The bit-sliced kernel's address if its blocks are as wide as the states' blocks; 0 otherwise."""
        address, words = self._sliced_kernel
        return address if words == states.words else 0

    @property
    def _sliced_kernel(self) -> tuple[int, int]:
        """The bit-sliced kernel's address and words per block, compiled on first use; `(0, 0)` when there is none.

        Only the llvm backend makes one. A handle passed into numba carries
        both, so that a call on a batch there runs on its blocks (`NumbaTypes`).
        """
        if self.program is None or self.backend != "llvm":
            return 0, 0
        return self._sliced_address()


class CompiledUpdate(_Compiled):
    """A compiled `FeedbackFunction` update: call it on a state or on a batch of states.

    `F(state)` returns the next state, and `F(states)`, for an $`m \\times n`$
    array with one state per row, returns the $`m`$ next states. Both accept
    `out=`, an array of the result's shape to write instead of allocating; it
    must not overlap the input. The same calls work inside a `numba.njit`
    function that is passed the handle (`NumbaTypes`).

    :ivar size: The number of bits in a state.
    :vartype size: int
    :ivar program: The lowered update, or None when the numba backend compiled
        generated code instead.
    :vartype program: IR.Program | None
    :ivar backend: "llvm" or "numba".
    :vartype backend: str
    """

    def __init__(self,
        size: int,
        program: IR.Program | None,
        backend: str,
        opt_level: int,
        keep_alive: Any,
        address: int,
        python_lines: list[str] | None = None,
        plan: Callable[[], Packed.PackedProgram | None] | None = None
    ):
        super().__init__(program, backend, opt_level, keep_alive, address, python_lines)
        self.size = size
        self._plan = plan
        self._packed_program: Packed.PackedProgram | None = None
        self._packed: PackedKernel | None = None
        self._clock_packed: bool | None = None

    @property
    def packed_program(self) -> Packed.PackedProgram | None:
        """The update on the packed layout, planned from the facts its family reported (`Facts`, `Packed`).

        Planned the first time it is asked for, from the functions and facts as
        they were when the update was compiled: only the period search uses
        it, and planning computes the ANF of every bit.

        :return: The program, or None when there were no facts or the packed
            form would not be faster.
        :rtype: Packed.PackedProgram | None
        """
        if self._plan is not None:
            self._packed_program = self._plan()
            self._plan = None
        return self._packed_program

    @property
    def packed(self) -> PackedKernel | None:
        """The packed kernel `period()` runs on, compiled the first time it is asked for.

        Compiling it costs about as much as the update itself, and only the
        period search uses it, so it is left to the first search.

        :return: The kernel, or None when there is no packed form.
        :rtype: PackedKernel | None
        """
        if self._packed is None and self.packed_program is not None:
            self._packed = PackedKernel(self.packed_program)
        return self._packed

    @property
    def clocks_packed(self) -> bool:
        """Whether a register clocked one call at a time, as in a user's numba loop, should hold its state packed.

        Decided the first time it is asked for, by timing both kernels called
        through their addresses, as such a loop calls them, on the same random
        state: the packed form must exist and take less time a clock. Both
        compute the same states, so the choice decides only the speed. It is
        measured rather than estimated because the cost of a packed residue,
        gates on bits read out of a word, against bytes loaded one per cell,
        depends on more than their counts: on the CMPRs of the benchmarks the
        two layouts are within 15% of each other, one way or the other.

        :return: True to hold the state packed.
        :rtype: bool
        """
        if self._clock_packed is None:
            packed = self.packed
            self._clock_packed = packed is not None and _packed_clocks_faster(self, packed)
        return self._clock_packed

    def __repr__(self) -> str:
        return f"<CompiledUpdate of {self.size} bits, {self.backend} backend>"

    def __reduce__(self) -> tuple[Callable, tuple]:
        if self.program is not None:
            return (_llvm_update, (self.size, self.program, self.opt_level, self.packed_program))
        return (_numba_update, (self.size, self._python_lines))

    def __call__(self,
        state: Any,
        out: np.ndarray | SlicedStates | None = None
    ) -> np.ndarray | SlicedStates:
        """The successor of a state, or of every row of a batch.

        :param state: A state of `size` bits, an array with one state per row,
            a `SlicedStates`, or a register, which stands for its state.
        :type state: np.ndarray | SlicedStates | FeedbackRegister
        :param out: Where to write the result, instead of a new array.
        :type out: np.ndarray | SlicedStates | None
        :return: The next state, or the next state of each row; a
            `SlicedStates` for a `SlicedStates`, unless `out` is an array.
        :rtype: np.ndarray | SlicedStates
        :raises ValueError: If a state's length is not `size`, or `out` does not fit.
        """
        # checked by exact type first: numba takes about 50 µs to reject an
        # argument none of the driver's signatures fits
        if type(state) is np.ndarray:
            try:
                if out is None:
                    return Drivers.step_new(self._address, self.size, state)
                Drivers.step_into(self._address, self.size, state, out)
                return out
            except TypeError:
                # not contiguous uint8 vectors: convert, or take the batch path
                pass
        elif isinstance(state, SlicedStates):
            return self._step_sliced_states(state, out)
        elif (register_state := _register_state(state)) is not None:
            return self(register_state, out)

        # as an array of bytes, converted if need be
        state = _as_byte_array(state, "state")
        if state.shape[-1] != self.size:
            raise ValueError(
                f"a state has {state.shape[-1]} bits, and the update was compiled for {self.size}"
            )

        if out is None:
            out = np.empty_like(state)
        else:
            out = _check_out(out, state.shape, state)

        if state.ndim == 1:
            Drivers.step(self._address, self.size, state, out)
        elif self._use_sliced(state.shape[0]):
            address, words = self._sliced_address()
            Drivers.step_sliced(address, words, self.size, self.size, state, out)
        else:
            Drivers.step_rows(self._address, self.size, state, out)

        return out

    def _step_sliced_states(self,
        states: SlicedStates,
        out: Any
    ) -> np.ndarray | SlicedStates:
        """The next states of a batch held bit-sliced, computed on its blocks."""
        if states.shape[1] != self.size:
            raise ValueError(
                f"a state has {states.shape[1]} bits, and the update was compiled for {self.size}"
            )

        if isinstance(out, SlicedStates):
            if out.blocks.shape != states.blocks.shape or out.rows != states.rows:
                raise ValueError(
                    f"out holds {out.rows} states of {out.shape[1]} bits, "
                    f"and the result {states.rows} of {self.size}"
                )
            if np.shares_memory(out.blocks, states.blocks):
                raise ValueError(
                    "out must not overlap the input: the kernel writes before it has read every bit"
                )
            result = out
        elif out is None:
            result = SlicedStates(np.empty_like(states.blocks), states.rows)
        else:
            # into an array of bytes: computed on the blocks, then converted once
            _check_out(out, states.shape, states.blocks)
            result = SlicedStates(np.empty_like(states.blocks), states.rows)

        address = self._sliced_kernel_for(states)
        if address:
            Drivers.step_blocks(
                address, states.words, self.size, self.size, states.blocks, result.blocks
            )
        else:
            # no bit-sliced kernel (the numba backend): one call per row
            Sliced._pack(self(states.matrix()), result.blocks)
        result.changed()

        if out is None or out is result:
            return result
        return Sliced.from_blocks(result.blocks, states.rows, out=out)


# the clocks each layout is timed over, and how many times, to choose between them
_CHOICE_CLOCKS = 4096
_CHOICE_REPEATS = 3


def _packed_clocks_faster(
    update: CompiledUpdate,
    packed: PackedKernel
) -> bool:
    """Whether `packed` takes less time a clock than `update`'s byte kernel, each called through its address."""
    state = np.random.default_rng(0).integers(0, 2, update.size, dtype=np.uint8)
    words = packed.pack(state)

    timings = {}
    for name, address, start in (("bytes", update._address, state), ("packed", packed.step_address, words)):
        # a warm-up call, not timed
        Drivers.clock_times(address, start, 1)

        best = float("inf")
        for _ in range(_CHOICE_REPEATS):
            began = time.perf_counter()
            Drivers.clock_times(address, start, _CHOICE_CLOCKS)
            best = min(best, time.perf_counter() - began)
        timings[name] = best

    return timings["packed"] < timings["bytes"]


class CompiledFunction(_Compiled):
    """A compiled `BooleanFunction`: call it on a state or on a batch of states.

    `f(state)` returns one bit, and `f(states)`, for an array with one state per
    row, returns one bit per row as a `uint8` array. A batch call accepts `out=`.
    The same calls work inside a `numba.njit` function that is passed the
    handle (`NumbaTypes`).

    :ivar width: The length a state must have at least: one more than the
        highest bit the function reads.
    :vartype width: int
    """

    def __init__(self,
        width: int,
        program: IR.Program | None,
        backend: str,
        opt_level: int,
        keep_alive: Any,
        address: int,
        python_lines: list[str] | None = None
    ):
        super().__init__(program, backend, opt_level, keep_alive, address, python_lines)
        self.width = width
        self._packed_engine: Any = None
        self._packed_address = 0

    @property
    def _packed_kernel(self) -> int:
        """The address of the function on the packed layout, `u8 f(const u64 *words)`, compiled on first use; 0 when there is none.

        A register whose update has a packed form holds its state that way in
        numba (`NumbaRegister`), and a function called on it there reads the
        words with this kernel. Only the llvm backend makes one.
        """
        if self.program is None or self.backend != "llvm":
            return 0

        if not self._packed_address:
            self._packed_engine, addresses = LLVM.compile_ir(
                [LLVM.packed_function_ir(self.program, "packed")], ["packed"], self.opt_level)
            self._packed_address = addresses["packed"]
        return self._packed_address

    def __repr__(self) -> str:
        return f"<CompiledFunction of {self.width} bits, {self.backend} backend>"

    def __reduce__(self) -> tuple[Callable, tuple]:
        if self.program is not None:
            return (_llvm_function, (self.program, self.opt_level))
        return (_numba_function, (self.width, self._python_lines))

    def __call__(self,
        state: Any,
        out: np.ndarray | None = None
    ) -> Any:
        """The function's value on a state, or on every row of a batch.

        :param state: A state, an array with one state per row, a
            `SlicedStates`, or a register, which stands for its state.
        :type state: np.ndarray | SlicedStates | FeedbackRegister
        :param out: For a batch, where to write the values, instead of a new array.
        :type out: np.ndarray | None
        :return: One bit as an int for a state; a `uint8` array of one bit per row for a batch.
        :rtype: int | np.ndarray
        :raises ValueError: If a state is shorter than `width`, or `out` does not fit.
        """
        # checked by exact type first, as in `CompiledUpdate.__call__`
        if type(state) is np.ndarray:
            if out is None:
                try:
                    return Drivers.evaluate(self._address, self.width, state)
                except TypeError:
                    pass
        elif isinstance(state, SlicedStates):
            return self._evaluate_sliced_states(state, out)
        elif (register_state := _register_state(state)) is not None:
            return self(register_state, out)

        # as an array of bytes, converted if need be
        state = _as_byte_array(state, "state")
        if state.shape[-1] < self.width:
            raise ValueError(
                f"a state has {state.shape[-1]} bits, and the function reads bit {self.width - 1}"
            )

        if state.ndim == 1:
            if out is not None:
                raise ValueError("out is only for a batch of states")
            return Drivers.evaluate(self._address, self.width, state)

        # a batch
        if out is None:
            out = np.empty(state.shape[0], dtype=np.uint8)
        else:
            out = _check_out(out, (state.shape[0],), state)

        if self._use_sliced(state.shape[0]):
            address, words = self._sliced_address()
            Drivers.step_sliced(address, words, self.width, 1, state, out.reshape(-1, 1))
        else:
            Drivers.evaluate_rows(self._address, self.width, state, out)

        return out

    def _evaluate_sliced_states(self,
        states: SlicedStates,
        out: np.ndarray | None
    ) -> np.ndarray:
        """The value on every state of a batch held bit-sliced, computed on its blocks.

        Only the one bit of each value is converted out of the bit-sliced
        layout, which costs about 0.05 ns per state against 0.15 ns per bit
        for converting the states themselves.
        """
        groups, bits, words = states.blocks.shape
        if bits < self.width:
            raise ValueError(f"a state has {bits} bits, and the function reads bit {self.width - 1}")

        if out is None:
            out = np.empty(states.rows, dtype=np.uint8)
        else:
            out = _check_out(out, (states.rows,), states.blocks)

        # no bit-sliced kernel: through the matrix
        address = self._sliced_kernel_for(states)
        if not address:
            return self(states.matrix(), out=out)

        values = np.empty((groups, 1, words), np.uint64)
        Drivers.step_blocks(address, words, self.width, 1, states.blocks, values)
        Sliced._unpack(values, out.reshape(-1, 1))
        return out


def _check_backend(backend: str) -> None:
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, not {backend!r}")


def compile_update(
    functions: Sequence[BooleanFunction],
    python_lines: Callable[[], list[str]],
    optimize: bool = True,
    backend: str = "llvm",
    opt_level: int | None = None,
    facts: Sequence[Fact] = ()
) -> CompiledUpdate:
    """Compile an update, one function per bit, into a `CompiledUpdate`.

    :param functions: Bit `i`'s next value is `functions[i]` of the current state.
    :type functions: Sequence[BooleanFunction]
    :param python_lines: Gives the update as generated Python statements reading
        `curr_state` and writing `next_state`, for the numba backend.
    :type python_lines: Callable[[], list[str]]
    :param optimize: Whether to compile the update rewritten by
        `Optimization.optimize` where that saves operations.
    :type optimize: bool
    :param backend: "llvm", or "numba" to compile generated Python as before.
        The LLVM backend falls back to numba for a node it cannot lower.
    :type backend: str
    :param opt_level: LLVM's optimization level, 0 to 3; None chooses 3, or 0
        for an update of more than `FAST_COMPILE_ABOVE` gates.
    :type opt_level: int | None
    :param facts: What the update's family reports about blocks of its bits;
        with the LLVM backend they give the packed form `period()` uses
        (`Packed.plan`). They are checked against the functions, so a wrong
        fact costs only speed.
    :type facts: Sequence[Fact]
    :return: The handle.
    :rtype: CompiledUpdate
    """
    _check_backend(backend)
    size = len(functions)

    if backend == "llvm":
        try:
            program = Lowering.lower(Lowering.choose_functions(functions, optimize), size)
        except Lowering.Unsupported as reason:
            log.debug("Compiling the update with numba: %s", reason)
        else:
            if program.width != size:
                raise ValueError(f"the update reads bit {program.width - 1} of a {size}-bit state")

            compiled = _llvm_update(size, program, _opt_level(program, opt_level))
            if facts:
                functions, facts = tuple(functions), tuple(facts)
                # the byte kernel also loads and stores every cell, which the packed
                # one does not
                budget = program.gate_count + size
                compiled._plan = lambda: Packed.plan(functions, facts, budget)
            return compiled

    return _numba_update(size, python_lines())


def compile_function(
    function: BooleanFunction,
    python_lines: Callable[[], list[str]],
    optimize: bool = True,
    backend: str = "llvm",
    opt_level: int | None = None
) -> CompiledFunction:
    """Compile one Boolean function into a `CompiledFunction`.

    :param function: The function.
    :type function: BooleanFunction
    :param python_lines: Gives the function as generated Python statements
        reading `array` and assigning `output`, for the numba backend.
    :type python_lines: Callable[[], list[str]]
    :param optimize: Whether to compile the function rewritten by
        `Optimization.optimize` where that saves operations.
    :type optimize: bool
    :param backend: "llvm", or "numba" to compile generated Python as before.
        The LLVM backend falls back to numba for a node it cannot lower.
    :type backend: str
    :param opt_level: LLVM's optimization level, 0 to 3; None chooses 3, or 0
        for a function of more than `FAST_COMPILE_ABOVE` gates.
    :type opt_level: int | None
    :return: The handle.
    :rtype: CompiledFunction
    """
    _check_backend(backend)
    if backend == "llvm":
        try:
            program = Lowering.lower(Lowering.choose_functions([function], optimize), 0)
        except Lowering.Unsupported as reason:
            log.debug("Compiling the function with numba: %s", reason)
        else:
            return _llvm_function(program, _opt_level(program, opt_level))

    # the numba backend: the function reads bits up to its highest VAR
    width = 1 + max((node.index for node in function.postorder() if type(node) is VAR), default=-1)
    return _numba_function(width, python_lines())


# the last step of each compile, which unpickling a handle repeats

def _llvm_update(
    size: int,
    program: IR.Program,
    opt_level: int,
    packed: Packed.PackedProgram | None = None
) -> CompiledUpdate:
    engine, addresses = LLVM.compile_ir([LLVM.update_ir(program, "update")], ["update"], opt_level)
    compiled = CompiledUpdate(size, program, "llvm", opt_level, engine, addresses["update"])
    compiled._packed_program = packed
    return compiled


def _numba_update(
    size: int,
    lines: list[str]
) -> CompiledUpdate:
    callback, address = NumbaBackend.compile_update(lines, size)
    return CompiledUpdate(size, None, "numba", 0, callback, address, lines)


def _llvm_function(
    program: IR.Program,
    opt_level: int
) -> CompiledFunction:
    engine, addresses = LLVM.compile_ir([LLVM.function_ir(program, "function")], ["function"], opt_level)
    return CompiledFunction(program.width, program, "llvm", opt_level, engine, addresses["function"])


def _numba_function(
    width: int,
    lines: list[str]
) -> CompiledFunction:
    callback, address = NumbaBackend.compile_function(lines, width)
    return CompiledFunction(width, None, "numba", 0, callback, address, lines)
