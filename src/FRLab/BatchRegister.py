"""A register holding a batch of states, clocked all at once, bit-sliced.

`FeedbackRegister(states, fn)` with `states` an $`m \\times n`$ array, one
state per row, makes a `BatchRegister`: $`m`$ copies of the register, each
from its own state, clocked together. It has the single register's methods,
applied to every state (docs/architecture/compilation/compilation-design/Interface Changes.md,
"A register holding a batch").

**How it holds its states.** Bit-sliced (`Compilation.Sliced`): in groups of
$`64 W`$ states, $`W`$ the words of the widest vector the processor has, with
block $`k`$ of a group holding bit $`k`$ of each. A clock is one call of the
bit-sliced update per group, each operation of which computes one bit of all
$`64 W`$ states, so a clock costs the update's gates once per group rather
than once per state. The states are converted to one row of bytes each only
when they are read (`_state`, indexing, iteration, printing), and the
conversion is kept until the next clock: converting costs more than a clock,
so a batch that is clocked many times between reads stays bit-sliced between
them.
"""
from collections.abc import Iterator
from itertools import count
from typing import Any, Self

import numpy as np

from FRLab.Compilation import Drivers, Sliced
from FRLab.Compilation.Backends.LLVM import slice_words

from FRLab.FeedbackFunctions import FeedbackFunction
from FRLab.FeedbackRegister import FeedbackRegister

_NOT_COMPILED = "Register Feedback Function is not compiled! Either set compiled = False, or compile the function"


class BatchRegister(FeedbackRegister):
    """A register holding $`m`$ states, one per row, clocked together.

    Made by `FeedbackRegister(states, fn)` with a two-dimensional `states`.
    `len(reg)` is the number of states and iterating gives them, as a single
    register's `len` is its number of bits and iterating gives the bits;
    `reg[j]` is state `j`, `reg[j, i]` its bit `i`, and `reg.size` the number
    of bits in each.
    """
    _seed: np.ndarray[tuple[int, int], np.dtype[np.uint8]]
    _blocks: np.ndarray
    _spare: np.ndarray

    def __init__(self,
        seed: list[list[int]] | np.ndarray[tuple[int, int], np.dtype[np.uint8]],
        fn: FeedbackFunction,
        compile: bool = False
    ):
        self.fn = fn
        self.size = len(fn)
        self._words = slice_words()
        self.seed(seed)
        self.reset()

        # eat the compilation costs up-front
        if compile:
            self.fn.compile()
            self.clock()
            for _ in self.run(1):
                pass
            self.reset()

    def __len__(self) -> int: return self._rows

    # ── Seeding and setting the states ──────────────────────────────────────

    def _as_states(self, states: Any) -> np.ndarray:
        array = np.array(states, dtype=np.uint8)
        if array.ndim != 2 or array.shape[1] != self.size:
            raise ValueError(f"A batch register takes one state of {self.size} bits per row, "
                             f"not an array of shape {array.shape}")
        return array

    def seed(self, seed: list[list[int]] | np.ndarray[tuple[int, int], np.dtype[np.uint8]]) -> None:
        """Set the seed: the states `reset()` returns to, one per row.

        :param seed: An $`m \\times n`$ array of bits, one state per row.
        :type seed: list[list[int]] | np.ndarray[tuple[int, int], np.dtype[np.uint8]]
        :raises ValueError: If the seed is not two-dimensional with `size` columns.
        """
        self._seed = self._as_states(seed)
        self._rows = self._seed.shape[0]

    def reset(self) -> None:
        """Set every state back to its seed."""
        self._load(self._seed)

    def set_state(self, state: list[list[int]] | np.ndarray[tuple[int, int], np.dtype[np.uint8]]) -> None:
        """Set every state, one per row, as many as the register holds.

        :param state: An $`m \\times n`$ array of bits, one state per row.
        :type state: list[list[int]] | np.ndarray[tuple[int, int], np.dtype[np.uint8]]
        :raises ValueError: If the array is not $`m \\times n`$.
        """
        states = self._as_states(state)
        if states.shape[0] != self._rows:
            raise ValueError(f"The register holds {self._rows} states, not {states.shape[0]}")
        self._load(states)

    def _load(self, states: np.ndarray) -> None:
        self._blocks = Sliced.to_blocks(states, self._words)
        self._spare = np.zeros_like(self._blocks)
        self._read = None

    # ── Reading the states ──────────────────────────────────────────────────

    @property
    def _state(self) -> np.ndarray[tuple[int, int], np.dtype[np.uint8]]:
        """The states, one row of bytes each; read-only, and converted once per clock."""
        if self._read is None:
            self._read = Sliced.from_blocks(self._blocks, self._rows)
            self._read.flags.writeable = False
        return self._read

    @property
    def _prev_state(self) -> np.ndarray[tuple[int, int], np.dtype[np.uint8]]:
        """The states before the last clock, one row each (zeros before the first)."""
        return Sliced.from_blocks(self._spare, self._rows)

    def __str__(self) -> str:
        return "\n".join("".join(str(x) for x in row[::-1]) for row in self._state)

    def __int__(self) -> int:
        raise TypeError("A batch register holds one state per row, and has no single integer value")

    def __list__(self) -> list:
        return self._state.tolist()

    def __getitem__(self, key: Any) -> Any:
        value = self._state[key]
        if isinstance(value, np.ndarray):
            return value.copy()
        return value

    def __setitem__(self, key: Any, val: Any) -> None:
        # written through the byte layout, and converted back: a write is rare
        # next to a clock, and this keeps one source of truth
        states = self._state.copy()
        states[key] = val
        self._load(states)

    # ── Clocking ────────────────────────────────────────────────────────────

    def _sliced_update(self) -> tuple[Any, int]:
        """The compiled update, and its bit-sliced kernel's address; None when it has none."""
        compiled = getattr(self.fn, "_compiled", None)
        if compiled is None:
            raise ValueError(_NOT_COMPILED)
        if compiled.program is None:
            # compiled by numba from generated code: there is no bit-sliced kernel
            return compiled, 0
        address, words = compiled._sliced_address()
        if words != self._words:
            raise ValueError("the update was compiled for blocks of another width than the register's")
        return compiled, address

    def _clock_with(self, compiled: Any, address: int) -> None:
        if address:
            Drivers.step_blocks(address, self._words, self.size, self.size, self._blocks, self._spare)
            self._blocks, self._spare = self._spare, self._blocks
        else:
            self._spare, states = self._blocks, compiled(self._state)
            self._blocks = Sliced.to_blocks(states, self._words)
        self._read = None

    def clock(self, compiled: bool = True) -> None:
        """Clock every state once.

        :param compiled: Whether to use the compiled update (the default), or
            evaluate each bit's function in Python.
        :type compiled: bool
        :raises ValueError: If `compiled` and the feedback function is not compiled.
        """
        if compiled:
            self._clock_with(*self._sliced_update())
        else:
            self._clock_uncompiled()

    def _clock_uncompiled(self) -> None:
        states = self._state
        successors = np.array([[f.eval(row) for f in self.fn.fn_list] for row in states], dtype=np.uint8)
        previous = self._blocks
        self._load(successors.reshape(states.shape))
        self._spare = previous

    def run(self, limit: int | None = None, compiled: bool = True) -> Iterator[Self]:
        """Yield the register, then clock every state, `limit` times or forever.

        As a single register's `run`: the first yield holds the states as they
        are, and the register is clocked once after each yield. A compiled run
        clocks with the update compiled when it started.

        :param limit: The number of times to yield, or None for no limit.
        :type limit: int | None
        :param compiled: Whether to use the compiled update.
        :type compiled: bool
        :yield: The register, on each clock.
        :rtype: Iterator[BatchRegister]
        :raises ValueError: If `compiled` and the feedback function is not compiled.
        """
        clocks = count() if limit is None else range(limit)
        if not compiled:
            for _ in clocks:
                yield self
                self._clock_uncompiled()
            return
        update = self._sliced_update()
        for _ in clocks:
            yield self
            self._clock_with(*update)

    def _evaluate(self, compiled_function: Any) -> np.ndarray[tuple[int], np.dtype[np.uint8]]:
        """A compiled `BooleanFunction`'s value on every state, one per row, computed bit-sliced.

        :param compiled_function: The function's `CompiledFunction`.
        :type compiled_function: CompiledFunction
        :return: One bit per state.
        :rtype: np.ndarray
        """
        if compiled_function.program is None or compiled_function.width > self.size:
            return compiled_function(self._state)
        address, words = compiled_function._sliced_address()
        if words != self._words:
            return compiled_function(self._state)
        values = np.empty((self._blocks.shape[0], 1, words), np.uint64)
        Drivers.step_blocks(address, words, compiled_function.width, 1, self._blocks, values)
        return Sliced.from_blocks(values, self._rows)[:, 0]

    # ── Periods ─────────────────────────────────────────────────────────────

    def period(self,
        compiled: bool = True,
        safe: bool = True,
        limit: int | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """The period and preperiod of each state's sequence.

        Each state is searched as a single register's `period` searches it,
        with the same arguments and defaults, one state at a time.

        :param compiled: Whether to search with the compiled update.
        :type compiled: bool
        :param safe: Whether to use Brent's cycle detection (see `FeedbackRegister.period`).
        :type safe: bool
        :param limit: The most clocks to search for each state.
        :type limit: int | None
        :return: `(periods, preperiods)`, two `int64` arrays with one entry per
            state, holding -1 in both where no repeat was found within `limit`.
        :rtype: tuple[np.ndarray, np.ndarray]
        """
        periods = np.full(self._rows, -1, np.int64)
        preperiods = np.full(self._rows, -1, np.int64)
        single = FeedbackRegister(np.zeros(self.size, np.uint8), self.fn)
        for j, state in enumerate(self._state):
            single.set_state(state)
            result = single.period(compiled=compiled, safe=safe, limit=limit)
            if result is not None:
                periods[j], preperiods[j] = result
        return periods, preperiods

    # ── Serialization ───────────────────────────────────────────────────────

    def _generate_JSON_entry(self, ids: dict[Any, int]) -> dict[str, Any]:
        """A JSON entry: the feedback function by id, and the seed and states as lists of rows.

        The bit-sliced blocks are not stored: their width depends on the
        processor, and they are rebuilt from the states when parsed.

        :param ids: A dictionary which maps each object to a unique id.
        :type ids: dict[Any, int]
        :return: A dictionary which represents the JSON data for one object
        :rtype: dict[str, Any]
        """
        return {
            "fn": ids[self.fn],
            "size": self.size,
            "_seed": self._seed.tolist(),
            "_state": self._state.tolist(),
        }

    @classmethod
    def _parse_JSON_entry(cls, object_data: dict[str, Any], parsed_objects: list[Any | None]) -> Self:
        """Parse an entry written by `_generate_JSON_entry`.

        :param object_data: The entry.
        :type object_data: dict[str, Any]
        :param parsed_objects: The objects parsed so far, by id.
        :type parsed_objects: list[Any | None]
        :return: The register, holding the stored states.
        :rtype: BatchRegister
        """
        register = object.__new__(cls)
        register.fn = parsed_objects[object_data["fn"]]
        register.size = object_data["size"]
        register._words = slice_words()
        register.seed(object_data["_seed"])
        register._load(register._as_states(object_data["_state"]))
        return register
