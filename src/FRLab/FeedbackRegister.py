from collections.abc import Iterator
from copy import deepcopy
from itertools import count
from typing import Any, Self

import numpy as np

from FRLab.JSON_Serialization import Serializable

from FRLab.Compilation import Drivers, Sliced
from FRLab.Compilation.NumbaRegister import register_numba_type
from FRLab.Compilation.Sliced import SlicedStates

from FRLab.FeedbackFunctions import FeedbackFunction

#import system

class FeedbackRegister(Serializable):
    """A register of `size` bits, clocked by a feedback function, holding one state or a batch.

    Seeded with one state, it is the register. Seeded with an $`m \\times n`$
    array, one state per row, it holds a **batch**: $`m`$ copies of the
    register, one from each row, clocked together. Every method applies to all
    of them, and what a method gives back has one more dimension: `_state` reads
    as the $`m \\times n`$ matrix, `reg[j]` is state $`j`$ and `reg[j, i]` its bit
    $`i`$, `len(reg)` is $`m`$ (as a single register's is its number of bits),
    iterating gives the states, and `str(reg)` is one line per state.
    `period()` is the batch's: the first period after which every state has
    recurred together, with the largest preperiod. A batch is held bit-sliced,
    as a `Compilation.Sliced.SlicedStates`, so a clock costs a fraction of a
    nanosecond per state, and a compiled function called on `reg._state` (or on
    `reg`) is evaluated without converting it
    (docs/architecture/compilation/compilation-design/Interface Changes.md,
    "A register holding a batch"). A batch, like one state, can be passed
    into a `numba.njit` function and clocked there
    (`Compilation.NumbaRegister`). Whether a register holds one state or a
    batch is decided by the state it is given, in `__init__`, `seed`,
    `set_state` and `reset`.
    """
    # The register's own attributes are slots. An attribute kept in the
    # instance's dictionary is read faster until something reads __dict__
    # (copying, pickling, vars()), which makes CPython build the dictionary,
    # and from then on every access is slower: clock() took 30% longer on a
    # register that had been copied. A slot is read the same way always.
    # Other attributes a user sets still go into the dictionary.
    #
    # `_buffered` is None outside a buffered run. During one, `_state` is a
    # row of the run's buffer, and `_buffered` holds the register's own two
    # arrays, for the state to go back into (`_leave_buffer`).
    __slots__ =("_buffered", "_prev_state", "_seed", "_state", "fn", "size")
    _buffered: tuple[np.ndarray, np.ndarray] | None
    _seed: np.ndarray
    _state: np.ndarray | SlicedStates
    _prev_state: np.ndarray | SlicedStates
    fn: FeedbackFunction
    size: int

    #INITIALIATION/DATA:
    def __init__(self,
        seed: int | list[int] | list[list[int]] | np.ndarray,
        fn: FeedbackFunction,
        compile: bool = False
    ):
        # attributes
        self.fn = fn
        self.size = len(fn)
        self._buffered = None

        # set seed
        self.seed(seed)

        # set states:
        self._hold(self._seed)

        # eat the compilation costs up-front
        if compile:
            self.fn.compile()
            self.period(limit=1)
            self.clock()
            for state in self.run(1):
                pass
            self.reset()

    # a state's number of bits, or a batch's number of states
    def __len__(self) -> int: return len(self._state)

    @property
    def _is_batch(self) -> bool:
        return type(self._state) is SlicedStates

    def _hold(self, state: np.ndarray | SlicedStates) -> None:
        """Make a copy of `state` the register's state: one state, or a batch held bit-sliced.

        The spare buffer, `_prev_state`, is kept when it has the new state's
        form, and is otherwise replaced by zeros of that form.
        """
        if isinstance(state, SlicedStates):
            held = SlicedStates(state.blocks.copy(), state.rows)
        elif state.ndim == 2:
            held = SlicedStates.from_matrix(state)
        else:
            held = np.array(state, dtype=np.uint8)

        # keep the spare buffer only if it has the new state's form
        previous = getattr(self, "_prev_state", None)
        if isinstance(held, SlicedStates):
            if not (isinstance(previous, SlicedStates) and previous.blocks.shape == held.blocks.shape
                    and previous.rows == held.rows):
                self._prev_state = SlicedStates(np.zeros_like(held.blocks), held.rows)
        elif not (type(previous) is np.ndarray and previous.shape == held.shape):
            self._prev_state = np.zeros_like(held)

        self._state = held

    def _as_states(self,
        state: Any,
        name: str
    ) -> np.ndarray | SlicedStates:
        """`state` as an array of one state or of one state per row, checked against `size`."""
        if isinstance(state, SlicedStates):
            if state.shape[1] != self.size:
                raise ValueError(f"{name} holds states of {state.shape[1]} bits, not {self.size}")
            return state

        if type(state) == int:
            if state < 0 or state >= 2**self.size:
                raise ValueError(f"{name} {state} outside register capacity")
            return np.asarray([int(x) for x in format(state, f'0{self.size}b')[::-1]], dtype='uint8')

        if type(state) == list or type(state) == np.ndarray:
            array = np.array(state, dtype='uint8')
            if array.ndim == 2:
                if array.shape[1] != self.size:
                    raise ValueError(
                        f"{name} must hold one state of {self.size} bits per row, "
                        f"not an array of shape {array.shape}"
                    )
                return array

            if len(state) != self.size: raise ValueError(f"{name} {state} must have exactly {self.size} bits")
            return array

        raise ValueError(f'Unexpected {name.lower()} type {type(state)}')

    #REGISTER SEED:
    def seed(self,
        seed: int | list[int] | list[list[int]] | np.ndarray
    ) -> None:
        """Sets the seed for the register.

        The seed value (which is stored in the property `register._seed`) defaults to
        the initial value held in the register. The Register can be set back to that
        state by using `register.reset()`. This method resets that value, using the same
        format as initializing a register.

        We accept either a list or np array to write the bits directly, or an integer, which
        represents the seed in binary. This also enables the use of `random.getrandbits(n)` to
        set an (insecure) random seed of the desired size, which is useful for statistical
        testing. An $`m \\times n`$ array (or list of lists, or `SlicedStates`)
        is a batch, one state per row, and the register then resets to a batch.
        
        :param seed: The new value to store as the seed
        :type seed: int | list[int] | list[list[int]] | np.ndarray
        :raises ValueError: If an incompatible seed is passed
        """
        seed = self._as_states(seed, "Seed")
        self._seed = seed.copy() if isinstance(seed, SlicedStates) else seed

    def reset(self):
        """Resets the register state (`register._state`) to whatever value is held in `register._seed`
        """
        if self._buffered is not None: self._leave_buffer()

        if self._seed.ndim == 1 and not self._is_batch:
            self._state = self._seed.copy()
        else:
            self._hold(self._seed)

    #TYPE CONVERSIONS / CASTING:
    def __str__(self) -> str:
        if self._is_batch:
            return "\n".join("".join(str(x) for x in row[::-1]) for row in self._state)
        return "".join(str(x) for x in self._state[::-1])

    def __int__(self) -> int:
        if self._is_batch:
            raise TypeError("A register holding a batch has one state per row, and no single integer value")
        return int(str(self),2)

    def __list__(self) -> list:
        if self._is_batch:
            return self._state.tolist()
        return [int(x) for x in self._state]

    #STATE MANIPULATION:
    def set_state(self,
        state: int | list[int] | list[list[int]] | np.ndarray | SlicedStates
    ):
        """Copies the given state into the register's _state array

        We accept either a list or np array to write the bits directly, or an integer, which
        represents the state in binary. This also enables the use of `random.getrandbits(n)` to
        set an random state of the desired size, which is useful for statistical testing.
        An $`m \\times n`$ array (or list of lists, or `SlicedStates`) makes the register
        hold a batch, one state per row.
        
        :param state: The new value to store as the state
        :type state: int | list[int] | list[list[int]] | np.ndarray | SlicedStates
        :raises ValueError: If an incompatible state is passed
        """
        state = self._as_states(state, "State")
        if self._buffered is not None: self._leave_buffer()

        if type(state) is np.ndarray and state.ndim == 1 and not self._is_batch:
            self._state = state
        else:
            self._hold(state)

    # key forwards to the state array, so a slice is valid and yields an ndarray,
    # copied so that it does not change with the register. A cell is a Python
    # int, not the numpy scalar indexing the array gives: a numpy scalar keeps
    # its width in arithmetic, so that `total += reg[0]` wraps at 256, and
    # Python's own arithmetic is two to five times slower on one than on an int.
    def __getitem__(self, key: int | slice) -> Any:
        state = self._state
        if type(key) is int and type(state) is np.ndarray:
            # `item` reads the cell as an int without making the scalar
            return state.item(key)
        value = state[key]
        if isinstance(value, np.ndarray):
            return value.copy()
        return int(value)

    def __setitem__(self,
        key: int,
        val: int
    ):
        if self._buffered is not None: self._leave_buffer()
        self._state[key] = val

    def _leave_buffer(self) -> None:
        """Take the state out of a buffered run's buffer, back into the register's own array.

        During `run(limit, buffer=K)` the state is a row of the run's buffer, and
        the rows after it hold the states computed ahead from it. Whatever writes
        the state calls this first, so that the write goes to the register's own
        array and leaves the buffer as it was; the run then finds that `_state`
        is not the row it gave, and computes the states that follow from the
        state the write left.
        """
        own, spare = self._buffered
        self._buffered = None

        own[:] = self._state
        self._state, self._prev_state = own, spare

    #ITERATION THROUGH REGISTER BITS:
    # the bits as Python ints, as `reg[i]` gives them; a batch's states one
    # row at a time, as its matrix gives them
    def __iter__(self):
        if self._is_batch:
            return iter(self._state)
        return iter(self._state.tolist())

    def __reversed__(self):
        if self._is_batch:
            return reversed(self._state)
        return reversed(self._state.tolist())

    def __deepcopy__(self, memo: dict[int, Any]) -> Self:
        # every attribute goes through the shared memo, so the feedback
        # function (and anything it references) is copied exactly once
        new_register = object.__new__(type(self))
        memo[id(self)] = new_register
        for name, value in self._attributes().items():
            setattr(new_register, name, deepcopy(value, memo))

        # a copy made during a buffered run holds the state, and is in no run
        new_register._buffered = None
        return new_register

    def _attributes(self) -> dict[str, Any]:
        """Every attribute the register has: its slots, then any others set on it.

        `_buffered` is left out. It belongs to a run in progress, which a copy
        of the register, or a file of it, is not part of.
        """
        attributes = {
            name: getattr(self, name) for name in FeedbackRegister.__slots__
            if name != "_buffered" and hasattr(self, name)
        }
        attributes.update(self.__dict__)
        return attributes

    # copies are always deep: a shallow copy would share state arrays and fn
    def __copy__(self) -> Self:
        return deepcopy(self)

    def copy(self) -> Self:
        return deepcopy(self)

    #CLOCKING AND RUNNING THE REGISTER:
    def clock(self, compiled = True):
        """Update the state held in the state by 1 clock cycle.

        Note that there is both a compiled and uncompiled implementation. Because the compiled version
        is dramatically faster, it is the default, but can be disabled by setting
        `compiled = False`. 

        :param compiled: Whether or not to use the compiled variant.
        :type compiled: bool
        :raises ValueError: If you try to call the compiled implementation while the 
            function has not been compiled, or if it was compiled for a state of
            another length than the register's (the state is then left as it was)
        """
        if not compiled:
            self._clock_uncompiled()
            return

        # the compiled branch is written out here, not in a method of its own:
        # clock() is called from Python once per clock, and a second method
        # call and a second lookup of the update cost a fifth of it
        compiled_update = getattr(self.fn, "_compiled", None)
        if compiled_update is None:
            raise ValueError(
                "Register Feedback Function is not compiled! " +
                "Either set compiled = False, or compile the function"
            )

        # a buffered run has the state in its buffer: clock the register's own
        if self._buffered is not None: self._leave_buffer()

        # write the successor into the spare buffer, then swap: if the call
        # raises, the register still holds its state
        state = self._state
        if type(state) is SlicedStates:
            compiled_update(state, out=self._prev_state)
        else:
            Drivers.step(compiled_update._address, compiled_update.size, state, self._prev_state)
        self._state, self._prev_state = self._prev_state, state

    def _clock_uncompiled(self):
        """The uncompiled branch of the `clock` method.

        Note that this is dramtically slower than the compiled variant, but may
        be appropriate if you are creating many functions which are only clocked a few
        times.
        """
        if self._buffered is not None: self._leave_buffer()

        # swap pointers to move _state to _prev_state
        self._state, self._prev_state = self._prev_state, self._state

        if self._is_batch:
            # each state's successor, bit by bit, then into the blocks at once
            functions = self.fn.fn_list
            successors = np.array(
                [[f.eval(row) for f in functions] for row in self._prev_state],
                dtype=np.uint8
            ).reshape(self._prev_state.shape)
            Sliced._pack(successors, self._state.blocks)
            self._state.changed()
            return

        # overwrite with the new state
        for i in range(len(self.fn.fn_list)):
            self._state[i] = self.fn.fn_list[i].eval(self._prev_state)

    def run(self, limit=None, compiled = True, buffer=None):
        """Returns an iterator which clocks the register for multiple cycles \
            and yields the entire `FeedbackRegister` object.

        Note that there is both a compiled and uncompiled implementation. Because the compiled version
        is dramatically faster, it is the default, but can be disabled by setting
        `compiled = False`. 

        If no limit is passed, the returned iterator will be infinite, and is expected that 
        the user will break the iteration on their end (to avoid an infinite loop).

        If a limit is passed, that many cycles will be returned, counting the initial state
        and excluding the final state. This matches the convention of many other iterators (e.g.
        `range`) to include the start and exclude the end of iteration, and allows seamless connection
        of loops. This is very natural once you get used to it, but worth noting for beginners, as it
        may not be immediately obvious. 
        
        For example, consider `register.run(n)`: this will iterate through the initial state of the 
        register and the next `n-1` states which follow it. If you index the states with the initial
        state being time `0`, then this is states `0` to `n-1`. The registers state after this will be
        the `nth` state, which was not returned in the loop; if another call to `run` is made, this
        current state will be the first one yielded, making multiple sequential calls to `run`
        work together as expected - no states are missed or yielded twice.

        A compiled run steps with the update that was compiled when it started: changing or
        recompiling the feedback function during the run takes effect at the next call to `run`.

        A write to the state in the loop body through the register (`reg[i] = v`, `set_state`,
        `reset`, `clock`, or a `numba.njit` function the register is passed to) is followed:
        the states after it are computed from the state the write leaves.

        With `buffer = K`, a compiled run of one state computes `K` states at a time and
        hands them out one per iteration, which costs less per state than a run without
        one. The states yielded and the state the register is left in are the same. During
        the run `_state` is a different array at every iteration, a row of the buffer that
        is overwritten later, so keep `reg._state.copy()` and not `reg._state`; `_prev_state`
        does not hold the previous state. A write through the register discards the states
        computed ahead. A write made into the array itself (`reg._state[i] = v`) is not seen
        by a buffered run, which goes on with the states it had computed. A batch and an
        uncompiled run are not buffered, and ignore `buffer`.

        :param limit: the limit on the number of states to iterate through
        :type limit: int | None
        :param compiled: if `compiled = True` (as is default), clock with the compiled update
        :type compiled: bool
        :param buffer: the number of states a compiled run computes at a time, or None
            (the default) to compute each state as it is yielded
        :type buffer: int | None
        :yield: Yields self on each clock cycle
        :rtype: FeedbackRegister
        :raises ValueError: If you try to call the compiled implementation while the 
            function has not been compiled, or if `buffer` is not a positive integer
        """
        if compiled and getattr(self.fn, "_compiled", None) is None:
            raise ValueError(
                "Register Feedback Function is not compiled! " +
                "Either set compiled = False, or compile the function"
            )
        if buffer is not None and (type(buffer) != int or buffer < 1):
            raise ValueError(f"buffer must be a positive number of states, not {buffer!r}")

        if compiled and buffer is not None and not self._is_batch:
            generator = self._run_buffered(limit, buffer)
        elif compiled:
            generator = self._run_compiled(limit)
        else:
            generator = self._run_uncompiled(limit)

        yield from generator

    def _run_compiled(self, limit: int | None = None) -> Iterator["FeedbackRegister"]:
        """The compiled branch of the `run` method.

        As this is the much faster variant, it is the default. When called
        directly it has no input validation, and the responsibility to validate
        that the function is compiled is on the programmer. When routed through
        the generic compile method this is not the case, but when calling this
        branch directly for performance reasons we trust the programmer to know
        what they are doing. Other than this difference, the behavior is the same as `run`:

        If no limit is passed, the returned iterator will be infinite, and is expected that 
        the user will break the iteration on their end (to avoid an infinite loop).

        If a limit is passed, that many cycles will be returned, counting the initial state
        and excluding the final state. This matches the convention of many other iterators (e.g.
        `range`) to include the start and exclude the end of iteration, and allows seamless connection
        of loops. This is very natural once you get used to it, but worth noting for beginners, as it
        may not be immediately obvious. 
        
        For example, consider `register.run(n)`: this will iterate through the initial state of the 
        register and the next `n-1` states which follow it. If you index the states with the initial
        state being time `0`, then this is states `0` to `n-1`. The registers state after this will be
        the `nth` state, which was not returned in the loop; if another call to `run` is made, this
        current state will be the first one yielded, making multiple calls work together as expected.

        :param limit: the limit on the number of states to iterate through
        :type limit: int | None
        :yield: Yields self on each clock cycle
        :rtype: FeedbackRegister
        """
        # the clocks happen inside a compiled generator, which updates the
        # register's two arrays in place (`Compilation.Drivers.run`); it calls
        # the kernel by address, so the handle holding the kernel's machine
        # code is kept here for as long as the run lasts: a run continues with
        # the update compiled when it started, even if the feedback function
        # is changed or recompiled during it
        compiled_update = self.fn._compiled
        if self._buffered is not None: self._leave_buffer()

        if self._is_batch:
            yield from self._run_batch(compiled_update, limit)
            return

        # the compiled generator clocks these two arrays for the whole run
        state, spare = self._state, self._prev_state
        clocks = Drivers.run(state, spare, compiled_update._address, compiled_update.size, limit)

        for _ in clocks:
            yield self

            # a write in the loop body that left the state in another array:
            # `set_state` and `reset` hold a new one, and a clock swaps the two
            if self._state is not state:
                if self._buffered is not None: self._leave_buffer()

                if self._is_batch:
                    # the rest of the run is the batch's. The compiled generator
                    # would yield once for each state the run has left, which
                    # counts them
                    remaining = None if limit is None else sum(1 for _ in clocks)

                    # the batch is clocked once, as the state yielded would have been
                    batch = self._state
                    compiled_update(batch, out=self._prev_state)
                    self._state, self._prev_state = self._prev_state, batch

                    yield from self._run_batch(compiled_update, remaining)
                    return

                # the state goes back into the array being clocked
                state[:] = self._state
                self._state, self._prev_state = state, spare

    def _run_buffered(self,
        limit: int | None,
        buffer: int
    ) -> Iterator["FeedbackRegister"]:
        """The compiled run of one state with a buffer: one call into compiled code per `buffer` states.

        `Compilation.Drivers.run_into` writes the state and its next successors
        into the rows of an array, and each row in turn is made the register's
        `_state` for one iteration: the state is pointed at the row, not copied
        from it. While it is, `_buffered` holds the register's own two arrays,
        and everything that writes the state moves it back into them first
        (`_leave_buffer`). The run sees that as a `_state` that is no longer the
        row it gave, and starts again from the successor of the state it finds,
        as a run without a buffer clocks whatever state its loop body leaves.

        When called directly it validates nothing, as `_run_compiled`. A
        register that holds a batch, or is made to hold one during the run, is
        run by `_run_batch`.

        :param limit: the limit on the number of states to iterate through
        :type limit: int | None
        :param buffer: the number of states computed by one call, at least 1
        :type buffer: int
        :yield: Yields self on each clock cycle
        :rtype: FeedbackRegister
        """
        # the kernel is called by address: as in `_run_compiled`, the handle
        # holding its machine code is kept for as long as the run lasts
        compiled_update = self.fn._compiled
        address, size = compiled_update._address, compiled_update.size

        # the states one call computes, and a row more: the state the next call starts from
        if limit is not None: buffer = min(buffer, max(limit, 1))
        states = np.empty((buffer + 1, size), dtype=np.uint8)
        rows = list(states)

        # another buffered run of this register may be under way
        if self._buffered is not None: self._leave_buffer()

        remaining = limit
        try:
            while remaining is None or remaining > 0:
                if self._buffered is None:
                    # at the start, and after a write: the state is in the register's own array
                    if self._is_batch:
                        yield from self._run_batch(compiled_update, remaining)
                        return

                    self._buffered = (self._state, self._prev_state)

                # compute the next states ahead of the loop
                count = buffer if remaining is None else min(buffer, remaining)
                Drivers.run_into(address, size, self._state, states, count)

                # hand them out, until a write takes the state out of the buffer
                written = False
                for row in rows[:count]:
                    self._state = row
                    yield self

                    if self._state is not row:
                        written = True
                        break

                if not written:
                    # all handed out: the row after them is the state the next call starts from
                    self._state = rows[count]
                    if remaining is not None: remaining -= count
                    continue

                # count the states handed out, up to the one that was written
                handed = 1
                while rows[handed - 1] is not row: handed += 1
                if remaining is not None: remaining -= handed

                # the state a write left is clocked once, as the state yielded
                # would have been, and the states after it are computed from there
                if self._buffered is not None: self._leave_buffer()

                state = self._state
                if type(state) is SlicedStates:
                    compiled_update(state, out=self._prev_state)
                else:
                    Drivers.step(address, size, state, self._prev_state)
                self._state, self._prev_state = self._prev_state, state

        finally:
            # however the run ends, the state goes back into the register's own array
            if self._buffered is not None: self._leave_buffer()

    def _run_batch(self,
        compiled_update: Any,
        limit: int | None
    ) -> Iterator["FeedbackRegister"]:
        """The compiled run of a batch: one kernel call per group of states per clock.

        The bit-sliced kernel is found once, for the whole run, and called on
        the blocks directly: through the handle, each clock would pay its
        checks again, about 0.7 µs.
        """
        clocks = count() if limit is None else range(limit)
        address = compiled_update._sliced_kernel_for(self._state)

        if not address:
            # no bit-sliced kernel (the numba backend): the handle converts
            for _ in clocks:
                yield self

                state = self._state
                compiled_update(state, out=self._prev_state)
                self._state, self._prev_state = self._prev_state, state
            return

        size = self.size
        words = self._state.words
        for _ in clocks:
            yield self

            state, successor = self._state, self._prev_state
            if type(state) is SlicedStates and state.words == words:
                Drivers.step_blocks(address, words, size, size, state.blocks, successor.blocks)
                successor.changed()
            else:
                # a write in the loop body made the register hold one state, or
                # states sliced another way, and the kernel found above is for
                # the batch the run started with: the handle clocks either
                compiled_update(state, out=successor)
            self._state, self._prev_state = successor, state

    def _run_uncompiled(self, limit: int | None = None) -> Iterator["FeedbackRegister"]:
        """The uncompiled branch of the `run` method.

        Note that this is dramtically slower than the compiled variant, but may
        be appropriate if you are creating many functions which are only clocked a few
        times. Other than this difference, the behavior is the same as `run`:

        If no limit is passed, the returned iterator will be infinite, and is expected that 
        the user will break the iteration on their end (to avoid an infinite loop).

        If a limit is passed, that many cycles will be returned, counting the initial state
        and excluding the final state. This matches the convention of many other iterators (e.g.
        `range`) to include the start and exclude the end of iteration, and allows seamless connection
        of loops. This is very natural once you get used to it, but worth noting for beginners, as it
        may not be immediately obvious. 
        
        For example, consider `register.run(n)`: this will iterate through the initial state of the 
        register and the next `n-1` states which follow it. If you index the states with the initial
        state being time `0`, then this is states `0` to `n-1`. The registers state after this will be
        the `nth` state, which was not returned in the loop; if another call to `run` is made, this
        current state will be the first one yielded, making multiple calls work together as expected.

        :param limit: the limit on the number of states to iterate through
        :type limit: int | None
        :yield: Yields self on each clock cycle
        :rtype: FeedbackRegister
        """
        #number of iterations to run
        if type(limit) == int:
            for _ in range(limit):
                yield self
                self._clock_uncompiled()

        #no limit
        elif limit == None:
            while True:
                yield self
                self._clock_uncompiled()


    # PERIOD CALCULATION:
    def period(self,
        compiled: bool = True,
        safe: bool = True,
        limit: int | None = None
    ) -> tuple[int,int] | None:
        """Determine the period of the register with the given state
        
        There are four implementations of this function, depending on the combination
        of the parameters for `safe` and `compiled`, which are explained below. In general,
        unsafe is slightly faster (but less robust) than safe, and compiled is many times
        faster than uncompiled. For general purpose, compiled/safe is the default combination
        which offers a good balance of performance and robustness. The default iteration limit,
        which is used unless an explicit limit is passed, is based on performance to keep the
        runtime roughly under a minute regardless of which implementation is used:

        - For (compiled, unsafe), the default limit is 2^26 cycles.
        - For (compiled, safe), the default limit is 2^25 cycles.
        - For (uncompiled, unsafe), the default limit is 2^16 cycles.
        - For (uncompiled, safe), the default limit is 2^14 cycles.

        :param compiled: if `compiled = True` (as is default), the compiled update is used, which
            is many times faster. Set `compiled = False` for a function which has not been compiled.
        :type compiled: bool
        :param safe: if `safe = False`, the period is computed using a naive loop until the state repeats;
            which might fail if the feedback function is non-bijective. if instead `safe = True` (as is default),
            Brent's algorithm for cycle finding is used. Although this adds some overhead, it will never fail.
            This parameter defaults to true, but can be turned off for a performance increase,
            if you are confident the function is bijective
        :type safe: bool
        :param limit: A maximum iteration limit, after which the function will fail and return `None`.
            If `compiled = True`, the limit must be less than 2^64, but since this is impractical to
            check anyway, that is fine. The function exits early upon finfing the period, so if you
            want to have no limit, use a limit such as `2^fn.size`, (or 2^64-1 if the function is 
            larger than 64 bits) which is large enough to catch any cycle. The default values are
            given above.
        :type limit: int, optional
        :return: `(period, preperiod)`: the cycle length, and the number of clocks
            before the state enters the cycle (always 0 when `safe = False`, and
            for any bijective register). None if no repeat is found within `limit`.
            For a batch, the batch's: the first count of clocks after which every
            state has recurred together (the least common multiple of their
            periods), and the largest of their preperiods.
        :rtype: tuple[int, int] | None
        """
        if compiled:
            if getattr(self.fn, "_compiled", None) is None:
                raise ValueError(
                    "Register Feedback Function is not compiled! " +
                    "Either set compiled = False, or compile the function"
                )

            if limit and limit >= 2**64-1:
                raise ValueError(
                    "For compiled mode, the largest allowed limit is 2^64-1"
                )

        if self._is_batch:
            if limit == None: limit = 2**25 if compiled else 2**14
            return self._period_batch(compiled, safe, limit)

        # cases (in order of speed):
        if compiled and not safe:
            if limit == None: limit = 2**26
            return self._period_compiled_unsafe(limit)
        elif compiled and safe:
            if limit == None: limit = 2**25
            return self._period_compiled_safe(limit)
        elif not compiled and not safe:
            if limit == None: limit = 2**16
            return self._period_uncompiled_unsafe(limit)
        elif not compiled and safe:
            if limit == None: limit = 2**14
            return self._period_uncompiled_safe(limit)

    def _period_compiled_unsafe(self, limit: int) -> tuple[int,int] | None:
        """The compiled, unsafe branch of the period function

        This branch runs a compiled loop (`Compilation.Drivers.period_unsafe`)
        calling the compiled update, or the same loop on the packed layout
        when the family reported facts about its update (`Compilation.Packed`), and implements a naive loop, searching for
        repeated states. If the feedback is non-bijective, it may fail and falsly
        report None, even if the limit is much higher than the actual period.

        :param limit: The maximum number of cycles to loop through. The default
            passed in the `period` method is 2^26
        :type limit: int
        :return: Either a tuple containing the period and preperiod (always 0 for this branch),
            or `None` if the method fails.
        :rtype: tuple[int,int] | None
        """
        compiled_update = self.fn._compiled
        if compiled_update.packed is not None:
            return compiled_update.packed.period(self._state, limit, safe=False)
        return Drivers.period_unsafe(
            np.ascontiguousarray(self._state), compiled_update._address, compiled_update.size, limit
        )

    def _period_compiled_safe(self,limit: int) -> tuple[int,int] | None:
        """The compiled, safe branch of the period function

        This branch runs a compiled loop (`Compilation.Drivers.period_safe`)
        calling the compiled update, or the same loop on the packed layout
        when the family reported facts about its update (`Compilation.Packed`), and implements Brent's cycle-finding algorithm.
        This safely handles non-bijective, feedback, and will simply report the preperiod
        in addition to the period. This is the default branch for `period`.

        :param limit: The maximum number of cycles to loop through. The default
            passed in the `period` method is 2^25
        :type limit: int
        :return: Either a tuple containing the period and preperiod, or `None` if the method fails.
        :rtype: tuple[int,int] | None
        """
        compiled_update = self.fn._compiled
        if compiled_update.packed is not None:
            return compiled_update.packed.period(self._state, limit, safe=True)
        return Drivers.period_safe(
            np.ascontiguousarray(self._state), compiled_update._address, compiled_update.size, limit
        )

    def _period_uncompiled_unsafe(self,limit: int) -> tuple[int,int] | None:
        """The uncompiled, unsafe branch of the period function

        This branch is not numba compiled, and so is dramtically slower (but may be
        appropriate if you are creating many small registers in a loop). Like the
        compiled variant, this branch implements a naive loop, searching for
        repeated states. If the feedback is non-bijective, it may fail and falsly
        report None, even if the limit is much higher than the actual period.

        :param limit: The maximum number of cycles to loop through. The default
            passed in the `period` method is 2^16
        :type limit: int
        :return: Either a tuple containing the period and preperiod (always 0 for this branch),
            or `None` if the method fails.
        :rtype: tuple[int,int] | None
        """
        first_state = self._state.copy()
        self._clock_uncompiled()
        count = 1

        while not(all(self._state == first_state)):
            self._clock_uncompiled()
            count += 1

            if count > limit:
                self._state = first_state.copy()
                return None

        self._state = first_state.copy()
        return (count, 0)

    def _period_uncompiled_safe(self,limit: int) -> tuple[int,int] | None:
        """The uncompiled, safe branch of the period function

        This branch is not numba compiled, and so is dramtically slower (but may be
        appropriate if you are creating many small registers in a loop). Like the
        compiled variant, this branch implements Brent's cycle-finding algorithm.
        This safely handles non-bijective, feedback, and will simply report the preperiod
        in addition to the period. This is the default branch for `period`.

        :param limit: The maximum number of cycles to loop through. The default
            passed in the `period` method is 2^14
        :type limit: int
        :return: Either a tuple containing the period and preperiod, or `None` if the method fails.
        :rtype: tuple[int,int] | None
        """
        # Source: slightly modified version of wikipedia's
        # implementation of Brent's algorithm
        slow = FeedbackRegister(self._state.copy(),self.fn)
        fast = FeedbackRegister(self._state.copy(),self.fn)
        fast._clock_uncompiled()

        period = 1
        power = 1

        while not np.all(slow._state == fast._state):
            if power == period:  # time to start a new power of two?
                slow._state = fast._state.copy()
                period = 0
                power *= 2

            fast._clock_uncompiled()
            period += 1

            if period > limit:
                return None

        # Find the position of the first repetition of length lambda
        slow.reset()
        fast.reset()
        for i in range(period):
            fast._clock_uncompiled()
        # The distance between the hare and tortoise is now lambda.
        # Next, the hare and tortoise move at same speed until they agree
        preperiod = 0
        while not np.all(slow._state == fast._state):
            slow._clock_uncompiled()
            fast._clock_uncompiled()
            preperiod += 1

        return period, preperiod

    def _period_batch(self,
        compiled: bool,
        safe: bool,
        limit: int
    ) -> tuple[int, int] | None:
        """The period and preperiod of a batch, on its bit-sliced blocks.

        With a compiled update that has a bit-sliced kernel, the search runs
        in a compiled loop (`Compilation.Drivers.period_blocks_safe` and
        `period_blocks_unsafe`); otherwise the same search runs here, one
        update of the whole batch per step.
        """
        states = self._state
        if compiled:
            compiled_update = self.fn._compiled
            address = compiled_update._sliced_kernel_for(states)
            if address:
                search = Drivers.period_blocks_safe if safe else Drivers.period_blocks_unsafe
                result = search(states.blocks, states.rows, address, states.words, self.size, limit)
                return None if result is None else (int(result[0]), int(result[1]))

            def step(
                source: SlicedStates,
                target: SlicedStates
            ) -> None:
                compiled_update(source, out=target)
        else:
            functions = self.fn.fn_list

            def step(
                source: SlicedStates,
                target: SlicedStates
            ) -> None:
                successors = np.array(
                    [[f.eval(row) for f in functions] for row in source],
                    dtype=np.uint8
                ).reshape(source.shape)
                Sliced._pack(successors, target.blocks)
                target.changed()

        def same(
            a: SlicedStates,
            b: SlicedStates
        ) -> bool:
            return Drivers.same_blocks(a.blocks, b.blocks, a.rows)

        def fresh() -> SlicedStates:
            return SlicedStates(np.empty_like(states.blocks), states.rows)

        def advance(
            current: SlicedStates,
            spare: SlicedStates
        ) -> tuple[SlicedStates, SlicedStates]:
            step(current, spare)
            return spare, current

        start = SlicedStates(states.blocks.copy(), states.rows)
        if not safe:
            current, spare = advance(SlicedStates(states.blocks.copy(), states.rows), fresh())
            for clocks in range(1, limit + 1):
                if same(current, start):
                    return clocks, 0
                current, spare = advance(current, spare)
            return None

        # Brent's search, as in `_period_uncompiled_safe`
        slow = SlicedStates(states.blocks.copy(), states.rows)
        fast, spare = advance(SlicedStates(states.blocks.copy(), states.rows), fresh())
        period = power = 1
        while not same(slow, fast):
            if power == period:
                slow = SlicedStates(fast.blocks.copy(), fast.rows)
                period = 0
                power *= 2

            fast, spare = advance(fast, spare)
            period += 1
            if period > limit:
                return None

        # the preperiod: restart both, the fast one `period` clocks ahead
        slow, slow_spare = SlicedStates(start.blocks.copy(), start.rows), fresh()
        fast = SlicedStates(start.blocks.copy(), start.rows)
        for _ in range(period):
            fast, spare = advance(fast, spare)

        preperiod = 0
        while not same(slow, fast):
            slow, slow_spare = advance(slow, slow_spare)
            fast, spare = advance(fast, spare)
            preperiod += 1
        return period, preperiod

    # # JSON / SERIALIZATION
    def generate_ids(self,
        previous_ids: dict[Any, int] | None = None,
        in_place: bool = True
    ) -> dict[Any, int]:
        """Generate a dictionary which maps each object to a unique ID.

        When called with no inputs, this function will create these IDs from scratch. However,
        the function can also recieve the output of previous calls as input, and will continue 
        to add in new IDs, reusing IDs where possible. This means the same function can also be
        used to add onto existing output. For example:

        .. code-block:: python

            ids = object_1.generate_ids()
            ids = object_2.generate_ids(ids)
            ids = object_3.generate_ids(ids)
            ...

        For efficiency reasons, this method both mutates the input and returns the mutated
        list of ids by default. This can be disabled by setting the parameter `in_place=False`

        :param previous_ids: the output of previous calls to the function
        :type previous_ids: dict[Any, int] | None
        :param in_place: whether the input list of ids is mutated in place or not. If false, a copy
            is created and returned. If true (by default) the data is modified in place with no copy.
        :type in_place: bool
        :return: A dict which maps each node to a unique id
        :rtype: dict[Any, int]
        """
        if not previous_ids:
            ids = {}
        elif in_place:
            ids = previous_ids
        else:
            # shallow copy to maintain objects, but new id dict
            ids = {k:v for k,v in previous_ids.items()}

        # create for function:
        ids = self.fn.generate_ids(ids)

        # lastly, add id for self -- unless an earlier call already gave it one:
        # renumbering would leave its old id empty and dangle references to it
        if self not in ids:
            ids[self] = max(ids.values()) + 1
        return ids

    def _generate_JSON_entry(self,
        ids: dict[Any, int]
    ) -> dict[str, Any]:
        """Create a JSON entry for a given object

        This should return a JSON encoding with all the data necessary to recreate the object
        to an acceptable degree, with a convention matching the corresponding `parse_JSON_entry`.
        This convention is dependent on the class, and this is the pair of methods to overwrite
        to implement JSON serialization for a custom object.

        For `FeedbackRegister` specifically, the `_seed`, `_state`, and `_prev_state` arrays
        are stored as lists, and parse back with the dtype uint8. The `fn` attribute is simply
        stored as a reference to the object's id. The rest of the attributes in `__dict__` are
        copied with no change. 

        :param ids: A dictionary which maps each object to a unique id.
        :type ids: dict[Any, int]
        :return: A dictionary which represents the JSON data for one object
        :rtype: dict[str, Any]
        """
        # copy class name and non-nested data
        JSON_data = self._attributes()
        JSON_data['fn'] = ids[self.fn]
        JSON_data['_seed'] = self._seed.tolist()
        JSON_data['_state'] = self._state.tolist()
        JSON_data['_prev_state'] = self._prev_state.tolist()
        return JSON_data

    @classmethod
    def _parse_JSON_entry(cls,
        object_data: dict[str,Any],
        parsed_objects: list[Any | None]
    ) -> Self:
        """Parse a JSON entry back into a given object.

        This method is able to parse JSON generated by `_generate_JSON_entry` for the
        corresponding class, according to some convention. This convention may be different,
        and is decided by the class implementer.

        For `FeedbackRegister` specifically, the `_seed`, `_state`, and `_prev_state` arrays
        are stored as lists, and parse back with the dtype uint8. The `fn` attribute is simply
        stored as a reference to the object's id. The rest of the attributes in `__dict__` are
        copied with no change. 

        :param object_data: A dictionary which contains the fields and data of the
            original node object, as generated by `_generate_JSON_entry`.
        :type object_data: dict[str, Any]
        :param parsed_objects: A list which contains the previously parsed objects.
            This can be used to get references to previously stored items, allowing the
            serialization methods to connect the parsed objects together in complex ways.
        :type parsed_objects: list[Any | None]
        :return: The parsed object, with data matching the JSON.
        :rtype: Self
        """
        # intantiate new object:
        new_obj = object.__new__(cls)
        new_obj._buffered = None
        for key,value in object_data.items():
            if key == 'fn':
                new_obj.fn = parsed_objects[value]
            elif key == "_seed":
                new_obj._seed = np.asarray(value,dtype='uint8')
            elif key in ("_state", "_prev_state"):
                # a batch's states are stored as their matrix, and sliced
                # again for the processor they are loaded on
                states = np.asarray(value,dtype='uint8')
                setattr(new_obj, key, SlicedStates.from_matrix(states) if states.ndim == 2 else states)
            else:
                setattr(new_obj,key,value)
        return new_obj


# a numba.njit function can take a register, and clock and run it (Compilation/NumbaRegister.py)
register_numba_type(FeedbackRegister)
