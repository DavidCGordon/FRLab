"""A `FeedbackRegister` inside a user's `@numba.njit` function.

Inside numba a register clocks, runs and is read as in Python, and when the
function returns the Python register holds the state the numba code left it
in, exactly as if Python had made the same calls. Inside numba the two
buffers are swapped by a flag, and the Python register's references are
swapped to match on return, so these tests compare with Python after both odd
and even numbers of clocks.
"""
import numba
import numpy as np
import pytest
from numba.core.errors import TypingError, UnsupportedError

import FRLab

from FRLab.BooleanLogic import AND, VAR, BooleanFunction

from FRLab.FeedbackFunctions import CMPR, MPR, Fibonacci, Galois, TFunction
from FRLab.FeedbackRegister import FeedbackRegister


@numba.njit
def clock_times(reg, clocks):
    for _ in range(clocks):
        reg.clock()


@numba.njit
def cell_0_over_run(reg, limit):
    total = 0
    for r in reg.run(limit):
        total += r[0]
    return total


@pytest.mark.parametrize("clocks", [0, 1, 2, 7])
def test_clock_in_numba_matches_python(clocks):
    fn = Fibonacci(5, [1, 0, 1, 0, 0, 1])
    fn.compile()
    in_numba = FeedbackRegister(1, fn)
    in_python = FeedbackRegister(1, fn)

    clock_times(in_numba, clocks)
    for _ in range(clocks):
        in_python.clock()

    assert int(in_numba) == int(in_python)

    # the register goes on clocking from Python where numba left it
    in_numba.clock()
    in_python.clock()
    assert int(in_numba) == int(in_python)


@pytest.mark.parametrize("limit", [0, 1, 2, 9])
def test_run_in_numba_yields_and_leaves_what_python_does(limit):
    fn = Fibonacci(5, [1, 0, 1, 0, 0, 1])
    fn.compile()
    in_numba = FeedbackRegister(1, fn)
    in_python = FeedbackRegister(1, fn)

    total = cell_0_over_run(in_numba, limit)

    assert total == sum(int(r._state[0]) for r in in_python.run(limit))
    # run(n) yields n states and clocks n times, the last when the loop ends
    assert int(in_numba) == int(in_python)


def test_breaking_out_of_run_clocks_as_python_does():
    @numba.njit
    def first_states(reg, count):
        for seen, _ in enumerate(reg.run(), 1):
            if seen == count:
                break

    fn = Fibonacci(5, [1, 0, 1, 0, 0, 1])
    fn.compile()
    in_numba = FeedbackRegister(1, fn)
    first_states(in_numba, 4)

    in_python = FeedbackRegister(1, fn)
    for seen, _ in enumerate(in_python.run(), start=1):
        if seen == 4:
            break

    assert int(in_numba) == int(in_python)


def test_cells_are_read_and_written_as_in_python():
    @numba.njit
    def read_and_write(reg):
        reg[0] = 0
        reg[-1] = 1
        return reg[0], reg[-1], reg[2], len(reg), reg.size

    fn = Fibonacci(5, [1, 0, 1, 0, 0, 1])
    fn.compile()
    reg = FeedbackRegister([1, 0, 1, 0, 0], fn)

    assert read_and_write(reg) == (0, 1, 1, 5, 5)
    assert list(reg) == [0, 0, 1, 0, 1]


def test_an_index_out_of_range_raises():
    @numba.njit
    def read(reg, index):
        return reg[index]

    fn = Fibonacci(5, [1, 0, 1, 0, 0, 1])
    fn.compile()

    with pytest.raises(IndexError):
        read(FeedbackRegister(1, fn), 5)
    with pytest.raises(IndexError):
        read(FeedbackRegister(1, fn), -6)


def test_a_register_passed_on_is_the_same_register():
    @numba.njit
    def clock_three_times_through_another_function(reg):
        clock_times(reg, 1)
        clock_times(reg, 2)

    fn = Fibonacci(5, [1, 0, 1, 0, 0, 1])
    fn.compile()
    in_numba = FeedbackRegister(1, fn)
    clock_three_times_through_another_function(in_numba)

    in_python = FeedbackRegister(1, fn)
    for _ in range(3):
        in_python.clock()

    assert int(in_numba) == int(in_python)


def test_the_state_is_handed_back_when_numba_raises():
    @numba.njit
    def clock_then_raise(reg):
        reg.clock()
        raise ValueError("raised after one clock")

    fn = Fibonacci(5, [1, 0, 1, 0, 0, 1])
    fn.compile()
    in_numba = FeedbackRegister(1, fn)
    with pytest.raises(ValueError, match="one clock"):
        clock_then_raise(in_numba)

    in_python = FeedbackRegister(1, fn)
    in_python.clock()

    assert int(in_numba) == int(in_python)


def test_the_compiled_update_is_required():
    fn = Fibonacci(5, [1, 0, 1, 0, 0, 1])
    with pytest.raises(ValueError, match="not compiled"):
        clock_times(FeedbackRegister(1, fn), 1)


def test_returning_the_register_returns_the_object_passed_in():
    @numba.njit
    def clock_and_give_back(reg):
        reg.clock()
        return reg

    fn = Fibonacci(5, [1, 0, 1, 0, 0, 1])
    fn.compile()
    reg = FeedbackRegister(1, fn)
    assert clock_and_give_back(reg) is reg

    in_python = FeedbackRegister(1, fn)
    in_python.clock()

    assert int(reg) == int(in_python)


def test_a_generator_may_not_use_a_register():
    @numba.njit
    def states(reg):
        for r in reg.run(3):
            yield r[0]

    fn = Fibonacci(5, [1, 0, 1, 0, 0, 1])
    fn.compile()
    # a generator outlives the call that hands the state back to Python
    with pytest.raises(UnsupportedError, match="generator"):
        list(states(FeedbackRegister(1, fn)))


def test_the_update_runs_from_the_handle_as_from_the_register():
    @numba.njit
    def by_hand(F, start, clocks):
        a = start.copy()
        b = np.empty_like(a)
        for _ in range(clocks):
            F(a, out=b)
            a, b = b, a
        return a

    fn = Fibonacci(5, [1, 0, 1, 0, 0, 1])
    fn.compile()
    reg = FeedbackRegister(1, fn)
    expected = by_hand(fn._compiled, reg._state, 11)

    clock_times(reg, 11)
    assert np.array_equal(reg._state, expected)


# ── A function of the register ──────────────────────────────────────────────

@pytest.mark.parametrize("backend", ["llvm", "numba"])
def test_a_function_reads_the_states_run_yields_in_numba(backend):
    fn = Fibonacci(5, [1, 0, 1, 0, 0, 1])
    fn.compile()
    output = BooleanFunction.from_ANF([[0, 3], [4], [1, 2]])
    f = output.compile(backend=backend)

    @numba.njit
    def keystream(reg, f, n):
        values = np.empty(n, np.uint8)
        for t, r in enumerate(reg.run(n)):
            values[t] = f(r)
        return values

    @numba.njit
    def as_a_list(reg, f, n):
        return [f(r) for r in reg.run(n)]

    @numba.njit
    def of_the_register(reg, f):
        return f(reg)

    expected = [output.eval(r._state) for r in FeedbackRegister(19, fn).run(40)]
    in_numba = FeedbackRegister(19, fn)
    assert keystream(in_numba, f, 40).tolist() == expected
    assert as_a_list(FeedbackRegister(19, fn), f, 40) == expected

    # as in Python, the register is left where run(40) leaves it, and stands for
    # that state
    reference = FeedbackRegister(19, fn)
    for _ in reference.run(40):
        pass

    assert np.array_equal(in_numba._state, reference._state)
    assert of_the_register(in_numba, f) == output.eval(reference._state)


def test_a_function_of_a_register_is_checked_as_of_a_state_in_numba():
    fn = Fibonacci(5, [1, 0, 1, 0, 0, 1])
    fn.compile()
    reg = FeedbackRegister(19, fn)

    @numba.njit
    def value(reg, f):
        return f(reg)

    @numba.njit
    def value_into(reg, f, out):
        return f(reg, out=out)

    # the function reads bit 5 of a 5-bit state
    with pytest.raises(ValueError, match="shorter than the highest bit"):
        value(reg, BooleanFunction.from_ANF([[5]]).compile())
    with pytest.raises(TypingError, match="out is only for a batch"):
        value_into(reg, BooleanFunction.from_ANF([[0]]).compile(), np.empty(1, np.uint8))


# ── How the state is held ───────────────────────────────────────────────────
#
# Inside numba a register whose family gives its update a packed form holds
# its state as words, cell i at bit i mod 64 of word i // 64, where clocking
# that way is faster, and as a byte per cell otherwise; the choice is timed
# the first time the register enters numba. Both must behave as Python does,
# so these hold each layout in turn. The two 70- and 100-bit registers take
# two words.

LAYOUT_FAMILIES = {
    "fibonacci": lambda: Fibonacci(5, [1, 0, 1, 0, 0, 1]),
    "galois": lambda: Galois(5, [1, 0, 1, 0, 0, 1]),
    "mpr": lambda: MPR(5, [1, 0, 1, 0, 0, 1], [1, 1, 0, 0, 1]),
    "tfunction": lambda: TFunction(6),
    "cmpr": lambda: CMPR([MPR(5, [1, 0, 1, 0, 0, 1], [1, 1, 0, 0, 1]), MPR(3, [1, 1, 0, 1], [1, 0, 1])]),
    "wide_mpr": lambda: MPR(
        70, [1] + [0] * 8 + [1] + [0] * 60 + [1], [1, 1, 0, 1] + [0] * 60 + [1, 0, 0, 0, 0, 1]
    ),
    "wide_fibonacci": lambda: Fibonacci(100, [1] + [0] * 36 + [1] + [0] * 62 + [1]),
}


@pytest.mark.parametrize("packed", [True, False])
@pytest.mark.parametrize("family", list(LAYOUT_FAMILIES))
def test_a_register_held_packed_or_as_bytes_runs_as_in_python(family, packed):
    fn = LAYOUT_FAMILIES[family]()
    if family == "cmpr":
        # chain the blocks: gates no fact of the family describes, left to the
        # packed residue
        fn[0].add_arguments(BooleanFunction.from_ANF([[5, 6], [7]]))
        fn[1].add_arguments(BooleanFunction.from_ANF([[0, 2]]))

    fn.compile()
    # hold the layout under test, whichever the timing would choose
    fn._compiled._clock_packed = packed

    output = BooleanFunction.from_ANF([[0], [1, 2], [fn.size - 1]])
    f = output.compile()
    start = np.random.default_rng(3).integers(0, 2, fn.size, dtype=np.uint8)

    @numba.njit
    def walk(reg, f, n, i):
        values = np.empty(n, np.uint8)
        for t, r in enumerate(reg.run(n)):
            values[t] = f(r) ^ r[i]
            if t == 3:
                r[1] = 1 - r[1]
        return values

    in_numba = FeedbackRegister(start, fn)
    assert str(numba.typeof(in_numba)) == ("FeedbackRegister(packed)" if packed else "FeedbackRegister")
    values = walk(in_numba, f, 9, fn.size - 2)

    in_python = FeedbackRegister(start, fn)
    expected = []
    for t, r in enumerate(in_python.run(9)):
        expected.append(output.eval(r._state) ^ int(r[fn.size - 2]))
        if t == 3:
            r[1] = 1 - r[1]

    assert values.tolist() == expected
    # the state is handed back, and the one before the last clock, as Python's
    # clock leaves them
    assert np.array_equal(in_numba._state, in_python._state)
    assert np.array_equal(in_numba._prev_state, in_python._prev_state)


@pytest.mark.parametrize("packed", [True, False])
def test_a_register_written_but_not_clocked_in_numba_hands_back_its_state(packed):
    fn = Fibonacci(5, [1, 0, 1, 0, 0, 1])
    fn.compile()
    fn._compiled._clock_packed = packed

    @numba.njit
    def flip(reg, i):
        reg[i] = 1 - reg[i]

    reg = FeedbackRegister(0b10110, fn)
    flip(reg, 4)
    assert int(reg) == 0b00110
    flip(reg, -5)
    assert int(reg) == 0b00111


def test_a_function_without_a_packed_kernel_reads_a_packed_register():
    # the numba backend compiles no packed kernel: the state is read out a bit
    # at a time
    fn = Fibonacci(5, [1, 0, 1, 0, 0, 1])
    fn.compile()
    fn._compiled._clock_packed = True
    output = BooleanFunction.from_ANF([[0, 3], [4], [1, 2]])

    @numba.njit
    def value(reg, f):
        return f(reg)

    reg = FeedbackRegister(0b10110, fn)
    assert value(reg, output.compile(backend="numba")) == output.eval(reg._state)


# ── The register's methods ──────────────────────────────────────────────────
#
# period(), reset(), set_state() and int(reg) are the calls Python makes, with
# Python's results, on each layout a register is held in.

@pytest.mark.parametrize("packed", [True, False])
def test_the_period_in_numba_is_pythons(packed):
    # a shift whose top bit is v0 AND v1 is not a bijection: most states fall
    # into a cycle after a preperiod, which only the safe search finds
    fn = Fibonacci(6, [1, 1, 0, 0, 0, 0, 1])
    fn[5] = AND(VAR(0), VAR(1))
    fn.compile()
    fn._compiled._clock_packed = packed

    @numba.njit
    def periods(reg):
        return (reg.period(), reg.period(safe=False), reg.period(True, True, 2),
                reg.period(limit=1000), reg.period(compiled=False))

    for value in range(64):
        reg = FeedbackRegister(value, fn)
        expected = (reg.period(), reg.period(safe=False), reg.period(True, True, 2),
                    reg.period(limit=1000), reg.period(compiled=False))
        assert periods(reg) == expected
        # the search reads a copy: the register is where it was
        assert int(reg) == value


@pytest.mark.parametrize("packed", [True, False])
@pytest.mark.parametrize("family", ["fibonacci", "cmpr", "tfunction"])
def test_a_period_is_read_by_index_once_it_is_not_none(family, packed):
    fn = LAYOUT_FAMILIES[family]()
    fn.compile()
    fn._compiled._clock_packed = packed

    @numba.njit
    def period_length(reg, limit):
        p = reg.period(limit=limit)
        if p is None:
            return -1
        return p[0] + p[1]

    reg = FeedbackRegister(1, fn)
    period, preperiod = reg.period(limit=10**6)
    assert period_length(reg, 10**6) == period + preperiod
    assert period_length(reg, period - 1) == -1


def test_the_period_of_a_batch_in_numba_is_pythons():
    np.random.seed(5)
    fn = Fibonacci(6, [1, 1, 0, 0, 0, 0, 1])
    fn[5] = AND(VAR(0), VAR(1))
    fn.compile()
    # more states than one group holds, so the last group has padding lanes
    batch = FeedbackRegister(np.random.randint(0, 2, (600, 6), dtype=np.uint8), fn)

    @numba.njit
    def periods(reg):
        return reg.period(), reg.period(safe=False), reg.period(limit=1)

    assert periods(batch) == (batch.period(), batch.period(safe=False), batch.period(limit=1))


@pytest.mark.parametrize("packed", [True, False])
@pytest.mark.parametrize("family", list(LAYOUT_FAMILIES))
def test_reset_and_set_state_in_numba_are_pythons(family, packed):
    fn = LAYOUT_FAMILIES[family]()
    fn.compile()
    fn._compiled._clock_packed = packed

    rng = np.random.default_rng(7)
    seed = rng.integers(0, 2, fn.size, dtype=np.uint8)
    bits = rng.integers(0, 2, fn.size, dtype=np.uint8)
    # within the capacity of the smallest register, 5 bits
    value = 0b10110

    @numba.njit
    def walk(reg, bits, value):
        for r in reg.run(5):
            pass
        reg.reset()
        reg.clock()

        reg.set_state(value)
        for r in reg.run(3):
            pass

        reg.set_state(bits)
        reg.clock()
        reg.set_state(list(bits))
        reg.clock()

    in_numba = FeedbackRegister(seed, fn)
    walk(in_numba, bits, value)

    in_python = FeedbackRegister(seed, fn)
    for r in in_python.run(5):
        pass
    in_python.reset()
    in_python.clock()

    in_python.set_state(value)
    for r in in_python.run(3):
        pass

    in_python.set_state(bits)
    in_python.clock()
    in_python.set_state(list(bits))
    in_python.clock()

    assert np.array_equal(in_numba._state, in_python._state)
    assert np.array_equal(in_numba._prev_state, in_python._prev_state)


@pytest.mark.parametrize("packed", [True, False])
def test_a_state_set_in_numba_is_checked_as_in_python(packed):
    fn = Fibonacci(5, [1, 0, 1, 0, 0, 1])
    fn.compile()
    fn._compiled._clock_packed = packed

    @numba.njit
    def set_to(reg, state):
        reg.set_state(state)

    reg = FeedbackRegister(0b10110, fn)
    for state in (32, -1):
        with pytest.raises(ValueError, match="capacity"):
            set_to(reg, state)
    for state in (np.zeros(4, np.uint8), np.zeros(6, np.uint8)):
        with pytest.raises(ValueError, match="as many bits as the register's size"):
            set_to(reg, state)

    # a failed set leaves the state as it was
    assert int(reg) == 0b10110
    set_to(reg, 31)
    assert int(reg) == 31

    with pytest.raises(TypingError):
        set_to(reg, np.zeros((2, 5), np.uint8))


def test_a_batch_is_reset_and_set_in_numba_as_in_python():
    np.random.seed(11)
    fn = Fibonacci(5, [1, 0, 1, 0, 0, 1])
    fn.compile()
    seed = np.random.randint(0, 2, (600, 5), dtype=np.uint8)
    states = np.random.randint(0, 2, (600, 5), dtype=np.uint8)

    @numba.njit
    def walk(reg, states):
        for r in reg.run(4):
            pass
        reg.reset()
        reg.clock()
        reg.set_state(states)
        reg.clock()

    in_numba = FeedbackRegister(seed, fn)
    walk(in_numba, states)

    in_python = FeedbackRegister(seed, fn)
    for r in in_python.run(4):
        pass
    in_python.reset()
    in_python.clock()
    in_python.set_state(states)
    in_python.clock()

    assert np.array_equal(np.asarray(in_numba._state), np.asarray(in_python._state))

    @numba.njit
    def set_to(reg, states):
        reg.set_state(states)

    # numba cannot change the number of states a register holds: Python can
    with pytest.raises(ValueError, match="as many states as it holds"):
        set_to(in_numba, states[:10])
    with pytest.raises(TypingError):
        set_to(in_numba, states[0])


def test_reset_to_a_seed_of_another_shape_is_left_to_python():
    fn = Fibonacci(5, [1, 0, 1, 0, 0, 1])
    fn.compile()
    reg = FeedbackRegister(np.zeros((3, 5), np.uint8), fn)
    # seeded with a batch, now holding one state: Python's reset makes it a batch again
    reg.set_state(0b101)

    @numba.njit
    def reset(reg):
        reg.reset()

    with pytest.raises(ValueError, match="another number of states"):
        reset(reg)
    assert int(reg) == 0b101


@pytest.mark.parametrize("packed", [True, False])
@pytest.mark.parametrize("family", list(LAYOUT_FAMILIES))
def test_int_of_a_register_in_numba_is_pythons(family, packed):
    fn = LAYOUT_FAMILIES[family]()
    fn.compile()
    fn._compiled._clock_packed = packed
    start = np.random.default_rng(13).integers(0, 2, fn.size, dtype=np.uint8)

    @numba.njit
    def values(reg, n):
        return [int(r) for r in reg.run(n)]

    reg = FeedbackRegister(start, fn)

    if fn.size > 63:
        # numba's integers hold 64 bits: Python's int has no bound
        with pytest.raises(OverflowError):
            values(reg, 3)
        return

    assert values(reg.copy(), 20) == [int(r) for r in reg.copy().run(20)]


def test_int_of_a_batch_is_rejected_in_numba_as_in_python():
    fn = Fibonacci(5, [1, 0, 1, 0, 0, 1])
    fn.compile()

    @numba.njit
    def value(reg):
        return int(reg)

    with pytest.raises(TypingError):
        value(FeedbackRegister(np.zeros((3, 5), np.uint8), fn))


@pytest.mark.parametrize("packed", [False, True])
def test_iterating_a_register_in_numba_gives_its_bits_as_in_python(packed):
    fn = Fibonacci(5, [1, 0, 1, 0, 0, 1])
    fn.compile()
    fn._compiled._clock_packed = packed

    def bits(reg):
        return [bit for bit in reg], list(reg), sum(reg), any(reg), all(reg)

    def weighted(reg):
        return sum(i * bit for i, bit in enumerate(reg)) + sum(a & b for a, b in zip(reg, reg))

    def weights(reg, n):
        # each state `run` yields is iterated in turn
        return [sum(r) for r in reg.run(n)], max(sum(r) for r in reg.run(n))

    def as_an_array(reg):
        return np.array([bit for bit in reg])

    for value in (0, 0b10110, 0b11111):
        assert numba.njit(bits)(FeedbackRegister(value, fn)) == bits(FeedbackRegister(value, fn))
        # the generator expressions of these two need FRLab.njit's pass
        assert FRLab.njit(weighted)(FeedbackRegister(value, fn)) == weighted(FeedbackRegister(value, fn))

    assert (
        FRLab.njit(weights)(FeedbackRegister(0b10110, fn), 40)
        == weights(FeedbackRegister(0b10110, fn), 40)
    )

    in_numba = numba.njit(as_an_array)(FeedbackRegister(0b10110, fn))
    assert np.array_equal(in_numba, as_an_array(FeedbackRegister(0b10110, fn)))
    assert in_numba.dtype == as_an_array(FeedbackRegister(0b10110, fn)).dtype


def test_iterating_a_batch_in_numba_gives_its_states_as_in_python():
    fn = Fibonacci(5, [1, 0, 1, 0, 0, 1])
    fn.compile()
    states = np.array([[(x >> i) & 1 for i in range(5)] for x in range(1, 32)], dtype=np.uint8)

    def weights(reg):
        return [int(state.sum()) for state in reg]

    def after(reg, clocks):
        for _ in range(clocks):
            reg.clock()
        return [int(state[0]) + 2 * int(state[4]) for state in reg]

    assert numba.njit(weights)(FeedbackRegister(states, fn)) == weights(FeedbackRegister(states, fn))
    assert numba.njit(after)(FeedbackRegister(states, fn), 9) == after(FeedbackRegister(states, fn), 9)


# ── A Boolean function inside numba ─────────────────────────────────────────

@pytest.mark.parametrize("packed", [True, False])
def test_eval_in_numba_is_pythons(packed):
    fn = Fibonacci(5, [1, 0, 1, 0, 0, 1])
    fn.compile()
    fn._compiled._clock_packed = packed
    output = BooleanFunction.from_ANF([[0], [1, 2], [4]])

    @numba.njit
    def keystream(reg, f, n):
        return [f.eval(r) for r in reg.run(n)]

    @numba.njit
    def value(f, state):
        return f.eval(state)

    @numba.njit
    def value_of_list(f, state):
        return f.eval([bit for bit in state])

    reg = FeedbackRegister(0b10110, fn)
    assert keystream(reg.copy(), output, 31) == [output.eval(r) for r in reg.copy().run(31)]

    for x in range(32):
        bits = np.array([(x >> i) & 1 for i in range(5)], np.uint8)
        expected = output.eval(bits)

        # one state as bytes, any integer or bool array, a strided view, a list
        # made in numba
        assert value(output, bits) == expected
        assert value(output, bits.astype(np.int64)) == expected
        assert value(output, bits.astype(np.bool_)) == expected
        assert value(output, np.repeat(bits, 2)[::2]) == expected
        assert value_of_list(output, bits) == expected


@pytest.mark.parametrize("packed", [False, True])
def test_a_bit_read_in_numba_is_an_int_as_in_python(packed):
    # A cell, and a function's value on one state, is a Python int in Python
    # and an int64, numba's Python int, in numba. Typed uint8, the unsigned
    # byte the state stores, the two would part on a difference: 0 - 1 is
    # 2**64 - 1 between unsigned numba integers.
    fn = Fibonacci(5, [1, 0, 1, 0, 0, 1])
    fn.compile()
    fn._compiled._clock_packed = packed
    output = BooleanFunction.from_ANF([[0], [1, 2], [4]])
    handle = output.compile()

    def differences(reg, f, h):
        # reg is 0b00010: cell 0 is 0 and cell 1 is 1, and f and h are 0 on it
        return reg[0] - reg[1], f.eval(reg) - reg[1], h(reg) - reg[1], -reg[1], ~reg[0]

    def cells(reg, n):
        return np.array([r[0] for r in reg.run(n)])

    in_python = differences(FeedbackRegister(0b00010, fn), output, handle)
    assert in_python == (-1, -1, -1, -1, -1)
    assert differences(FeedbackRegister(0b00010, fn), output, handle) == in_python
    assert numba.njit(differences)(FeedbackRegister(0b00010, fn), output, handle) == in_python

    # an array made from the bits has the type numpy gives Python ints
    assert numba.njit(cells)(FeedbackRegister(0b00010, fn), 7).dtype == np.array([0, 1]).dtype

    batch = FeedbackRegister(np.array([[0, 1, 0, 0, 0], [1, 0, 0, 0, 0]], dtype=np.uint8), fn)

    def difference_in_a_batch(reg):
        return reg[0, 0] - reg[1, 0]

    assert numba.njit(difference_in_a_batch)(batch) == difference_in_a_batch(batch) == -1


def test_a_boolean_function_is_compiled_as_it_enters_numba():
    output = BooleanFunction.from_ANF([[0, 1], [2]])

    @numba.njit
    def value(f, state):
        return f.eval(state)

    state = np.array([1, 1, 0], np.uint8)
    assert value(output, state) == 1

    # changing the function discards its compiled form; the next call compiles
    # the new one
    output.add_arguments(BooleanFunction.from_ANF([[2]]))
    assert value(output, state) == output.eval(state)


def test_eval_in_numba_is_checked():
    output = BooleanFunction.from_ANF([[0], [4]])
    fn = Fibonacci(5, [1, 0, 1, 0, 0, 1])
    fn.compile()

    @numba.njit
    def value(f, state):
        return f.eval(state)

    with pytest.raises(ValueError, match="shorter than the highest bit"):
        value(output, np.zeros(3, np.uint8))

    # a batch's values are the compiled function's call: eval reads one state
    with pytest.raises(TypingError):
        value(output, FeedbackRegister(np.zeros((3, 5), np.uint8), fn))
    with pytest.raises(TypingError):
        value(output, np.zeros((3, 5), np.uint8))

