"""A `FeedbackRegister` holding a batch of states.

Seeded with an $`m \\times n`$ array, a register holds $`m`$ states and behaves
as $`m`$ single registers over the same feedback function, each seeded with
one row, clocked together: most tests here compare it with those single
registers. Its state is a `SlicedStates`, the batch held bit-sliced in groups
of $`64 W`$ states for a processor whose widest vector holds $`W`$ words, so
the batches are 700 states: more than one group on every processor, with the
last group partly filled.
"""
import copy
import pickle
from math import lcm

import numba
import numpy as np
import pytest

from FRLab.BooleanLogic import BooleanFunction

from FRLab.Compilation import Drivers
from FRLab.Compilation.Backends.LLVM import slice_words
from FRLab.Compilation.Sliced import SlicedStates

from FRLab.FeedbackFunctions import CMPR, MPR, Fibonacci
from FRLab.FeedbackRegister import FeedbackRegister


def chained_cmpr():
    """An 8-bit CMPR(M5, M3) whose chaining is nonlinear and crosses blocks."""
    fn = CMPR([MPR(5, [1, 0, 1, 0, 0, 1], [1, 1, 0, 0, 1]), MPR(3, [1, 1, 0, 1], [1, 0, 1])])
    fn[0].add_arguments(BooleanFunction.from_ANF([[5, 6], [7]]))
    fn[1].add_arguments(BooleanFunction.from_ANF([[0, 2]]))
    return fn


def random_states(rows, bits, seed=7):
    return np.random.default_rng(seed).integers(0, 2, (rows, bits), dtype=np.uint8)


def test_a_two_dimensional_seed_holds_a_batch():
    fn = Fibonacci(5, [1, 0, 1, 0, 0, 1])
    batch = FeedbackRegister(random_states(3, 5), fn)

    assert type(batch) is FeedbackRegister
    assert type(batch._state) is SlicedStates

    # len counts states, as a single register's counts bits; size is the bits of
    # each
    assert len(batch) == 3
    assert batch.size == 5
    assert batch._state.shape == (3, 5)

    # a one-dimensional seed is one state
    assert type(FeedbackRegister(random_states(3, 5)[0], fn)._state) is np.ndarray


@pytest.mark.parametrize("clocks", [0, 1, 2, 7])
def test_clock_matches_single_registers(clocks):
    fn = chained_cmpr()
    fn.compile()
    states = random_states(700, 8)
    batch = FeedbackRegister(states, fn)
    singles = [FeedbackRegister(row, fn) for row in states]

    for _ in range(clocks):
        batch.clock()
        for single in singles:
            single.clock()

    assert np.array_equal(batch._state, [single._state for single in singles])


def test_run_yields_what_single_registers_yield():
    fn = chained_cmpr()
    fn.compile()
    states = random_states(700, 8)
    batch = FeedbackRegister(states, fn)
    singles = [FeedbackRegister(row, fn) for row in states]

    # the first yield holds the seeds; the register is clocked after each yield
    yielded = [r._state.copy() for r in batch.run(5)]
    expected = [np.array([s._state.copy() for s in singles])]
    for _ in range(4):
        for single in singles:
            single.clock()
        expected.append(np.array([s._state.copy() for s in singles]))

    assert len(yielded) == 5
    assert all(np.array_equal(a, b) for a, b in zip(yielded, expected, strict=True))

    # one clock after the last yield, as for a single register
    for single in singles:
        single.clock()
    assert np.array_equal(batch._state, [single._state for single in singles])


@pytest.mark.parametrize(
    "write",
    [
        lambda reg: reg.set_state(random_states(40, 8, seed=3)),
        lambda reg: reg.reset(),
        lambda reg: reg.clock(),
        # the register holds one state from here on, or a batch of another size
        lambda reg: reg.set_state(random_states(1, 8, seed=3)[0]),
        lambda reg: reg.set_state(random_states(700, 8, seed=3)),
    ],
    ids=["set_state", "reset", "clock", "one_state", "larger_batch"]
)
def test_a_write_in_the_loop_body_of_a_batch_run_is_followed(write):
    fn = chained_cmpr()
    fn.compile()
    states = random_states(40, 8)

    # the reference: an uncompiled run clocks whatever its loop body leaves
    expected = []
    reference = FeedbackRegister(states, fn)
    for t, r in enumerate(reference.run(8, compiled=False)):
        expected.append(str(r))
        if t in (2, 3, 7):
            write(r)

    seen = []
    batch = FeedbackRegister(states, fn)
    for t, r in enumerate(batch.run(8)):
        seen.append(str(r))
        if t in (2, 3, 7):
            write(r)

    assert seen == expected
    assert str(batch) == str(reference)


def test_uncompiled_clock_matches_compiled_clock():
    fn = chained_cmpr()
    states = random_states(100, 8)
    uncompiled = FeedbackRegister(states, fn)
    for _ in range(3):
        uncompiled.clock(compiled=False)

    fn.compile()
    compiled = FeedbackRegister(states, fn)
    for _ in range(3):
        compiled.clock()

    assert np.array_equal(uncompiled._state, compiled._state)


def test_an_update_compiled_by_numba_clocks_a_batch():
    fn = chained_cmpr()
    states = random_states(700, 8)
    fn.compile()
    expected = FeedbackRegister(states, fn)
    fn.compile(backend="numba")
    batch = FeedbackRegister(states, fn)

    for _ in range(3):
        expected.clock()
        batch.clock()

    assert np.array_equal(batch._state, expected._state)


def test_clocking_without_a_compiled_update_raises():
    batch = FeedbackRegister(random_states(4, 8), chained_cmpr())

    with pytest.raises(ValueError, match="not compiled"):
        batch.clock()
    with pytest.raises(ValueError, match="not compiled"):
        next(batch.run(1))


@pytest.mark.parametrize("backend", ["llvm", "numba"])
def test_a_compiled_function_takes_the_batch_or_the_register(backend):
    fn = chained_cmpr()
    fn.compile()
    output = BooleanFunction.from_ANF([[0, 3], [5], [1, 6, 7]])
    compiled_output = output.compile(backend=backend)

    batch = FeedbackRegister(random_states(700, 8), fn)
    batch.clock()
    expected = [output.eval(row) for row in batch._state]

    assert np.array_equal(compiled_output(batch._state), expected)
    assert np.array_equal(compiled_output(batch), expected)

    written = np.empty(700, np.uint8)
    assert compiled_output(batch._state, out=written) is written
    assert np.array_equal(written, expected)


def test_a_compiled_update_takes_the_batch_and_keeps_it_sliced():
    fn = chained_cmpr()
    update = fn.compile()
    batch = FeedbackRegister(random_states(700, 8), fn)

    successors = update(batch._state)
    as_rows = update(np.array(batch._state))
    written = np.empty((700, 8), np.uint8)
    update(batch, out=written)

    assert type(successors) is SlicedStates
    assert np.array_equal(successors, as_rows)
    assert np.array_equal(written, as_rows)

    with pytest.raises(ValueError, match="overlap"):
        update(batch._state, out=batch._state)


def test_the_state_reads_as_its_matrix_and_writes_through():
    fn = Fibonacci(5, [1, 0, 1, 0, 0, 1])
    batch = FeedbackRegister([[0, 1, 1, 1, 1], [1, 1, 1, 1, 1], [1, 1, 1, 1, 1]], fn)

    batch[2, 4] = 0
    row = batch[2]
    row[0] = 0

    # a read is a copy: writing into it does not change the register
    assert batch[2].tolist() == [1, 1, 1, 1, 0]
    assert batch[0, 0] == 0
    assert [state.tolist() for state in batch] == [[0, 1, 1, 1, 1], [1, 1, 1, 1, 1], [1, 1, 1, 1, 0]]

    # one line per state, most significant bit first, as a single register prints
    assert str(batch) == "11110\n11111\n01111"
    with pytest.raises(TypeError):
        int(batch)

    # the matrix the blocks are read as is read-only: a write into it would be
    # lost
    with pytest.raises(ValueError, match="read-only"):
        batch._state.matrix()[0, 0] = 1


def test_the_state_given_decides_between_one_state_and_a_batch():
    fn = Fibonacci(5, [1, 0, 1, 0, 0, 1])
    fn.compile()
    register = FeedbackRegister(random_states(3, 5), fn)

    register.set_state([1, 0, 0, 0, 0])
    register.clock()
    single = FeedbackRegister([1, 0, 0, 0, 0], fn)
    single.clock()

    assert type(register._state) is np.ndarray
    assert len(register) == 5
    assert int(register) == int(single)

    register.reset()
    assert type(register._state) is SlicedStates
    assert len(register) == 3

    register.set_state(random_states(10, 5))
    register.clock()
    assert len(register) == 10

    with pytest.raises(ValueError, match="one state of 5 bits per row"):
        register.seed(random_states(3, 4))


def test_reset_returns_every_state_to_its_seed():
    fn = chained_cmpr()
    fn.compile()
    states = random_states(700, 8)
    batch = FeedbackRegister(states, fn)

    batch.clock()
    batch.reset()
    assert np.array_equal(batch._state, states)


def test_period_is_when_every_state_has_recurred_together():
    # a singular LFSR: its 32 states lie on cycles of length 1 and 7, some of
    # them up to 2 clocks before their cycle. The batch's sequence repeats
    # once every state's has, after lcm(1, 7) clocks from clock 2.
    fn = Fibonacci(5, [1, 1, 0, 1, 0, 0])
    fn.compile()
    states = np.array([[(s >> i) & 1 for i in range(5)] for s in range(32)], np.uint8)
    singles = [FeedbackRegister(row, fn).period() for row in states]

    expected = (lcm(*(period for period, _ in singles)), max(preperiod for _, preperiod in singles))
    assert expected == (7, 2)
    assert FeedbackRegister(states, fn).period() == expected
    assert FeedbackRegister(states, fn).period(compiled=False) == expected


@pytest.mark.parametrize("compiled", [True, False])
def test_period_is_the_lcm_of_the_periods_and_the_largest_preperiod(compiled):
    # the chained CMPR is not a bijection: some states lie before their cycle
    fn = chained_cmpr()
    fn.compile()
    states = random_states(700 if compiled else 40, 8)
    singles = [FeedbackRegister(row, fn).period() for row in states]

    batch = FeedbackRegister(states, fn)

    assert batch.period(compiled=compiled) == (lcm(*(p for p, _ in singles)), max(q for _, q in singles))
    # the search leaves the register where it was
    assert np.array_equal(batch._state, states)


@pytest.mark.parametrize("compiled", [True, False])
def test_unsafe_period_is_the_first_return_of_every_state(compiled):
    # a primitive 5-bit LFSR is a bijection: its nonzero states lie on one
    # cycle of 31, and the zero state is fixed, so the batch returns at 31
    fn = Fibonacci(5, [1, 0, 1, 0, 0, 1])
    fn.compile()
    states = np.array([[(s >> i) & 1 for i in range(5)] for s in range(32)], np.uint8)

    assert FeedbackRegister(states, fn).period(compiled=compiled, safe=False) == (31, 0)


def test_period_with_an_update_compiled_by_numba():
    fn = chained_cmpr()
    fn.compile(backend="numba")
    states = random_states(100, 8)
    singles = [FeedbackRegister(row, fn).period(compiled=False) for row in states]
    expected = (lcm(*(p for p, _ in singles)), max(q for _, q in singles))

    assert FeedbackRegister(states, fn).period() == expected


def test_period_returns_none_past_the_limit():
    # the 5-bit LFSR's nonzero states have period 31, beyond a limit of 10
    fn = Fibonacci(5, [1, 0, 1, 0, 0, 1])
    fn.compile()
    batch = FeedbackRegister([[0, 0, 0, 0, 0], [1, 0, 0, 0, 0]], fn)

    assert batch.period(limit=10) is None
    assert batch.period(limit=10, safe=False) is None
    assert batch.period(limit=40) == (31, 0)


def test_a_comparison_of_batches_ignores_the_padding_lanes():
    # 70 states on one 64-bit word per block: the second group holds states
    # 64 to 69 in its lowest 6 bits, and its other 58 lanes are padding
    a = np.zeros((2, 3, 1), np.uint64)
    b = a.copy()

    # a difference in a padding lane, bit 6, is no difference
    b[1, 2, 0] = np.uint64(1) << np.uint64(6)
    assert Drivers.same_blocks(a, b, 70)

    # bit 5 holds state 69
    b[1, 2, 0] |= np.uint64(1) << np.uint64(5)
    assert not Drivers.same_blocks(a, b, 70)


def test_json_pickle_and_copy_keep_seed_and_states():
    fn = chained_cmpr()
    fn.compile()
    states = random_states(700, 8)
    batch = FeedbackRegister(states, fn)
    batch.clock()

    for restored in (
        FeedbackRegister.from_JSON(batch.to_JSON()),
        pickle.loads(pickle.dumps(batch)),
        copy.deepcopy(batch),
    ):
        assert type(restored._state) is SlicedStates
        assert np.array_equal(restored._state, batch._state)

        # the seed is kept too
        restored.fn.compile()
        restored.clock()
        restored.reset()
        assert np.array_equal(restored._state, states)


# ── Inside a user's numba.njit function ─────────────────────────────────────
#
# Inside numba the two buffers of blocks are swapped by a flag, and the Python
# register's references swapped to match on return, so these compare with
# Python after both odd and even numbers of clocks.

@numba.njit
def clock_times(reg, clocks):
    for _ in range(clocks):
        reg.clock()
    return reg


@pytest.mark.parametrize("clocks", [0, 1, 2, 7])
def test_a_batch_clocks_in_numba_as_in_python(clocks):
    fn = chained_cmpr()
    fn.compile()
    states = random_states(700, 8)
    in_numba = FeedbackRegister(states, fn)
    in_python = FeedbackRegister(states, fn)

    assert clock_times(in_numba, clocks) is in_numba
    for _ in range(clocks):
        in_python.clock()

    assert type(in_numba._state) is SlicedStates
    assert np.array_equal(in_numba._state, in_python._state)

    # the batch goes on clocking from Python where numba left it
    in_numba.clock()
    in_python.clock()
    assert np.array_equal(in_numba._state, in_python._state)


@pytest.mark.parametrize("limit", [0, 1, 4])
def test_a_batch_runs_in_numba_as_in_python(limit):
    fn = chained_cmpr()
    fn.compile()
    states = random_states(700, 8)
    in_numba = FeedbackRegister(states, fn)
    in_python = FeedbackRegister(states, fn)

    @numba.njit
    def weight_of_cell_5(reg, limit):
        total = 0
        for r in reg.run(limit):
            for j in range(len(r)):
                total += r[j, 5]
        return total

    assert weight_of_cell_5(in_numba, limit) == sum(int(r._state[:, 5].sum()) for r in in_python.run(limit))
    assert np.array_equal(in_numba._state, in_python._state)


def test_a_batch_is_read_and_written_in_numba_as_in_python():
    fn = chained_cmpr()
    fn.compile()
    states = random_states(700, 8)
    batch = FeedbackRegister(states, fn)
    # held as the matrix, which numba's writes must replace
    batch._state.matrix()

    @numba.njit
    def read_and_write(reg):
        # state 699 sits in the last group, past its first word on every
        # processor
        reg[699, 3] = 1 - reg[699, 3]
        reg[-2, -1] = 1
        reg[5] = np.zeros(reg.size, np.uint8)
        return reg[699], reg[-2, 7], len(reg), reg.size

    state_699, bit, rows, size = read_and_write(batch)

    expected = states.copy()
    expected[699, 3] ^= 1
    expected[698, 7] = 1
    expected[5] = 0

    assert np.array_equal(state_699, expected[699])
    assert (bit, rows, size) == (1, 700, 8)
    assert np.array_equal(batch._state, expected)


def test_an_index_out_of_the_batch_raises_in_numba():
    fn = chained_cmpr()
    fn.compile()
    batch = FeedbackRegister(random_states(700, 8), fn)

    @numba.njit
    def read(reg, j, i):
        return reg[j, i]

    @numba.njit
    def write_state(reg, j, bits):
        reg[j] = bits

    for j, i in [(700, 0), (-701, 0), (0, 8), (0, -9)]:
        with pytest.raises(IndexError):
            read(batch, j, i)

    with pytest.raises(ValueError, match="as many bits"):
        write_state(batch, 0, np.zeros(7, np.uint8))


def test_one_numba_function_takes_a_batch_and_a_single_register():
    fn = chained_cmpr()
    fn.compile()
    states = random_states(700, 8)
    batch = FeedbackRegister(states, fn)
    single = FeedbackRegister(states[10], fn)

    @numba.njit
    def clock_twice(reg):
        reg.clock()
        reg.clock()

    clock_twice(batch)
    clock_twice(single)

    # compiled once for each kind of register
    assert len(clock_twice.signatures) == 2
    assert np.array_equal(batch._state[10], single._state)


def test_a_batch_needs_a_bit_sliced_kernel_in_numba():
    fn = chained_cmpr()
    batch = FeedbackRegister(random_states(700, 8), fn)
    with pytest.raises(ValueError, match="not compiled"):
        clock_times(batch, 1)

    # the numba backend compiles no bit-sliced kernel
    fn.compile(backend="numba")
    with pytest.raises(ValueError, match="bit-sliced kernel"):
        clock_times(batch, 1)


# ── Batches of every size ───────────────────────────────────────────────────
#
# A group holds 64 W states, W = slice_words() (512 with AVX-512, 256 with
# AVX2), so the sizes below are counted from the group size: one state, a
# group short of full, exactly full and one over, and several groups with
# the last partly filled, whatever the processor.

@pytest.mark.parametrize(("groups", "extra"), [(0, 1), (1, -1), (1, 0), (1, 1), (2, 0), (5, 37)])
def test_a_batch_of_any_size_clocks_and_reads_as_its_states(groups, extra):
    lanes = 64 * slice_words()
    rows = groups * lanes + extra

    fn = chained_cmpr()
    F = fn.compile()
    output = BooleanFunction.from_ANF([[0, 3], [5], [1, 6, 7]])
    f = output.compile()

    # three clocks of each state on its own
    states = random_states(rows, 8)
    expected = states.copy()
    for _ in range(3):
        expected = np.array([F(row) for row in expected])

    batch = FeedbackRegister(states, fn)
    for _ in range(3):
        batch.clock()

    in_numba = FeedbackRegister(states, fn)
    clock_times(in_numba, 3)

    assert np.array_equal(batch._state, expected)
    assert np.array_equal(in_numba._state, expected)
    assert np.array_equal(f(batch), [output.eval(row) for row in expected])

    # the last state, in the last group's last lane in use, read and written in
    # numba
    @numba.njit
    def flip_last(reg):
        for i in range(reg.size):
            reg[-1, i] = 1 - reg[-1, i]
        return reg[len(reg) - 1]

    assert np.array_equal(flip_last(in_numba), 1 - expected[-1])

    expected[-1] ^= 1
    assert np.array_equal(in_numba._state, expected)


@pytest.mark.parametrize(("groups", "extra"), [(0, 1), (1, -1), (1, 0), (1, 1), (5, 37)])
def test_a_function_of_a_batch_of_any_size_in_numba_is_its_value_on_each_state(groups, extra):
    rows = groups * 64 * slice_words() + extra
    fn = chained_cmpr()
    fn.compile()
    output = BooleanFunction.from_ANF([[0, 3], [5], [1, 6, 7]])
    f = output.compile()
    states = random_states(rows, 8)
    expected = np.array(
        [[output.eval(r) for r in reg.run(6)] for reg in (FeedbackRegister(row, fn) for row in states)],
        np.uint8
    )

    @numba.njit
    def keystreams(reg, f, n):
        values = np.empty((n, len(reg)), np.uint8)
        for t, r in enumerate(reg.run(n)):
            f(r, out=values[t])
        return values

    @numba.njit
    def sums(reg, f, n):
        # the sum over GF(2) of the states' values at each time: a cube sum
        return [f(r).sum() & 1 for r in reg.run(n)]

    assert np.array_equal(keystreams(FeedbackRegister(states, fn), f, 6).T, expected)
    assert sums(FeedbackRegister(states, fn), f, 6) == np.bitwise_xor.reduce(expected, axis=0).tolist()


def test_a_function_without_a_bit_sliced_kernel_reads_a_batch_in_numba():
    # the numba backend compiles no bit-sliced kernel: the batch is read a state
    # at a time
    fn = chained_cmpr()
    fn.compile()
    output = BooleanFunction.from_ANF([[0, 3], [5], [1, 6, 7]])
    states = random_states(700, 8)

    @numba.njit
    def values(reg, f):
        return f(reg)

    assert np.array_equal(
        values(FeedbackRegister(states, fn), output.compile(backend="numba")),
        [output.eval(row) for row in states]
    )


def test_a_function_of_a_batch_is_checked_in_numba():
    fn = chained_cmpr()
    fn.compile()
    batch = FeedbackRegister(random_states(700, 8), fn)

    @numba.njit
    def values_into(reg, f, out):
        return f(reg, out=out)

    with pytest.raises(ValueError, match="one entry per state"):
        values_into(batch, BooleanFunction.from_ANF([[0]]).compile(), np.empty(699, np.uint8))

    # the function reads bit 8 of 8-bit states
    with pytest.raises(ValueError, match="shorter than the highest bit"):
        values_into(batch, BooleanFunction.from_ANF([[8]]).compile(), np.empty(700, np.uint8))


@pytest.mark.parametrize(("groups", "extra"), [(0, 1), (1, 0), (1, 1), (5, 37)])
def test_the_period_of_a_batch_of_any_size(groups, extra):
    # the 8-bit CMPR has preperiods and several cycles, so lanes in different
    # groups have different (period, preperiod) to combine
    rows = groups * 64 * slice_words() + extra
    fn = chained_cmpr()
    fn.compile()
    states = random_states(rows, 8)

    # each distinct state's period, found once
    single = {}
    for row in states:
        if row.tobytes() not in single:
            single[row.tobytes()] = FeedbackRegister(row, fn).period()
    singles = [single[row.tobytes()] for row in states]

    assert (
        FeedbackRegister(states, fn).period()
        == (lcm(*(p for p, _ in singles)), max(q for _, q in singles))
    )


def test_a_batch_of_wide_states_clocks_in_python_and_numba():
    # 600 bits a state: 600 blocks a group, over three groups
    fn = Fibonacci(600, [1] + [0] * 598 + [1, 1])
    F = fn.compile()
    states = random_states(2 * 64 * slice_words() + 5, 600)
    expected = np.array([F(F(row)) for row in states])

    batch = FeedbackRegister(states, fn)
    batch.clock()
    batch.clock()

    in_numba = FeedbackRegister(states, fn)
    clock_times(in_numba, 2)

    assert np.array_equal(batch._state, expected)
    assert np.array_equal(in_numba._state, expected)


def test_step_blocks_checks_the_shape_of_the_blocks():
    fn = chained_cmpr()
    fn.compile()
    address, words = fn._compiled._sliced_address()
    blocks = np.zeros((2, 8, words), np.uint64)

    Drivers.step_blocks(address, words, 8, 8, blocks, np.zeros((2, 8, words), np.uint64))

    # a wrong output, then a wrong input
    for wrong_out in ((1, 8, words), (2, 7, words), (2, 8, words + 1)):
        with pytest.raises(ValueError, match="shape the kernel was compiled for"):
            Drivers.step_blocks(address, words, 8, 8, blocks, np.zeros(wrong_out, np.uint64))
    with pytest.raises(ValueError, match="shape the kernel was compiled for"):
        Drivers.step_blocks(address, words, 8, 8, blocks[:, :7].copy(), np.zeros((2, 8, words), np.uint64))
