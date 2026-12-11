"""A `FeedbackRegister` made from a batch of states: a `BatchRegister`.

A batch register holding $`m`$ states behaves as $`m`$ single registers over
the same feedback function, each seeded with one row, clocked together: every
test here compares it with those single registers. It holds its states
bit-sliced, in groups of $`64 W`$ states for a processor whose widest vector
holds $`W`$ words, so the batches are 700 states: more than one group on
every processor, with the last group partly filled.
"""
import copy
import pickle

import numba
import numpy as np
import pytest

from FRLab.BooleanLogic import BooleanFunction

from FRLab.Compilation import Drivers

from FRLab.BatchRegister import BatchRegister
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


def test_a_two_dimensional_seed_makes_a_batch_register():
    fn = Fibonacci(5, [1, 0, 1, 0, 0, 1])
    batch = FeedbackRegister(random_states(3, 5), fn)
    single = FeedbackRegister(random_states(3, 5)[0], fn)

    assert type(batch) is BatchRegister
    assert type(single) is FeedbackRegister
    # len counts states, as a single register's counts bits; size is the bits of each
    assert len(batch) == 3
    assert batch.size == 5
    assert batch._state.shape == (3, 5)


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
def test_evaluate_gives_a_function_on_every_state(backend):
    fn = chained_cmpr()
    fn.compile()
    output = BooleanFunction.from_ANF([[0, 3], [5], [1, 6, 7]])
    compiled_output = output.compile(backend=backend)
    batch = FeedbackRegister(random_states(700, 8), fn)
    batch.clock()

    values = batch._evaluate(compiled_output)

    assert values.shape == (700,)
    assert np.array_equal(values, [output.eval(row) for row in batch._state])


def test_the_states_read_only_and_a_compiled_update_accepts_them():
    fn = chained_cmpr()
    fn.compile()
    batch = FeedbackRegister(random_states(700, 8), fn)

    # the states are converted out of the bit-sliced layout when read; writing
    # into that conversion would be lost on the next clock, so it is read-only
    with pytest.raises(ValueError, match="read-only"):
        batch._state[0, 0] = 1
    successors = fn._compiled(batch._state)
    batch.clock()
    assert np.array_equal(successors, batch._state)


def test_period_searches_each_state_as_a_single_register():
    fn = chained_cmpr()
    fn.compile()
    states = random_states(20, 8)
    batch = FeedbackRegister(states, fn)

    periods, preperiods = batch.period()

    for row, period, preperiod in zip(states, periods, preperiods, strict=True):
        assert (period, preperiod) == FeedbackRegister(row, fn).period()


def test_period_marks_states_whose_cycle_is_not_found():
    # the all-zero state is fixed by an LFSR; any other state of a primitive
    # 5-bit LFSR has period 31, longer than the limit
    fn = Fibonacci(5, [1, 0, 1, 0, 0, 1])
    fn.compile()
    batch = FeedbackRegister([[0, 0, 0, 0, 0], [1, 0, 0, 0, 0]], fn)

    periods, preperiods = batch.period(limit=10)

    assert periods.tolist() == [1, -1]
    assert preperiods.tolist() == [0, -1]


def test_indexing_reads_and_writes_states():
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


def test_seeds_and_states_must_have_the_registers_shape():
    fn = Fibonacci(5, [1, 0, 1, 0, 0, 1])
    batch = FeedbackRegister(random_states(3, 5), fn)

    with pytest.raises(ValueError, match="one state of 5 bits per row"):
        batch.seed(random_states(3, 4))
    with pytest.raises(ValueError, match="holds 3 states"):
        batch.set_state(random_states(2, 5))


def test_reset_returns_every_state_to_its_seed():
    fn = chained_cmpr()
    fn.compile()
    states = random_states(700, 8)
    batch = FeedbackRegister(states, fn)
    batch.clock()
    batch.reset()
    assert np.array_equal(batch._state, states)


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
        assert type(restored) is BatchRegister
        assert np.array_equal(restored._state, batch._state)
        restored.fn.compile()
        restored.clock()
        restored.reset()
        assert np.array_equal(restored._state, states)


def test_a_batch_register_cannot_be_passed_into_numba():
    fn = Fibonacci(5, [1, 0, 1, 0, 0, 1])
    fn.compile()
    batch = FeedbackRegister(random_states(3, 5), fn)

    @numba.njit
    def clock_once(reg):
        reg.clock()

    with pytest.raises(ValueError, match="pass a single register"):
        clock_once(batch)


def test_step_blocks_checks_the_shape_of_the_blocks():
    fn = chained_cmpr()
    fn.compile()
    address, words = fn._compiled._sliced_address()
    blocks = np.zeros((2, 8, words), np.uint64)

    Drivers.step_blocks(address, words, 8, 8, blocks, np.zeros((2, 8, words), np.uint64))
    for wrong_out in ((1, 8, words), (2, 7, words), (2, 8, words + 1)):
        with pytest.raises(ValueError, match="shape the kernel was compiled for"):
            Drivers.step_blocks(address, words, 8, 8, blocks, np.zeros(wrong_out, np.uint64))
    with pytest.raises(ValueError, match="shape the kernel was compiled for"):
        Drivers.step_blocks(address, words, 8, 8, blocks[:, :7].copy(), np.zeros((2, 8, words), np.uint64))
