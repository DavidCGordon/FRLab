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
from numba.core.errors import UnsupportedError

from FRLab.FeedbackFunctions import Fibonacci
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
