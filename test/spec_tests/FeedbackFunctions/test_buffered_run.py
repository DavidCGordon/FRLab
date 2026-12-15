"""A buffered run, `FeedbackRegister.run(limit, buffer=K)`.

A buffered run is a faster way to make the loop `run(limit)` makes, so its
states, and the state the register is left in, are those of a run without a
buffer. Compiled code computes `K` states ahead of the loop, which is what a
write to the state in the loop body has to undo: after one, the states that
follow are computed from the state the write left, as in any run. The
reference for that is the uncompiled run, which clocks the state held when
its loop body returns.
"""
from itertools import islice

import numba
import numpy as np
import pytest

from FRLab.FeedbackFunctions import CMPR, FCSR, MPR, Fibonacci, Galois, TFunction
from FRLab.FeedbackRegister import FeedbackRegister


@numba.njit
def clock_twice(reg):
    reg.clock()
    reg.clock()


@numba.njit
def flip_cell_0(reg):
    reg[0] = 1 - reg[0]


@pytest.mark.parametrize(
    ("fn", "seed"),
    [
        (MPR(5, [1, 0, 1, 0, 0, 1]), 31),
        (Fibonacci(5, "12"), 31),
        (Galois(5, "12"), 31),
        (FCSR(5, 37), 100),
        (TFunction(6), 21),
        (CMPR([MPR(3, [1, 1, 0, 1]), MPR(4, [1, 1, 0, 0, 1])]), 100),
    ],
    ids=["MPR", "Fibonacci", "Galois", "FCSR", "TFunction", "CMPR"]
)
@pytest.mark.parametrize("buffer", [1, 3, 8, 64])
@pytest.mark.parametrize("limit", [0, 1, 8, 20])
def test_a_buffered_run_yields_the_states_of_a_run(fn, seed, buffer, limit):
    fn.compile()

    plain = FeedbackRegister(seed, fn)
    expected = [int(r) for r in plain.run(limit)]

    # limits below, at and above the buffer's length, and not a multiple of it
    reg = FeedbackRegister(seed, fn)
    assert [int(r) for r in reg.run(limit, buffer=buffer)] == expected

    # the register is left at the state after the last one yielded, so the
    # next run starts there
    assert int(reg) == int(plain)
    assert [int(r) for r in reg.run(5, buffer=buffer)] == [int(r) for r in plain.run(5)]


def test_a_buffered_run_without_a_limit_goes_on_until_it_is_stopped():
    fn = Fibonacci(5, "12")
    fn.compile()
    expected = [int(r) for r in FeedbackRegister(1, fn).run(20)]

    reg = FeedbackRegister(1, fn)
    assert [int(r) for r in islice(reg.run(buffer=8), 20)] == expected

    # stopped at its twentieth state, the register holds that state
    assert int(reg) == expected[19]


def test_a_buffered_run_stopped_early_leaves_the_state_it_last_yielded():
    fn = Fibonacci(5, "12")
    fn.compile()
    expected = [int(r) for r in FeedbackRegister(1, fn).run(12)]

    # the buffer holds states 4 to 7 when the loop stops at state 6
    reg = FeedbackRegister(1, fn)
    for t, r in enumerate(reg.run(12, buffer=4)):
        if t == 6:
            break

    assert int(reg) == expected[6]
    assert [int(r) for r in reg.run(3, buffer=4)] == expected[6:9]

    # the states computed ahead were dropped: a clock gives the next state
    reg.clock()
    assert int(reg) == expected[10]


@pytest.mark.parametrize(
    "write",
    [
        lambda reg: reg.__setitem__(0, 1 - reg[0]),
        lambda reg: reg.set_state(7),
        lambda reg: reg.set_state([1, 0, 1, 1, 0]),
        lambda reg: reg.reset(),
        lambda reg: reg.clock(),
        # two clocks put the state back in the array it was in before them
        lambda reg: (reg.clock(), reg.clock()),
        lambda reg: reg.clock(compiled=False),
        lambda reg: list(reg.run(3)),
        lambda reg: list(reg.run(3, compiled=False)),
        lambda reg: list(reg.run(3, buffer=2)),
        clock_twice,
        flip_cell_0,
    ],
    ids=[
        "setitem", "set_state", "set_state_array", "reset", "clock", "two_clocks", "uncompiled_clock",
        "run", "uncompiled_run", "buffered_run", "numba_clocks", "numba_setitem",
    ]
)
@pytest.mark.parametrize("buffer", [1, 4, 64])
def test_a_write_in_the_loop_body_is_followed(write, buffer):
    fn = Fibonacci(5, "12")
    fn.compile()

    # written in consecutive iterations, in the middle of a buffer, and in the
    # last iteration, where the write decides the state the register is left in
    times = (2, 3, 7, 11)

    expected = []
    reference = FeedbackRegister(1, fn)
    for t, r in enumerate(reference.run(12, compiled=False)):
        expected.append(int(r))
        if t in times:
            write(r)

    seen = []
    reg = FeedbackRegister(1, fn)
    for t, r in enumerate(reg.run(12, buffer=buffer)):
        seen.append(int(r))
        if t in times:
            write(r)

    assert seen == expected
    assert int(reg) == int(reference)


def test_setting_the_seed_during_a_buffered_run_changes_only_the_seed():
    fn = Fibonacci(5, "12")
    fn.compile()
    expected = [int(r) for r in FeedbackRegister(1, fn).run(12)]

    seen = []
    reg = FeedbackRegister(1, fn)
    for r in reg.run(12, buffer=4):
        seen.append(int(r))
        r.seed(21)

    assert seen == expected
    reg.reset()
    assert int(reg) == 21


def test_two_buffered_runs_of_one_register_taken_in_turn_each_clock_it():
    fn = Fibonacci(5, "12")
    fn.compile()

    # each run clocks the register when it is resumed, so the two together
    # move it two states per pair
    reference = FeedbackRegister(1, fn)
    expected = [
        (int(a), int(b))
        for a, b in zip(reference.run(6, compiled=False), reference.run(6, compiled=False), strict=True)
    ]

    reg = FeedbackRegister(1, fn)
    seen = [(int(a), int(b)) for a, b in zip(reg.run(6, buffer=4), reg.run(6, buffer=4), strict=True)]

    assert seen == expected
    assert int(reg) == int(reference)


def test_a_buffered_run_goes_on_as_a_batch_when_a_write_makes_the_register_hold_one():
    fn = Fibonacci(5, "12")
    fn.compile()
    batch = np.array([[1, 0, 0, 0, 0], [1, 1, 0, 1, 0], [0, 0, 1, 1, 1]], dtype=np.uint8)

    expected = []
    reference = FeedbackRegister(1, fn)
    for t, r in enumerate(reference.run(10, compiled=False)):
        expected.append(str(r))
        if t == 3:
            r.set_state(batch)

    seen = []
    reg = FeedbackRegister(1, fn)
    for t, r in enumerate(reg.run(10, buffer=4)):
        seen.append(str(r))
        if t == 3:
            r.set_state(batch)

    assert seen == expected
    assert str(reg) == str(reference)


def test_a_batch_and_an_uncompiled_run_ignore_the_buffer():
    fn = Fibonacci(5, "12")
    fn.compile()
    batch = np.array([[1, 0, 0, 0, 0], [1, 1, 0, 1, 0], [0, 0, 1, 1, 1]], dtype=np.uint8)

    expected = [str(r) for r in FeedbackRegister(batch, fn).run(10)]
    assert [str(r) for r in FeedbackRegister(batch, fn).run(10, buffer=4)] == expected

    expected = [int(r) for r in FeedbackRegister(1, fn).run(10)]
    assert [int(r) for r in FeedbackRegister(1, fn).run(10, compiled=False, buffer=4)] == expected

    # an uncompiled run needs no compiled update, with a buffer or without
    uncompiled = Fibonacci(5, "12")
    assert [int(r) for r in FeedbackRegister(1, uncompiled).run(10, compiled=False, buffer=4)] == expected


@pytest.mark.parametrize("buffer", [0, -1, 2.5, "8", True])
def test_a_buffer_that_is_not_a_positive_integer_is_rejected(buffer):
    fn = Fibonacci(5, "12")
    fn.compile()
    reg = FeedbackRegister(1, fn)

    with pytest.raises(ValueError, match="buffer must be a positive number of states"):
        next(reg.run(10, buffer=buffer))
    with pytest.raises(ValueError, match="buffer must be a positive number of states"):
        next(reg.run(10, compiled=False, buffer=buffer))

    assert int(reg) == 1


def test_a_buffered_run_needs_a_compiled_update():
    reg = FeedbackRegister(1, Fibonacci(5, "12"))

    with pytest.raises(ValueError, match="not compiled"):
        next(reg.run(10, buffer=4))


def test_a_copy_made_during_a_buffered_run_holds_the_state_and_is_in_no_run():
    fn = Fibonacci(5, "12")
    fn.compile()
    expected = [int(r) for r in FeedbackRegister(1, fn).run(12)]

    seen = []
    reg = FeedbackRegister(1, fn)
    for t, r in enumerate(reg.run(12, buffer=4)):
        seen.append(int(r))
        if t == 5:
            copy = r.copy()
            loaded = FeedbackRegister.from_JSON(r.to_JSON())

            # clocking the copy moves neither the register nor its run
            copy.clock(compiled=False)

    assert seen == expected
    assert int(copy) == expected[6]
    assert int(loaded) == expected[5]

    # the copies are registers like any other: they clock, run and are written
    loaded[0] = 1 - loaded[0]
    loaded[0] = 1 - loaded[0]
    assert [int(r) for r in loaded.run(3, compiled=False)] == expected[5:8]
    assert [int(r) for r in copy.run(3, compiled=False)] == expected[6:9]
