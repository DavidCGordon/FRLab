"""Compiled handles inside a user's `@numba.njit` function.

Importing FRLab gives `CompiledUpdate` and `CompiledFunction` numba types, so a
plain njit function can take a handle as an argument and call it. Inside numba
every call must give exactly what the same call gives from Python, and must
make the same checks, since the kernel reads and writes raw memory.
"""
import random

import numba
import numpy as np
import pytest
from numba.core.errors import TypingError

from FRLab.BooleanLogic import AND, NOT, VAR, XOR
from FRLab.BooleanLogic.ChainingGeneration.Templates import fast_template

from FRLab.FeedbackFunctions import CMPR, MPR, Fibonacci
from FRLab.FeedbackRegister import FeedbackRegister


def make_cmpr():
    random.seed(0)
    np.random.seed(0)
    chained = CMPR([
        MPR(7, [1, 1, 0, 0, 0, 0, 0, 1], [1, 0, 0, 0, 0, 1, 0]),
        MPR(5, [1, 0, 1, 0, 0, 1], [1, 1, 0, 0, 1]),
    ])
    chained.generate_chaining(template=fast_template())
    return chained


@numba.njit
def count_ones_in_cell_0(F, start, clocks):
    # the loop the handles exist for: clock into a second buffer, swap, and
    # look at every state without returning to Python
    a = start.copy()
    b = np.empty_like(a)

    total = 0
    for _ in range(clocks):
        F(a, out=b)
        a, b = b, a
        total += a[0]

    return total


@pytest.mark.parametrize("backend", ["llvm", "numba"])
def test_user_loop_matches_the_register(backend):
    fn = make_cmpr()
    F = fn.compile(backend=backend)
    reg = FeedbackRegister(1, fn)

    # run(n + 1) yields the start and the next n states; the loop counts the n
    # after the start
    expected = sum(int(r._state[0]) for r in FeedbackRegister(1, fn).run(301)) - int(reg._state[0])
    assert count_ones_in_cell_0(F, reg._state, 300) == expected


def test_every_call_form_matches_python():
    @numba.njit
    def every_call(F, f, state, states):
        out_state = np.empty_like(state)
        out_states = np.empty_like(states)
        out_values = np.empty(states.shape[0], np.uint8)
        return (F(state), F(state, out=out_state), F(state, None), F(states), F(states, out=out_states),
                f(state), f(states), f(states, out=out_values))

    fn = make_cmpr()
    F = fn.compile()
    f = XOR(AND(VAR(0), VAR(4)), NOT(VAR(9)))
    f_compiled = f.compile()

    np.random.seed(1)
    states = np.random.randint(0, 2, (50, fn.size), dtype=np.uint8)

    one, one_into, one_none, many, many_into, value, values, values_into = every_call(
        F, f_compiled, states[0], states
    )
    assert (one == F(states[0])).all()
    assert (one_into == one).all()
    assert (one_none == one).all()
    assert (many == F(states)).all()
    assert (many_into == many).all()

    assert value == f_compiled(states[0])
    assert (values == f_compiled(states)).all()
    assert (values_into == values).all()


def test_non_contiguous_states_are_copied_first():
    @numba.njit
    def call(F, state, states):
        return F(state), F(states)

    fn = make_cmpr()
    F = fn.compile()

    np.random.seed(2)
    wide = np.random.randint(0, 2, 2 * fn.size, dtype=np.uint8)
    batch = np.random.randint(0, 2, (40, fn.size), dtype=np.uint8)

    # every other bit, and every other row: views that do not hold their bits
    # contiguously
    one, many = call(F, wide[::2], batch[::2])
    assert (one == F(np.ascontiguousarray(wide[::2]))).all()
    assert (many == F(np.ascontiguousarray(batch[::2]))).all()


def test_one_compiled_function_serves_every_handle():
    """The kernel's address is data, so a second handle reuses the compiled loop."""
    first = make_cmpr()
    second = Fibonacci(12, [1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 1])

    for fn in (first, second):
        F = fn.compile()
        expected = sum(int(r._state[0]) for r in FeedbackRegister(1, fn).run(101)) - 1
        assert count_ones_in_cell_0(F, FeedbackRegister(1, fn)._state, 100) == expected

    assert len(count_ones_in_cell_0.signatures) == 1


def test_the_checks_python_makes_are_made_in_numba():
    @numba.njit
    def next_state(F, state):
        return F(state)

    @numba.njit
    def next_state_into(F, state, out):
        return F(state, out=out)

    @numba.njit
    def value(f, state):
        return f(state)

    fn = make_cmpr()
    F = fn.compile()

    with pytest.raises(ValueError, match="register's size"):
        next_state(F, np.zeros(fn.size - 1, np.uint8))
    with pytest.raises(ValueError, match="register's size"):
        next_state_into(F, np.zeros(fn.size, np.uint8), np.zeros(fn.size + 1, np.uint8))

    # the kernel writes some bits before it has read all of them
    shared = np.zeros(fn.size, np.uint8)
    with pytest.raises(ValueError, match="overlap"):
        next_state_into(F, shared, shared)

    with pytest.raises(ValueError, match="reads"):
        value(XOR(VAR(0), VAR(7)).compile(), np.zeros(7, np.uint8))

    # the kernel reads bytes, so any other dtype is refused when the caller
    # compiles
    with pytest.raises(TypingError):
        next_state(F, np.zeros(fn.size, np.int64))
