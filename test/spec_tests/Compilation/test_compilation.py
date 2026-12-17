"""Tests for FRLab.Compilation: compiled updates and functions agree with eval.

A compiled update or function is a faster evaluation of the same Boolean
functions, so on every state of bits it must give exactly what `eval` gives,
bit for bit. That is checked on each register family, on both backends, on one
state and on batches, including the bit-sliced batch path, whose kernel
evaluates 64 * W states at once and must agree row by row with the byte one.
"""
import copy
import random

import numpy as np
import pytest

from FRLab.BooleanLogic import (
    AND,
    CONST,
    NAND,
    NOR,
    NOT,
    OR,
    VAR,
    XNOR,
    XOR,
    BooleanFunction,
)
from FRLab.BooleanLogic.ChainingGeneration.Templates import fast_template

from FRLab.Compilation import CompiledFunction, CompiledUpdate, Runtime

from FRLab.FeedbackFunctions import (
    CMPR,
    FCSR,
    MPR,
    CrossJoin,
    Fibonacci,
    Galois,
    TFunction,
)
from FRLab.FeedbackRegister import FeedbackRegister


def make_family(name):
    # polynomials are written lowest coefficient first: x^5 + x^2 + 1 is
    # [1, 0, 1, 0, 0, 1]
    random.seed(0)
    np.random.seed(0)

    if name == "fibonacci":
        return Fibonacci(5, [1, 0, 1, 0, 0, 1])
    if name == "galois":
        return Galois(5, [1, 0, 1, 0, 0, 1])
    if name == "mpr":
        return MPR(5, [1, 0, 1, 0, 0, 1], [1, 1, 0, 0, 1])
    if name == "tfunction":
        return TFunction(6)
    if name == "fcsr":
        # q = 13: 2 has order 12 modulo 13, the maximal-period case
        return FCSR(4, 13)

    if name == "crossjoin":
        joined = CrossJoin(7, [1, 1, 0, 0, 0, 0, 0, 1])
        joined.generate_nonlinearity(max_ands=3, tap_density=0.5)
        return joined

    # otherwise a chained CMPR:
    chained = CMPR([
        MPR(7, [1, 1, 0, 0, 0, 0, 0, 1], [1, 0, 0, 0, 0, 1, 0]),
        MPR(5, [1, 0, 1, 0, 0, 1], [1, 1, 0, 0, 1]),
        MPR(3, [1, 1, 0, 1], [1, 0, 1]),
    ])
    chained.generate_chaining(template=fast_template())
    return chained


FAMILIES = ["fibonacci", "galois", "mpr", "tfunction", "fcsr", "crossjoin", "cmpr"]


@pytest.mark.parametrize("backend", ["llvm", "numba"])
@pytest.mark.parametrize("family", FAMILIES)
def test_compiled_update_matches_eval(family, backend):
    fn = make_family(family)
    compiled = fn.compile(backend=backend)
    assert compiled is fn._compiled
    assert isinstance(compiled, CompiledUpdate)
    assert compiled.backend == backend

    np.random.seed(1)
    # 63, 64 and 65 rows sit on either side of one bit-sliced block's lanes
    for rows in (1, 63, 64, 65, 300):
        states = np.random.randint(0, 2, (rows, fn.size), dtype=np.uint8)
        expected = np.array([[f.eval(state) for f in fn.fn_list] for state in states], dtype=np.uint8)
        assert (compiled(states) == expected).all(), f"{family}: batch of {rows}"

        for state, row in zip(states[:5], expected[:5]):
            assert (compiled(state) == row).all(), f"{family}: one state"


@pytest.mark.parametrize("family", FAMILIES)
def test_bit_sliced_batches_match_rows(family, monkeypatch):
    """Forces every batch through the bit-sliced kernel, whatever its size.

    The sliced kernel evaluates bit k of 64 * W states as one block of W
    words, so a transposition error shows up as rows swapped or bits moved
    between rows, never as a plausible-looking state: comparing with eval row
    by row catches it.
    """
    monkeypatch.setattr(Runtime._Compiled, "_use_sliced", lambda self, rows: self.program is not None)
    fn = make_family(family)
    compiled = fn.compile()

    np.random.seed(2)
    for rows in (1, 63, 64, 65, 513):
        states = np.random.randint(0, 2, (rows, fn.size), dtype=np.uint8)
        expected = np.array([[f.eval(state) for f in fn.fn_list] for state in states], dtype=np.uint8)
        assert (compiled(states) == expected).all(), f"{family}: sliced batch of {rows}"

    assert compiled._sliced is not None


def test_update_writes_into_out():
    fn = make_family("cmpr")
    compiled = fn.compile()

    np.random.seed(3)
    state = np.random.randint(0, 2, fn.size, dtype=np.uint8)
    out = np.zeros(fn.size, dtype=np.uint8)
    assert compiled(state, out=out) is out
    assert (out == compiled(state)).all()

    states = np.random.randint(0, 2, (100, fn.size), dtype=np.uint8)
    batch_out = np.zeros_like(states)
    assert compiled(states, out=batch_out) is batch_out
    assert (batch_out == compiled(states)).all()


def test_update_rejects_bad_arguments():
    fn = make_family("mpr")
    compiled = fn.compile()
    state = np.zeros(fn.size, dtype=np.uint8)

    with pytest.raises(ValueError, match="compiled for"):
        compiled(np.zeros(fn.size + 1, dtype=np.uint8))
    with pytest.raises(ValueError, match="compiled for"):
        compiled(np.zeros((4, fn.size - 1), dtype=np.uint8))
    with pytest.raises(ValueError, match="dimensions"):
        compiled(np.zeros((2, 2, fn.size), dtype=np.uint8))

    # the kernel writes some bits before it has read all of them, so the
    # result may not share memory with the input
    with pytest.raises(ValueError, match="overlap"):
        compiled(state, out=state)
    with pytest.raises(ValueError, match="shape"):
        compiled(state, out=np.zeros(fn.size + 1, dtype=np.uint8))
    with pytest.raises(ValueError, match="uint8"):
        compiled(state, out=np.zeros(fn.size, dtype=np.int64))


def test_update_accepts_lists_and_other_dtypes():
    fn = make_family("fibonacci")
    compiled = fn.compile()
    state = [1, 0, 0, 1, 1]
    expected = [f.eval(state) for f in fn.fn_list]
    assert list(compiled(state)) == expected
    assert list(compiled(np.array(state, dtype=np.int64))) == expected


def test_compiled_function_matches_eval_on_every_gate():
    # every node class the LLVM backend lowers, including the complemented gates
    # and both constants
    f = XOR(
        AND(VAR(0), VAR(3)),
        NAND(VAR(1), VAR(2), VAR(4)),
        NOR(VAR(5), CONST(1)),
        XNOR(VAR(2), NOT(VAR(6))),
        OR(VAR(0), CONST(0)),
    )
    compiled = f.compile()
    assert compiled is f._compiled
    assert isinstance(compiled, CompiledFunction)
    assert compiled.backend == "llvm"
    assert compiled.width == 7

    states = np.array([[(n >> k) & 1 for k in range(7)] for n in range(128)], dtype=np.uint8)
    expected = np.array([f.eval(state) for state in states], dtype=np.uint8)
    values = [compiled(state) for state in states]
    assert all(type(value) is int for value in values)
    assert values == list(expected)
    assert (compiled(states) == expected).all()

    out = np.zeros(128, dtype=np.uint8)
    assert compiled(states, out=out) is out
    assert (out == expected).all()

    # a state may be longer than the bits the function reads
    assert compiled(np.concatenate([states[5], [1, 1]])) == expected[5]
    with pytest.raises(ValueError, match="reads"):
        compiled(states[0][:6])


def test_unsupported_nodes_fall_back_to_numba():
    class MAJ(BooleanFunction):
        """Majority of three bits: a node class the LLVM backend does not know."""

        def _eval(self, values, array):
            a, b, c = (values[arg] for arg in self.args)
            return (a & b) | (a & c) | (b & c)

        def _generate_python(self, python_strings, array_name):
            a, b, c = (python_strings[arg] for arg in self.args)
            return f"(({a} & {b}) | ({a} & {c}) | ({b} & {c}))"

    f = XOR(MAJ(VAR(0), VAR(1), VAR(2)), VAR(3))
    compiled = f.compile()
    assert compiled.backend == "numba"

    states = np.array([[(n >> k) & 1 for k in range(4)] for n in range(16)], dtype=np.uint8)
    assert [compiled(state) for state in states] == [f.eval(state) for state in states]
    assert (compiled(states) == np.array([f.eval(state) for state in states])).all()


def test_opt_levels_agree():
    fn = make_family("cmpr")
    np.random.seed(4)
    states = np.random.randint(0, 2, (50, fn.size), dtype=np.uint8)

    results = []
    for level in (0, 1, 2, 3):
        compiled = fn.compile(opt_level=level)
        assert compiled.opt_level == level
        results.append(compiled(states))
    assert all((result == results[0]).all() for result in results)

    with pytest.raises(ValueError, match="opt_level"):
        fn.compile(opt_level=4)
    with pytest.raises(ValueError, match="backend"):
        fn.compile(backend="c")


@pytest.mark.parametrize("backend", ["llvm", "numba"])
def test_register_runs_on_either_backend(backend):
    fn = make_family("cmpr")
    fn.compile(backend=backend)
    reg = FeedbackRegister(1, fn)

    compiled_run = [reg._state.copy() for _ in reg.run(200)]
    reg.reset()
    plain_run = [reg._state.copy() for _ in reg.run(200, compiled=False)]
    assert all((a == b).all() for a, b in zip(compiled_run, plain_run))

    reg.reset()
    assert reg.period() == reg.period(compiled=False)


def test_copies_share_the_compiled_update_and_json_drops_it():
    fn = make_family("galois")
    compiled = fn.compile()
    duplicate = copy.deepcopy(fn)
    # the handle is immutable machine code built from fn_list, which the copy
    # reproduces exactly
    assert duplicate._compiled is compiled

    restored = type(fn).from_JSON(fn.to_JSON())
    # a parsed function is uncompiled: callers test getattr(fn, "_compiled", None)
    assert getattr(restored, "_compiled", None) is None
