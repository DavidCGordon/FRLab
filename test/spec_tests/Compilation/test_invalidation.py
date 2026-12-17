"""Changing what was compiled discards the compiled code.

A compiled update is machine code built from `fn_list` and its nodes as they
stood at `compile()`. Changing any of them through the public API -- the
function, its list, or a node's methods -- sets `_compiled` back to None, so
a register asks for `compile()` instead of clocking the update as it was.
Whatever is compiled, a register never runs a kernel on a state of another
length: the kernel reads and writes raw memory.
"""
import pickle

import numpy as np
import pytest

from FRLab.BooleanLogic import AND, VAR, XOR

from FRLab.FeedbackFunctions import FeedbackFunction, Fibonacci
from FRLab.FeedbackRegister import FeedbackRegister

# Each changes a 5-bit Fibonacci register's update through a different public
# route. Bit 4 is the feedback, an XOR of taps; bits 0-3 are the shift, VARs.
MUTATIONS = {
    "assign an item": lambda fn: fn.__setitem__(0, VAR(2)),
    "replace fn_list": lambda fn: setattr(fn, "fn_list", list(fn.fn_list)),
    "assign into fn_list": lambda fn: fn.fn_list.__setitem__(0, VAR(2)),
    "reverse fn_list": lambda fn: fn.fn_list.reverse(),
    "flip": lambda fn: fn.flip(),
    "invert": lambda fn: fn.invert(),
    "add an argument": lambda fn: fn.fn_list[4].add_arguments(VAR(1)),
    "remove an argument": lambda fn: fn.fn_list[4].remove_arguments(fn.fn_list[4].args[0]),
    "remap indices in place": lambda fn: fn.fn_list[3].remap_indices({4: 0}, in_place=True),
    "shift indices in place": lambda fn: fn.fn_list[0].shift_indices(1, in_place=True),
    "compose in place": lambda fn: fn.fn_list[4].compose({0: AND(VAR(0), VAR(1))}, in_place=True),
    "merge redundant in place": lambda fn: fn.fn_list[4].merge_redundant(in_place=True),
}


@pytest.mark.parametrize("mutation", MUTATIONS.values(), ids=MUTATIONS.keys())
def test_changing_the_update_discards_the_compiled_update(mutation):
    fn = Fibonacci(5, [1, 0, 1, 0, 0, 1])
    fn.compile()
    register = FeedbackRegister(1, fn)

    mutation(fn)

    assert fn._compiled is None
    with pytest.raises(ValueError, match="not compiled"):
        register.clock()
    # the uncompiled path still runs, on the update as it is now
    register.clock(compiled=False)


def test_methods_that_return_a_new_function_keep_the_compiled_update():
    fn = Fibonacci(5, [1, 0, 1, 0, 0, 1])
    compiled = fn.compile()
    feedback = fn.fn_list[4]

    feedback.remap_indices({0: 1}, in_place=False)
    feedback.compose({0: VAR(1)}, in_place=False)
    feedback.merge_redundant(in_place=False)
    feedback.copy().add_arguments(VAR(1))

    assert fn._compiled is compiled


def test_a_node_in_two_updates_discards_both():
    shared = XOR(VAR(0), VAR(1))
    first = FeedbackFunction([shared, VAR(0)])
    second = FeedbackFunction([VAR(1), AND(shared, VAR(0))])
    first.compile()
    second.compile()

    shared.add_arguments(VAR(1))

    assert first._compiled is None
    assert second._compiled is None


def test_a_copy_shares_the_update_until_one_side_changes():
    fn = Fibonacci(5, [1, 0, 1, 0, 0, 1])
    compiled = fn.compile()
    copy = fn.copy()
    assert copy._compiled is compiled

    # the copy's nodes are its own, so changing them discards only its update
    copy.fn_list[4].add_arguments(VAR(1))
    assert copy._compiled is None
    assert fn._compiled is compiled

    fn[0] = VAR(2)
    assert fn._compiled is None


def test_a_recompiled_update_ignores_its_old_nodes():
    fn = Fibonacci(5, [1, 0, 1, 0, 0, 1])
    fn.compile()
    old_feedback = fn.fn_list[4]

    fn.fn_list = [f.copy() for f in fn.fn_list]
    compiled = fn.compile()
    old_feedback.add_arguments(VAR(1))

    assert fn._compiled is compiled


def test_changing_a_compiled_boolean_function_discards_it():
    inner = AND(VAR(0), VAR(1))
    f = XOR(inner, VAR(2))
    f.compile()

    inner.add_arguments(VAR(3))

    assert not hasattr(f, "_compiled")


def test_unpickled_updates_are_compiled_and_tracked():
    fn = Fibonacci(5, [1, 0, 1, 0, 0, 1])
    fn.compile()
    register = FeedbackRegister(1, fn)

    loaded = pickle.loads(pickle.dumps(register))
    # machine code is not pickled: unpickling compiles the update again
    assert loaded.fn._compiled is not None
    assert loaded.period() == register.period()

    loaded.fn.fn_list[4].add_arguments(VAR(1))
    assert loaded.fn._compiled is None
    assert fn._compiled is not None


def test_an_update_of_another_size_is_never_run_on_the_state():
    fn = FeedbackFunction([XOR(VAR(0), VAR(1)), VAR(0), VAR(1)])
    fn.compile()
    register = FeedbackRegister(1, fn)
    state = register._state.copy()

    # recompiled to 2 bits under a register holding 3: the kernel would read
    # and write past the state, so every compiled path refuses it
    fn.fn_list = [VAR(1), VAR(0)]
    fn.size = 2
    fn.compile()

    with pytest.raises(ValueError, match="compiled for"):
        register.clock()
    with pytest.raises(ValueError, match="compiled for"):
        list(register.run(3))
    with pytest.raises(ValueError, match="compiled for"):
        list(register.run(3, buffer=2))
    with pytest.raises(ValueError, match="compiled for"):
        register.period()

    assert (register._state == state).all()


@pytest.mark.parametrize("buffer", [None, 2, 8])
def test_a_run_finishes_with_the_update_it_started_with(buffer):
    fn = Fibonacci(5, [1, 0, 1, 0, 0, 1])
    fn.compile()
    expected = [r._state.copy() for r in FeedbackRegister(1, fn.copy()).run(10)]

    # with a buffer of 2 the run calls the update again after the change; with
    # one of 8 it computed the states that follow before the change was made
    register = FeedbackRegister(1, fn)
    states = []
    for r in register.run(10, buffer=buffer):
        states.append(r._state.copy())
        # change the update part of the way through the run
        if len(states) == 3:
            fn.fn_list[4].add_arguments(VAR(1))

    assert fn._compiled is None
    assert all(np.array_equal(a, b) for a, b in zip(states, expected, strict=True))
