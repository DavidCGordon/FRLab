"""Generator expressions and comprehensions inside compiled code, and `FRLab.njit`.

numba rejects every generator expression. `FRLab.njit` is `numba.njit` with
one more compiler pass (`FRLab.NumbaPipeline`), which compiles a generator
expression as the loop that consumes it
(`FRLab.Compilation.NumbaComprehensions`); numba itself is as shipped. The
tests of a compiled form each state one thing: the function gives in numba
what it gives in Python.
"""
import math
import warnings

import numba
import numpy as np
import pytest
from numba.core import byteflow, compiler, errors, inline_closurecall
from numba.core.registry import CPUDispatcher

import FRLab

from FRLab.BooleanLogic import AND, VAR, XOR

from FRLab.Compilation import NumbaComprehensions

from FRLab.FeedbackFunctions import CMPR, MPR, Fibonacci, TFunction
from FRLab.FeedbackRegister import FeedbackRegister

# ── FRLab.njit is numba.njit ─────────────────────────────────────────────────

def test_njit_is_numbas_decorator_with_the_pipeline_named():
    def double(n):
        return n * 2

    # bare, with numba's options, and with a signature: numba's three forms
    bare = FRLab.njit(double)
    with_options = FRLab.njit(nogil=True)(double)
    with_signature = FRLab.njit("int64(int64)")(double)
    for compiled in (bare, with_options, with_signature):
        # numba's dispatcher, not a wrapper of it
        assert type(compiled) is CPUDispatcher
        assert compiled._compiler.pipeline_class is FRLab.NumbaPipeline
        assert compiled(21) == 42

    # it sets none of numba's options itself
    assert bare.targetoptions == numba.njit(double).targetoptions
    assert with_options.targetoptions["nogil"] is True
    assert with_signature.signatures == [(numba.int64,)]

    # the same thing written with numba's name
    assert numba.njit(pipeline_class=FRLab.NumbaPipeline)(lambda n: sum(i for i in range(n)))(5) == 10
    # a pipeline the caller names is the caller's
    assert FRLab.njit(pipeline_class=compiler.Compiler)(double)._compiler.pipeline_class is compiler.Compiler


def test_functions_of_the_two_decorators_call_each_other():
    @numba.njit
    def square(x):
        return x * x

    @FRLab.njit
    def sum_of_squares(n):
        return sum(square(i) for i in range(n))

    @numba.njit
    def one_more(n):
        return sum_of_squares(n) + 1

    assert sum_of_squares(10) == 285
    assert one_more(10) == 286


def test_numba_itself_is_as_shipped():
    # importing FRLab replaces nothing inside numba: the pass that inlines
    # closures, the reader of SET_ADD and the length of an iterator are
    # numba's own functions
    assert inline_closurecall.InlineClosureCallPass.run.__module__ == "numba.core.inline_closurecall"
    assert byteflow.TraceRunner.op_SET_ADD.__module__ == "numba.core.byteflow"
    assert inline_closurecall.length_of_iterator._defn.__module__ == "numba.core.inline_closurecall"

    # so a generator expression under numba's own decorator is rejected by
    # numba, as it is without FRLab
    def total(n):
        return sum(i * i for i in range(n))

    with warnings.catch_warnings():
        # numba's own, raised on Python 3.15 as it reads the generator
        warnings.simplefilter("ignore", DeprecationWarning)
        with pytest.raises(errors.UnsupportedError, match="yield in a closure"):
            numba.njit(total)(5)

    assert FRLab.njit(total)(5) == 30


def test_in_object_mode_the_pipeline_is_numbas():
    # object mode's lowering cannot take the fused loop, so the pass is not
    # in its pipeline: numba rejects the generator expression as it does alone
    def total(n):
        return sum(i * i for i in range(n))

    with warnings.catch_warnings():
        # numba's own, raised on Python 3.15 as it reads the generator
        warnings.simplefilter("ignore", DeprecationWarning)
        with pytest.raises(errors.UnsupportedError, match="yield in a closure"):
            numba.jit(forceobj=True, pipeline_class=FRLab.NumbaPipeline)(total)(5)


# ── A generator expression and what consumes it ─────────────────────────────

@pytest.mark.parametrize("function", [
    lambda n: sum(i * i for i in range(n)),
    lambda n: sum((i * i for i in range(n)), 7),
    lambda n: sum((i * 0.5 for i in range(n)), start=1.5),
    lambda n: math.prod(i % 5 + 1 for i in range(n)),
    lambda n: any(i == 7 for i in range(n)),
    lambda n: any(i < 0 for i in range(n)),
    lambda n: all(i < 7 for i in range(n)),
    lambda n: all(i >= 0 for i in range(n)),
    lambda n: min(((i * 7) % 13 + 2 for i in range(n)), default=-1),
    lambda n: max(((i * 7) % 13 for i in range(n)), default=-1),
    lambda n: max((i for i in range(n)), key=lambda i: (i * 7) % 13, default=-1),
    lambda n: min((i for i in range(n)), key=lambda i: (i * 7) % 13, default=-1),
    lambda n: list(i * 2 for i in range(n) if i % 3),  # noqa: C400 (the call is what is tested)
    lambda n: sorted((i * 7) % 13 for i in range(n)),
    lambda n: sorted(((i * 7) % 13 for i in range(n)), reverse=True),
    lambda n: next((i for i in range(n) if i * i > 50), -1),
    lambda n: sum(a * b for a in range(n) for b in range(a)),
    lambda n: sum(sum(b for b in range(a)) for a in range(n)),
    lambda n: sum(max(sum(c for c in range(b + 1)) for b in range(a + 1)) for a in range(n)),
    lambda n: any(all(b % (a + 2) for b in range(1, a + 2)) for a in range(n)),
    lambda n: [sum(b for b in range(a)) for a in range(n)],
    lambda n: sum(1 for _ in (i for i in range(n) if i % 2)),
], ids=["sum", "sum_start", "sum_start_keyword", "prod", "any_true", "any_false", "all_false", "all_true",
        "min_default", "max_default", "max_key", "min_key", "list_filtered", "sorted", "sorted_reverse",
        "next_default", "two_fors", "nested", "nested_three_deep", "any_of_all",
        "inside_a_list_comprehension", "generator_of_a_generator"])
def test_a_generator_expression_handed_to_a_consumer_is_pythons(function):
    compiled = FRLab.njit(function)
    # 0 gives the empty generator, 1 a single value, 40 enough to pass every
    # threshold the cases test (i == 7, i * i > 50, the residues modulo 13)
    for n in (0, 1, 40):
        assert compiled(n) == function(n)


def test_min_max_and_next_of_nothing_raise_as_in_python():
    def least(n):
        return min(i for i in range(n))

    def most(n):
        return max(i for i in range(n))

    def first(n):
        return next(i for i in range(n))

    assert FRLab.njit(least)(3) == 0
    assert FRLab.njit(most)(3) == 2
    assert FRLab.njit(first)(3) == 0

    with pytest.raises(ValueError, match="iterable argument is empty"):
        FRLab.njit(least)(0)
    with pytest.raises(ValueError, match="iterable argument is empty"):
        FRLab.njit(most)(0)
    with pytest.raises(StopIteration):
        FRLab.njit(first)(0)


def test_sets_and_dicts_are_built_from_a_generator_expression():
    def as_set(n):
        return set(i % 7 for i in range(n))  # noqa: C401 (the call is what is tested)

    def as_dict(n):
        return dict((i % 7, i) for i in range(n))  # noqa: C402 (the call is what is tested)

    assert FRLab.njit(as_set)(30) == as_set(30)
    assert dict(FRLab.njit(as_dict)(30)) == as_dict(30)


def test_a_for_loop_over_a_generator_expression_is_pythons():
    def total(n, limit):
        result = 0
        for value in (i * i for i in range(n) if i % 3):
            if value > limit:
                break
            if value % 2:
                continue
            result += value
        else:
            result = -result
        return result

    compiled = FRLab.njit(total)
    # with the break taken, and with the loop running out into its else
    assert compiled(40, 300) == total(40, 300)
    assert compiled(40, 10**6) == total(40, 10**6)


def test_a_generator_expression_in_a_nested_function_is_a_loop_too():
    # numba inlines a nested function where it is called, and would meet the
    # generator expression there; its default values are read when it is
    # defined, so `scale=k` is k's value before `k` is assigned again
    def nested(n, k):
        def scaled(m, scale=k, shift=1):
            return sum(i * scale + shift for i in range(m))

        k = k + 100
        return scaled(n) + scaled(n, 5) + scaled(n, shift=2) + scaled(m=n, scale=7) + k

    def captured(n, k):
        def scaled(m):
            return sum(sum(j * k for j in range(i)) for i in range(m))

        return scaled(n) + scaled(n + 1)

    assert FRLab.njit(nested)(10, 3) == nested(10, 3)
    assert FRLab.njit(captured)(10, 3) == captured(10, 3)


def test_any_and_all_take_other_iterables_too():
    # numba has no `any` or `all`; they are added for every iterable through
    # numba.extending.overload, so numba's own decorator compiles them
    def over_a_list(n):
        values = [i % 5 for i in range(n)]
        return any(values), all(values)

    def over_an_array(values):
        return any(values), all(values)

    assert numba.njit(over_a_list)(12) == over_a_list(12)
    for values in (np.zeros(4), np.ones(4), np.array([0.0, 2.0])):
        assert numba.njit(over_an_array)(values) == over_an_array(values)


# ── Over a register ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("family", ["fibonacci", "cmpr", "tfunction"])
def test_reductions_over_a_register_are_pythons(family):
    # a Fibonacci register and a T-function are held packed inside numba, a
    # small CMPR on bytes: the same code reads all three
    update = {
        "fibonacci": lambda: Fibonacci(16, [1, 0, 1, 1, 0, 1] + [0] * 10 + [1]),
        "cmpr": lambda: CMPR([MPR(5, [1, 0, 1, 0, 0, 1], [1, 1, 0, 0, 1]), MPR(3, [1, 1, 0, 1], [1, 0, 1])]),
        "tfunction": lambda: TFunction(8)
    }[family]()
    update.compile()

    f = XOR(VAR(0), AND(VAR(2), VAR(5)))

    def weight(reg, f, n):
        return sum(f.eval(r) for r in reg.run(n))

    def first_repeat(reg, n):
        start = int(reg)
        # skipping time 0, the first time the register is back at its state
        return next((t for t, r in enumerate(reg.run(n)) if t and int(r) == start), -1)

    def largest(reg, n):
        return max(int(r) for r in reg.run(n))

    for function, arguments in ((weight, (f, 300)), (first_repeat, (300,)), (largest, (300,))):
        in_python, in_numba = FeedbackRegister(5, update), FeedbackRegister(5, update)
        assert FRLab.njit(function)(in_numba, *arguments) == function(in_python, *arguments)
        # the generator is driven by its consumer, so the register stops
        # where Python's does: after n clocks, or at the state `next` found
        assert int(in_numba) == int(in_python)


def test_a_search_over_an_endless_run_stops_at_what_it_finds():
    update = Fibonacci(16, [1, 0, 1, 1, 0, 1] + [0] * 10 + [1])
    update.compile()

    def time_of(reg, state):
        return next(t for t, r in enumerate(reg.run()) if int(r) == state)

    def reaches(reg, state):
        return any(int(r) == state for r in reg.run())

    target = FeedbackRegister(5, update)
    for _ in range(1234):
        target.clock()

    in_python, in_numba = FeedbackRegister(5, update), FeedbackRegister(5, update)
    assert FRLab.njit(time_of)(in_numba, int(target)) == time_of(in_python, int(target)) == 1234
    assert int(in_numba) == int(in_python) == int(target)
    assert FRLab.njit(reaches)(FeedbackRegister(5, update), int(target))


@pytest.mark.parametrize("decorator", [numba.njit, FRLab.njit], ids=["numba.njit", "FRLab.njit"])
def test_an_array_comprehension_over_a_run_is_pythons(decorator):
    # numba fills the array in a loop once it has the iterator's length,
    # which is added to its `length_of_iterator` through
    # numba.extending.overload: its own decorator compiles these too
    update = Fibonacci(16, [1, 0, 1, 1, 0, 1] + [0] * 10 + [1])
    update.compile()
    f = XOR(VAR(0), AND(VAR(2), VAR(5)))

    def keystream(reg, f, n):
        return np.array([f.eval(r) for r in reg.run(n)], dtype=np.uint8)

    def states(reg, n):
        return np.array([int(r) for r in reg.run(n)])

    def numbered(reg, f, n):
        return np.array([t * f.eval(r) for t, r in enumerate(reg.run(n))])

    def paired(reg, f, n):
        # zip ends with the shorter of the two: the range, three short of the run
        return np.array([t + f.eval(r) for t, r in zip(range(n - 3), reg.run(n))])

    def kept(reg, f, n):
        return np.array([int(r) for r in reg.run(n) if f.eval(r)])

    for function, arguments in (
        (keystream, (f, 300)), (states, (300,)), (numbered, (f, 300)), (paired, (f, 300)), (kept, (f, 300))
    ):
        in_python, in_numba = FeedbackRegister(5, update), FeedbackRegister(5, update)
        result = decorator(function)(in_numba, *arguments)
        assert np.array_equal(result, function(in_python, *arguments))

    assert decorator(keystream)(FeedbackRegister(5, update), f, 10).dtype == np.uint8
    assert len(decorator(states)(FeedbackRegister(5, update), 0)) == 0


def test_an_array_comprehension_over_an_endless_run_is_refused():
    update = Fibonacci(16, [1, 0, 1, 1, 0, 1] + [0] * 10 + [1])
    update.compile()

    @numba.njit
    def states(reg):
        return np.array([int(r) for r in reg.run()])

    with pytest.raises(ValueError, match="never ends"):
        states(FeedbackRegister(5, update))


# ── What does not compile ────────────────────────────────────────────────────

def test_a_generator_expression_no_loop_can_replace_is_refused_with_the_reason():
    def twice(n):
        squares = (i * i for i in range(n))
        return sum(squares) + sum(squares)

    def as_a_tuple(n):
        return tuple(i for i in range(n))

    def by_another_function(n):
        return list(enumerate(i for i in range(n)))

    def sorted_by_a_key(n):
        # numba's sort is not stable: equal keys would not keep Python's order
        return sorted((i for i in range(n)), key=lambda i: i % 3)

    for function in (twice, as_a_tuple, by_another_function, sorted_by_a_key):
        with pytest.raises(errors.UnsupportedError, match="where a loop can take its place") as refusal:
            FRLab.njit(function)(5)
        # numba names the step that failed, which is the pass by what it does
        assert "compile generator expressions as loops" in str(refusal.value)


def test_a_function_with_no_generator_expression_is_not_touched():
    def plain(values):
        return [v * 2 for v in values if v]

    func_ir = compiler.run_frontend(plain)
    before = [(label, block, list(block.body)) for label, block in func_ir.blocks.items()]

    assert NumbaComprehensions.compile_generator_expressions(func_ir) is False

    # the same blocks, holding the same statements
    after = [(label, block, list(block.body)) for label, block in func_ir.blocks.items()]
    assert len(after) == len(before)
    for (label, block, body), (label_before, block_before, body_before) in zip(after, before):
        assert label == label_before
        assert block is block_before
        assert all(stmt is stmt_before for stmt, stmt_before in zip(body, body_before, strict=True))


def test_a_failure_of_the_rewrite_is_reported_as_frlabs(monkeypatch):
    def total(n):
        return sum(i for i in range(n))

    def broken(*arguments):
        raise RuntimeError("no fusion today")

    monkeypatch.setattr(NumbaComprehensions, "_fuse", broken)

    # the function is not compiled some other way: the error says the fault
    # is the rewrite's, with what went wrong, and how to write the function
    with pytest.raises(errors.UnsupportedError, match="fault in FRLab") as failure:
        FRLab.njit(total)(5)
    assert "RuntimeError: no fusion today" in str(failure.value)
    assert "for loop" in str(failure.value)
