"""Simulation: finding periods and clocking registers, compiled and uncompiled,
across every kind of register the library has."""
from collections import Counter

import numba
import numpy as np

import FRLab

from FRLab.BooleanLogic import BooleanFunction

from FRLab.FeedbackRegister import FeedbackRegister

from FRLab.Tools.ClockControlled import (
    alternating_step_generator,
    self_shrinking_generator,
    shrinking_generator,
)

from benchmarks import targets
from benchmarks.harness import benchmark, same_every_time

# Registers whose period from the all-ones state is known in closed form:
# 2^n - 1 for a primitive LFSR or MPR, 2^n for a counter, the product of the
# block periods for a CMPR whose blocks are all nonzero, q - 1 for an FCSR
# with 2 a primitive root mod q, from the state 1. A CrossJoin's is checked as
# it was the first time.
_PERIODIC = {
    "fibonacci_23": (lambda: targets.fibonacci(23), "all", 2**23 - 1),
    "galois_23": (lambda: targets.galois_lfsr(23), "all", 2**23 - 1),
    "mpr_23": (lambda: targets.mpr(23), "all", 2**23 - 1),
    "cmpr_23": (lambda: targets.cmpr("cmpr23"), "all", targets.cmpr_period("cmpr23")),
    "tfunction_24": (lambda: targets.tfunction(24), "all", 2**24),
    "crossjoin_23": (lambda: targets.crossjoin(23), "all", None),
    "fcsr_24": (lambda: targets.fcsr(24), "one", targets.fcsr_connection(24) - 1),
}


def _start(fn, which):
    return (1 << fn.size) - 1 if which == "all" else 1


@benchmark("Period of the {kind} register from a fixed state, compiled, by Brent's algorithm.",
           cases={name: {"kind": name} for name in _PERIODIC})
def period_compiled(kind):
    build, which, period = _PERIODIC[kind]
    fn = build()
    reg = FeedbackRegister(_start(fn, which), fn, compile=True)
    if period is None:
        return same_every_time(reg.period)

    def run():
        assert reg.period() == (period, 0)
    return run


@benchmark("Period of the {kind} register, compiled, without Brent's cycle check (safe=False).",
           cases={name: {"kind": name} for name in ("fibonacci_23", "cmpr_23", "tfunction_24")})
def period_compiled_unsafe(kind):
    build, which, period = _PERIODIC[kind]
    fn = build()
    reg = FeedbackRegister(_start(fn, which), fn, compile=True)

    def run():
        assert reg.period(safe=False) == (period, 0)
    return run


# Small registers for the uncompiled path, which runs a Python-level clock per
# state: about 4,000 to 16,000 states each.
_SMALL = {
    "fibonacci_14": (lambda: targets.fibonacci(14), (2**14 - 1, 0)),
    "mpr_14": (lambda: targets.mpr(14), (2**14 - 1, 0)),
    "cmpr_12": (lambda: targets.cmpr("cmpr12"), (targets.cmpr_period("cmpr12"), 0)),
    "tfunction_12": (lambda: targets.tfunction(12), (2**12, 0)),
    "crossjoin_12": (lambda: targets.crossjoin(12), None),
    "fcsr_12": (lambda: targets.fcsr(12), None),
}


@benchmark("Period of the {kind} register, uncompiled: the Python-level clock, state by state.",
           cases={name: {"kind": name} for name in _SMALL})
def period_uncompiled(kind):
    build, expected = _SMALL[kind]
    fn = build()
    reg = FeedbackRegister((1 << fn.size) - 1, fn)
    if expected is None:
        return same_every_time(lambda: reg.period(compiled=False, limit=2**17))

    def run():
        assert reg.period(compiled=False, limit=2**17) == expected
    return run


@benchmark("The cycle structure of the 8-bit CMPR: the period of each of its 256 states, compiled.")
def cycle_structure_cmpr_8():
    cmpr = targets.cmpr("cmpr8")
    cmpr.compile()

    def run():
        periods = Counter(FeedbackRegister(state, cmpr).period() for state in range(256))
        # Every state is on exactly one cycle: the states sum to 256.
        assert sum(count for count in periods.values()) == 256
    return run


# Registers for the clocking benchmarks, each from its all-ones state.
_CLOCKED = {
    "fibonacci_32": lambda: targets.fibonacci(32),
    "cmpr_23": lambda: targets.cmpr("cmpr23"),
    "cmpr_61": lambda: targets.cmpr("cmpr61"),
    "tfunction_32": lambda: targets.tfunction(32),
    "fcsr_24": lambda: targets.fcsr(24),
}


@benchmark("A Python loop over 1,000,000 states of the {kind} register, clocked by compiled code.",
           cases={name: {"kind": name} for name in _CLOCKED})
def run_compiled(kind):
    fn = _CLOCKED[kind]()
    fn.compile()
    start = (1 << fn.size) - 1

    def run():
        count = 0
        for _ in FeedbackRegister(start, fn).run(1_000_000):
            count += 1
        assert count == 1_000_000
    return run


@numba.njit
def _ones_in_cell_0(F, start, clocks):
    # a user's own numba loop: clock through the compiled update into a second
    # buffer, swap, and look at every state without returning to Python
    a = start.copy()
    b = np.empty_like(a)
    total = 0
    for _ in range(clocks):
        F(a, out=b)
        a, b = b, a
        total += a[0]
    return total


@benchmark("A user's @numba.njit loop over 10,000,000 states of the {kind} register: it calls the "
           "compiled update on each state and adds up its cell 0, checked against run().",
           cases={name: {"kind": name} for name in _CLOCKED})
def user_njit_loop(kind):
    fn = _CLOCKED[kind]()
    F = fn.compile()
    start = FeedbackRegister((1 << fn.size) - 1, fn)._state
    # run(n + 1) yields the start and the n states after it; the loop counts those n
    expected = sum(int(reg._state[0]) for reg in FeedbackRegister(start, fn).run(10_000_001)) - int(start[0])

    def run():
        assert _ones_in_cell_0(F, start, 10_000_000) == expected
    return run


@numba.njit
def _keystream(reg, f, n):
    values = np.empty(n, np.uint8)
    for t, r in enumerate(reg.run(n)):
        values[t] = f(r)
    return values


@benchmark("10,000,000 bits of an output (cell 0) of the {kind} register, read by a user's @numba.njit "
           "loop calling the compiled output on each state run yields; compare user_njit_loop.",
           cases={name: {"kind": name} for name in _CLOCKED})
def njit_keystream(kind):
    fn = _CLOCKED[kind]()
    F = fn.compile()
    f = BooleanFunction.from_ANF([[0]]).compile()
    start = FeedbackRegister((1 << fn.size) - 1, fn)._state
    # the loop of user_njit_loop counts cell 0 on the states after each of its
    # clocks: those run yields from the state after the start
    expected = _ones_in_cell_0(F, start, 10_000_000)
    after_start = F(start)

    def run():
        assert int(_keystream(FeedbackRegister(after_start, fn), f, 10_000_000).sum()) == expected
    return run


@FRLab.njit
def _keystream_comprehension(reg, f, n):
    return np.array([f.eval(r) for r in reg.run(n)], dtype=np.uint8)


@benchmark("10,000,000 bits of an output (cell 0) of the {kind} register, as an array comprehension over "
           "run in a user's @FRLab.njit function, the output passed in as a BooleanFunction; compare "
           "njit_keystream, the same bits by a loop into an array.",
           cases={name: {"kind": name} for name in _CLOCKED})
def njit_keystream_comprehension(kind):
    fn = _CLOCKED[kind]()
    F = fn.compile()
    f = BooleanFunction.from_ANF([[0]])
    start = FeedbackRegister((1 << fn.size) - 1, fn)._state
    expected = _ones_in_cell_0(F, start, 10_000_000)
    after_start = F(start)

    def run():
        assert int(_keystream_comprehension(FeedbackRegister(after_start, fn), f, 10_000_000).sum()) == expected
    return run


@FRLab.njit
def _weight(reg, f, n):
    return sum(f.eval(r) for r in reg.run(n))


@benchmark("The ones among 10,000,000 bits of an output (cell 0) of the {kind} register, by sum over a "
           "generator expression in a user's @FRLab.njit function (numba.njit with the pass that compiles "
           "one as a loop); compare njit_register_run, the same count by a loop.",
           cases={name: {"kind": name} for name in _CLOCKED})
def njit_sum_generator(kind):
    fn = _CLOCKED[kind]()
    F = fn.compile()
    f = BooleanFunction.from_ANF([[0]])
    start = FeedbackRegister((1 << fn.size) - 1, fn)._state
    expected = _ones_in_cell_0(F, start, 10_000_000)
    after_start = F(start)

    def run():
        assert _weight(FeedbackRegister(after_start, fn), f, 10_000_000) == expected
    return run


@numba.njit
def _ones_in_cell_0_by_clock(reg, clocks):
    # the same loop with the register itself: clock() and reg[0] inside numba
    total = 0
    for _ in range(clocks):
        reg.clock()
        total += reg[0]
    return total


@numba.njit
def _ones_in_cell_0_by_run(reg, clocks):
    # the same loop written with run(), which yields the start and the states after it
    total = 0
    for r in reg.run(clocks + 1):
        total += r[0]
    return total


@benchmark("A user's @numba.njit loop over 10,000,000 states of the {kind} register, clocking the "
           "register itself with reg.clock() and reading reg[0]; compare user_njit_loop.",
           cases={name: {"kind": name} for name in _CLOCKED})
def njit_register_clock(kind):
    fn = _CLOCKED[kind]()
    fn.compile()
    start = FeedbackRegister((1 << fn.size) - 1, fn)._state
    expected = sum(int(reg._state[0]) for reg in FeedbackRegister(start, fn).run(10_000_001)) - int(start[0])

    def run():
        assert _ones_in_cell_0_by_clock(FeedbackRegister(start, fn), 10_000_000) == expected
    return run


@benchmark("A user's @numba.njit loop over 10,000,000 states of the {kind} register, as "
           "`for r in reg.run(n)` reading r[0]; compare user_njit_loop.",
           cases={name: {"kind": name} for name in _CLOCKED})
def njit_register_run(kind):
    fn = _CLOCKED[kind]()
    fn.compile()
    start = FeedbackRegister((1 << fn.size) - 1, fn)._state
    # run(n + 1) yields the start and the n states after it
    expected = sum(int(reg._state[0]) for reg in FeedbackRegister(start, fn).run(10_000_001))

    def run():
        assert _ones_in_cell_0_by_run(FeedbackRegister(start, fn), 10_000_000) == expected
    return run


def _short_periods_in_python(reg, count, limit):
    found = 0
    for k in range(count):
        reg.set_state(k + 1)
        p = reg.period(limit=limit)
        if p is not None:
            found += p[0]
    return found


# the same loop, compiled by numba: set_state and period() inside it
_short_periods = numba.njit(_short_periods_in_python)


@benchmark("2,000 period searches of at most 1,000 clocks on the {kind} register, from the states "
           "1 to 2,000 set with set_state, in a user's @numba.njit loop; compare short_periods_python.",
           cases={name: {"kind": name} for name in _CLOCKED})
def njit_short_periods(kind):
    fn = _CLOCKED[kind]()
    fn.compile()
    expected = _short_periods_in_python(FeedbackRegister(1, fn), 2000, 1000)

    def run():
        assert _short_periods(FeedbackRegister(1, fn), 2000, 1000) == expected
    return run


@benchmark("The loop of njit_short_periods on the {kind} register, in Python: 2,000 period searches "
           "of at most 1,000 clocks, from the states 1 to 2,000 set with set_state.",
           cases={name: {"kind": name} for name in _CLOCKED})
def short_periods_python(kind):
    fn = _CLOCKED[kind]()
    fn.compile()
    expected = _short_periods_in_python(FeedbackRegister(1, fn), 2000, 1000)

    def run():
        assert _short_periods_in_python(FeedbackRegister(1, fn), 2000, 1000) == expected
    return run


@benchmark("200,000 single compiled clock() calls on the {kind} register: the per-call overhead.",
           cases={name: {"kind": name} for name in ("fibonacci_32", "cmpr_61")})
def clock_calls(kind):
    fn = _CLOCKED[kind]()
    fn.compile()
    start = (1 << fn.size) - 1
    expected = FeedbackRegister(start, fn)
    for _ in expected.run(200_000):
        pass

    def run():
        reg = FeedbackRegister(start, fn)
        for _ in range(200_000):
            reg.clock()
        assert int(reg) == int(expected)
    return run


# Cube sums: 2^16 states of a register, clocked 500 times, with the sum over
# GF(2) of an output x0 + x1 x2 on all of them at every clock, as a cube attack
# sums its output over a cube of 16 variables
_CUBE_REGISTERS = {
    "cube_target_17": targets.cube_target,
    "fibonacci_32": lambda: targets.fibonacci(32),
    "cmpr_61": lambda: targets.cmpr("cmpr61"),
    "tfunction_32": lambda: targets.tfunction(32),
}


def _cube_states(fn):
    return np.random.default_rng(1).integers(0, 2, (1 << 16, fn.size), dtype=np.uint8)


def _cube_sums_by_rows(F, f, states):
    current, successor = states.copy(), np.empty_like(states)
    sums = []
    for _ in range(500):
        sums.append(np.count_nonzero(f(current)) & 1)
        F(current, out=successor)
        current, successor = successor, current
    return sums


@benchmark("500 cube sums over 65,536 states of the {kind} register held by a batch register, bit-sliced "
           "throughout: the output is evaluated on the blocks; compare rows_cube_sum.",
           cases={name: {"kind": name} for name in _CUBE_REGISTERS})
def batch_cube_sum(kind):
    fn = _CUBE_REGISTERS[kind]()
    F = fn.compile()
    f = BooleanFunction.from_ANF([[0], [1, 2]]).compile()
    states = _cube_states(fn)
    expected = _cube_sums_by_rows(F, f, states)

    def run():
        sums = [np.count_nonzero(f(reg)) & 1 for reg in FeedbackRegister(states, fn).run(500)]
        assert sums == expected
    return run


@benchmark("500 cube sums over 65,536 states of the {kind} register, one compiled call per clock on "
           "the states as rows of bytes, each converted to the bit-sliced layout and back.",
           cases={name: {"kind": name} for name in _CUBE_REGISTERS})
def rows_cube_sum(kind):
    fn = _CUBE_REGISTERS[kind]()
    F = fn.compile()
    f = BooleanFunction.from_ANF([[0], [1, 2]]).compile()
    states = _cube_states(fn)
    return same_every_time(lambda: _cube_sums_by_rows(F, f, states))


@numba.njit
def _cube_sums(reg, f, n):
    values = np.empty(len(reg), np.uint8)
    return [f(r, out=values).sum() & 1 for r in reg.run(n)]


@benchmark("500 cube sums over 65,536 states of the {kind} register, summed by a user's @numba.njit "
           "loop over a batch register; compare batch_cube_sum, the same loop in Python.",
           cases={name: {"kind": name} for name in _CUBE_REGISTERS})
def njit_cube_sum(kind):
    fn = _CUBE_REGISTERS[kind]()
    F = fn.compile()
    f = BooleanFunction.from_ANF([[0], [1, 2]]).compile()
    states = _cube_states(fn)
    expected = _cube_sums_by_rows(F, f, states)

    def run():
        assert _cube_sums(FeedbackRegister(states, fn), f, 500) == expected
    return run


@numba.njit
def _keystreams(reg, f, n):
    values = np.empty((n, len(reg)), np.uint8)
    for t, r in enumerate(reg.run(n)):
        f(r, out=values[t])
    return values


@benchmark("The keystreams of 500 bits from 65,536 states of the {kind} register, a byte per value, "
           "written by a user's @numba.njit loop over a batch register, checked by their sums.",
           cases={name: {"kind": name} for name in _CUBE_REGISTERS})
def njit_batch_keystream(kind):
    fn = _CUBE_REGISTERS[kind]()
    F = fn.compile()
    f = BooleanFunction.from_ANF([[0], [1, 2]]).compile()
    states = _cube_states(fn)
    expected = _cube_sums_by_rows(F, f, states)

    def run():
        values = _keystreams(FeedbackRegister(states, fn), f, 500)
        assert values.shape == (500, len(states))
        assert np.bitwise_xor.reduce(values, axis=1).tolist() == expected
    return run


# A batch of one group's worth of states, 512 on a processor with AVX-512:
# few enough that a clock costs about what a Python call does
def _group_states(fn):
    return np.random.default_rng(1).integers(0, 2, (512, fn.size), dtype=np.uint8)


@numba.njit
def _weight_of_cell_0_over_batch_run(reg, clocks):
    total = 0
    for r in reg.run(clocks):
        for j in range(len(r)):
            total += r[j, 0]
    return total


@benchmark("A user's @numba.njit loop over 20,000 clocks of a batch register of 512 states of the "
           "{kind} register, summing cell 0 of every state; compare batch_run_small.",
           cases={name: {"kind": name} for name in _CUBE_REGISTERS})
def njit_batch_run(kind):
    fn = _CUBE_REGISTERS[kind]()
    fn.compile()
    states = _group_states(fn)
    expected = sum(int(reg._state[:, 0].sum()) for reg in FeedbackRegister(states, fn).run(20_000))

    def run():
        assert _weight_of_cell_0_over_batch_run(FeedbackRegister(states, fn), 20_000) == expected
    return run


@benchmark("A Python loop over 20,000 clocks of a batch register of 512 states of the {kind} register, "
           "`for r in reg.run(n)`, reading the states at the end; compare njit_batch_run.",
           cases={name: {"kind": name} for name in _CUBE_REGISTERS})
def batch_run_small(kind):
    fn = _CUBE_REGISTERS[kind]()
    fn.compile()
    states = _group_states(fn)

    def compute():
        reg = FeedbackRegister(states, fn)
        for _ in reg.run(20_000):
            pass
        return np.asarray(reg._state).tobytes()
    return same_every_time(compute)


@benchmark("2,000 uncompiled clocks of the {kind} register, checked against the compiled path.",
           cases={name: {"kind": name} for name in _CLOCKED})
def run_uncompiled(kind):
    fn = _CLOCKED[kind]()
    fn.compile()
    start = (1 << fn.size) - 1
    expected = [int(r) for r in FeedbackRegister(start, fn).run(2000)][-1]

    def run():
        # run() yields the register itself, which it clocks again after the
        # last yield, so the state is read inside the loop.
        last = None
        for state in FeedbackRegister(start, fn).run(2000, compiled=False):
            last = int(state)
        assert last == expected
    return run


@benchmark("500 steps backwards through the 23-bit CMPR with reverse_clock, checked by clocking forward.")
def reverse_clock_cmpr_23():
    cmpr = targets.cmpr("cmpr23")
    cmpr.compile()
    start = FeedbackRegister((1 << cmpr.size) - 1, cmpr)
    for _ in start.run(500):
        pass
    end = [int(b) for b in start._state]

    def run():
        state = end
        for _ in range(500):
            state = cmpr.reverse_clock(state)
        assert int(FeedbackRegister([int(b) for b in state], cmpr)) == (1 << cmpr.size) - 1
    return run


def _lfsr_bits(size: int, count: int) -> list[int]:
    fn = targets.fibonacci(size)
    fn.compile()
    return [int(r[0]) for r in FeedbackRegister(1, fn).run(count)]


@benchmark("The {kind} clock-controlled generator on 2,000,000 bits of LFSR output.",
           cases={"shrinking": {"kind": "shrinking"}, "self_shrinking": {"kind": "self_shrinking"},
                  "alternating_step": {"kind": "alternating_step"}})
def clock_controlled(kind):
    a, b, c = _lfsr_bits(17, 2_000_000), _lfsr_bits(19, 2_000_000), _lfsr_bits(23, 2_000_000)
    if kind == "shrinking":
        return same_every_time(lambda: sum(shrinking_generator(a, b)))
    if kind == "self_shrinking":
        return same_every_time(lambda: sum(self_shrinking_generator(c)))
    return same_every_time(lambda: sum(alternating_step_generator(a, b, c)))
