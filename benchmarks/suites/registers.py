"""Simulation: finding periods and clocking registers, compiled and uncompiled."""
from FRLab.FeedbackFunctions import Fibonacci
from FRLab.FeedbackRegister import FeedbackRegister

from benchmarks.harness import benchmark
from benchmarks.targets import CMPR23_PERIOD, cmpr23, poly


@benchmark("Period of a 23-bit primitive LFSR (2^23 - 1 = 8,388,607 states), compiled.")
def lfsr_period_compiled():
    reg = FeedbackRegister(1, Fibonacci(23, poly(23, [5])), compile=True)

    def run():
        assert reg.period() == (2**23 - 1, 0)
    return run


@benchmark("Period of a 14-bit primitive LFSR (16,383 states), uncompiled.")
def lfsr_period_uncompiled():
    reg = FeedbackRegister(1, Fibonacci(14, poly(14, [1, 6, 10])))

    def run():
        assert reg.period(compiled=False, limit=2**15) == (2**14 - 1, 0)
    return run


@benchmark("Period of a chained 23-bit CMPR(M11, M7, M5) (8,059,039 states), compiled.")
def cmpr_period_compiled():
    reg = FeedbackRegister(12345, cmpr23(), compile=True)

    def run():
        assert reg.period() == (CMPR23_PERIOD, 0)
    return run


@benchmark("A Python loop over 2,000,000 states of the 23-bit CMPR, clocked by compiled code.")
def cmpr_run_compiled():
    cmpr = cmpr23()
    cmpr.compile()

    def run():
        count = 0
        for _ in FeedbackRegister(12345, cmpr).run(2_000_000):
            count += 1
        assert count == 2_000_000
    return run


@benchmark("2,000 clocks of the 23-bit CMPR, uncompiled, checked against the compiled path.")
def cmpr_run_uncompiled():
    cmpr = cmpr23()
    cmpr.compile()
    expected = [int(r) for r in FeedbackRegister(12345, cmpr).run(2000)][-1]

    def run():
        # run() yields the register itself, which it clocks again after the
        # last yield, so the state is read inside the loop.
        last = None
        for state in FeedbackRegister(12345, cmpr).run(2000, compiled=False):
            last = int(state)
        assert last == expected
    return run
