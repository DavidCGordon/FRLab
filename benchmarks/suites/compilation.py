"""Compiling a feedback function's update to machine code with numba."""
from FRLab.FeedbackRegister import FeedbackRegister

from benchmarks.harness import benchmark
from benchmarks.targets import cmpr23


@benchmark("Build the 23-bit CMPR, compile its update with numba, and clock it once.")
def cmpr_build_and_compile():
    expected = FeedbackRegister(12345, cmpr23())
    expected.clock(compiled=False)

    def run():
        # A fresh register every time: compile() keeps the compiled update on
        # the feedback function, so reusing one would time a cache hit.
        cmpr = cmpr23()
        cmpr.compile()
        reg = FeedbackRegister(12345, cmpr)
        reg.clock()
        assert int(reg) == int(expected)
    return run
