"""Compiling a feedback function's update to machine code with numba, for each
kind of register, and with and without the logic optimization compile() does
first."""
from FRLab.FeedbackFunctions import FeedbackFunction
from FRLab.FeedbackRegister import FeedbackRegister

from benchmarks import targets
from benchmarks.harness import benchmark

_BUILDERS = {
    "fibonacci_64": lambda: targets.fibonacci(64),
    "galois_64": lambda: targets.galois_lfsr(64),
    "cmpr_23": lambda: targets.cmpr("cmpr23"),
    "cmpr_61": lambda: targets.cmpr("cmpr61"),
    "cmpr_28_cubic": lambda: targets.cmpr("cmpr28", max_and=3),
    "tfunction_32": lambda: targets.tfunction(32),
    "crossjoin_31": lambda: targets.crossjoin(31),
    "fcsr_24": lambda: targets.fcsr(24),
}


@benchmark("Build the {kind} register, compile its update with numba (optimize={optimize}), "
           "and clock it once, checked against the uncompiled clock.",
           cases={**{name: {"kind": name, "optimize": True} for name in _BUILDERS},
                  **{f"{name}_unoptimized": {"kind": name, "optimize": False}
                     for name in ("cmpr_61", "cmpr_28_cubic", "tfunction_32")}})
def build_and_compile(kind, optimize):
    build = _BUILDERS[kind]
    reference = build()
    start = (1 << reference.size) - 1
    expected = FeedbackRegister(start, reference)
    expected.clock(compiled=False)

    def run():
        # A fresh register every time: compile() keeps the compiled update on
        # the feedback function, so reusing one would time a cache hit.
        fn = build()
        fn.compile(optimize=optimize)
        reg = FeedbackRegister(start, fn)
        reg.clock()
        assert int(reg) == int(expected)
    return run


@benchmark("Compile an update unrolled 4 clocks deep (the 8-bit CMPR composed with itself), "
           "and clock it once, checked against 4 clocks of the original.")
def unrolled_update():
    base = targets.cmpr("cmpr8")
    start = 0b10100101
    expected = FeedbackRegister(start, base)
    for _ in range(4):
        expected.clock(compiled=False)
    *_, unrolled = base.iterator(4)

    def run():
        fn = FeedbackFunction([f.copy() for f in unrolled])
        fn.compile()
        reg = FeedbackRegister(start, fn)
        reg.clock()
        assert int(reg) == int(expected)
    return run
