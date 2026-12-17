"""Register synthesis: recovering a register from its output, linear
(Berlekamp-Massey), nonlinear and 2-adic (FCSR)."""
import random

import numpy as np

from FRLab.FeedbackFunctions import FCSR, Fibonacci, Galois
from FRLab.FeedbackRegister import FeedbackRegister

from FRLab.Tools.RegisterSynthesis.fcsrSynthesis import BM_FCSR
from FRLab.Tools.RegisterSynthesis.lfsrSynthesis import (
    berlekamp_massey,
    berlekamp_massey_iterator,
)
from FRLab.Tools.RegisterSynthesis.nlfsrSynthesis import BM_NL

from benchmarks import targets
from benchmarks.harness import benchmark, same_every_time


def _output(
    fn,
    count: int,
    bit: int = 0
) -> list[int]:
    fn.compile()
    return [int(r[bit]) for r in FeedbackRegister((1 << fn.size) - 1, fn).run(count)]


def _random_bits(count: int) -> list[int]:
    rng = random.Random(10)
    return [rng.randint(0, 1) for _ in range(count)]


# each source: what the description calls it, and how to make `count` bits
_SOURCES = {
    "fibonacci_23": ("a 23-bit primitive LFSR's output", lambda n: _output(targets.fibonacci(23), n)),
    "cmpr_8": ("the 8-bit CMPR's output", lambda n: _output(targets.cmpr("cmpr8"), n)),
    "cmpr_23": ("the 23-bit CMPR's output", lambda n: _output(targets.cmpr("cmpr23"), n)),
    "tfunction_bit_12": ("bit 12 of the 20-bit T-function", lambda n: _output(targets.tfunction(20), n, 12)),
    "crossjoin_12": ("a 12-bit CrossJoin's output", lambda n: _output(targets.crossjoin(12), n)),
    "fcsr_16": ("a 16-bit FCSR's output", lambda n: _output(targets.fcsr(16), n)),
    "fcsr_24": ("a 24-bit FCSR's output", lambda n: _output(targets.fcsr(24), n)),
    "random": ("seeded random bits", _random_bits),
}


def _cases(lengths: dict[str, int]) -> dict[str, dict]:
    return {
        name: {"name": name, "source": _SOURCES[name][0], "length": length}
        for name, length in lengths.items()
    }


@benchmark("Berlekamp-Massey on {length:,} bits of {source}.",
           cases=_cases({"fibonacci_23": 2_000_000, "cmpr_23": 200_000, "tfunction_bit_12": 100_000,
                         "random": 30_000}))
def berlekamp_massey_on(name, source, length):
    sequence = _SOURCES[name][1](length)
    if name == "fibonacci_23":
        def run():
            # an m-sequence of a degree-23 primitive polynomial has linear complexity 23
            assert berlekamp_massey(sequence)[0] == 23
        return run

    return same_every_time(lambda: berlekamp_massey(sequence)[0])


# several sequences fitted together: bit 0 of a register from 512 random
# states; the joint relation is the minimal polynomial of the span of the
# register's bit-0 sequences, whatever the states, when one of them is full
_JOINT_SOURCES = {
    "cmpr_12": (lambda: targets.cmpr("cmpr12"), 4_000),
    "cmpr_23": (lambda: targets.cmpr("cmpr23"), 4_000),
}


@benchmark("Berlekamp-Massey fitting 512 sequences of {length:,} bits of the {name} register's bit 0, "
           "from random states, together; compare berlekamp_massey_rows_alone.",
           cases={name: {"name": name, "length": length} for name, (_, length) in _JOINT_SOURCES.items()})
def berlekamp_massey_joint(name, length):
    fn = _JOINT_SOURCES[name][0]()
    fn.compile()
    states = np.random.default_rng(11).integers(0, 2, (512, fn.size), dtype=np.uint8)
    sequences = np.array([r._state[:, 0] for r in FeedbackRegister(states, fn).run(length)]).T.copy()
    return same_every_time(lambda: berlekamp_massey(sequences)[0])


@benchmark("Berlekamp-Massey on each of the 512 sequences of berlekamp_massey_joint[{name}] in turn, "
           "one call each: the work the joint fit does together.",
           cases={name: {"name": name, "length": length} for name, (_, length) in _JOINT_SOURCES.items()})
def berlekamp_massey_rows_alone(name, length):
    fn = _JOINT_SOURCES[name][0]()
    fn.compile()
    states = np.random.default_rng(11).integers(0, 2, (512, fn.size), dtype=np.uint8)
    sequences = np.array([r._state[:, 0] for r in FeedbackRegister(states, fn).run(length)]).T.copy()
    return same_every_time(lambda: [berlekamp_massey(row)[0] for row in sequences])


@benchmark("Berlekamp-Massey restricted to bijective registers, on 10,000 bits of the 12-bit CMPR.")
def berlekamp_massey_bijective():
    # the bijective fit eliminates afresh at every length (lfsrSynthesis.py),
    # so its cost grows with the length it ends at, 33 here; the next
    # benchmark ends at 1,001
    cmpr = targets.cmpr("cmpr12")
    sequence = _output(cmpr, 10_000)
    return same_every_time(lambda: berlekamp_massey(sequence, bijective=True)[0])


@benchmark("Berlekamp-Massey restricted to bijective registers, on 2,000 bits of the 23-bit CMPR, "
           "whose shortest bijective fit there has length 1,001.")
def berlekamp_massey_bijective_long():
    sequence = _SOURCES["cmpr_23"][1](2_000)

    def run():
        assert berlekamp_massey(sequence, bijective=True)[0] == 1001
    return run


@benchmark("Streaming Berlekamp-Massey over 200,000 bits of the 23-bit CMPR, a yield every 1,000.")
def berlekamp_massey_streaming():
    sequence = _SOURCES["cmpr_23"][1](200_000)
    return same_every_time(
        lambda: [step[0] for step in berlekamp_massey_iterator(sequence, yield_rate=1000)][-1]
    )


@benchmark("Nonlinear synthesis (BM_NL) on {length:,} bits of {source}.",
           cases=_cases({"cmpr_8": 400, "crossjoin_12": 600, "random": 300}))
def nonlinear_synthesis(name, source, length):
    sequence = _SOURCES[name][1](length)
    return same_every_time(lambda: BM_NL(sequence)[0])


@benchmark("Invert the bijective nonlinear Fibonacci register fitted to {length:,} seeded random bits "
           "({width} bits wide), checked by running it 8 steps backwards.",
           cases={"random_800": {"length": 800, "width": 18}, "random_3000": {"length": 3_000, "width": 23}})
def invert_nonlinear(length, width):
    sequence = _random_bits(length)
    _, register = Fibonacci.from_seq(sequence, nonlinear=True, bijective=True)
    assert register.size == width
    T = length - width

    def run():
        # inverting twice restores the forward register for the next repetition
        register.invert()
        backwards = [int(r[0]) for r in FeedbackRegister(sequence[T:], register).run(8, compiled=False)]
        register.invert()
        assert backwards == sequence[T:T - 8:-1]
    return run


@benchmark("2-adic synthesis (BM_FCSR) on {length:,} bits of {source}.",
           cases=_cases({"fcsr_16": 8_000, "fcsr_24": 8_000, "random": 3_000}))
def fcsr_synthesis(name, source, length):
    sequence = _SOURCES[name][1](length)
    return same_every_time(lambda: BM_FCSR(sequence)[0])


@benchmark("{kind}.from_seq on {length:,} output bits, checked by regenerating them.",
           cases={"fibonacci": {"kind": "Fibonacci", "length": 2_000},
                  "galois": {"kind": "Galois", "length": 2_000},
                  "fcsr": {"kind": "FCSR", "length": 400}})
def from_seq(kind, length):
    cls = {"Fibonacci": Fibonacci, "Galois": Galois, "FCSR": FCSR}[kind]
    sequence = _SOURCES["fcsr_16" if kind == "FCSR" else "cmpr_8"][1](length)

    def run():
        seed, register = cls.from_seq(sequence)
        regenerated = [int(r[0]) for r in FeedbackRegister(seed, register).run(length, compiled=False)]
        assert regenerated == sequence
    return run
