"""The benchmarks: one per workload a user of the library runs.

Each function below builds its inputs and returns the function that is timed;
`@benchmark` registers it as ``group.function_name``. The timed function checks
its result, so a benchmark cannot get faster by getting wrong.

The sizes are chosen so that one repetition takes between about 20 ms and a
few seconds on a CI runner: long enough that timer resolution and per-call
overhead do not matter, short enough that the budget holds many repetitions.

A benchmark's name, and what its timed function does, are what make its
numbers comparable from one release to the next. Change one only on purpose,
and then rename it, so that a comparison never sets two different workloads
side by side.
"""
import random

import numpy as np

from FRLab.BooleanLogic import AND, VAR, XOR, BooleanFunction
from FRLab.BooleanLogic.ChainingGeneration.Templates import arman_template

from FRLab.FeedbackFunctions import CMPR, MPR, Fibonacci
from FRLab.FeedbackRegister import FeedbackRegister

from FRLab.Tools.RegisterSynthesis.lfsrSynthesis import berlekamp_massey

from FRLab.Cryptanalysis.Attacks.cube_attacks import (
    access_fns,
    cmpr_cube_attack_offline,
    cube_attack_online,
)
from FRLab.Cryptanalysis.Attacks.fast_algebraic_attack import FAA_offline, FAA_online
from FRLab.Cryptanalysis.Attacks.naive_algebraic_attack import NAA_offline, NAA_online
from FRLab.Cryptanalysis.Attacks.reduced_algebraic_attack import RAA_offline, RAA_online
from FRLab.Cryptanalysis.Components.Annihilators.SparseAnnihilator import annihilators

from benchmarks.harness import benchmark

# ── the registers ────────────────────────────────────────────────────────────


def _poly(degree: int, taps: list[int]) -> list[int]:
    """Coefficients of x^degree + (the taps) + 1.

    Every polynomial passed here is primitive, and so is its reciprocal, so
    the result is primitive whichever end of the list a constructor reads as
    the constant term.
    """
    coefficients = [0] * (degree + 1)
    for k in (0, degree, *taps):
        coefficients[k] = 1
    return coefficients


def _cmpr23() -> CMPR:
    """CMPR(M11, M7, M5) with seeded arman chaining: 23 bits.

    The block periods 2^11 - 1, 2^7 - 1 and 2^5 - 1 (2047, 127, 31) are
    pairwise coprime, and every state the benchmarks start from lies on a
    cycle of length their product, 8,059,039.
    """
    random.seed(1)
    np.random.seed(1)
    cmpr = CMPR([MPR(11, _poly(11, [2])), MPR(7, _poly(7, [1])), MPR(5, _poly(5, [2]))])
    cmpr.generate_chaining(template=arman_template(max_and=2))
    return cmpr


def _cmpr28() -> CMPR:
    """CMPR(M13, M7, M5, M3) with seeded arman chaining of up to cubic terms."""
    random.seed(1)
    np.random.seed(1)
    cmpr = CMPR([MPR(13, _poly(13, [1, 3, 4])), MPR(7, _poly(7, [1])),
                 MPR(5, _poly(5, [2])), MPR(3, _poly(3, [1]))])
    cmpr.generate_chaining(template=arman_template(max_and=3))
    return cmpr


def _attack_target() -> tuple[CMPR, BooleanFunction]:
    """The 8-bit CMPR(M5, M3) and output f = x0 x1 + x2 of the attack tests."""
    random.seed(1)
    np.random.seed(1)
    cmpr = CMPR([MPR(5, [1, 0, 1, 0, 0, 1], [1, 1, 0, 0, 1]), MPR(3, [1, 1, 0, 1], [1, 0, 1])])
    cmpr.generate_chaining(template=arman_template(max_and=2))
    return cmpr, XOR(AND(VAR(0), VAR(1)), VAR(2))


def _cube_target() -> CMPR:
    """Arman's 17-bit CMPR(M7, M5, M3, M2) of the cube-attack tests, whose
    chaining reaches across blocks so that cubes over some blocks say
    something about the others."""
    cmpr = CMPR([
        MPR(7, [1, 1, 0, 0, 0, 0, 0, 1], [1, 0, 0, 0, 0, 1, 0]),
        MPR(5, [1, 0, 1, 0, 0, 1], [1, 1, 0, 0, 1]),
        MPR(3, [1, 1, 0, 1], [1, 0, 1]),
        MPR(2, [1, 1, 1], [1, 1]),
    ])
    cmpr[0].add_arguments(BooleanFunction.from_ANF([True, [6], [2, 3, 7, 13]]))
    cmpr[1].add_arguments(BooleanFunction.from_ANF([[2], [3], [4, 9, 11, 14]]))
    cmpr[2].add_arguments(BooleanFunction.from_ANF([True, [10], [5, 7, 11, 15]]))
    cmpr[3].add_arguments(BooleanFunction.from_ANF([[5], [7], [8, 9, 14, 15]]))
    cmpr[4].add_arguments(BooleanFunction.from_ANF([[11], [13], [6, 7, 10, 16]]))
    cmpr[5].add_arguments(BooleanFunction.from_ANF([True, [14], [10, 11, 12, 13]]))
    cmpr[7].add_arguments(BooleanFunction.from_ANF([[10], [15], [11, 12, 13, 14]]))
    cmpr[8].add_arguments(BooleanFunction.from_ANF([True, [10], [11, 12, 14, 16]]))
    cmpr[9].add_arguments(BooleanFunction.from_ANF([[11], [12], [13, 14, 15, 16]]))
    return cmpr


# ── registers ────────────────────────────────────────────────────────────────

@benchmark("registers", "Period of a 23-bit primitive LFSR (2^23 - 1 = 8,388,607 states), compiled.")
def lfsr_period_compiled():
    reg = FeedbackRegister(1, Fibonacci(23, _poly(23, [5])), compile=True)

    def run():
        assert reg.period() == (2**23 - 1, 0)
    return run


@benchmark("registers", "Period of a 14-bit primitive LFSR (16,383 states), uncompiled.")
def lfsr_period_uncompiled():
    reg = FeedbackRegister(1, Fibonacci(14, _poly(14, [1, 6, 10])))

    def run():
        assert reg.period(compiled=False, limit=2**15) == (2**14 - 1, 0)
    return run


@benchmark("registers", "Period of a chained 23-bit CMPR(M11, M7, M5) (8,059,039 states), compiled.")
def cmpr_period_compiled():
    reg = FeedbackRegister(12345, _cmpr23(), compile=True)

    def run():
        assert reg.period() == (2047 * 127 * 31, 0)
    return run


@benchmark("registers", "A Python loop over 2,000,000 states of the 23-bit CMPR, clocked by compiled code.")
def cmpr_run_compiled():
    cmpr = _cmpr23()
    cmpr.compile()

    def run():
        count = 0
        for _ in FeedbackRegister(12345, cmpr).run(2_000_000):
            count += 1
        assert count == 2_000_000
    return run


@benchmark("registers", "2,000 clocks of the 23-bit CMPR, uncompiled, checked against the compiled path.")
def cmpr_run_uncompiled():
    cmpr = _cmpr23()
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


# ── compilation ──────────────────────────────────────────────────────────────

@benchmark("compilation", "Build the 23-bit CMPR, compile its update with numba, and clock it once.")
def cmpr_build_and_compile():
    expected = FeedbackRegister(12345, _cmpr23())
    expected.clock(compiled=False)

    def run():
        cmpr = _cmpr23()
        cmpr.compile()
        reg = FeedbackRegister(12345, cmpr)
        reg.clock()
        assert int(reg) == int(expected)
    return run


# ── Boolean functions ────────────────────────────────────────────────────────

@benchmark("boolean", "Generate the optimized Python update of the 28-bit CMPR, 50 times.")
def generate_python_optimized():
    cmpr = _cmpr28()
    expected = cmpr.generate_python(optimize=True)

    def run():
        for _ in range(50):
            optimized = cmpr.generate_python(optimize=True)
        assert optimized == expected
    return run


@benchmark("boolean", "Equations of 8 outputs of the 23-bit CMPR, by composing the update and "
                      "translating to ANF; each checked against a simulated keystream.")
def anf_equations():
    cmpr = _cmpr23()
    output = XOR(AND(VAR(0), VAR(1)), VAR(2), AND(VAR(12), VAR(20)))
    secret = FeedbackRegister(0b10110011100011110000111, cmpr)
    bits = [int(b) for b in secret._state]
    keystream = [int(output.eval(r._state)) for r in secret.copy().run(8, compiled=False)]

    def run():
        state = [VAR(i) for i in range(cmpr.size)]
        for t in range(8):
            equation = output.compose(state).translate_ANF()
            assert int(equation.eval(bits)) == keystream[t]
            state = [f.compose(state).translate_ANF() for f in cmpr.fn_list]
    return run


@benchmark("boolean", "The lowest-degree annihilator pairs of a seeded random 8-variable Boolean function.")
def annihilators_8_vars():
    rng = random.Random(3)
    terms = [sorted(rng.sample(range(8), rng.randint(1, 4))) for _ in range(20)]
    f = BooleanFunction.from_ANF(terms)
    expected = annihilators(f)[0]

    def run():
        assert annihilators(f)[0] == expected
    return run


# ── synthesis ────────────────────────────────────────────────────────────────

@benchmark("synthesis", "Berlekamp-Massey on 200,000 output bits of the 23-bit CMPR.")
def berlekamp_massey_200k():
    cmpr = _cmpr23()
    cmpr.compile()
    sequence = [int(r[0]) for r in FeedbackRegister(12345, cmpr).run(200_000)]
    expected = berlekamp_massey(sequence)[0]

    def run():
        assert berlekamp_massey(sequence)[0] == expected
    return run


# ── root counting ────────────────────────────────────────────────────────────

@benchmark("root_counting", "Build the 28-bit CMPR, then its monomial profiles and the "
                            "linear-complexity bounds of every bit.")
def profiles_and_lc_bounds():
    def run():
        cmpr = _cmpr28()
        assert len(cmpr.monomial_profiles()) == cmpr.size
        for bit in range(cmpr.size):
            low, high = cmpr.estimate_LC(bit)
            assert low <= high
    return run


# ── serialization ────────────────────────────────────────────────────────────

@benchmark("serialization", "JSON round trip of the 28-bit CMPR, 100 times.")
def json_round_trip():
    cmpr = _cmpr28()
    expected = cmpr.generate_python()

    def run():
        for _ in range(100):
            copy = CMPR.from_JSON(cmpr.to_JSON())
        assert copy.generate_python() == expected
    return run


# ── attacks ──────────────────────────────────────────────────────────────────
# Each runs both offline paths -- with monomial profiles and without -- then
# the online phase on a keystream from a secret state, with the default store
# and solver, and checks that the state it recovers is the secret.

_TIME_LIMIT = 120


def _attack(cmpr, f, offline):
    """Time both offline paths of an attack, each followed by its online phase.

    ``offline(**path)`` runs the attack's offline phase on the path's keyword
    arguments; the online phase is the attack's default.
    """
    secret = FeedbackRegister(42, cmpr)
    state = [int(b) for b in secret._state]

    def keystream(length):
        return np.array([int(f.eval(r._state)) for r in secret.copy().run(length, compiled=False)],
                        dtype=np.uint8)

    def run():
        for path in ({"monomial_profiles": cmpr.monomial_profiles(), "variable_blocks": cmpr.blocks}, {}):
            # FAA's path without profiles draws from random.
            random.seed(1)
            attack_data, online = offline(**path)
            recovered = online(cmpr, f, keystream(attack_data.keystream_needed), attack_data)
            assert [int(b) for b in np.asarray(recovered).ravel()] == state
    return run


@benchmark("attacks", "Naive algebraic attack (NAA) on an 8-bit CMPR, both offline paths, LU solver.")
def naa():
    cmpr, f = _attack_target()
    return _attack(cmpr, f, lambda **path: (NAA_offline(cmpr, f, 0, _TIME_LIMIT, **path), NAA_online))


@benchmark("attacks", "Reduced algebraic attack (RAA) on an 8-bit CMPR with f's best annihilator pair, "
                      "both offline paths.")
def raa():
    cmpr, f = _attack_target()
    _degrees, basis = annihilators(f)
    g, h = basis[0], AND(f, basis[0]).translate_ANF()
    return _attack(cmpr, f, lambda **path: (RAA_offline(cmpr, g, h, 0, 4, _TIME_LIMIT, **path), RAA_online))


@benchmark("attacks", "Fast algebraic attack (FAA) on an 8-bit CMPR with g = x0 and h = f g, "
                      "both offline paths.")
def faa():
    cmpr, f = _attack_target()
    g, h = VAR(0), AND(f, VAR(0)).translate_ANF()
    return _attack(cmpr, f, lambda **path: (FAA_offline(cmpr, g, h, 0, 4, _TIME_LIMIT, **path), FAA_online))


def _cube(tweakable: list[int], max_degree: int | None):
    cmpr = _cube_target()
    register = FeedbackRegister(12345, cmpr)
    secret = [int(b) for b in register._state]
    access_fn, sim_fn, test_fn = access_fns(register, VAR(0), tweakable, init_rounds=100)
    known = {bit: secret[bit] for bit in tweakable}

    def attack():
        attack_data = cmpr_cube_attack_offline(cmpr, VAR(0), sim_fn, tweakable, known,
                                               max_degree=max_degree, time_limit=_TIME_LIMIT)
        recovered = cube_attack_online(cmpr, VAR(0), access_fn, test_fn, attack_data)
        assert [int(b) for b in recovered] == secret
    return attack


@benchmark("attacks", "Cube attack on a 17-bit CMPR with linear superpolys: cubes alone, then "
                      "cubes and guessing, 4 times each.")
def cube_linear():
    attacks = [_cube(list(range(10)), 1), _cube(list(range(2, 10)), 1)]

    def run():
        # One pass takes about 12 ms; four keep a repetition well above the
        # per-call noise.
        for _ in range(4):
            for attack in attacks:
                attack()
    return run


@benchmark("attacks", "Cube attack on a 17-bit CMPR tweaking its driving block, whose superpolys "
                      "are nonlinear.", slow=True)
def cube_nonlinear():
    return _cube(list(range(10, 17)), None)
