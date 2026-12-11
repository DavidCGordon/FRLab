"""Attacks: algebraic attacks (NAA, RAA, FAA) and cube attacks, end to end.

The algebraic attacks each run both offline paths -- with monomial profiles
and without -- then the online phase on a keystream from a secret state, with
the default store and solver, and check that the state they recover is the
secret. The cube attacks run their offline and online phases and check the
same.
"""
import random

import numpy as np

from FRLab.BooleanLogic import AND, VAR

from FRLab.FeedbackRegister import FeedbackRegister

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
from benchmarks.targets import attack_target, cube_target

_TIME_LIMIT = 120


def _attack(cmpr, f, offline):
    """Time both offline paths of an attack, each followed by its online phase.

    ``offline(**path)`` runs the attack's offline phase on the path's keyword
    arguments, and returns its attack data and the online phase to run.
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


@benchmark("Naive algebraic attack (NAA) on an 8-bit CMPR, both offline paths, LU solver.")
def naa():
    cmpr, f = attack_target()
    return _attack(cmpr, f, lambda **path: (NAA_offline(cmpr, f, 0, _TIME_LIMIT, **path), NAA_online))


@benchmark("Reduced algebraic attack (RAA) on an 8-bit CMPR with f's best annihilator pair, "
           "both offline paths.")
def raa():
    cmpr, f = attack_target()
    _degrees, basis = annihilators(f)
    g, h = basis[0], AND(f, basis[0]).translate_ANF()
    return _attack(cmpr, f, lambda **path: (RAA_offline(cmpr, g, h, 0, 4, _TIME_LIMIT, **path), RAA_online))


@benchmark("Fast algebraic attack (FAA) on an 8-bit CMPR with g = x0 and h = f g, "
           "both offline paths.")
def faa():
    cmpr, f = attack_target()
    g, h = VAR(0), AND(f, VAR(0)).translate_ANF()
    return _attack(cmpr, f, lambda **path: (FAA_offline(cmpr, g, h, 0, 4, _TIME_LIMIT, **path), FAA_online))


def _cube(tweakable: list[int], max_degree: int | None):
    """One cube attack on `cube_target`, with ``tweakable`` as the public IV."""
    cmpr = cube_target()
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


@benchmark("Cube attack on a 17-bit CMPR with linear superpolys: cubes alone, then "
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


@benchmark("Cube attack on a 17-bit CMPR tweaking its driving block, whose superpolys "
           "are nonlinear.", slow=True)
def cube_nonlinear():
    return _cube(list(range(10, 17)), None)
