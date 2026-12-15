"""Attacks: algebraic attacks (NAA, RAA, FAA) and cube attacks, end to end,
with each documented store and solver.

The algebraic attacks each run both offline paths -- with monomial profiles
and without -- then the online phase on a keystream from a secret state, and
check that the state they recover is the secret. The cube attacks run their
offline and online phases and check the same. The pairings are the ones
docs/architecture/cryptanalysis/Attack_Compatibilities.md documents.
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
from FRLab.Cryptanalysis.Components.EquationSolving.GaussElim import GaussElimSolver
from FRLab.Cryptanalysis.Components.EquationSolving.Grob_Solver import GrobnerSolver
from FRLab.Cryptanalysis.Components.EquationSolving.LU_Solver import LUSolver
from FRLab.Cryptanalysis.Components.EquationSolving.SplitGrob_Solver import (
    SplitGrobnerSolver,
)
from FRLab.Cryptanalysis.Components.EquationStores.GrobnerEqStore import GroebnerEqStore

from benchmarks import targets
from benchmarks.harness import benchmark

_TIME_LIMIT = 120

# the online store and solver of each pairing, made fresh for every attack
_ONLINE = {
    "lu": dict,
    "gauss": lambda: {"solver": GaussElimSolver()},
    "groebner": lambda: {"solver": GrobnerSolver(), "online_store": GroebnerEqStore(simplify_mode=None)},
    "split_groebner": lambda: {
        "solver": SplitGrobnerSolver(), "online_store": GroebnerEqStore(simplify_mode=None)
    },
}


def _attack(cmpr, f, offline, online, online_kwargs):
    """Time both offline paths of an attack, each followed by its online phase.

    ``offline(**path)`` runs the attack's offline phase on the path's keyword
    arguments; ``online_kwargs()`` gives the online phase's store and solver.
    """
    secret = FeedbackRegister(42, cmpr)
    state = [int(b) for b in secret._state]

    def keystream(length):
        return np.array(
            [int(f.eval(r._state)) for r in secret.copy().run(length, compiled=False)],
            dtype=np.uint8
        )

    def run():
        for path in ({"monomial_profiles": cmpr.monomial_profiles(), "variable_blocks": cmpr.blocks}, {}):
            # FAA's path without profiles draws from random
            random.seed(1)
            attack_data = offline(**path)
            recovered = online(
                cmpr, f, keystream(attack_data.keystream_needed), attack_data, **online_kwargs()
            )
            assert [int(b) for b in np.asarray(recovered).ravel()] == state
    return run


@benchmark("Naive algebraic attack (NAA) on the {target} CMPR, both offline paths, {solver} solver.",
           cases={"lu": {"solver": "lu", "target": "8-bit"},
                  "gauss": {"solver": "gauss", "target": "8-bit"},
                  "lu_10_bit": {"solver": "lu", "target": "10-bit"}})
def naa(solver, target):
    cmpr, f = targets.attack_target() if target == "8-bit" else targets.larger_attack_target()
    make = LUSolver if solver == "lu" else GaussElimSolver
    return _attack(
        cmpr, f, lambda **path: NAA_offline(cmpr, f, 0, _TIME_LIMIT, **path),
        NAA_online, lambda: {"solver": make()}
    )


@benchmark("Reduced algebraic attack (RAA) on the {target} CMPR with f's best annihilator pair, "
           "both offline paths, {online} online.",
           cases={**{name: {"online": name, "target": "8-bit"} for name in _ONLINE},
                  "lu_10_bit": {"online": "lu", "target": "10-bit"}})
def raa(online, target):
    cmpr, f = targets.attack_target() if target == "8-bit" else targets.larger_attack_target()
    _degrees, basis = annihilators(f)
    g, h = basis[0], AND(f, basis[0]).translate_ANF()
    return _attack(
        cmpr, f, lambda **path: RAA_offline(cmpr, g, h, 0, 4, _TIME_LIMIT, **path),
        RAA_online, _ONLINE[online]
    )


@benchmark("Fast algebraic attack (FAA) on the {target} CMPR with g = x0 and h = f g, both offline "
           "paths, {online} online.",
           cases={**{name: {"online": name, "target": "8-bit"} for name in _ONLINE},
                  "lu_10_bit": {"online": "lu", "target": "10-bit"}})
def faa(online, target):
    cmpr, f = targets.attack_target() if target == "8-bit" else targets.larger_attack_target()
    g, h = VAR(0), AND(f, VAR(0)).translate_ANF()
    return _attack(
        cmpr, f, lambda **path: FAA_offline(cmpr, g, h, 0, 4, _TIME_LIMIT, **path),
        FAA_online, _ONLINE[online]
    )


@benchmark("Fast algebraic attack (FAA) on the 8-bit CMPR handed RAA's true annihilator (h = 0), "
           "both offline paths.")
def faa_true_annihilator():
    cmpr, f = targets.attack_target()
    _degrees, basis = annihilators(f)
    g, h = basis[0], AND(f, basis[0]).translate_ANF()
    return _attack(
        cmpr, f, lambda **path: FAA_offline(cmpr, g, h, 0, 4, _TIME_LIMIT, **path),
        FAA_online, dict
    )


def _cube(
    tweakable: list[int],
    max_degree: int | None,
    online_kwargs=dict
):
    """One cube attack on `targets.cube_target`, with ``tweakable`` as the public IV."""
    cmpr = targets.cube_target()
    register = FeedbackRegister(12345, cmpr)
    secret = [int(b) for b in register._state]

    access_fn, sim_fn, test_fn = access_fns(register, VAR(0), tweakable, init_rounds=100)
    known = {bit: secret[bit] for bit in tweakable}

    def attack():
        attack_data = cmpr_cube_attack_offline(
            cmpr, VAR(0), sim_fn, tweakable, known,
            max_degree=max_degree, time_limit=_TIME_LIMIT
        )
        recovered = cube_attack_online(cmpr, VAR(0), access_fn, test_fn, attack_data, **online_kwargs())
        assert [int(b) for b in recovered] == secret
    return attack


@benchmark("Cube attack on a 17-bit CMPR with linear superpolys, {online} online: cubes alone, then "
           "cubes and guessing, 4 times each.",
           cases={name: {"online": name} for name in _ONLINE})
def cube_linear(online):
    attacks = [_cube(list(range(10)), 1, _ONLINE[online]), _cube(list(range(2, 10)), 1, _ONLINE[online])]

    def run():
        # one pass takes about 12 ms; four keep a repetition well above the
        # per-call noise
        for _ in range(4):
            for attack in attacks:
                attack()
    return run


@benchmark("Cube attack on a 17-bit CMPR tweaking its driving block, whose superpolys "
           "are nonlinear.", slow=True)
def cube_nonlinear():
    return _cube(list(range(10, 17)), None)
