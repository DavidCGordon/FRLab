"""The parts algebraic attacks are built from, each measured on its own:
equation generators, equation stores and solvers.

Two systems are used. The linear one, from a 32-bit primitive LFSR read at
bit 0, has a unique solution, the secret state, once 64 equations are in;
every solver must recover it. The nonlinear one is the attack target, an
8-bit chained CMPR with a quadratic output, linearized over its monomials.
"""
from itertools import islice

import numpy as np

from FRLab.BooleanLogic import CONST, VAR, XOR
from FRLab.BooleanLogic.BooleanANF import BooleanANF

from FRLab.FeedbackRegister import FeedbackRegister

from FRLab.Tools.RootCounting.MonomialProfile import MonomialProfile

from FRLab.Cryptanalysis.Components.EquationGenerators.CubeEqGenerator import (
    CubeEqGenerator,
    get_var_map,
)
from FRLab.Cryptanalysis.Components.EquationGenerators.SubstitutionEqGenerator import (
    SubstitutionEqGenerator,
)
from FRLab.Cryptanalysis.Components.EquationGenerators.SymbolicEqGenerator import (
    SymbolicEqGenerator,
)
from FRLab.Cryptanalysis.Components.EquationSolving import (
    GaussElim,
    Grob_Solver,
    LU_Solver,
)
from FRLab.Cryptanalysis.Components.EquationSolving.GaussElim import GaussElimSolver
from FRLab.Cryptanalysis.Components.EquationSolving.Grob_Solver import GrobnerSolver
from FRLab.Cryptanalysis.Components.EquationSolving.LU_Solver import LUSolver
from FRLab.Cryptanalysis.Components.EquationStores.EqStore import EqStore
from FRLab.Cryptanalysis.Components.EquationStores.GrobnerEqStore import GroebnerEqStore
from FRLab.Cryptanalysis.Components.EquationStores.LUEqStore import LUEqStore
from FRLab.Cryptanalysis.Components.EquationStores.SymbolicEqStore import (
    SymbolicEqStore,
)

from benchmarks import targets
from benchmarks.harness import benchmark, same_every_time

_SECRET = 0x9E3779B9


def _system(kind: str):
    """The register, output function, secret state and keystream of a system."""
    if kind == "linear_32":
        fn, output, clocks = targets.fibonacci(32), VAR(0), 64
        secret = FeedbackRegister(_SECRET, fn)
    else:
        (fn, output), clocks = targets.attack_target(), 120
        secret = FeedbackRegister(0b10110101, fn)

    state = [int(b) for b in secret._state]
    keystream = [int(output.eval(r._state)) for r in secret.copy().run(clocks, compiled=False)]
    return fn, output, state, keystream


def _equations(kind: str):
    """Each clock's equation, f(state_t) + z_t = 0, as a Boolean function."""
    fn, output, state, keystream = _system(kind)
    equations = [
        XOR(equation, CONST(bit)) for equation, bit in
        zip(SymbolicEqGenerator(fn, output, len(keystream) - 1), keystream, strict=True)
    ]
    return fn, state, equations


_SYSTEMS = ("linear_32", "cmpr_8")


@benchmark("Generate the {kind} system's equations with the {generator} generator.",
           cases={f"{generator}_{kind}": {"generator": generator, "kind": kind}
                  for generator in ("symbolic", "substitution") for kind in _SYSTEMS})
def generate_equations(generator, kind):
    fn, output, _, keystream = _system(kind)
    expected = [equation.translate_ANF() for equation in SymbolicEqGenerator(fn, output, len(keystream) - 1)]
    make = SymbolicEqGenerator if generator == "symbolic" else SubstitutionEqGenerator

    def run():
        equations = [equation.translate_ANF() for equation in make(fn, output, len(keystream) - 1)]
        # compared as ANFs: the same polynomial can be written in either order
        assert [BooleanANF.from_BooleanFunction(e) for e in equations] == [
            BooleanANF.from_BooleanFunction(e) for e in expected
        ]
    return run


@benchmark("Generate 2,000 coefficient vectors of the 8-bit CMPR's output with the cube generator, "
           "over the monomials its profiles allow.")
def generate_cube_equations():
    fn, output = targets.attack_target()
    profiles = fn.monomial_profiles()
    output_profile = output.remap_constants([
        (0, MonomialProfile.logical_zero()), (1, MonomialProfile.logical_one()),
    ]).eval_ANF(profiles)
    var_map = get_var_map(fn, output_profile, fn.blocks, complete_subsets=True, include_constant=True)

    def compute():
        vectors = list(islice(CubeEqGenerator(fn, output, 2000, var_map), 2000))
        return len(vectors), int(np.sum([np.sum(v) for v in vectors]))
    return same_every_time(compute)


@benchmark("Insert the {kind} system's equations into a {store} store.",
           cases={f"{store}_{kind}": {"store": store, "kind": kind}
                  for store in ("lu", "lu_static", "groebner", "symbolic") for kind in _SYSTEMS})
def insert_equations(store, kind):
    _, _, equations = _equations(kind)
    reference = LUEqStore(consistent=True)
    for equation in equations:
        reference.insert_equation(equation)
    comb_to_idx = dict(reference.comb_to_idx)

    def make():
        if store == "lu":
            return LUEqStore(consistent=True)
        if store == "lu_static":
            return LUEqStore(comb_to_idx, consistent=True)
        if store == "groebner":
            return GroebnerEqStore(simplify_mode=None)
        return SymbolicEqStore(comb_to_idx=comb_to_idx)

    def compute():
        target = make()
        for equation in equations:
            target.insert_equation(equation)
        return len(equations)
    return same_every_time(compute)


@benchmark("Solve the linear system for the secret 32-bit state with the {solver} solver: insert its "
           "equations into the solver's own store, then solve, checked against the secret.",
           cases={name: {"solver": name} for name in ("lu", "gauss", "groebner")})
def solve_linear(solver):
    fn, output, state, keystream = _system("linear_32")
    _, _, equations = _equations("linear_32")
    stream = np.array(keystream, dtype=np.uint8)

    def make():
        if solver == "lu":
            return LUEqStore(consistent=True), LUSolver()
        if solver == "gauss":
            return EqStore(comb_to_idx={(): 0, **{(i,): i + 1 for i in range(32)}}), GaussElimSolver()
        return GroebnerEqStore(simplify_mode=None), GrobnerSolver()

    def run():
        store, method = make()
        for equation in equations:
            store.insert_equation(equation)
        result = method.solve(store, fn, output, stream, test_length=len(keystream))
        assert [int(b) for b in np.asarray(result.state).ravel()] == state
    return run


@benchmark("Reduce the 8-bit CMPR's linearized system with the {solver} solver, from its own store.",
           cases={name: {"solver": name} for name in ("lu", "gauss", "groebner")})
def reduce_nonlinear(solver):
    _, _, equations = _equations("cmpr_8")
    reference = LUEqStore(consistent=True)
    for equation in equations:
        reference.insert_equation(equation)
    comb_to_idx = dict(reference.comb_to_idx)

    def compute():
        if solver == "groebner":
            store = GroebnerEqStore(simplify_mode=None)
            for equation in equations:
                store.insert_equation(equation)
            return sorted(Grob_Solver.reduce(store).solved_vars.items())

        # LU or Gauss:
        store = LUEqStore(consistent=True) if solver == "lu" else EqStore(comb_to_idx=comb_to_idx)
        for equation in equations:
            store.insert_equation(equation)
        return [int(b) for b in (LU_Solver if solver == "lu" else GaussElim).reduce(store)]
    return same_every_time(compute)
