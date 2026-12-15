"""Root counting: monomial profiles, root expressions and linear-complexity
bounds, for each kind of register that has them, and the Jordan-partition
solver and cost estimates built on them."""
import random

import numba
import numpy as np
from numba.typed import List

from FRLab.BooleanLogic import AND, VAR, XOR

from FRLab.FeedbackFunctions import CMPR, MPR

from FRLab.Tools.CostEstimation import estimate_cost_comp, estimate_cost_cube
from FRLab.Tools.RootCounting.JordanPartition import JP_solve

from benchmarks import targets
from benchmarks.harness import benchmark, same_every_time

_STRUCTURED = {
    "cmpr_23": lambda: targets.cmpr("cmpr23"),
    "cmpr_28_cubic": lambda: targets.cmpr("cmpr28", max_and=3),
    "cmpr_61": lambda: targets.cmpr("cmpr61"),
    "tfunction_16": lambda: targets.tfunction(16),
    "crossjoin_31": lambda: targets.crossjoin(31),
}

# computations per repetition: these are fast for CMPRs and CrossJoins (about
# 2 ms for the 61-bit CMPR's profiles, under 1 ms for the CrossJoin's), and
# slow for the T-function, whose bits each depend on every bit below
_PROFILE_TIMES = {"cmpr_23": 20, "cmpr_28_cubic": 20, "cmpr_61": 20, "tfunction_16": 1, "crossjoin_31": 100}
_EXPRESSION_TIMES = {
    "cmpr_23": 20, "cmpr_28_cubic": 20, "cmpr_61": 20, "tfunction_16": 50, "crossjoin_31": 100
}


@benchmark("The monomial profiles of every bit of the {kind} register, {times} times.",
           cases={name: {"kind": name, "times": _PROFILE_TIMES[name]} for name in _STRUCTURED})
def monomial_profiles(kind, times):
    fn = _STRUCTURED[kind]()

    def compute():
        for _ in range(times):
            profiles = fn.monomial_profiles()
        assert len(profiles) == fn.size
        return [str(profile) for profile in profiles]
    return same_every_time(compute)


@benchmark("The root expressions of every bit of the {kind} register, with their upper and lower "
           "linear-complexity bounds, {times} times.",
           cases={name: {"kind": name, "times": _EXPRESSION_TIMES[name]} for name in _STRUCTURED})
def root_expressions(kind, times):
    fn = _STRUCTURED[kind]()

    def compute():
        for _ in range(times):
            bounds = [(expression.lower(), expression.upper()) for expression in fn.root_expressions()]
        assert all(low <= high for low, high in bounds)
        return bounds
    return same_every_time(compute)


@benchmark("Linear-complexity bounds of every bit of the {kind} CMPR, by estimate_LC.",
           cases={name: {"kind": name} for name in ("cmpr_23", "cmpr_28_cubic", "cmpr_61")})
def lc_bounds(kind):
    cmpr = _STRUCTURED[kind]()

    def compute():
        bounds = [cmpr.estimate_LC(bit) for bit in range(cmpr.size)]
        assert all(low <= high for low, high in bounds)
        return bounds
    return same_every_time(compute)


@benchmark("The root expression of an output function of the 23-bit CMPR: products and sums of its "
           "bits' expressions, for 20 seeded functions of degree 2 and 3.")
def output_root_expressions():
    cmpr = targets.cmpr("cmpr23")
    expressions = cmpr.root_expressions()
    rng = random.Random(14)
    terms = [[rng.sample(range(cmpr.size), rng.randint(2, 3)) for _ in range(3)] for _ in range(20)]

    def compute():
        bounds = []
        for function in terms:
            # the function's expression: the sum of its terms' products
            total = None
            for term in function:
                product = expressions[term[0]]
                for bit in term[1:]:
                    product = product * expressions[bit]
                total = product if total is None else total + product

            bounds.append((total.lower(), total.upper()))

        return bounds
    return same_every_time(compute)


@benchmark("The monomial profiles of 2,000 seeded output functions of the 23-bit CMPR, each a sum of "
           "three products of two or three bits' profiles, {where}; the two cases do the same arithmetic.",
           cases={"python": {"where": "in a Python loop"},
                  "numba": {"where": "in one numba.njit function"}})
def profile_arithmetic(where):
    cmpr = targets.cmpr("cmpr23")
    profiles = cmpr.monomial_profiles()
    rng = random.Random(15)
    # one row per product: its bits, -1 where it has only two
    products = np.array([
        (sorted(rng.sample(range(cmpr.size), rng.randint(2, 3)), reverse=True) + [-1])[:3]
        for _ in range(3 * 2000)
    ])

    def terms_of_all(profiles, products):
        # the number of terms of every function's profile, added up
        terms = 0
        for function in range(products.shape[0] // 3):
            # its first product...
            total = profiles[products[3 * function, 0]] * profiles[products[3 * function, 1]]
            if products[3 * function, 2] >= 0:
                total = total * profiles[products[3 * function, 2]]

            # ...plus the other two
            for row in range(3 * function + 1, 3 * function + 3):
                product = profiles[products[row, 0]] * profiles[products[row, 1]]
                if products[row, 2] >= 0:
                    product = product * profiles[products[row, 2]]
                total = total + product
            terms += len(total)
        return terms

    if where == "in a Python loop":
        return same_every_time(lambda: terms_of_all(profiles, products))

    # in one numba.njit function:
    compiled = numba.njit(terms_of_all)
    typed = List(profiles)
    return same_every_time(lambda: compiled(typed, products))


@benchmark("Jordan partitions JP_solve(s, t, 2) for every s, t from 1 to 40, from an empty cache.")
def jordan_partitions():
    def compute():
        JP_solve.cache_clear()
        return sum(len(JP_solve(s, t, 2)) for s in range(1, 41) for t in range(1, 41))
    return same_every_time(compute)


@benchmark("Attack-cost estimates ({method}) of the CMPR(M7, M5, M3) for 36 output functions, 20 "
           "times: every pair product of 8 bits, and 8 sums of three.",
           cases={"composition": {"method": "composition"}, "cube": {"method": "cube"}})
def cost_estimates(method):
    cmpr = CMPR([MPR(7, "65"), MPR(5, "12"), MPR(3, "5")])
    profiles = cmpr.monomial_profiles()
    outputs = [AND(VAR(i), VAR(j)) for i in range(8) for j in range(i + 1, 8)]
    outputs += [XOR(VAR(i), VAR(i + 3), AND(VAR(i + 1), VAR(i + 5))) for i in range(8)]
    estimate = estimate_cost_comp if method == "composition" else estimate_cost_cube
    return same_every_time(
        lambda: [[estimate(cmpr, output, profiles) for output in outputs] for _ in range(20)][-1]
    )
