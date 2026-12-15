"""Boolean functions: code generation, logic optimization, ANF translation and
arithmetic, evaluation, SAT, annihilators, DAG operations and chaining."""
import random
import tempfile
from pathlib import Path

import numpy as np

import FRLab

from FRLab.BooleanLogic import AND, VAR, XOR
from FRLab.BooleanLogic.BooleanANF import BooleanANF
from FRLab.BooleanLogic.ChainingGeneration.Templates import (
    arman_template,
    fast_template,
)
from FRLab.BooleanLogic.GradedANF import GradedANF
from FRLab.BooleanLogic.Optimization import operation_count, optimize

from FRLab.FeedbackFunctions import CMPR, FeedbackFunction
from FRLab.FeedbackRegister import FeedbackRegister

from FRLab.Cryptanalysis.Components.Annihilators.GaussianAnnihilator import (
    annihilators as gaussian_annihilators,
)
from FRLab.Cryptanalysis.Components.Annihilators.SparseAnnihilator import (
    annihilators as sparse_annihilators,
)

from benchmarks import targets
from benchmarks.harness import benchmark, same_every_time


def _unrolled_cmpr8() -> FeedbackFunction:
    *_, unrolled = targets.cmpr("cmpr8").iterator(4)
    return FeedbackFunction(unrolled)


_UPDATES = {
    "cmpr_28_cubic": lambda: targets.cmpr("cmpr28", max_and=3),
    "cmpr_61": lambda: targets.cmpr("cmpr61"),
    "tfunction_32": lambda: targets.tfunction(32),
    "crossjoin_31": lambda: targets.crossjoin(31),
    "unrolled_cmpr_8": _unrolled_cmpr8,
}


# ── code generation ──────────────────────────────────────────────────────────

@benchmark("Generate the Python update of the {kind} register (optimize={optimize}), 20 times.",
           cases={**{f"{name}_plain": {"kind": name, "optimize": False} for name in _UPDATES},
                  **{f"{name}_optimized": {"kind": name, "optimize": True} for name in _UPDATES}})
def generate_python(kind, optimize):
    fn = _UPDATES[kind]()
    expected = fn.generate_python(optimize=optimize)

    def run():
        for _ in range(20):
            code = fn.generate_python(optimize=optimize)
        assert code == expected
    return run


@benchmark("Optimize the {kind} update's bits together, 10 times, never into more operations than before.",
           cases={name: {"kind": name} for name in _UPDATES})
def optimize_update(kind):
    functions = _UPDATES[kind]().fn_list
    before = operation_count(functions)

    def run():
        for _ in range(10):
            assert operation_count(optimize(functions)) <= before
    return run


@benchmark("Optimize 128 seeded random functions of 24 variables together (16 monomials of degree "
           "up to 3 each), never into more operations than before.")
def optimize_random_functions():
    functions = [targets.random_anf(24, 16, 3, seed) for seed in range(128)]
    before = operation_count(functions)

    def run():
        assert operation_count(optimize(functions)) <= before
    return run


@benchmark("Write the 28-bit CMPR's update as {kind}, 20 times.",
           cases={"latex": {"kind": "latex"}, "vhdl": {"kind": "vhdl"}, "c": {"kind": "c"}})
def write_update(kind):
    cmpr = targets.cmpr("cmpr28", max_and=3)
    if kind == "latex":
        return same_every_time(lambda: [cmpr.generate_latex() for _ in range(20)][-1])
    if kind == "c":
        return same_every_time(lambda: [
            [line for f in cmpr.fn_list for line in f.generate_c()] for _ in range(20)
        ][-1])

    # VHDL is written to a file:
    folder = Path(tempfile.mkdtemp(prefix="frlab-bench-"))

    def vhdl():
        path = folder / "update.vhd"
        for _ in range(20):
            cmpr.write_VHDL(str(path))
        return path.read_text(encoding="utf-8")
    return same_every_time(vhdl)


# ── ANF ──────────────────────────────────────────────────────────────────────

_CIRCUITS = {
    # a random DAG: gates sharing nodes, mixing AND, XOR, OR and NOT
    "random_dag": lambda: targets.random_dag(16, 60, 5),
    # a deep chain: each gate reads the one before, so depth is the size
    "deep_chain": lambda: _chain(14, 120),
    # wide: a few large ANDs and XORs over many variables
    "wide": lambda: XOR(*[AND(*[VAR(i) for i in range(start, start + 5)]) for start in range(0, 40, 2)]),
    # the majority of 11 variables: symmetric, an OR of 462 ANDs
    "majority_11": lambda: targets.majority(11),
}


def _chain(
    num_vars: int,
    length: int
):
    rng = random.Random(9)
    node = VAR(0)
    for step in range(length):
        other = VAR(rng.randrange(num_vars))
        node = AND(node, other) if step % 3 == 0 else XOR(node, other, VAR(step % num_vars))
    return node


# translations per repetition: the small circuits translate in a few
# milliseconds, so each repetition translates them several times
_TRANSLATIONS = {"random_dag": 10, "deep_chain": 10, "wide": 20, "majority_11": 1}


@benchmark(
    "Translate the {kind} circuit to ANF, {times} times, checked against the circuit "
    "on 64 seeded states.",
    cases={name: {"kind": name, "times": _TRANSLATIONS[name]} for name in _CIRCUITS}
)
def translate_anf(kind, times):
    circuit = _CIRCUITS[kind]()
    width = circuit.max_idx() + 1
    rng = random.Random(4)
    states = [[rng.randint(0, 1) for _ in range(width)] for _ in range(64)]
    values = [int(circuit.eval(state)) for state in states]

    def run():
        for _ in range(times):
            anf = circuit.translate_ANF()
        assert [int(anf.eval(state)) for state in states] == values
    return run


@benchmark("Equations of {steps} outputs of the {kind} register, by composing the update and "
           "translating to ANF; each checked against a simulated keystream.",
           cases={"cmpr_23": {"kind": "cmpr_23", "steps": 8},
                  "fibonacci_32": {"kind": "fibonacci_32", "steps": 64},
                  "tfunction_16": {"kind": "tfunction_16", "steps": 6},
                  "crossjoin_20": {"kind": "crossjoin_20", "steps": 7}})
def anf_equations(kind, steps):
    fn = {
        "cmpr_23": lambda: targets.cmpr("cmpr23"), "fibonacci_32": lambda: targets.fibonacci(32),
        "tfunction_16": lambda: targets.tfunction(16), "crossjoin_20": lambda: targets.crossjoin(20)
    }[kind]()
    output = XOR(AND(VAR(0), VAR(1)), VAR(2), AND(VAR(fn.size // 2), VAR(fn.size - 3)))

    # a secret state, and the keystream it gives
    secret = FeedbackRegister((0b10110011100011110000111 * 0x9E37) % (1 << fn.size) or 1, fn)
    bits = [int(b) for b in secret._state]
    keystream = [int(output.eval(r._state)) for r in secret.copy().run(steps, compiled=False)]

    def run():
        state = [VAR(i) for i in range(fn.size)]
        for t in range(steps):
            equation = output.compose(state).translate_ANF()
            assert int(equation.eval(bits)) == keystream[t]
            state = [f.compose(state).translate_ANF() for f in fn.fn_list]
    return run


@benchmark("BooleanANF arithmetic: the product of 5 seeded random sums of 12 monomials of degree "
           "up to 2 over 20 variables, then its sum with 8 more.")
def anf_arithmetic():
    rng = random.Random(6)

    def poly():
        return BooleanANF([sorted(rng.sample(range(20), rng.randint(1, 2))) for _ in range(12)])

    factors = [poly() for _ in range(5)]
    extras = [poly() for _ in range(8)]

    def compute():
        product = factors[0]
        for factor in factors[1:]:
            product = product * factor
        for extra in extras:
            product = product + extra
        assert product.degree() <= 10
        return len(product)
    return same_every_time(compute)


@benchmark("The product of two seeded random BooleanANFs of 1,500 monomials of degree up to 3 over 128 "
           "variables, on up to {threads} thread(s) (FRLab.set_num_threads).",
           cases={"1_thread": {"threads": 1}, "4_threads": {"threads": 4}})
def anf_product(threads):
    rng = random.Random(8)
    f, g = (
        BooleanANF(
            {frozenset(rng.sample(range(128), rng.randint(1, 3))) for _ in range(1500)}, fast_init=True
        )
        for _ in range(2)
    )
    pairs = len(f) * len(g)
    # a fresh process runs each benchmark, so the setting ends with it
    FRLab.set_num_threads(threads)

    def compute():
        product = f * g
        assert pairs // 2 < len(product) <= pairs
        return len(product)
    return same_every_time(compute)


@benchmark("Write a BooleanANF of 50,000 seeded random monomials of degree up to 4 over 64 variables "
           "as a BooleanFunction, one AND for each monomial.")
def anf_to_function():
    rng = random.Random(14)
    anf = BooleanANF(
        {frozenset(rng.sample(range(64), rng.randint(1, 4))) for _ in range(50_000)}, fast_init=True
    )

    def compute():
        function = anf.to_BooleanFunction()
        assert len(function.args) == len(anf)
        return len(function.args)
    return same_every_time(compute)


@benchmark(
    "The same arithmetic as anf_arithmetic, on GradedANF: the product of 5 seeded random sums "
    "of 12 monomials of degree up to 2 over 20 variables, then its sum with 8 more."
)
def graded_anf_arithmetic():
    rng = random.Random(6)

    def poly():
        return GradedANF([sorted(rng.sample(range(20), rng.randint(1, 2))) for _ in range(12)])

    factors = [poly() for _ in range(5)]
    extras = [poly() for _ in range(8)]

    def compute():
        product = factors[0]
        for factor in factors[1:]:
            product = product * factor
        for extra in extras:
            product = product + extra
        assert product.degree() <= 10
        return len(product)
    return same_every_time(compute)


# ── evaluation ───────────────────────────────────────────────────────────────

@benchmark("Evaluate every bit of the {kind} update on 1,000 seeded states, in Python.",
           cases={name: {"kind": name} for name in ("cmpr_28_cubic", "tfunction_32", "crossjoin_31")})
def eval_update(kind):
    fn = _UPDATES[kind]()
    rng = random.Random(8)
    states = [[rng.randint(0, 1) for _ in range(fn.size)] for _ in range(1000)]
    return same_every_time(lambda: sum(int(f.eval(state)) for state in states for f in fn.fn_list))


@benchmark("Evaluate a 2,000-gate random circuit on 300 seeded states, in Python.")
def eval_random_circuit():
    circuit = targets.random_circuit(24, 2000, 5)
    rng = random.Random(8)
    states = [[rng.randint(0, 1) for _ in range(24)] for _ in range(300)]
    return same_every_time(lambda: sum(int(circuit.eval(state)) for state in states))


# ── SAT ──────────────────────────────────────────────────────────────────────

_SAT = {
    "satisfy_random_circuits": "satisfying assignments of 10 seeded 2,000-gate random circuits, each model "
                               "checked by evaluating the circuit",
    "count_xor_models": "every model of the XOR of 12 variables, of which there are 2,048",
    "equivalence_after_optimization": "that a random 20-variable function equals its optimized form",
    "equivalence_of_unrolled_bits": "that each bit of the 8-bit CMPR unrolled 4 clocks equals its ANF",
}


# a SAT solver's time on one instance can vary by orders of magnitude from one
# call to the next (the equivalence check below took 3 s once and 48 minutes the
# next time), so each call is stopped at 10 s and counted at 10 s in the median;
# the report notes every benchmark that hit it
@benchmark(
    "SAT: {what}.", cases={name: {"kind": name, "what": what} for name, what in _SAT.items()}, limit=10.0
)
def sat(kind, what):
    if kind == "satisfy_random_circuits":
        circuits = [targets.random_circuit(40, 2000, seed) for seed in range(10)]

        def run():
            for circuit in circuits:
                model = circuit.sat()
                if model is not None:
                    assignment = [int(model.get(i, False)) for i in range(40)]
                    assert int(circuit.eval(assignment)) == 1
        return run

    if kind == "count_xor_models":
        xor = XOR(*[VAR(i) for i in range(12)])

        def run():
            assert sum(1 for _ in xor.enum_models()) == 2**11
        return run

    if kind == "equivalence_after_optimization":
        f = targets.random_anf(20, 60, 4, 12)
        optimized = optimize([f])[0]

        def run():
            assert f.functionally_equivalent(optimized)
        return run

    # equivalence_of_unrolled_bits:
    unrolled = _unrolled_cmpr8().fn_list
    anfs = [f.translate_ANF() for f in unrolled]

    def run():
        assert all(f.functionally_equivalent(anf) for f, anf in zip(unrolled, anfs, strict=True))
    return run


@benchmark("Tseytin-encode a 20,000-gate random circuit as CNF.")
def tseytin_encoding():
    circuit = targets.random_circuit(40, 20_000, 13)
    return same_every_time(lambda: len(circuit.tseytin()[0]))


# ── annihilators ─────────────────────────────────────────────────────────────

_ANNIHILATED = {
    "random_6": lambda: targets.random_anf(6, 10, 3, 3),
    "random_8": lambda: targets.random_anf(8, 20, 4, 3),
    "majority_7": lambda: targets.majority(7),
    "filter_8": lambda: XOR(
        AND(VAR(0), VAR(1), VAR(2)), AND(VAR(3), VAR(4)), VAR(5), AND(VAR(6), VAR(7), VAR(0))
    ),
}


@benchmark("The lowest-degree annihilator pairs of the {kind} function, by the {method} algorithm.",
           cases={f"{name}_{method}": {"kind": name, "method": method}
                  for name in _ANNIHILATED for method in ("sparse", "gaussian")})
def annihilator_pairs(kind, method):
    f = _ANNIHILATED[kind]()
    find = sparse_annihilators if method == "sparse" else gaussian_annihilators
    return same_every_time(lambda: find(f)[0])


# ── DAG operations ───────────────────────────────────────────────────────────

@benchmark("{operation} on a 20,000-gate random circuit.",
           cases={name: {"operation": name}
                  for name in ("copy", "merge_redundant", "binarize", "subfunctions", "postorder")})
def dag_operation(operation):
    circuit = targets.random_circuit(40, 20_000, 13)
    if operation == "postorder":
        return same_every_time(lambda: sum(1 for _ in circuit.postorder()))
    if operation == "subfunctions":
        return same_every_time(lambda: len(circuit.subfunctions()))
    return same_every_time(lambda: getattr(circuit, operation)().num_nodes())


@benchmark(
    "Generate the {template} template's chaining for the {kind} CMPR from fresh blocks, {times} times.",
    cases={
        f"{template}_{kind}": {"template": template, "kind": kind, "times": 3 if template == "arman" else 50}
        for template in ("arman", "fast") for kind in ("cmpr28", "cmpr61")
    }
)
def chaining_generation(template, kind, times):
    build = arman_template if template == "arman" else fast_template

    def compute():
        for _ in range(times):
            random.seed(1)
            np.random.seed(1)
            chained = CMPR([targets.mpr(size) for size in targets.CMPR_SIZES[kind]])
            chained.generate_chaining(template=build(max_and=3))
        return chained.generate_python()
    return same_every_time(compute)
