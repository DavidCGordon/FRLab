"""Boolean functions: code generation, ANF translation and annihilators."""
import random

from FRLab.BooleanLogic import AND, VAR, XOR, BooleanFunction

from FRLab.FeedbackRegister import FeedbackRegister

from FRLab.Cryptanalysis.Components.Annihilators.SparseAnnihilator import annihilators

from benchmarks.harness import benchmark
from benchmarks.targets import cmpr23, cmpr28


@benchmark("Generate the optimized Python update of the 28-bit CMPR, 50 times.")
def generate_python_optimized():
    cmpr = cmpr28()
    expected = cmpr.generate_python(optimize=True)

    def run():
        for _ in range(50):
            optimized = cmpr.generate_python(optimize=True)
        assert optimized == expected
    return run


@benchmark("Equations of 8 outputs of the 23-bit CMPR, by composing the update and "
           "translating to ANF; each checked against a simulated keystream.")
def anf_equations():
    cmpr = cmpr23()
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


@benchmark("The lowest-degree annihilator pairs of a seeded random 8-variable Boolean function.")
def annihilators_8_vars():
    rng = random.Random(3)
    terms = [sorted(rng.sample(range(8), rng.randint(1, 4))) for _ in range(20)]
    f = BooleanFunction.from_ANF(terms)
    expected = annihilators(f)[0]

    def run():
        assert annihilators(f)[0] == expected
    return run
