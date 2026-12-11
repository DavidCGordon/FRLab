"""Serialization: saving and restoring the library's objects as JSON."""
import json
import random
import tempfile
from pathlib import Path

from FRLab.JSON_Serialization import generate_JSON, parse_JSON

from FRLab.BooleanLogic import AND, VAR, XOR, BooleanFunction
from FRLab.BooleanLogic.BooleanANF import BooleanANF

from FRLab.FeedbackFunctions import CMPR, FeedbackFunction
from FRLab.FeedbackRegister import FeedbackRegister

from benchmarks import targets
from benchmarks.harness import benchmark

_FUNCTIONS = {
    "cmpr_28_cubic": (lambda: targets.cmpr("cmpr28", max_and=3), CMPR, 50),
    "cmpr_61": (lambda: targets.cmpr("cmpr61"), CMPR, 20),
    "tfunction_32": (lambda: targets.tfunction(32), FeedbackFunction, 20),
    "fcsr_24": (lambda: targets.fcsr(24), FeedbackFunction, 50),
    "crossjoin_31": (lambda: targets.crossjoin(31), FeedbackFunction, 50),
}


@benchmark("JSON round trip of the {kind} register's feedback function, {times} times, checked by "
           "the update it generates.",
           cases={name: {"kind": name, "times": times} for name, (_, _, times) in _FUNCTIONS.items()})
def feedback_function_round_trip(kind, times):
    build, cls, _ = _FUNCTIONS[kind]
    fn = build()
    expected = fn.generate_python()

    def run():
        for _ in range(times):
            copy = cls.from_JSON(json.loads(json.dumps(fn.to_JSON())))
        assert copy.generate_python() == expected
    return run


@benchmark("JSON round trip of a 3,000-gate random circuit, 10 times, checked on 64 seeded states.")
def circuit_round_trip():
    circuit = targets.random_circuit(40, 3000, 13)
    rng = random.Random(15)
    states = [[rng.randint(0, 1) for _ in range(40)] for _ in range(64)]
    values = [int(circuit.eval(state)) for state in states]

    def run():
        for _ in range(10):
            copy = BooleanFunction.from_JSON(json.loads(json.dumps(circuit.to_JSON())))
        assert [int(copy.eval(state)) for state in states] == values
    return run


@benchmark("JSON round trip of a BooleanANF of about 2,000 monomials, 20 times.")
def anf_round_trip():
    rng = random.Random(16)
    anf = BooleanANF([sorted(rng.sample(range(40), rng.randint(1, 5))) for _ in range(2000)])

    def run():
        for _ in range(20):
            copy = BooleanANF.from_JSON(json.loads(json.dumps(anf.to_JSON())))
        assert copy == anf
    return run


@benchmark("JSON round trip of a FeedbackRegister on the 61-bit CMPR, 20 times, checked by its "
           "next 100 states.")
def register_round_trip():
    reg = FeedbackRegister((1 << 61) - 1, targets.cmpr("cmpr61"))
    expected = [int(r) for r in reg.copy().run(100, compiled=False)]

    def run():
        for _ in range(20):
            copy = FeedbackRegister.from_JSON(json.loads(json.dumps(reg.to_JSON())))
        assert [int(r) for r in copy.run(100, compiled=False)] == expected
    return run


@benchmark("Store 400 functions that share subexpressions in one JSON document, and read them back "
           "with the sharing kept.")
def shared_structure():
    rng = random.Random(17)
    shared = [AND(VAR(i), VAR(i + 1)) for i in range(100)]
    functions = [XOR(*rng.sample(shared, 6), VAR(rng.randrange(100))) for _ in range(400)]

    def run():
        restored = parse_JSON(json.loads(json.dumps(generate_JSON(*functions))))
        # A node the originals shared is one object in the copies too: as many
        # distinct AND nodes come back as went in.
        nodes = {id(arg) for function in restored for arg in function.args if isinstance(arg, AND)}
        originals = {id(arg) for function in functions for arg in function.args if isinstance(arg, AND)}
        assert len(nodes) == len(originals)
    return run


@benchmark("Write the 61-bit CMPR to a JSON file and read it back, 20 times.")
def file_round_trip():
    cmpr = targets.cmpr("cmpr61")
    expected = cmpr.generate_python()
    path = Path(tempfile.mkdtemp(prefix="frlab-bench-")) / "cmpr.json"

    def run():
        for _ in range(20):
            cmpr.to_file(str(path))
            copy = CMPR.from_file(str(path))
        assert copy.generate_python() == expected
    return run
