"""Serialization: saving and restoring feedback functions as JSON."""
from FRLab.FeedbackFunctions import CMPR

from benchmarks.harness import benchmark
from benchmarks.targets import cmpr28


@benchmark("JSON round trip of the 28-bit CMPR, 100 times.")
def json_round_trip():
    cmpr = cmpr28()
    expected = cmpr.generate_python()

    def run():
        for _ in range(100):
            copy = CMPR.from_JSON(cmpr.to_JSON())
        assert copy.generate_python() == expected
    return run
