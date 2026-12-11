"""Register synthesis: recovering a register from its output."""
from FRLab.FeedbackRegister import FeedbackRegister

from FRLab.Tools.RegisterSynthesis.lfsrSynthesis import berlekamp_massey

from benchmarks.harness import benchmark
from benchmarks.targets import cmpr23


@benchmark("Berlekamp-Massey on 200,000 output bits of the 23-bit CMPR.")
def berlekamp_massey_200k():
    cmpr = cmpr23()
    cmpr.compile()
    sequence = [int(r[0]) for r in FeedbackRegister(12345, cmpr).run(200_000)]
    expected = berlekamp_massey(sequence)[0]

    def run():
        assert berlekamp_massey(sequence)[0] == expected
    return run
