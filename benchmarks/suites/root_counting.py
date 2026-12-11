"""Root counting: monomial profiles and linear-complexity bounds of a CMPR."""
from benchmarks.harness import benchmark
from benchmarks.targets import cmpr28


@benchmark("Build the 28-bit CMPR, then its monomial profiles and the "
           "linear-complexity bounds of every bit.")
def profiles_and_lc_bounds():
    def run():
        cmpr = cmpr28()
        assert len(cmpr.monomial_profiles()) == cmpr.size
        for bit in range(cmpr.size):
            low, high = cmpr.estimate_LC(bit)
            assert low <= high
    return run
