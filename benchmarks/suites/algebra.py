"""Algebra the analyses rest on: number theory, decimation, discrete logarithms,
rational functions over GF(2) and their matrices, and Mersenne-period
combinatorics."""
import galois
import numpy as np
import sympy

from FRLab.BooleanLogic.BooleanGF import BooleanGF

from FRLab.FeedbackFunctions import MPR
from FRLab.FeedbackRegister import FeedbackRegister

from FRLab.Tools import MersenneTools
from FRLab.Tools.AlgClosure import NumberTheory
from FRLab.Tools.AlgClosure.DLP import DLP_brute_force, discrete_logarithm
from FRLab.Tools.ResolventSolving import field_eye, field_invert

from benchmarks import targets
from benchmarks.harness import benchmark, same_every_time


@benchmark("Decimate a degree-23 primitive polynomial by {factor}: the minimal polynomial of "
           "alpha^{factor}, checked primitive.",
           cases={"by_12345": {"factor": 12345}, "by_3": {"factor": 3}})
def decimation(factor):
    base = list(targets.primitive_poly(23))

    def run():
        decimated = NumberTheory.fast_decimate(base, factor)
        # gcd(factor, 2^23 - 1) = 1, so alpha^factor is again primitive.
        assert galois.Poly(decimated[::-1]).is_primitive()
    return run


@benchmark("The multiplicative order of 2 modulo the 40 primes after 1,000,000, each checked to "
           "divide p - 1.")
def multiplicative_orders():
    primes = list(sympy.primerange(1_000_000, 1_000_700))[:40]

    def run():
        for p in primes:
            assert (p - 1) % NumberTheory.order(2, p) == 0
    return run


@benchmark("Carmichael's function and Euler's totient of 2^n - 1 for n from 40 to 80.")
def totients():
    def compute():
        return [(NumberTheory.carmichael_lambda(2**n - 1), NumberTheory.euler_totient(2**n - 1))
                for n in range(40, 81)]
    return same_every_time(compute)


@benchmark("A brute-force discrete logarithm in GF(2^17): the step at which an MPR reaches the "
           "state alpha^50000, which is 50,000.")
def discrete_log():
    poly = list(targets.primitive_poly(17))
    times_x = [0, 1] + [0] * 15
    reg = FeedbackRegister(1, MPR(17, poly, times_x), compile=True)
    for _ in reg.run(50_000):
        pass
    target = [int(b) for b in reg._state]
    dlp = DLP_brute_force(poly, times_x)

    def run():
        assert dlp(target) == 50_000
    return run


# What each field makes discrete_logarithm do: the order 2^n - 1 of x, and how
# its prime factors are searched.
_LOG_FIELDS = {
    "gf_2_17": (17, "a prime, by baby and giant steps; the logarithm of the brute-force benchmark"),
    "gf_2_31": (31, "a prime, by 46,341 baby steps"),
    "gf_2_42": (42, "3^2 * 7^2 * 43 * 127 * 337 * 5419, a digit at a time"),
    "gf_2_59": (59, "179951 by steps and a 42-bit prime by index calculus"),
    "gf_2_61": (61, "a prime, by index calculus"),
    "gf_2_64": (64, "seven primes below 2^23, on two words to an element"),
    "gf_2_96": (96, "twelve primes, the largest of 25 bits, on two words"),
}


@benchmark("8 discrete logarithms to the base x in GF(2^{degree}), each the exponent it was built "
           "from. The order of x: {how}.",
           cases={name: {"degree": degree, "how": how} for name, (degree, how) in _LOG_FIELDS.items()})
def discrete_logarithms(degree, how):
    poly = list(targets.primitive_poly(degree))
    # x^e for seeded exponents e (the first is the brute-force benchmark's), by
    # squaring: an element is the integer whose bit i is the coefficient of x^i
    rng = np.random.default_rng(15)
    exponents = [50_000] + [int(e) % (2**degree - 1) for e in rng.integers(1, 2**62, 7)]
    modulus = sum(c << i for i, c in enumerate(poly))
    elements = []
    for e in exponents:
        power, square = 1, 2
        while e:
            for factor in ([square] if e & 1 else []):
                # power * factor modulo the polynomial, a coefficient at a time
                product = 0
                while factor:
                    if factor & 1:
                        product ^= power
                    factor >>= 1
                    power <<= 1
                    if power >> degree:
                        power ^= modulus
                power = product
            squared, a, b = 0, square, square
            while b:
                if b & 1:
                    squared ^= a
                b >>= 1
                a <<= 1
                if a >> degree:
                    a ^= modulus
            square = squared
            e >>= 1
        elements.append([(power >> i) & 1 for i in range(degree)])
    dlp = discrete_logarithm(poly, [0, 1] + [0] * (degree - 2))

    def run():
        assert [dlp(element) for element in elements] == exponents
    return run


@benchmark("Prepare discrete logarithms to the base x in GF(2^{degree}): {what}, checked on one logarithm.",
           cases={"gf_2_61": {"degree": 61, "what": "the logarithms of 127 irreducible polynomials, by index calculus"},
                  "gf_2_67": {"degree": 67, "what": "872,834 baby steps for the 40-bit prime factor of 2^67 - 1"}})
def discrete_logarithm_setup(degree, what):
    poly = list(targets.primitive_poly(degree))
    x = [0, 1] + [0] * (degree - 2)
    x_cubed = [0, 0, 0, 1] + [0] * (degree - 4)

    def run():
        assert discrete_logarithm(poly, x)(x_cubed) == 3
    return run


@benchmark("The rational function over GF(2) of 20,000 bits of the 23-bit CMPR's output "
           "(BooleanGF.from_seq).")
def rational_from_sequence():
    cmpr = targets.cmpr("cmpr23")
    cmpr.compile()
    sequence = [int(r[0]) for r in FeedbackRegister((1 << cmpr.size) - 1, cmpr).run(20_000)]
    return same_every_time(lambda: str(BooleanGF.from_seq(sequence)))


@benchmark("Invert a 6 x 6 unipotent matrix of rational functions over GF(2), checked by "
           "multiplying back to the identity.")
def resolvent_inverse():
    D, one, zero = BooleanGF.delay(), BooleanGF.one(), BooleanGF.zero()
    size = 6
    # Upper triangular with ones on the diagonal: invertible, whatever is above it.
    entries = [[one if i == j else (D ** ((i + j) % 3 + 1) + one if i < j and (i + j) % 2 else zero)
                for j in range(size)] for i in range(size)]
    M = np.array(entries, dtype=object)
    identity = field_eye(BooleanGF, size)

    def run():
        inverse = field_invert(BooleanGF, M)
        product = M.dot(inverse)
        assert all(product[i, j].simplify() == identity[i, j].simplify()
                   for i in range(size) for j in range(size))
    return run


@benchmark("Mersenne-period combinatorics: the best block sizes for every target size from 20 to 120, "
           "20 times, and the expected periods of 200 block combinations.")
def mersenne_combinatorics():
    combinations = [[31, 17, 13, 7], [13, 7, 5, 3, 2], [19, 17, 13], [61, 31], [7, 5, 3]] * 40

    def compute():
        for _ in range(20):
            best = MersenneTools.mersenne_combinations(list(range(20, 121)))
        periods = [MersenneTools.expected_period(sizes) for sizes in combinations]
        return len(best), sum(periods)
    return same_every_time(compute)
