"""The registers and functions the suites measure, shared between them.

Each builder seeds ``random`` and ``np.random`` before generating anything
random, so every call returns the same object, in every process and in every
release.
"""
import random

import numpy as np

from FRLab.BooleanLogic import AND, VAR, XOR, BooleanFunction
from FRLab.BooleanLogic.ChainingGeneration.Templates import arman_template

from FRLab.FeedbackFunctions import CMPR, MPR


def poly(degree: int, taps: list[int]) -> list[int]:
    """Coefficients of x^degree + (the taps) + 1.

    Every polynomial passed here is primitive, and so is its reciprocal, so
    the result is primitive whichever end of the list a constructor reads as
    the constant term.
    """
    coefficients = [0] * (degree + 1)
    for k in (0, degree, *taps):
        coefficients[k] = 1
    return coefficients


# The period of every state of cmpr23() that the suites start from.
CMPR23_PERIOD = 2047 * 127 * 31


def cmpr23() -> CMPR:
    """CMPR(M11, M7, M5) with seeded arman chaining: 23 bits.

    The block periods 2^11 - 1, 2^7 - 1 and 2^5 - 1 (2047, 127, 31) are
    pairwise coprime, and every state the benchmarks start from lies on a
    cycle of length their product, `CMPR23_PERIOD` = 8,059,039.
    """
    random.seed(1)
    np.random.seed(1)
    cmpr = CMPR([MPR(11, poly(11, [2])), MPR(7, poly(7, [1])), MPR(5, poly(5, [2]))])
    cmpr.generate_chaining(template=arman_template(max_and=2))
    return cmpr


def cmpr28() -> CMPR:
    """CMPR(M13, M7, M5, M3) with seeded arman chaining of up to cubic terms."""
    random.seed(1)
    np.random.seed(1)
    cmpr = CMPR([MPR(13, poly(13, [1, 3, 4])), MPR(7, poly(7, [1])),
                 MPR(5, poly(5, [2])), MPR(3, poly(3, [1]))])
    cmpr.generate_chaining(template=arman_template(max_and=3))
    return cmpr


def attack_target() -> tuple[CMPR, BooleanFunction]:
    """The 8-bit CMPR(M5, M3) and output f = x0 x1 + x2 of the attack tests."""
    random.seed(1)
    np.random.seed(1)
    cmpr = CMPR([MPR(5, [1, 0, 1, 0, 0, 1], [1, 1, 0, 0, 1]), MPR(3, [1, 1, 0, 1], [1, 0, 1])])
    cmpr.generate_chaining(template=arman_template(max_and=2))
    return cmpr, XOR(AND(VAR(0), VAR(1)), VAR(2))


def cube_target() -> CMPR:
    """Arman's 17-bit CMPR(M7, M5, M3, M2) of the cube-attack tests, whose
    chaining reaches across blocks so that cubes over some blocks say
    something about the others."""
    cmpr = CMPR([
        MPR(7, [1, 1, 0, 0, 0, 0, 0, 1], [1, 0, 0, 0, 0, 1, 0]),
        MPR(5, [1, 0, 1, 0, 0, 1], [1, 1, 0, 0, 1]),
        MPR(3, [1, 1, 0, 1], [1, 0, 1]),
        MPR(2, [1, 1, 1], [1, 1]),
    ])
    cmpr[0].add_arguments(BooleanFunction.from_ANF([True, [6], [2, 3, 7, 13]]))
    cmpr[1].add_arguments(BooleanFunction.from_ANF([[2], [3], [4, 9, 11, 14]]))
    cmpr[2].add_arguments(BooleanFunction.from_ANF([True, [10], [5, 7, 11, 15]]))
    cmpr[3].add_arguments(BooleanFunction.from_ANF([[5], [7], [8, 9, 14, 15]]))
    cmpr[4].add_arguments(BooleanFunction.from_ANF([[11], [13], [6, 7, 10, 16]]))
    cmpr[5].add_arguments(BooleanFunction.from_ANF([True, [14], [10, 11, 12, 13]]))
    cmpr[7].add_arguments(BooleanFunction.from_ANF([[10], [15], [11, 12, 13, 14]]))
    cmpr[8].add_arguments(BooleanFunction.from_ANF([True, [10], [11, 12, 14, 16]]))
    cmpr[9].add_arguments(BooleanFunction.from_ANF([[11], [12], [13, 14, 15, 16]]))
    return cmpr
