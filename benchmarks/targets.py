"""The registers and functions the suites measure, shared between them.

Every builder is deterministic: those that generate anything at random seed
``random`` and ``np.random`` first, so every call returns the same object, in
every process and in every release. A builder's result is never shared
between benchmarks; each benchmark calls the builder it needs.

The targets are chosen to be qualitatively different, not only of different
sizes: linear registers in each form the library has (Fibonacci, Galois, MPR),
chained CMPRs of two to four blocks, a T-function (a binary counter, whose
bits depend triangularly on the bits below), a CrossJoin (an LFSR with
nonlinear terms added), an FCSR (carries instead of XORs), and Boolean
functions that are sparse, dense, deep or wide.
"""
import functools
import random

import galois
import numpy as np
import sympy

from FRLab.BooleanLogic import AND, NOT, OR, VAR, XOR, BooleanFunction
from FRLab.BooleanLogic.ChainingGeneration.Templates import (
    arman_template,
    fast_template,
)

from FRLab.FeedbackFunctions import (
    CMPR,
    FCSR,
    MPR,
    CrossJoin,
    Fibonacci,
    Galois,
    TFunction,
)


def _seed(n: int) -> None:
    random.seed(n)
    np.random.seed(n)


# ── polynomials ──────────────────────────────────────────────────────────────

@functools.cache
def primitive_poly(degree: int) -> tuple[int, ...]:
    """Coefficients c_0..c_degree of the least primitive polynomial of that
    degree over GF(2), lowest first.

    "Least" is galois's ``primitive_poly(2, degree)``, the primitive
    polynomial whose coefficient vector is lexicographically smallest, so the
    choice does not depend on a table. Its reciprocal is primitive too, so
    the result is primitive whichever end a constructor reads as the
    constant term.
    """
    poly = galois.primitive_poly(2, degree)
    return tuple(int(c) for c in poly.coeffs[::-1])


# ── linear registers ─────────────────────────────────────────────────────────

def fibonacci(size: int) -> Fibonacci:
    """A Fibonacci LFSR with a primitive polynomial: period 2^size - 1."""
    return Fibonacci(size, list(primitive_poly(size)))


def galois_lfsr(size: int) -> Galois:
    """A Galois LFSR with a primitive polynomial: period 2^size - 1."""
    return Galois(size, list(primitive_poly(size)))


def mpr(size: int) -> MPR:
    """An MPR with a primitive polynomial and the default update, times x:
    period 2^size - 1 from any nonzero state."""
    return MPR(size, list(primitive_poly(size)))


# ── chained registers ────────────────────────────────────────────────────────

# each CMPR's block sizes have pairwise coprime periods 2^n - 1: the suites
# check a CMPR's period against their product (`cmpr_period`) only where they
# have measured that the state they start from lies on such a cycle
CMPR_SIZES = {
    "cmpr8": (5, 3),
    "cmpr12": (7, 5),
    "cmpr23": (11, 7, 5),
    "cmpr28": (13, 7, 5, 3),
    "cmpr61": (31, 17, 13),
}


def cmpr(
    name: str,
    template: str = "arman",
    max_and: int = 2
) -> CMPR:
    """A CMPR with the block sizes `CMPR_SIZES` gives ``name``, chained by a
    seeded template."""
    _seed(1)
    chained = CMPR([mpr(size) for size in CMPR_SIZES[name]])
    build = arman_template if template == "arman" else fast_template
    chained.generate_chaining(template=build(max_and=max_and))
    return chained


def cmpr_period(name: str) -> int:
    """The product of the block periods of ``name``: the cycle length of a
    state whose every block is nonzero."""
    product = 1
    for size in CMPR_SIZES[name]:
        product *= 2**size - 1
    return product


def attack_target() -> tuple[CMPR, BooleanFunction]:
    """The 8-bit CMPR(M5, M3) and output f = x0 x1 + x2 of the attack tests."""
    _seed(1)
    chained = CMPR([MPR(5, [1, 0, 1, 0, 0, 1], [1, 1, 0, 0, 1]), MPR(3, [1, 1, 0, 1], [1, 0, 1])])
    chained.generate_chaining(template=arman_template(max_and=2))
    return chained, XOR(AND(VAR(0), VAR(1)), VAR(2))


def larger_attack_target() -> tuple[CMPR, BooleanFunction]:
    """A 10-bit CMPR(M7, M3), chained, with the same output function."""
    _seed(2)
    chained = CMPR([MPR(7, [1, 1, 0, 0, 0, 0, 0, 1], [1, 0, 0, 0, 0, 1, 0]), MPR(3, [1, 1, 0, 1], [1, 0, 1])])
    chained.generate_chaining(template=arman_template(max_and=2))
    return chained, XOR(AND(VAR(0), VAR(1)), VAR(2))


def cube_target() -> CMPR:
    """Arman's 17-bit CMPR(M7, M5, M3, M2) of the cube-attack tests, whose
    chaining reaches across blocks so that cubes over some blocks say
    something about the others."""
    chained = CMPR([
        MPR(7, [1, 1, 0, 0, 0, 0, 0, 1], [1, 0, 0, 0, 0, 1, 0]),
        MPR(5, [1, 0, 1, 0, 0, 1], [1, 1, 0, 0, 1]),
        MPR(3, [1, 1, 0, 1], [1, 0, 1]),
        MPR(2, [1, 1, 1], [1, 1]),
    ])

    # the chaining, bit by bit:
    chained[0].add_arguments(BooleanFunction.from_ANF([True, [6], [2, 3, 7, 13]]))
    chained[1].add_arguments(BooleanFunction.from_ANF([[2], [3], [4, 9, 11, 14]]))
    chained[2].add_arguments(BooleanFunction.from_ANF([True, [10], [5, 7, 11, 15]]))
    chained[3].add_arguments(BooleanFunction.from_ANF([[5], [7], [8, 9, 14, 15]]))
    chained[4].add_arguments(BooleanFunction.from_ANF([[11], [13], [6, 7, 10, 16]]))
    chained[5].add_arguments(BooleanFunction.from_ANF([True, [14], [10, 11, 12, 13]]))
    chained[7].add_arguments(BooleanFunction.from_ANF([[10], [15], [11, 12, 13, 14]]))
    chained[8].add_arguments(BooleanFunction.from_ANF([True, [10], [11, 12, 14, 16]]))
    chained[9].add_arguments(BooleanFunction.from_ANF([[11], [12], [13, 14, 15, 16]]))

    return chained


# ── nonlinear registers of other kinds ───────────────────────────────────────

def tfunction(size: int) -> TFunction:
    """The size-bit T-function: a binary counter, with period 2^size from
    every state."""
    return TFunction(size)


def crossjoin(size: int) -> CrossJoin:
    """An LFSR of the given size with seeded nonlinear terms joined in."""
    _seed(3)
    joined = CrossJoin(size, list(primitive_poly(size)))
    joined.generate_nonlinearity(max_ands=3, tap_density=0.5)
    return joined


@functools.cache
def fcsr_connection(bits: int) -> int:
    """The least prime q of the given bit length with 2 a primitive root.

    Such a q makes the FCSR's 2-adic sequences maximal: period q - 1.
    """
    q = sympy.nextprime(2 ** (bits - 1))
    while sympy.n_order(2, q) != q - 1:
        q = sympy.nextprime(q)
    return int(q)


def fcsr(bits: int) -> FCSR:
    """An FCSR whose connection integer is `fcsr_connection(bits)`."""
    q = fcsr_connection(bits)
    return FCSR(q.bit_length(), q)


# ── Boolean functions ────────────────────────────────────────────────────────

def random_anf(
    num_vars: int,
    num_terms: int,
    max_degree: int,
    seed: int
) -> BooleanFunction:
    """A seeded random function in ANF: ``num_terms`` monomials of degree 1
    to ``max_degree`` over ``num_vars`` variables."""
    rng = random.Random(seed)
    terms = [sorted(rng.sample(range(num_vars), rng.randint(1, max_degree))) for _ in range(num_terms)]
    return BooleanFunction.from_ANF(terms)


def random_dag(
    num_vars: int,
    num_gates: int,
    seed: int
) -> BooleanFunction:
    """A seeded random circuit of AND, XOR, OR and NOT gates, each reading
    two or three earlier nodes (a NOT reads one), so that nodes are shared: a
    DAG rather than a tree. The output XORs the last eight gates."""
    rng = random.Random(seed)
    nodes: list[BooleanFunction] = [VAR(i) for i in range(num_vars)]

    for _ in range(num_gates):
        kind = rng.choice((AND, XOR, XOR, OR, NOT))
        if kind is NOT:
            nodes.append(NOT(rng.choice(nodes)))
        else:
            nodes.append(kind(*rng.sample(nodes, rng.randint(2, 3))))

    return XOR(*nodes[-8:])


def random_circuit(
    num_vars: int,
    num_gates: int,
    seed: int
) -> BooleanFunction:
    """A seeded random circuit like `random_dag`, but whose output XORs every
    gate that no other gate reads, so that every gate is part of it."""
    rng = random.Random(seed)
    nodes: list[BooleanFunction] = [VAR(i) for i in range(num_vars)]
    read: set[int] = set()

    for _ in range(num_gates):
        kind = rng.choice((AND, XOR, XOR, OR, NOT))
        chosen = (
            [rng.randrange(len(nodes))] if kind is NOT
            else rng.sample(range(len(nodes)), rng.randint(2, 3))
        )
        read.update(chosen)
        nodes.append(kind(*[nodes[i] for i in chosen]))

    # the output reads every gate nothing else reads
    return XOR(*[node for i, node in enumerate(nodes) if i >= num_vars and i not in read])


def majority(num_vars: int) -> BooleanFunction:
    """The majority function of an odd number of variables, as the OR of
    every AND of (n + 1) / 2 of them: a symmetric function, where the random
    ones have no structure."""
    from itertools import combinations
    need = (num_vars + 1) // 2
    return OR(*[AND(*[VAR(i) for i in chosen]) for chosen in combinations(range(num_vars), need)])
