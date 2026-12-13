"""Tests for BooleanANF inside numba.njit functions.

A BooleanANF passed into a compiled function is its graded arrays over its
own space of variables there, and every operation the type supports must give
the polynomial the same operation gives in Python, for ANFs from both of
BooleanANF's tiers (a frozenset up to SMALL_TERMS monomials, graded arrays
above), over ints, over other variables and over both; an ANF returned to
Python is a BooleanANF again.
"""
import random

import pytest
from numba import njit
from numba.typed import List

from FRLab.BooleanLogic.BooleanANF import SMALL_TERMS, BooleanANF


@njit
def _operations(a, b):
    # (a + b) + b is a again, reached by another route
    return a + b, a ^ b, a * b, a & b, ~a, a == b, (a + b) + b == a, len(a), a.degree()


@pytest.mark.parametrize("variables", [
    list(range(100)),                       # ints: the small tier holds them as bitsets
    ["a", "b", ("s", 1), None],             # named variables
    [0, 5, "k", ("s", 2), 5000, 2**40],     # both, and ints too large to be bits
])
def test_operations_in_a_compiled_function_match_python(variables):
    rng = random.Random(len(variables))
    # from one monomial to past the small tier, so both tiers enter the function
    for size in (1, 3, SMALL_TERMS, 3 * SMALL_TERMS):
        a, b = (BooleanANF([rng.sample(variables, rng.randint(0, 3)) for _ in range(size)]) for _ in range(2))
        total, xor, product, conjunction, complement, equal, reflexive, length, degree = _operations(a, b)
        assert isinstance(total, BooleanANF)
        assert total == a + b
        assert xor == a ^ b
        assert product == a * b
        assert conjunction == a & b
        assert complement == ~a
        assert equal == (a == b)
        assert reflexive
        assert length == len(a)
        assert degree == a.degree()


def test_a_typed_list_of_anfs_passes_in():
    @njit
    def square_sum(polynomials):
        total = polynomials[0] * polynomials[0]
        for p in polynomials[1:]:
            total = total + p * p
        return total

    random.seed(4)
    polynomials = [BooleanANF([random.sample(range(40), random.randint(1, 3)) for _ in range(10)])
                   for _ in range(8)]
    expected = polynomials[0] * polynomials[0]
    for p in polynomials[1:]:
        expected = expected + p * p
    assert square_sum(List(polynomials)) == expected


def test_a_sum_not_yet_merged_passes_in():
    @njit
    def plus_one(a):
        return a + a * a + a + a * a, len(a)

    # a sum of a large polynomial and a small one is held unmerged until it is
    # read; passing it in reads it
    random.seed(5)
    large = BooleanANF([random.sample(range(90), random.randint(1, 3)) for _ in range(2000)])
    total = large + BooleanANF([[0, 1]]) + BooleanANF([[2]])
    zero, length = plus_one(total)
    assert zero == BooleanANF()
    assert length == len(large.terms ^ {frozenset({0, 1}), frozenset({2})})


def test_anfs_over_different_variables_combine_in_a_compiled_function():
    # each ANF arrives over its own space; the two meet in the union of their
    # spaces, so an int-only ANF and a named one combine as they do in Python
    ints, named = BooleanANF([[1], [2, 3]]), BooleanANF([["x"], ["x", 1]])
    total, _, product, *_ = _operations(ints, named)
    assert total == ints + named
    assert product == ints * named


def test_a_constant_combines_with_either_form_in_a_compiled_function():
    named = BooleanANF([["x"], ["y", "z"]])
    for constant in (BooleanANF(), BooleanANF([True])):
        total, _, product, *_ = _operations(named, constant)
        assert total == named + constant
        assert product == named * constant
