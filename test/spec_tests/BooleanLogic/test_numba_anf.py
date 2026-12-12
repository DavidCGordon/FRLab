"""Tests for BooleanANF inside numba.njit functions.

A BooleanANF passed into a compiled function is its graded arrays there, and
every operation the type supports must give the polynomial the same operation
gives in Python, for ANFs from both of BooleanANF's tiers (a frozenset of ints
up to SMALL_TERMS monomials, graded arrays above), over ints and over other
variables; an ANF returned to Python is a BooleanANF again.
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


# the second list has no ints: an ANF over an int and a string variable mixes
# the two forms, which a compiled function cannot combine (tested below)
@pytest.mark.parametrize("variables", [list(range(100)), ["a", "b", ("s", 1), None]])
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


def test_anfs_over_ints_and_over_other_variables_do_not_mix_in_a_compiled_function():
    # the map from other variables to indices lives in Python, so a compiled
    # function cannot bring the two forms to the same indices
    with pytest.raises(ValueError, match="cannot be combined"):
        _operations(BooleanANF([["x"]]), BooleanANF([[1]]))


def test_a_constant_combines_with_either_form_in_a_compiled_function():
    named = BooleanANF([["x"], ["y", "z"]])
    for constant in (BooleanANF(), BooleanANF([True])):
        total, _, product, *_ = _operations(named, constant)
        assert total == named + constant
        assert product == named * constant
