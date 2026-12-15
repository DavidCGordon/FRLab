"""`MonomialProfile` and `RootExpression` inside `numba.njit` functions.

A profile or an expression passed into a compiled function is its table
there (`Tools/RootCounting/NumbaProfiles.py`), and every operation the type
supports must give what the same operation gives in Python; one returned to
Python is a `MonomialProfile` or a `RootExpression` again. What the
operations compute is in `test_weight_tables.py`.
"""
import random

import galois
import numpy as np
from numba import njit
from numba.typed import List

from FRLab.BooleanLogic.ChainingGeneration.Templates import arman_template

from FRLab.FeedbackFunctions.CMPR import CMPR
from FRLab.FeedbackFunctions.MPR import MPR

from FRLab.Tools.RootCounting.JordanSet import JordanSet
from FRLab.Tools.RootCounting.MonomialProfile import MonomialProfile, TermSet
from FRLab.Tools.RootCounting.RootExpression import RootExpression


@njit
def _operations(a, b):
    return a + b, a ^ b, a * b, a & b, ~a, a == b, a * b + a == b * a + a, len(a)


def test_profile_operations_in_a_compiled_function_match_python():
    sizes = [7, 5, 3, 2]
    random.seed(21)

    for _ in range(40):
        profiles = []
        # from the zero profile (no terms) up to several terms
        for _ in range(2):
            terms = []
            for _ in range(random.randint(0, 5)):
                blocks = random.sample(range(4), random.randint(0, 4))
                terms.append(TermSet(
                    {b: sizes[b] for b in blocks}, {b: random.randint(1, sizes[b]) for b in blocks}
                ))
            profiles.append(MonomialProfile(terms))
        a, b = profiles

        total, xor, product, conjunction, complement, equal, same, length = _operations(a, b)
        assert isinstance(total, MonomialProfile)
        assert total == a + b
        assert xor == a ^ b
        assert product == a * b
        assert conjunction == a & b
        assert complement == ~a
        assert equal == (a == b)
        assert same
        assert length == len(a)
        assert product.upper() == (a * b).upper()


def test_expression_operations_in_a_compiled_function_match_python():
    degrees = [7, 5, 3, 2]
    random.seed(22)

    for _ in range(40):
        expressions = []
        for _ in range(2):
            table = {}
            for _ in range(random.randint(0, 5)):
                fields = tuple(sorted(random.sample(degrees, random.randint(0, 4))))
                # lengths up to 70, so that some terms need a second word of
                # length bits
                term = JordanSet(
                    {field: random.randint(1, field) for field in fields},
                    set(random.sample(range(1, 71), random.randint(1, 3)))
                )
                if fields not in table:
                    table[fields] = set()
                table[fields].add(term)
            expressions.append(RootExpression(table))
        a, b = expressions

        total, xor, product, conjunction, complement, equal, same, length = _operations(a, b)
        assert isinstance(total, RootExpression)
        assert total == a + b
        assert xor == a ^ b
        assert product == a * b
        assert conjunction == a & b
        assert complement == ~a
        assert equal == (a == b)
        assert same
        assert length == len(a)
        assert product.upper() == (a * b).upper()
        assert product.lower() == (a * b).lower()


def test_a_typed_list_of_profiles_passes_in():
    @njit
    def product_of_all(items):
        total = items[0]
        for item in items[1:]:
            total = total * item
        return total

    # The state bits of a CMPR, one profile and one expression each: the
    # product of all of them is the profile of the monomial x_0 x_1 ... x_{n-1}.
    cmpr = CMPR([MPR(5, [1, 0, 1, 0, 0, 1], [1, 1, 0, 0, 1]), MPR(3, [1, 1, 0, 1], [1, 0, 1])])
    random.seed(23)
    np.random.seed(23)
    cmpr.generate_chaining(template=arman_template(max_and=2))

    profiles = cmpr.monomial_profiles()
    expected = profiles[0]
    for profile in profiles[1:]:
        expected = expected * profile
    assert product_of_all(List(profiles)) == expected

    expressions = cmpr.root_expressions()
    expected = expressions[0]
    for expression in expressions[1:]:
        expected = expected * expression
    result = product_of_all(List(expressions))
    assert result == expected
    assert result.upper() == expected.upper()


def test_long_programs_in_a_compiled_function_match_python():
    # Every bit of a 28-bit CMPR, its profile and its expression: for 300
    # seeded output functions of two to four bits per product and three
    # products each, the compiled function and Python build the same
    # profile and expression, and the sums reach more than 16 terms.
    @njit
    def outputs(items, products):
        results = List()
        for function in range(products.shape[0] // 3):
            total = items[products[3 * function, 0]]
            for row in range(3 * function, 3 * function + 3):
                product = items[products[row, 0]]
                for column in range(1, products.shape[1]):
                    if products[row, column] >= 0:
                        product = product * items[products[row, column]]
                total = product if row == 3 * function else total + product

            results.append(total)

        return results

    random.seed(24)
    np.random.seed(24)
    cmpr = CMPR([
        MPR(size, [int(c) for c in galois.primitive_poly(2, size).coeffs[::-1]]) for size in (13, 7, 5, 3)
    ])
    cmpr.generate_chaining(template=arman_template(max_and=2))

    # one row per product: its bits, -1 for the places it leaves empty
    products = np.array([
        (random.sample(range(cmpr.size), random.randint(2, 4)) + [-1, -1])[:4] for _ in range(3 * 300)
    ])

    for items in (cmpr.monomial_profiles(), cmpr.root_expressions()):
        compiled = outputs(List(items), products)

        largest = 0
        for function in range(300):
            total = None
            for row in range(3 * function, 3 * function + 3):
                product = items[products[row, 0]]
                for bit in products[row, 1:]:
                    if bit >= 0:
                        product = product * items[bit]
                total = product if total is None else total + product

            assert compiled[function] == total
            assert compiled[function].upper() == total.upper()
            largest = max(largest, len(total))
        assert largest > 16
