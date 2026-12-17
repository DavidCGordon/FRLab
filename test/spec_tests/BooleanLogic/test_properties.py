"""The measurements of FRLab.BooleanLogic.Properties, each against its definition.

The module computes everything from the Walsh transform or by linear algebra
over GF(2). The tests here compute the same quantities the slow way, straight
from the definitions, on functions small enough to enumerate.
"""
import random
from itertools import combinations, product

import numpy as np
import pytest

from FRLab.BooleanLogic import AND, CONST, NAND, NOR, NOT, OR, VAR, XNOR, XOR
from FRLab.BooleanLogic.Properties import (
    algebraic_immunity,
    correlation_immunity,
    is_balanced,
    nonlinearity,
    resiliency,
    truth_table,
    walsh_spectrum,
)

# ── the truth table ──────────────────────────────────────────────────────────

def test_truth_table_agrees_with_eval_through_every_gate():
    """Entry x is the value at the input whose variable j is bit j of x."""
    x = [VAR(i) for i in range(5)]
    function = XOR(
        AND(x[0], OR(x[1], x[2])),
        NAND(x[3], x[4], x[0]),
        NOR(x[1], NOT(x[4])),
        XNOR(x[2], x[3]),
        CONST(1),
    )
    table = truth_table(function)
    assert table.dtype == np.uint8
    for index in range(32):
        state = [(index >> j) & 1 for j in range(5)]
        assert table[index] == int(function.eval(state)), index


def test_truth_table_numbers_its_inputs_by_the_variables_given():
    """The j-th variable listed is bit j of the index, whatever its own index is."""
    function = AND(VAR(7), NOT(VAR(2)))
    # by default the variables are sorted: x2 is bit 0 and x7 is bit 1
    assert truth_table(function).tolist() == [0, 0, 1, 0]
    assert truth_table(function, [7, 2]).tolist() == [0, 1, 0, 0]
    # a variable the function does not read doubles the table
    assert truth_table(function, [2, 5, 7]).tolist() == [0, 0, 0, 0, 1, 0, 1, 0]


def test_truth_table_of_a_function_without_variables_is_its_constant():
    assert truth_table(CONST(1)).tolist() == [1]
    assert truth_table(CONST(0), [3, 4]).tolist() == [0, 0, 0, 0]
    assert truth_table(XOR(CONST(1), CONST(1))).tolist() == [0]


def test_truth_table_rejects_variables_that_leave_one_out_or_repeat():
    function = XOR(VAR(0), VAR(3))
    with pytest.raises(ValueError, match="reads"):
        truth_table(function, [0, 1])
    with pytest.raises(ValueError, match="twice"):
        truth_table(function, [0, 3, 3])


# ── the Walsh transform ──────────────────────────────────────────────────────

def test_walsh_spectrum_is_the_sum_it_is_defined_as():
    """W(a) = sum over x of (-1)^(f(x) + a.x), with a.x the parity of x & a."""
    random.seed(11)
    x = [VAR(i) for i in range(5)]
    for _ in range(10):
        function = XOR(*(AND(*random.sample(x, random.randint(1, 3))) for _ in range(4)))
        table = truth_table(function, range(5)).tolist()
        expected = [
            sum((-1) ** (table[point] ^ ((point & a).bit_count() & 1)) for point in range(32))
            for a in range(32)
        ]
        assert walsh_spectrum(function, range(5)).tolist() == expected


def test_nonlinearity_is_the_distance_to_the_nearest_affine_function():
    """The least number of inputs on which f differs from a.x or a.x + 1."""
    random.seed(12)
    x = [VAR(i) for i in range(4)]
    for _ in range(10):
        function = XOR(*(AND(*random.sample(x, random.randint(1, 3))) for _ in range(3)))
        table = truth_table(function, range(4)).tolist()
        distances = []
        for a, constant in product(range(16), (0, 1)):
            affine = [((point & a).bit_count() & 1) ^ constant for point in range(16)]
            distances.append(sum(u != v for u, v in zip(table, affine, strict=True)))
        assert nonlinearity(function, range(4)) == min(distances)


def test_balance_is_half_ones():
    assert is_balanced(XOR(VAR(0), AND(VAR(1), VAR(2))))
    assert not is_balanced(AND(VAR(0), VAR(1)))
    assert not is_balanced(CONST(1))


# ── correlation immunity ─────────────────────────────────────────────────────

def test_correlation_immunity_is_independence_from_every_m_inputs():
    """The order found from the Walsh transform is the order of the definition.

    f is correlation immune of order m when fixing any m of its inputs, to
    any values, leaves the proportion of inputs with f = 1 unchanged. The
    module tests instead that W(a) = 0 for 1 <= weight(a) <= m (Xiao and
    Massey); here the definition is applied directly.
    """
    random.seed(13)
    x = [VAR(i) for i in range(5)]
    functions = [
        XOR(x[0], x[1], x[2]),                    # order 2, the most for 3 variables
        XOR(AND(x[0], x[1]), x[2], x[3]),         # order 1
        AND(x[0], x[1]),                          # order 0
        XOR(AND(XOR(x[0], x[1]), XOR(x[2], x[3])), x[4]),
    ]
    functions += [XOR(*(AND(*random.sample(x, random.randint(1, 2))) for _ in range(3))) for _ in range(8)]
    for function in functions:
        variables = sorted(function.idxs_used())
        n = len(variables)
        table = truth_table(function).tolist()
        ones = sum(table)
        order = 0
        for m in range(1, n + 1):
            immune = True
            for fixed in combinations(range(n), m):
                mask = sum(1 << j for j in fixed)
                for values in range(1 << n):
                    if values & ~mask:
                        continue
                    restricted = [table[point] for point in range(1 << n) if point & mask == values]
                    # the proportion of ones on the restriction equals the whole proportion
                    if sum(restricted) * (1 << n) != ones * len(restricted):
                        immune = False
            if not immune:
                break
            order = m
        assert correlation_immunity(function) == order, function


def test_resiliency_is_correlation_immunity_of_a_balanced_function():
    x = [VAR(i) for i in range(4)]
    assert resiliency(XOR(x[0], x[1], x[2])) == 2
    assert resiliency(XOR(AND(x[0], x[1]), x[2])) == 0
    # an unbalanced function is not resilient of any order, however immune it is
    assert resiliency(AND(x[0], x[1])) == -1
    assert resiliency(CONST(0)) == -1


# ── algebraic immunity ───────────────────────────────────────────────────────

def test_algebraic_immunity_is_the_least_degree_of_an_annihilator():
    """Checked against a search through every polynomial of each degree.

    A polynomial g in 4 variables is a subset of the 16 monomials. For each
    degree d in turn, every nonzero g of degree at most d is tried: it
    annihilates f when f g = 0 everywhere, and f + 1 when (f + 1) g = 0.
    """
    random.seed(14)
    x = [VAR(i) for i in range(4)]
    monomials = sorted(range(16), key=lambda mask: mask.bit_count())
    # the truth table of each monomial: 1 at the points that cover its mask
    tables = {mask: sum(1 << point for point in range(16) if point & mask == mask) for mask in monomials}
    for _ in range(12):
        function = XOR(*(AND(*random.sample(x, random.randint(1, 4))) for _ in range(random.randint(1, 4))))
        table = truth_table(function, range(4)).tolist()
        support = sum(1 << point for point in range(16) if table[point])
        complement = support ^ 0xFFFF

        expected = None
        for degree in range(5):
            allowed = [mask for mask in monomials if mask.bit_count() <= degree]
            for chosen in range(1, 1 << len(allowed)):
                g = 0
                for position, mask in enumerate(allowed):
                    if (chosen >> position) & 1:
                        g ^= tables[mask]
                # g vanishes on the support of f, or on the support of f + 1
                if g & support == 0 or g & complement == 0:
                    expected = degree
                    break
            if expected is not None:
                break
        assert algebraic_immunity(function, range(4)) == expected, function


def test_algebraic_immunity_of_known_functions():
    x = [VAR(i) for i in range(5)]
    # a constant is annihilated by the constant 1, of degree 0
    assert algebraic_immunity(CONST(1)) == 0
    # x0 x1 is annihilated by x0 + 1
    assert algebraic_immunity(AND(x[0], x[1])) == 1
    assert algebraic_immunity(XOR(x[0], x[1], x[2])) == 1
    # the majority of three variables reaches the bound ceil(3 / 2)
    assert algebraic_immunity(XOR(AND(x[0], x[1]), AND(x[0], x[2]), AND(x[1], x[2]))) == 2
