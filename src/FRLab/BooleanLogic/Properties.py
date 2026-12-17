"""Cryptographic properties of a Boolean function, measured from its truth table.

Balance, nonlinearity, correlation immunity, resiliency and algebraic immunity
of a function of n variables, each computed from all 2^n of its values, so
these are for functions of up to about twenty variables (algebraic immunity:
about a dozen).

Throughout, the variables of a function are the indices it reads, in
increasing order, unless a list is given; the input x assigns bit j of its
index to the j-th variable.

See docs/theory/boolean-functions/Cryptographic Properties.md for the
definitions and the theorems the measurements rest on.
"""
from collections.abc import Sequence
from itertools import combinations
from typing import Any

import numpy as np

from FRLab.BooleanLogic.BooleanFunction import BooleanFunction


class _Column:
    """The values of a function on every input at once, as an array of 0s and 1s.

    `eval_ANF` combines values with `^`, `&` and inversion only, so an object
    with those three evaluates a function on all 2^n inputs in one walk. A
    constant met on the way is an int (or bool), which stands for the column
    holding it everywhere.
    """

    __slots__ = ("values",)

    def __init__(self, values: np.ndarray) -> None:
        self.values = values

    def __xor__(self, other: Any) -> "_Column":
        other_values = other.values if isinstance(other, _Column) else int(other) & 1
        return _Column(self.values ^ other_values)

    def __and__(self, other: Any) -> "_Column":
        other_values = other.values if isinstance(other, _Column) else int(other) & 1
        return _Column(self.values & other_values)

    __rxor__ = __xor__
    __rand__ = __and__

    def __invert__(self) -> "_Column":
        return _Column(self.values ^ 1)


def _variables(
    function: BooleanFunction,
    variables: Sequence[int] | None
) -> list[int]:
    """The variables a measurement runs over: those given, or those the function reads.

    :param function: The function measured.
    :type function: BooleanFunction
    :param variables: The variables, or None for the indices the function reads, sorted.
    :type variables: Sequence[int] | None
    :return: The variables, in the order that numbers the inputs.
    :rtype: list[int]
    :raises ValueError: If the function reads a variable that is not listed, or
        one is listed twice.
    """
    used = function.idxs_used()
    if variables is None:
        return sorted(used)

    listed = list(variables)
    if len(set(listed)) != len(listed):
        raise ValueError(f"a variable is listed twice in {listed}")
    if not used <= set(listed):
        raise ValueError(
            f"the function reads {sorted(used - set(listed))}, which are not among the variables given"
        )
    return listed


def truth_table(
    function: BooleanFunction,
    variables: Sequence[int] | None = None
) -> np.ndarray:
    """The values of a function on all 2^n inputs.

    Entry x is the value at the input whose j-th variable is bit j of x.

    :param function: The function.
    :type function: BooleanFunction
    :param variables: The variables, in the order that numbers the inputs.
        Defaults to the indices the function reads, in increasing order. A
        listed variable the function does not read doubles the table.
    :type variables: Sequence[int] | None
    :return: The 2^n values, each 0 or 1.
    :rtype: numpy.ndarray
    :raises ValueError: If the function reads a variable that is not listed, or
        one is listed twice.
    """
    order = _variables(function, variables)
    inputs = np.arange(1 << len(order), dtype=np.int64)
    columns = {variable: _Column(((inputs >> j) & 1).astype(np.uint8)) for j, variable in enumerate(order)}

    value = function.eval_ANF(columns)
    if isinstance(value, _Column):
        return value.values

    # a function with no variable left in it evaluates to its constant
    return np.full(len(inputs), int(value) & 1, dtype=np.uint8)


def walsh_spectrum(
    function: BooleanFunction,
    variables: Sequence[int] | None = None
) -> np.ndarray:
    """The Walsh transform of a function: its correlation with every linear function.

    Entry a is W(a), the sum over all inputs x of (-1)^(f(x) + a.x), where a.x
    is the sum of the bits of x selected by a. It is 2^n minus twice the
    number of inputs on which f differs from the linear function x -> a.x.

    :param function: The function f.
    :type function: BooleanFunction
    :param variables: The variables, as for `truth_table`.
    :type variables: Sequence[int] | None
    :return: The 2^n values W(a), as int64.
    :rtype: numpy.ndarray
    :raises ValueError: As for `truth_table`.
    """
    spectrum = 1 - 2 * truth_table(function, variables).astype(np.int64)

    # the fast Walsh-Hadamard transform: one butterfly per variable
    half = 1
    while half < len(spectrum):
        pairs = spectrum.reshape(-1, 2, half)
        low, high = pairs[:, 0, :].copy(), pairs[:, 1, :].copy()
        pairs[:, 0, :] = low + high
        pairs[:, 1, :] = low - high
        half *= 2

    return spectrum


def is_balanced(
    function: BooleanFunction,
    variables: Sequence[int] | None = None
) -> bool:
    """Whether a function takes the values 0 and 1 equally often.

    :param function: The function.
    :type function: BooleanFunction
    :param variables: The variables, as for `truth_table`.
    :type variables: Sequence[int] | None
    :return: True if exactly half of its 2^n values are 1.
    :rtype: bool
    :raises ValueError: As for `truth_table`.
    """
    table = truth_table(function, variables)
    return 2 * int(table.sum()) == len(table)


def nonlinearity(
    function: BooleanFunction,
    variables: Sequence[int] | None = None
) -> int:
    """The least number of inputs on which a function differs from an affine function.

    An affine function is x -> a.x or its complement, and f differs from
    those two on (2^n - W(a)) / 2 and (2^n + W(a)) / 2 inputs, so the least
    over all a is 2^(n-1) - M / 2, where M is the largest absolute value of
    W(a).

    :param function: The function f.
    :type function: BooleanFunction
    :param variables: The variables, as for `truth_table`.
    :type variables: Sequence[int] | None
    :return: The nonlinearity.
    :rtype: int
    :raises ValueError: As for `truth_table`.
    """
    spectrum = walsh_spectrum(function, variables)
    return (len(spectrum) - int(np.abs(spectrum).max())) // 2


def correlation_immunity(
    function: BooleanFunction,
    variables: Sequence[int] | None = None
) -> int:
    """The largest m for which a function is correlation immune of order m.

    A function is correlation immune of order m when its value is
    statistically independent of every m of its inputs, the inputs being
    uniform and independent. By the Xiao-Massey characterization that holds
    exactly when W(a) = 0 for every a with between 1 and m bits set, which is
    what is tested here.

    :param function: The function.
    :type function: BooleanFunction
    :param variables: The variables, as for `truth_table`.
    :type variables: Sequence[int] | None
    :return: The order, between 0 and n; n for a constant function.
    :rtype: int
    :raises ValueError: As for `truth_table`.
    """
    spectrum = walsh_spectrum(function, variables)
    weights = np.array([a.bit_count() for a in range(len(spectrum))])

    # the weights of the nonzero a with W(a) != 0
    correlated = weights[(spectrum != 0) & (weights > 0)]
    if len(correlated) == 0:
        return int(weights.max())
    return int(correlated.min()) - 1


def resiliency(
    function: BooleanFunction,
    variables: Sequence[int] | None = None
) -> int:
    """The largest m for which a function is m-resilient, or -1 if it is not balanced.

    A function is m-resilient when it is balanced and correlation immune of
    order m; 0-resilient is balanced.

    :param function: The function.
    :type function: BooleanFunction
    :param variables: The variables, as for `truth_table`.
    :type variables: Sequence[int] | None
    :return: The order, or -1 for an unbalanced function.
    :rtype: int
    :raises ValueError: As for `truth_table`.
    """
    if not is_balanced(function, variables):
        return -1
    return correlation_immunity(function, variables)


def algebraic_immunity(
    function: BooleanFunction,
    variables: Sequence[int] | None = None
) -> int:
    """The least degree of a nonzero function g with f g = 0 or (f + 1) g = 0.

    g annihilates f exactly when g is 0 at every input where f is 1. A
    nonzero g of degree at most d with that property exists exactly when the
    monomials of degree at most d, restricted to those inputs, are linearly
    dependent over GF(2): when the matrix with a row for each such input and a
    column for each monomial has rank below its number of columns. The rank is
    found here for d = 0, 1, ... and for both f and f + 1.

    The matrix for degree d has up to 2^n rows and as many columns as there
    are monomials of degree at most d, so this is for about a dozen variables.

    :param function: The function f.
    :type function: BooleanFunction
    :param variables: The variables, as for `truth_table`.
    :type variables: Sequence[int] | None
    :return: The algebraic immunity; 0 for a constant function.
    :rtype: int
    :raises ValueError: As for `truth_table`.
    """
    table = truth_table(function, variables)
    num_variables = len(table).bit_length() - 1
    monomials: list[int] = []

    for degree in range(num_variables + 1):
        # each monomial as the mask of its variables:
        # it is 1 at x when x covers the mask
        monomials += [sum(1 << j for j in chosen) for chosen in combinations(range(num_variables), degree)]

        for value in (1, 0):
            # one row per input where the function is `value`, as an int with
            # bit c set when monomial c is 1 there
            pivots: dict[int, int] = {}
            for x in np.flatnonzero(table == value).tolist():
                row = 0
                for column, mask in enumerate(monomials):
                    if x & mask == mask:
                        row |= 1 << column

                # reduce by the rows kept so far, each filed under its highest bit
                while row:
                    top = row.bit_length() - 1
                    if top not in pivots:
                        pivots[top] = row
                        break
                    row ^= pivots[top]

            # rank below the number of columns: a nonzero annihilator of this degree
            if len(pivots) < len(monomials):
                return degree

    return num_variables
