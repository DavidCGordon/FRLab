from functools import cache
from itertools import chain, combinations
from math import comb


def choose(
    n: int,
    k: int
) -> int:
    """The binomial coefficient C(n, k), as an exact integer.

    :param n: The size of the set.
    :type n: int
    :param k: The size of the subsets counted.
    :type k: int
    :return: The number of `k`-element subsets of an `n`-element set; 0 when
        `k > n` or `k < 0`, there being no such subset.
    :rtype: int
    """
    if k < 0:
        return 0
    return comb(n, k)


@cache
def binsum(
    n: int,
    d: int
) -> int:
    """The number of nonempty subsets of at most `d` elements of an `n`-element set.

    This is the size of the class <n . d>, of a monomial profile or of a root
    expression: the sum of C(n, k) for k from 1 to d (Proposition 1).

    :param n: The size of the set.
    :type n: int
    :param d: The largest subset size counted.
    :type d: int
    :return: The count, an exact integer.
    :rtype: int
    """
    tot = 0
    for k in range(1,d+1):
        tot += comb(n,k)
    return tot


def powerset(ls):
    "powerset([1,2,3]) --> () (1,) (2,) (3,) (1,2) (1,3) (2,3) (1,2,3)"
    return chain.from_iterable(combinations(ls, r) for r in range(len(ls)+1))
