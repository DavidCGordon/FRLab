"""Tests for AlgClosure.DLP: discrete logarithms in GF(2^n).

An element is a coefficient list, entry i the coefficient of x^i, and inside
the module an integer with bit i the coefficient of x^i. `galois` writes an
element as the same integer, so its fields are the independent reference
where they are small enough to list.
"""
import random

import galois
import numpy as np
import pytest
import sympy

from FRLab.Tools.AlgClosure.DLP import (
    DLP_brute_force,
    _as_fraction,
    _degree,
    _irreducibles,
    _multiply,
    _power,
    _smooth_steps,
    _solve_modulo,
    _times_table,
    discrete_logarithm,
)

# Primitive polynomials, as the exponents of their terms. 2^89 - 1 is prime, so
# an irreducible polynomial of degree 89 is primitive.
_TERMS = {
    17: (17, 3, 0),
    31: (31, 3, 0),
    42: (42, 7, 4, 3, 0),
    59: (59, 7, 4, 2, 0),
    61: (61, 5, 2, 1, 0),
    64: (64, 4, 3, 1, 0),
    67: (67, 5, 2, 1, 0),
    89: (89, 38, 0),
    96: (96, 10, 9, 6, 0),
}


def test_the_polynomials_used_here_are_irreducible():
    for n, terms in _TERMS.items():
        assert max(terms) == n
        # galois lists coefficients from the highest degree down
        coefficients = [1 if n - i in terms else 0 for i in range(n + 1)]
        assert galois.Poly(coefficients, field=galois.GF(2)).is_irreducible(), n


# ── every logarithm of a small field ─────────────────────────────────────────

@pytest.mark.parametrize("n", range(2, 9))
def test_every_logarithm_in_a_small_field_matches_the_list_of_powers(n):
    # For irreducible polynomials of degree n (all of them up to degree 5, four
    # above) and several bases, the powers of the base are listed with galois,
    # and each of the 2^n elements must get the exponent the list gives it, or
    # None when it is not listed: zero, and the elements outside the subgroup
    # a non-generator spans.
    random.seed(n)
    irreducibles = list(galois.irreducible_polys(2, n))
    for irreducible in irreducibles if n <= 5 else random.sample(irreducibles, 4):
        polynomial = [int(c) for c in irreducible.coeffs[::-1]]
        field = galois.GF(2**n, irreducible_poly=irreducible)
        for base in random.sample(range(1, 2**n), min(6, 2**n - 1)):
            exponent_of = {}
            power = field(1)
            exponent = 0
            while int(power) not in exponent_of:
                exponent_of[int(power)] = exponent
                power = power * field(base)
                exponent += 1
            dlp = discrete_logarithm(polynomial, [(base >> i) & 1 for i in range(n)])
            for element in range(2**n):
                found = dlp([(element >> i) & 1 for i in range(n)])
                assert found == exponent_of.get(element), (polynomial, base, element)


def test_the_field_of_two_elements():
    # GF(2) = GF(2)[x] / (x + 1): its one nonzero element is 1 = 1^0
    dlp = discrete_logarithm([1, 1], [1])
    assert dlp([1]) == 0
    assert dlp([0]) is None


def test_it_agrees_with_the_register_that_defines_the_logarithm():
    # DLP_brute_force clocks an MPR multiplying by the base from the state 1,
    # and returns the step at which it reaches the element. In GF(2^9) with
    # x^9 + x^4 + 1 the base x^2 + x generates the group and x^3 (of order 73,
    # since x has order 511 = 7 * 73) does not.
    polynomial = [1, 0, 0, 0, 1, 0, 0, 0, 0, 1]
    random.seed(9)
    for base in ([0, 1, 1, 0, 0, 0, 0, 0, 0], [0, 0, 0, 1, 0, 0, 0, 0, 0]):
        brute = DLP_brute_force(polynomial, base, limit=600)
        dlp = discrete_logarithm(polynomial, base)
        for _ in range(40):
            element = [random.randint(0, 1) for _ in range(9)]
            assert dlp(element) == brute(element), (base, element)


# ── at scale ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("n", [17, 31, 42, 59, 61, 64, 67, 96])
def test_logarithms_in_large_fields_recover_the_exponent(n):
    # h = x^i for random i, and the logarithm to the base x must be i. The
    # fields are chosen for what the order 2^n - 1 of x makes the method do:
    #   17, 31   one prime, searched by baby and giant steps
    #   42       3^2 * 7^2 * ...: prime powers, a digit at a time
    #   59       179951 by steps and a 42-bit prime by index calculus, joined
    #   61       2^61 - 1 is prime: index calculus alone
    #   64       two words to an element; seven small primes
    #   67, 96   two words, and a prime of 40 bits (873,000 baby steps)
    polynomial = [1 if i in _TERMS[n] else 0 for i in range(n + 1)]
    modulus = sum(1 << i for i in _TERMS[n])
    dlp = discrete_logarithm(polynomial, [0, 1] + [0] * (n - 2))
    random.seed(n)
    for _ in range(6):
        i = random.randrange(2**n - 1)
        h = _power(2, i, modulus, n)
        assert dlp([(h >> k) & 1 for k in range(n)]) == i


def test_field_powers_satisfy_the_field_identities_at_61_bits():
    # The tests above compute h = x^i with the module's own _power, so it is
    # checked here by identities no wrong reduction satisfies: a^(2^n) = a
    # (Frobenius), a^(2^n - 1) = 1, and (a b)^e = a^e b^e.
    n = 61
    modulus = sum(1 << i for i in _TERMS[n])
    random.seed(61)
    for _ in range(20):
        a = random.randrange(1, 2**n)
        b = random.randrange(1, 2**n)
        e = random.randrange(2**n)
        assert _power(a, 2**n, modulus, n) == a
        assert _power(a, 2**n - 1, modulus, n) == 1
        assert _power(_multiply(a, b, modulus, n), e, modulus, n) == _multiply(
            _power(a, e, modulus, n), _power(b, e, modulus, n), modulus, n)


def test_a_base_of_smaller_order_in_a_large_field():
    # In GF(2^59), 2^59 - 1 = 179951 * 3203431780337. The base x^179951 has
    # order the 42-bit prime, so only index calculus runs; the base
    # x^3203431780337 has order 179951. An element outside the subgroup has
    # no logarithm: x itself is in neither.
    n = 59
    polynomial = [1 if i in _TERMS[n] else 0 for i in range(n + 1)]
    modulus = sum(1 << i for i in _TERMS[n])
    random.seed(59)
    for cofactor, order in ((179951, 3203431780337), (3203431780337, 179951)):
        base = _power(2, cofactor, modulus, n)
        dlp = discrete_logarithm(polynomial, [(base >> k) & 1 for k in range(n)])
        for _ in range(5):
            i = random.randrange(order)
            h = _power(base, i, modulus, n)
            assert dlp([(h >> k) & 1 for k in range(n)]) == i
        assert dlp([0, 1] + [0] * (n - 2)) is None
        assert dlp([0] * n) is None


# ── what it refuses ──────────────────────────────────────────────────────────

def test_it_refuses_a_reducible_polynomial_and_a_zero_base():
    # x^4 + 1 = (x + 1)^4
    with pytest.raises(ValueError, match="reducible"):
        discrete_logarithm([1, 0, 0, 0, 1], [0, 1, 0, 0])
    with pytest.raises(ValueError, match="zero"):
        discrete_logarithm([1, 1, 0, 0, 1], [0, 0, 0, 0])
    # an element is at most n coefficients
    with pytest.raises(ValueError, match="higher degree"):
        discrete_logarithm([1, 1, 0, 0, 1], [0, 1, 0, 0])([0, 0, 0, 0, 1])


def test_it_refuses_a_prime_it_cannot_search():
    # 2^89 - 1 is prime and the field has more than 63 bits: neither method
    # reaches it, and the error names the prime.
    polynomial = [1 if i in _TERMS[89] else 0 for i in range(90)]
    with pytest.raises(ValueError, match=str(2**89 - 1)):
        discrete_logarithm(polynomial, [0, 1] + [0] * 87)
    # GF(2^67) has a 40-bit prime, which needs 872,834 baby steps
    polynomial = [1 if i in _TERMS[67] else 0 for i in range(68)]
    with pytest.raises(ValueError, match="above the limit of 1000"):
        discrete_logarithm(polynomial, [0, 1] + [0] * 65, limit=1000)


# ── the parts of index calculus ──────────────────────────────────────────────

def test_the_factor_base_is_the_irreducible_polynomials_up_to_the_bound():
    expected = sorted(
        int("".join(str(int(c)) for c in p.coeffs), 2)
        for degree in range(1, 9) for p in galois.irreducible_polys(2, degree)
    )
    assert _irreducibles(8) == expected
    assert len(expected) == 71


def test_an_element_is_the_quotient_of_its_two_halves():
    # _as_fraction gives r and t with r = t c modulo P, deg r <= n/2 and
    # deg t < n/2 (it stops at the first remainder of degree at most n/2).
    n = 61
    modulus = sum(1 << i for i in _TERMS[n])
    random.seed(7)
    for _ in range(200):
        c = random.randrange(1, 2**n)
        r, t = _as_fraction(c, modulus, n)
        assert r
        assert t
        assert _degree(r) <= n // 2
        assert 2 * _degree(t) < n
        assert _multiply(int(t), c, modulus, n) == int(r)


def test_each_relation_holds_in_the_field():
    # _smooth_steps reports start * c^i = product of p_j^(e_j). Each side is
    # computed separately here, a negative exponent as the power 2^n - 1 + e_j.
    n = 61
    modulus = sum(1 << i for i in _TERMS[n])
    factor_base = _irreducibles(8)
    primes = np.array(factor_base, np.uint64)
    degrees = np.array([p.bit_length() - 1 for p in factor_base], np.int64)
    start, c = 0x123456789ABCDEF, 0xFEDCBA987654321
    step = _times_table(np.array([c], np.uint64), np.array([modulus], np.uint64), n)
    steps, rows = _smooth_steps(start, step, 1, modulus, n, primes, degrees, 25, 2**40)
    assert len(steps) == 25
    assert list(steps) == sorted(set(steps.tolist()))
    for i, row in zip(steps.tolist(), rows.tolist(), strict=True):
        product = 1
        for p, e in zip(factor_base, row, strict=True):
            product = _multiply(product, _power(p, e % (2**n - 1), modulus, n), modulus, n)
        assert product == _multiply(start, _power(c, i, modulus, n), modulus, n)


def test_the_linear_solve_modulo_a_large_prime():
    # 30 random equations in 20 unknowns modulo 2^61 - 1, built from a known
    # solution; then the same with one column a copy of another, which no
    # number of equations determines.
    prime = 2**61 - 1
    random.seed(11)
    solution = [random.randrange(prime) for _ in range(20)]
    rows = np.array([[random.randint(-3, 3) for _ in range(20)] for _ in range(30)], np.int64)
    values = [sum(int(a) * x for a, x in zip(row, solution, strict=True)) for row in rows]
    assert _solve_modulo(rows, values, prime) == solution
    rows[:, 5] = rows[:, 4]
    assert _solve_modulo(rows, values, prime) is None


def test_the_order_of_the_group_splits_as_the_scale_test_says():
    # the factorizations the comments above rely on
    assert sympy.factorint(2**59 - 1) == {179951: 1, 3203431780337: 1}
    assert sympy.isprime(2**61 - 1)
    assert sympy.isprime(2**89 - 1)
    assert sympy.factorint(2**42 - 1)[3] == 2
    assert sympy.factorint(2**42 - 1)[7] == 2
    assert max(sympy.factorint(2**67 - 1)).bit_length() == 40
