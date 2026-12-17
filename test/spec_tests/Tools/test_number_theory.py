"""Tests for AlgClosure.NumberTheory."""
from math import gcd, lcm

import galois
import pytest
import sympy

import FRLab.Tools.AlgClosure.NumberTheory as number_theory

# x^5 + x^2 + 1, as coefficients [a0, a1, ..., a5] -- the library's convention
_BASE = [1, 0, 1, 0, 0, 1]
_DEGREE = len(_BASE) - 1


@pytest.mark.parametrize(
    "d", [d for d in range(1, 2 ** _DEGREE - 1) if gcd(d, 2 ** _DEGREE - 1) == 1]
)
def test_decimation_gives_the_minimal_polynomial_of_alpha_to_the_d(d):
    """Decimating an m-sequence by d gives an m-sequence of the same degree.

    With alpha a root of the base polynomial, the base sequence is
    s_t = Tr(c * alpha^t), so the decimated one s_{dt} = Tr(c * (alpha^d)^t)
    has alpha^d as a characteristic root, and its connection polynomial is the
    minimal polynomial of alpha^d. Every d coprime to 2^n - 1 keeps alpha^d
    primitive, so that polynomial is primitive of degree n too.

    `galois` lists coefficients highest degree first, so its polynomials are
    reversed into the library's [a0, ..., an] before comparing -- and the
    comparison is against the minimal polynomial itself, not its reciprocal.
    """
    field = galois.GF(2 ** _DEGREE, irreducible_poly=galois.Poly(_BASE[::-1]))
    minimal = (field("x") ** d).minimal_poly()
    expected = [int(c) for c in minimal.coeffs[::-1]]

    decimated = number_theory.fast_decimate(_BASE, d)

    assert decimated == expected
    assert all(type(c) is int for c in decimated), "coefficients must be plain ints"
    assert galois.Poly(decimated[::-1]).is_primitive()


def test_decimation_by_one_is_the_identity():
    assert number_theory.fast_decimate(_BASE, 1) == _BASE


def test_decimation_composes():
    """Decimating by d then by e is decimating by d*e (mod 2^n - 1)."""
    order = 2 ** _DEGREE - 1
    twice = number_theory.fast_decimate(number_theory.fast_decimate(_BASE, 3), 5)
    assert twice == number_theory.fast_decimate(_BASE, (3 * 5) % order)


# ── multiplicative orders ────────────────────────────────────────────────────

def test_the_order_is_the_least_exponent_that_gives_one():
    # every unit of every modulus below 300, against counting through the powers
    for mod in range(1, 300):
        for num in range(mod + 1):
            if gcd(num, mod) != 1:
                continue
            power, count = num % mod, 1
            while power != 1 % mod:
                power = power * num % mod
                count += 1
            assert number_theory.order(num, mod) == count, (num, mod)


def test_the_order_of_a_residue_does_not_depend_on_its_representative():
    # 8 = 1 modulo 7, and -1 has order 2
    assert number_theory.order(8, 7) == 1
    assert number_theory.order(-1, 7) == 2
    assert number_theory.order(10**30 + 3, 7) == number_theory.order((10**30 + 3) % 7, 7)


def test_the_order_modulo_large_primes_is_least():
    # The order k of 2 modulo the primes after 10^15 is least exactly when
    # 2^k = 1 and 2^(k/p) != 1 for every prime p dividing k: the order divides
    # every exponent that gives 1, so if it were a proper divisor of k it
    # would divide k/p for some prime p, and 2^(k/p) would be 1.
    for prime in list(sympy.primerange(10**15, 10**15 + 2000))[:20]:
        k = number_theory.order(2, prime)
        assert pow(2, k, prime) == 1
        assert (prime - 1) % k == 0
        for p in sympy.factorint(k):
            assert pow(2, k // p, prime) != 1


def test_a_known_multiple_replaces_the_factorizations():
    # 2 has order 521 modulo the prime 2^521 - 1; lambda is 2^521 - 2, whose
    # factorization is out of reach, and the multiple 521 needs none.
    assert number_theory.order(2, 2**521 - 1, multiple=521) == 521
    # a multiple far above the order is reduced to it
    assert number_theory.order(2, 2**61 - 1, multiple=61 * 3**5 * 1000) == 61
    with pytest.raises(ValueError, match="not a multiple of the order"):
        number_theory.order(2, 2**61 - 1, multiple=60)


def test_a_number_sharing_a_factor_with_the_modulus_has_no_order():
    # every power of 6 is divisible by 3, so none is 1 modulo 15
    with pytest.raises(ValueError, match="share the factor 3"):
        number_theory.order(6, 15)
    with pytest.raises(ValueError, match="share the factor"):
        number_theory.order(0, 15)


@pytest.mark.parametrize("n", [3, 5, 7, 13, 17, 19, 31, 61, 89, 107, 127, 521])
def test_the_field_of_a_mersenne_prime_period_is_its_exponent(n):
    # q = 2^n - 1 divides 2^k - 1 exactly when n divides k, so the elements of
    # period q lie in GF(2^n) and no smaller field.
    assert number_theory.get_field(2**n - 1) == n


def test_the_field_of_a_period_is_the_order_of_two():
    # 21 = 3 * 7: lcm(2, 3) = 6 (the worked example of the theory page);
    # 2^11 - 1 = 23 * 89, and each factor already needs GF(2^11)
    assert number_theory.get_field(21) == 6
    assert number_theory.get_field(23) == 11
    assert number_theory.get_field(89) == 11
    assert number_theory.get_field(1) == 1
    # 2 is a primitive root modulo the prime 1,000,003: an order far past the
    # 16 * 20 degrees get_field steps through before it factors
    assert number_theory.get_field(1_000_003) == 1_000_002
    with pytest.raises(ValueError, match="share the factor 2"):
        number_theory.get_field(10)


def test_carmichaels_function_is_the_largest_order():
    # lambda(m) is the exponent of the group of units: the lcm of their
    # orders. With three prime factors it is not their totients' product over
    # their gcd: lambda(105) = lcm(2, 4, 6) = 12.
    assert number_theory.carmichael_lambda(105) == 12
    for mod in range(1, 400):
        orders = [number_theory.order(a, mod) for a in range(mod + 1) if gcd(a, mod) == 1]
        assert number_theory.carmichael_lambda(mod) == lcm(*orders), mod
