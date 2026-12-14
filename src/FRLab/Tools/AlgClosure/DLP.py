"""Discrete logarithms in GF(2^n) = GF(2)[x] / P(x).

Given a base g and an element h of the field, the discrete logarithm of h is
the exponent i with g^i = h: the conversion from the polynomial form of an
element to its exponential form. The algorithms here are stated and proved
in docs/theory/foundations/roots-and-the-algebraic-closure/
Orders and Discrete Logarithms.md.

An element is given as its coefficient list, entry i the coefficient of x^i,
which is how a register holds a state; the polynomial P is given the same way,
with n + 1 entries. Inside this module an element is an integer, bit i the
coefficient of x^i, and in the compiled search an array of 64-bit words of
that integer, least significant first.

`DLP_brute_force` clocks a register until it reaches the element.
`discrete_logarithm` splits the problem over the prime factors of the base's
order (Pohlig-Hellman), and solves each part by baby steps and giant steps or,
for a large prime in a field of at most 63 bits, by index calculus.
"""
from collections.abc import Callable, Iterable
from math import isqrt, log2, sqrt

import galois
import numpy as np
import sympy
from numba import njit

from FRLab import FeedbackRegister

from FRLab.FeedbackFunctions import MPR


def DLP_brute_force(
    primitive_polynomial: list[int],
    base_element: list[int],
    limit: int = 2**30
) -> Callable[[Iterable[int]], int | None]:
    """Discrete logarithms by counting: clock a register until it shows the element.

    An MPR with update polynomial g multiplies its state by g each clock, so
    from the state 1 its states are 1, g, g^2, ...: the step at which it holds
    h is the logarithm of h. This takes up to N clocks for a base of order N,
    where `discrete_logarithm` takes about the square root of N's largest
    prime factor, so it is the reference the fast method is tested against
    and the choice for a field of a few dozen bits at most.

    :param primitive_polynomial: The polynomial P of degree n, as its n + 1
        coefficients, entry i the coefficient of x^i.
    :type primitive_polynomial: list[int]
    :param base_element: The base g, as its n coefficients.
    :type base_element: list[int]
    :param limit: How many powers to try before giving up.
    :type limit: int
    :return: A function taking an element's coefficients to the least i below
        `limit` with g^i equal to it, or None if there is none.
    :rtype: Callable[[Iterable[int]], int | None]
    """
    def dlp(search_element: Iterable[int]) -> int | None:
        target = np.array(list(search_element), dtype='uint8')
        M = MPR(len(primitive_polynomial) - 1, primitive_polynomial, base_element)
        M.compile()
        F = FeedbackRegister(1, M)
        for i, state in enumerate(F.run(limit)):
            if np.all(state._state == target):
                return i
        return None
    return dlp


# ── field arithmetic ─────────────────────────────────────────────────────────
#
# The arithmetic runs compiled, on an element's words; `_multiply` and `_power`
# are its entry points from Python, on integers.

@njit(cache=True)
def _times_x(a, modulus, n):
    """Multiply a field element by x, in place.

    Every coefficient moves up one place, and if that made a term x^n, P is
    subtracted: its leading term cancels x^n and the rest is x^n modulo P.
    """
    one = np.uint64(1)
    for w in range(a.shape[0] - 1, 0, -1):
        a[w] = (a[w] << one) | (a[w - 1] >> np.uint64(63))
    a[0] = a[0] << one
    if (a[n >> 6] >> np.uint64(n & 63)) & one:
        for w in range(a.shape[0]):
            a[w] ^= modulus[w]


@njit(cache=True)
def _product(a, b, modulus, n):
    """The product a * b modulo P of two field elements, in words."""
    product = np.zeros_like(a)
    # a * x^i modulo P, added to the product for each term x^i of b
    shifted = a.copy()
    for i in range(n):
        if (b[i >> 6] >> np.uint64(i & 63)) & np.uint64(1):
            for w in range(a.shape[0]):
                product[w] ^= shifted[w]
        _times_x(shifted, modulus, n)
    return product


@njit(cache=True)
def _power_of(a, exponent, bits, modulus, n):
    """a^exponent in the field, by squaring: the exponent in words, of `bits` bits."""
    result = np.zeros_like(a)
    result[0] = 1
    # a^(2^i), multiplied into the result for each bit i of the exponent
    square = a.copy()
    for i in range(bits):
        if (exponent[i >> 6] >> np.uint64(i & 63)) & np.uint64(1):
            result = _product(result, square, modulus, n)
        square = _product(square, square, modulus, n)
    return result


def _words(value: int, count: int) -> np.ndarray:
    """A nonnegative integer as `count` 64-bit words, least significant first."""
    return np.array([(value >> (64 * w)) & 0xFFFFFFFFFFFFFFFF for w in range(count)], np.uint64)


def _as_int(coefficients: Iterable[int], degree: int) -> int:
    """The integer whose bit i is entry i of a coefficient list of at most `degree` entries."""
    value = 0
    for i, coefficient in enumerate(coefficients):
        if coefficient:
            value |= 1 << i
    if value >> degree:
        raise ValueError(f"An element of GF(2^{degree}) has {degree} coefficients; this one has a term of higher degree")
    return value


def _multiply(a: int, b: int, modulus: int, n: int) -> int:
    """The product of two field elements: a * b modulo P, of degree n."""
    # bit n of the modulus has to fit in the words
    count = n // 64 + 1
    product = _product(_words(a, count), _words(b, count), _words(modulus, count), n)
    return sum(int(word) << (64 * w) for w, word in enumerate(product))


def _power(a: int, exponent: int, modulus: int, n: int) -> int:
    """a^exponent in the field, for an exponent that is not negative."""
    count = n // 64 + 1
    bits = exponent.bit_length()
    result = _power_of(
        _words(a, count), _words(exponent, bits // 64 + 1), bits, _words(modulus, count), n)
    return sum(int(word) << (64 * w) for w, word in enumerate(result))


# ── the compiled search ──────────────────────────────────────────────────────

@njit(cache=True)
def _times_table(element, modulus, n):
    """The table of multiplication by one field element, a row for each value of each byte.

    Multiplying by a fixed element c is linear over GF(2): c (a + b) = c a + c b.
    So the product c a is the sum, over the bytes of a, of c times that byte
    in its place, and `table[position, value]` holds c * value * x^(8 position)
    modulo P. A product is then one lookup and one XOR for each byte of a
    (`_times`), in place of a shift and a reduction for each bit.

    :param element: The element c, in words.
    :type element: numpy.ndarray
    :param modulus: The polynomial P of degree n, in the same number of words.
    :type modulus: numpy.ndarray
    :param n: The degree of the field.
    :type n: int
    :return: The table, of shape (bytes of an element, 256, words).
    :rtype: numpy.ndarray
    """
    words = modulus.shape[0]
    positions = (n + 7) // 8
    table = np.zeros((positions, 256, words), np.uint64)
    # c * x^i modulo P, for i = 0, 1, 2, ...
    shifted = element.copy()
    for position in range(positions):
        for bit in range(8):
            # a value whose top bit is `bit` is a lower value plus x^bit
            for value in range(1 << bit, 2 << bit):
                for w in range(words):
                    table[position, value, w] = table[position, value - (1 << bit), w] ^ shifted[w]
            _times_x(shifted, modulus, n)
    return table


@njit(cache=True)
def _times(table, a, out):
    """Write to `out` the product of `a` and the element `table` was built for."""
    for w in range(out.shape[0]):
        out[w] = 0
    for position in range(table.shape[0]):
        value = (a[position >> 3] >> np.uint64(8 * (position & 7))) & np.uint64(255)
        for w in range(out.shape[0]):
            out[w] ^= table[position, value, w]


@njit(cache=True)
def _slot(a, shift):
    """Where the hash table looks first for the element `a`: the top bits of a multiplicative hash."""
    key = np.uint64(0)
    for w in range(a.shape[0]):
        key = (key ^ a[w]) * np.uint64(0x9E3779B97F4A7C15)
    return np.int64(key >> np.uint64(shift))


@njit(cache=True)
def _baby_steps(step, count):
    """The powers gamma^0, ..., gamma^(count - 1), and a hash table that finds each.

    :param step: The table of multiplication by gamma (`_times_table`).
    :type step: numpy.ndarray
    :param count: How many powers; at most the order of gamma, so that they
        are distinct.
    :type count: int
    :return: `powers`, with gamma^j in row j, and `slots`: slot s holds a j or
        -1 for empty, and gamma^j is in the first slot free at or after its
        hash, so a search from an element's hash to the next empty slot meets
        every j it could equal.
    :rtype: tuple[numpy.ndarray, numpy.ndarray]
    """
    words = step.shape[2]
    powers = np.empty((count, words), np.uint64)
    # at least twice as many slots as entries, a power of two
    bits = 1
    while (1 << bits) < 2 * count:
        bits += 1
    slots = np.full(1 << bits, -1, np.int64)
    mask = (1 << bits) - 1

    current = np.zeros(words, np.uint64)
    current[0] = 1
    following = np.empty(words, np.uint64)
    for j in range(count):
        powers[j] = current
        slot = _slot(current, 64 - bits)
        while slots[slot] >= 0:
            slot = (slot + 1) & mask
        slots[slot] = j
        _times(step, current, following)
        current, following = following, current
    return powers, slots


@njit(cache=True)
def _giant_steps(powers, slots, stride, target, strides):
    """The exponent d with gamma^d = target, searched as d = i * count + j.

    gamma^(i count + j) = target says gamma^j = target * gamma^(-i count), so
    the target is multiplied by gamma^(-count) again and again, i times after
    i steps, and looked up among the baby steps gamma^j each time.

    :param powers: The baby steps gamma^j, j < count (`_baby_steps`).
    :type powers: numpy.ndarray
    :param slots: Their hash table.
    :type slots: numpy.ndarray
    :param stride: The table of multiplication by gamma^(-count).
    :type stride: numpy.ndarray
    :param target: The element to find, in words.
    :type target: numpy.ndarray
    :param strides: How many i to try: 0, ..., strides - 1.
    :type strides: int
    :return: The least d = i * count + j found, or -1 if the target is none of
        gamma^0, ..., gamma^(strides * count - 1).
    :rtype: int
    """
    words = target.shape[0]
    count = powers.shape[0]
    mask = slots.shape[0] - 1
    bits = 0
    while (1 << bits) < slots.shape[0]:
        bits += 1

    current = target.copy()
    following = np.empty(words, np.uint64)
    for i in range(strides):
        slot = _slot(current, 64 - bits)
        while slots[slot] >= 0:
            j = slots[slot]
            equal = True
            for w in range(words):
                if powers[j, w] != current[w]:
                    equal = False
                    break
            if equal:
                return i * count + j
            slot = (slot + 1) & mask
        _times(stride, current, following)
        current, following = following, current
    return -1


# ── index calculus, in a field of at most 63 bits ────────────────────────────
#
# Here a polynomial over GF(2) of degree at most 63 is one unsigned 64-bit
# word, bit i the coefficient of x^i. Every argument is converted on entry
# (`np.uint64(a)`): a word that has been through Python comes back as a signed
# integer, and numba would mix the two kinds into a float.

@njit(cache=True)
def _degree(a):
    """The degree of a polynomial over GF(2), -1 for the zero polynomial."""
    a = np.uint64(a)
    degree = -1
    while a:
        a >>= np.uint64(1)
        degree += 1
    return degree


@njit(cache=True)
def _divide(a, b):
    """Quotient and remainder of a by b, polynomials over GF(2), b not zero."""
    a = np.uint64(a)
    b = np.uint64(b)
    quotient = np.uint64(0)
    degree_b = _degree(b)
    degree_a = _degree(a)
    while degree_a >= degree_b:
        # cancel a's leading term with b * x^shift
        shift = np.uint64(degree_a - degree_b)
        quotient |= np.uint64(1) << shift
        a ^= b << shift
        degree_a = _degree(a)
    return quotient, a


@njit(cache=True)
def _polynomial_product(a, b):
    """The product of two polynomials over GF(2) whose degrees add up to at most 63."""
    a = np.uint64(a)
    b = np.uint64(b)
    product = np.uint64(0)
    while b:
        if b & np.uint64(1):
            product ^= a
        b >>= np.uint64(1)
        a <<= np.uint64(1)
    return product


@njit(cache=True)
def _as_fraction(element, modulus, n):
    """A field element as a quotient r / t of polynomials of about half the field's degree.

    Euclid's algorithm on P and the element c produces remainders r_i of
    falling degree, and with each a polynomial t_i such that

        r_i = t_i * c   modulo P,

    starting from r = P, t = 0 and r = c, t = 1 and keeping the relation
    through each step r_(i+1) = r_(i-1) - q r_i, t_(i+1) = t_(i-1) - q t_i.
    The degrees of r_i fall as those of t_i rise (deg t_(i+1) = n - deg r_i),
    so stopping at the first remainder of degree at most n/2 gives c = r / t
    with both of degree about n/2. Two polynomials of half the degree are both
    products of small factors far more often than one of the full degree is.

    :param element: The element c, not zero.
    :type element: int
    :param modulus: The irreducible polynomial P, of degree n.
    :type modulus: int
    :param n: The degree of the field.
    :type n: int
    :return: r and t, with c = r / t in the field: t is not zero and has
        degree below n, so it is invertible modulo P.
    :rtype: tuple[int, int]
    """
    previous_r = np.uint64(modulus)
    r = np.uint64(element)
    previous_t = np.uint64(0)
    t = np.uint64(1)
    while _degree(r) > n // 2:
        quotient, remainder = _divide(previous_r, r)
        previous_r, r = r, remainder
        # subtraction is XOR over GF(2)
        previous_t, t = t, previous_t ^ _polynomial_product(quotient, t)
    return r, t


@njit(cache=True)
def _divide_out(a, primes, degrees, exponents, sign):
    """Divide a polynomial by the factor base, recording the exponents.

    :param a: The polynomial, not zero.
    :type a: int
    :param primes: The factor base: irreducible polynomials, by rising degree.
    :type primes: numpy.ndarray
    :param degrees: Their degrees.
    :type degrees: numpy.ndarray
    :param exponents: Entry i is changed by `sign` for each factor `primes[i]`
        divided out.
    :type exponents: numpy.ndarray
    :param sign: 1 for a numerator, -1 for a denominator.
    :type sign: int
    :return: True if nothing but 1 is left: the polynomial is a product of
        members of the factor base.
    :rtype: bool
    """
    a = np.uint64(a)
    degree = _degree(a)
    for i in range(primes.shape[0]):
        if degrees[i] > degree:
            break
        while True:
            quotient, remainder = _divide(a, primes[i])
            if remainder:
                break
            a = quotient
            degree -= degrees[i]
            exponents[i] += sign
    return a == np.uint64(1)


@njit(cache=True)
def _smooth_steps(start, step, first, modulus, n, primes, degrees, wanted, attempts):
    """Elements h * c^i that factor over the factor base, for i = first, first + 1, ...

    Each element is written as a fraction r / t (`_as_fraction`), and kept
    when r and t are both products of the factor base's polynomials p_j:

        h * c^i  =  product of p_j ^ rows[.., j]     in the field,

    with the exponents of t's factors negative.

    :param start: The element h * c^(first - 1), where the walk resumes.
    :type start: int
    :param step: The table of multiplication by c (`_times_table`).
    :type step: numpy.ndarray
    :param first: The index i of the first step taken.
    :type first: int
    :param modulus: The irreducible polynomial P, of degree n.
    :type modulus: int
    :param n: The degree of the field.
    :type n: int
    :param primes: The factor base, by rising degree.
    :type primes: numpy.ndarray
    :param degrees: The degrees of its members.
    :type degrees: numpy.ndarray
    :param wanted: How many factored elements to return.
    :type wanted: int
    :param attempts: How many steps to take at most.
    :type attempts: int
    :return: `steps`, the indices i that factored, and `rows`, their exponent
        vectors; fewer than `wanted` of each if the attempts ran out.
    :rtype: tuple[numpy.ndarray, numpy.ndarray]
    """
    rows = np.zeros((wanted, primes.shape[0]), np.int64)
    steps = np.empty(wanted, np.int64)
    exponents = np.empty(primes.shape[0], np.int64)
    # the field has at most 63 bits, so an element is one word
    current = np.empty(1, np.uint64)
    current[0] = start
    following = np.empty(1, np.uint64)
    found = 0
    for i in range(first, first + attempts):
        if found == wanted:
            break
        _times(step, current, following)
        current, following = following, current
        r, t = _as_fraction(current[0], modulus, n)
        exponents[:] = 0
        if _divide_out(r, primes, degrees, exponents, 1) and _divide_out(t, primes, degrees, exponents, -1):
            rows[found] = exponents
            steps[found] = i
            found += 1
    return steps[:found], rows[:found]


def _irreducibles(bound: int) -> list[int]:
    """The irreducible polynomials over GF(2) of degree at most `bound`, by rising degree."""
    found: list[int] = []
    for degree in range(1, bound + 1):
        for candidate in range(1 << degree, 2 << degree):
            # reducible means divisible by an irreducible of at most half the degree
            if all(_divide(candidate, p)[1] for p in found if 2 * (p.bit_length() - 1) <= degree):
                found.append(candidate)
    return found


def _solve_modulo(rows: np.ndarray, values: list[int], prime: int) -> list[int] | None:
    """The one solution X of rows X = values modulo a prime, if there is exactly one.

    Gaussian elimination on Python integers, since the prime can have 63 bits
    and a product of two residues 126.

    :param rows: The coefficients, one equation to a row, more rows than
        columns.
    :type rows: numpy.ndarray
    :param values: The right-hand sides.
    :type values: list[int]
    :param prime: The modulus.
    :type prime: int
    :return: X, or None when the equations do not determine it (some column
        has no pivot). The equations are taken to be consistent.
    :rtype: list[int] | None
    """
    equations, unknowns = rows.shape
    matrix = np.empty((equations, unknowns + 1), object)
    matrix[:, :unknowns] = rows.astype(object) % prime
    matrix[:, unknowns] = [value % prime for value in values]
    for column in range(unknowns):
        # equations 0 .. column - 1 are the pivots of the columns before
        pivot = None
        for row in range(column, equations):
            if matrix[row, column]:
                pivot = row
                break
        if pivot is None:
            return None
        matrix[[column, pivot]] = matrix[[pivot, column]]
        # scale the pivot to 1, then clear the column from every other equation
        matrix[column] = matrix[column] * pow(int(matrix[column, column]), -1, prime) % prime
        others = [row for row in range(equations) if row != column and matrix[row, column]]
        if others:
            matrix[others] = (matrix[others] - np.outer(matrix[others, column], matrix[column])) % prime
    return [int(x) for x in matrix[:unknowns, unknowns]]


def _index_calculus(base: int, prime: int, modulus: int, n: int) -> Callable[[int], int]:
    """Logarithms to the base g modulo a prime l, in a field of at most 63 bits.

    Take a factor base: the irreducible polynomials p_1, ..., p_r of degree at
    most a bound B. Whenever a power of g is a product of them,

        g^k = p_1^(e_1) ... p_r^(e_r)        (exponents of either sign),

    taking logarithms to a generator w of the field's multiplicative group
    gives k log(g) = e_1 log(p_1) + ... + e_r log(p_r) modulo 2^n - 1, and so
    modulo l. Because l^2 does not divide 2^n - 1 (the caller's condition),
    log(g) is invertible modulo l (Lemma 5 of the theory page), and dividing
    by it leaves

        k = e_1 X_1 + ... + e_r X_r   modulo l,      X_j = log(p_j) / log(g):

    one linear equation in the unknowns X_j, which are the logarithms of the
    factor base to the base g, modulo l. Enough such equations determine them
    (`_solve_modulo`). Then for an element h = g^x, a k at which h g^k
    factors, h g^k = product of p_j^(f_j), gives

        x = f_1 X_1 + ... + f_r X_r - k   modulo l.

    The powers tried are g^(s i) for i = 1, 2, ..., with s a fixed step: the
    walk multiplies by one fixed element c = g^s, so that neighbouring
    elements are unrelated (whereas for g = x, g^(i+1) is g^i shifted one
    place, and its fraction is the fraction of g^i times x).

    B trades the two halves of the work: a larger factor base makes an
    element factor more often, and makes the linear system larger.

    :param base: The base g. Its order must be divisible by `prime`.
    :type base: int
    :param prime: The prime l, whose square must not divide 2^n - 1.
    :type prime: int
    :param modulus: The irreducible polynomial P, of degree n <= 63.
    :type modulus: int
    :param n: The degree of the field.
    :type n: int
    :return: A function taking a power h = g^x of the base to x modulo l.
    :rtype: Callable[[int], int]
    """
    # The degree bound of the factor base. Its growth as sqrt(n log2 n) is the
    # balance described above; the factor 1/2, rounded down, was chosen by
    # timing n = 59 and n = 61, where it gives 9 (127 polynomials): 10 halves
    # the time of a logarithm and triples the time spent here, on elimination.
    bound = max(2, int(sqrt(n * log2(n)) / 2))
    factor_base = _irreducibles(bound)
    primes = np.array(factor_base, np.uint64)
    degrees = np.array([p.bit_length() - 1 for p in factor_base], np.int64)
    unknowns = len(factor_base)

    # The walk's step s: any residue that is not 0 modulo l will do, so that
    # c = g^s still has order divisible by l and the walk does not close early.
    stride = 0x9E3779B97F4A7C15 % prime or 1
    multiplier = _power(base, stride, modulus, n)
    step = _times_table(_words(multiplier, 1), _words(modulus, 1), n)

    # Collect equations until they determine the unknowns. A polynomial of the
    # top degree divides few elements, so its column needs many equations
    # before it has a pivot: start from twice as many equations as unknowns.
    steps = np.empty(0, np.int64)
    rows = np.empty((0, unknowns), np.int64)
    current, taken = 1, 0
    logs = None
    while logs is None:
        wanted = 2 * unknowns if taken == 0 else unknowns // 2
        new_steps, new_rows = _smooth_steps(
            current, step, taken + 1, modulus, n, primes, degrees, wanted, 2**62)
        steps = np.concatenate((steps, new_steps))
        rows = np.concatenate((rows, new_rows))
        # resume after the last step taken: the element there is c^taken
        taken = int(steps[-1])
        current = _power(multiplier, taken, modulus, n)
        # step i is the power g^(s i)
        logs = _solve_modulo(rows, [stride * int(i) for i in steps], prime)
    known = logs

    def log(target: int) -> int:
        # h c^i factors for about one i in some hundreds. The walk is taken in
        # pieces of 2^20 steps, each resumed from h c^(first - 1).
        first = 1
        while True:
            resume = _multiply(target, _power(multiplier, first - 1, modulus, n), modulus, n)
            found, exponents = _smooth_steps(
                resume, step, first, modulus, n, primes, degrees, 1, 2**20)
            if len(found):
                break
            first += 2**20
        # h g^(s i) = product of p_j^(f_j), so x + s i = sum of f_j X_j
        total = sum(int(f) * known[j] for j, f in enumerate(exponents[0]) if f)
        return (total - stride * int(found[0])) % prime

    return log


# ── Pohlig-Hellman ───────────────────────────────────────────────────────────

# A prime factor l of the base's order with sqrt(l) at most this is searched by
# baby steps and giant steps whatever the field: the search then takes
# microseconds, and nothing has to be set up first.
_SMALL_SEARCH = 2**16


def discrete_logarithm(
    polynomial: list[int],
    base_element: list[int],
    limit: int = 2**22
) -> Callable[[Iterable[int]], int | None]:
    """Discrete logarithms to one base in GF(2^n) = GF(2)[x] / P(x).

    Let g be the base and N its multiplicative order. The exponent i with
    g^i = h is wanted modulo N, and by the Chinese remainder theorem that is
    the same as knowing it modulo each prime power l^e in the factorization of
    N (Pohlig and Hellman). Raising to the power N / l^e sends g to an element
    of order l^e and h to the same power of it, so i modulo l^e is a logarithm
    in a group of order l^e, and there it is found one base-l digit at a time,
    each digit a logarithm in the group of order l generated by
    gamma = g^(N/l). So the cost is set by the largest prime factor of N, not
    by N, where counting through the powers of g takes up to N steps.

    A group of prime order l is searched in one of two ways.

    - **Baby steps and giant steps**, in any group: about sqrt(l) elements
      stored once for the base, and at most sqrt(l) multiplications for each
      logarithm. Used when sqrt(l) is at most 2^16, and in a field of more
      than 63 bits.
    - **Index calculus**, which uses the field's polynomials and not only its
      multiplication (`_index_calculus`): used for a larger prime in a field
      of at most 63 bits, where an element is one machine word. This is what
      reaches GF(2^61), whose multiplicative group has prime order 2^61 - 1
      and so cannot be split.

    A field of more than 63 bits whose group order has a prime factor above
    about limit^2 is out of reach: 2^89 - 1 and 2^127 - 1 are prime.

    Everything that depends only on the base is computed here, once: its
    order, and for each prime the baby steps or the logarithms of the factor
    base. The function returned reuses them for every element.

    :param polynomial: The irreducible polynomial P of degree n, as its n + 1
        coefficients, entry i the coefficient of x^i. It need not be
        primitive.
    :type polynomial: list[int]
    :param base_element: The base g, a nonzero element, as its coefficients
        (at most n of them). It need not generate the field's whole
        multiplicative group.
    :type base_element: list[int]
    :param limit: The most baby steps to store for one prime factor l of the
        base's order, which bounds the primes that search handles to about
        limit^2: the default 2^22 handles primes up to 2^44, with about
        100 MB for a field of at most 127 bits.
    :type limit: int
    :return: A function taking an element's coefficients to the exponent i
        with g^i equal to it, 0 <= i < N, or to None when the element is not
        a power of g.
    :rtype: Callable[[Iterable[int]], int | None]
    :raises ValueError: If P is not irreducible, the base is zero, or the
        base's order has a prime factor that needs more than `limit` baby
        steps and is not handled by index calculus (the field has more than
        63 bits, or the prime is below 2^32 and `limit` was lowered).
    """
    n = len(polynomial) - 1
    if n < 1 or not polynomial[n]:
        raise ValueError("The polynomial needs its n + 1 coefficients, the last one (of x^n) being 1")
    # galois lists coefficients from the highest degree down
    if not galois.Poly([int(c) for c in polynomial[::-1]], field=galois.GF(2)).is_irreducible():
        raise ValueError("The polynomial is reducible, so GF(2)[x] / P(x) is not a field")
    modulus = _as_int(polynomial, n + 1)
    base = _as_int(base_element, n)
    if base == 0:
        raise ValueError("The base is zero, which has no powers but itself")

    # The order N of the base. It divides 2^n - 1, the order of the field's
    # multiplicative group, and is reached from it by dividing out each prime
    # for as long as the base still goes to 1 (as in NumberTheory.order).
    order = 2**n - 1
    for prime in sympy.factorint(order):
        while order % prime == 0 and _power(base, order // prime, modulus, n) == 1:
            order //= prime
    factors = sympy.factorint(order)

    # bit n of the modulus has to fit in the words
    modulus_words = _words(modulus, n // 64 + 1)

    # One entry for each prime l, with l^e the power of it in N: l^e, and the
    # function taking a power h of g to its logarithm modulo l^e.
    parts: list[tuple[int, Callable[[int], int]]] = []
    for prime, exponent in factors.items():
        count = isqrt(prime - 1) + 1
        if count > _SMALL_SEARCH and n <= 63:
            # l > 2^32 and 2^n - 1 < 2^63, so l^2 does not divide 2^n - 1:
            # the exponent is 1, as `_index_calculus` needs
            parts.append((prime, _index_calculus(base, prime, modulus, n)))
            continue
        if count > limit:
            raise ValueError(
                f"The base's order {order} has the prime factor {prime}. A logarithm in a group of "
                f"prime order l takes about sqrt(l) stored elements by baby steps and giant steps "
                f"({count} here, above the limit of {limit}). Index calculus is used only for a "
                f"prime above 2^32 in a field of at most 63 bits; this field has {n}"
            )
        parts.append((prime**exponent, _digits_by_steps(
            base, order, prime, exponent, count, modulus, modulus_words, n)))

    def dlp(search_element: Iterable[int]) -> int | None:
        target = _as_int(search_element, n)
        # The field's multiplicative group is cyclic, so its elements h with
        # h^N = 1 are the N elements of its one subgroup of order N: the
        # powers of g. Anything else has no logarithm.
        if target == 0 or _power(target, order, modulus, n) != 1:
            return None

        result, combined = 0, 1
        for size, log in parts:
            residue = log(target)
            # Chinese remainder: `result` is i modulo `combined`; add the multiple
            # of `combined` that makes it `residue` modulo l^e as well.
            result += combined * ((residue - result) * pow(combined, -1, size) % size)
            combined *= size
        return result

    return dlp


def _digits_by_steps(
    base: int,
    order: int,
    prime: int,
    exponent: int,
    count: int,
    modulus: int,
    modulus_words: np.ndarray,
    n: int
) -> Callable[[int], int]:
    """Logarithms to the base g modulo l^e, a digit at a time, each digit by baby and giant steps.

    :param base: The base g, of order N.
    :type base: int
    :param order: N.
    :type order: int
    :param prime: A prime l dividing N.
    :type prime: int
    :param exponent: e, with l^e the power of l in N.
    :type exponent: int
    :param count: The number of baby steps, with count^2 >= l.
    :type count: int
    :param modulus: The irreducible polynomial P, of degree n.
    :type modulus: int
    :param modulus_words: P in 64-bit words (`_words`).
    :type modulus_words: numpy.ndarray
    :param n: The degree of the field.
    :type n: int
    :return: A function taking a power h = g^x of the base to x modulo l^e.
    :rtype: Callable[[int], int]
    """
    words = modulus_words.shape[0]
    size = prime**exponent
    # g_l = g^(N / l^e) has order l^e, and gamma = g^(N / l) has order l
    g_l = _power(base, order // size, modulus, n)
    gamma = _power(g_l, prime**(exponent - 1), modulus, n)
    powers, slots = _baby_steps(_times_table(_words(gamma, words), modulus_words, n), count)
    # one giant step multiplies by gamma^(-count) = gamma^(l - count), as gamma^l = 1
    back = _power(gamma, (prime - count) % prime, modulus, n)
    stride = _times_table(_words(back, words), modulus_words, n)

    def log(target: int) -> int:
        # h_l = h^(N / l^e) = g_l^x, and x modulo l^e is wanted:
        #   x = d_0 + d_1 l + ... + d_(e-1) l^(e-1)   modulo l^e
        h_l = _power(target, order // size, modulus, n)
        residue = 0
        for k in range(exponent):
            # With the digits below d_k known (`residue`), dividing them out leaves
            #   h_l g_l^(-residue) = g_l^(l^k (d_k + l (...))),
            # and its power l^(e-1-k) is g_l^(l^(e-1) d_k) = gamma^(d_k): every
            # later digit carries a factor l^e, the order of g_l.
            reduced = _multiply(h_l, _power(g_l, (size - residue) % size, modulus, n), modulus, n)
            reduced = _power(reduced, prime**(exponent - 1 - k), modulus, n)
            # count^2 >= l, so count strides of count steps reach every digit
            digit = int(_giant_steps(powers, slots, stride, _words(reduced, words), count))
            residue += digit * prime**k
        return residue

    return log


# Exploratory run. Guarded so that importing this module doesn't compile and
# brute-force a discrete log, and print the answer, as a side effect.
if __name__ == "__main__":
    print(DLP_brute_force(
        [1,1,0,1],
        [0,1,0]
    )([1,1,1]))
