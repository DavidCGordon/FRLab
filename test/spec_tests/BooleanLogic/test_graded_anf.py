"""Tests for GradedANF: the graded bitset form of a polynomial over GF(2).

A `GradedANF` must be the same polynomial as the `BooleanANF` it came from,
under every operation, since both are the unique ANF of one Boolean
function; and its monomials must sit in the graded order, degree first and
then the bitset as an integer, because the Gröbner store reads the leading
monomial off the last row.
"""
import random

import numpy as np
import pytest
from numba import njit

from FRLab.BooleanLogic.BooleanANF import BooleanANF
from FRLab.BooleanLogic.GradedANF import (
    GradedANF,
    Variables,
    _multiply_by_insertion,
    _multiply_by_sorting,
    _multiply_dense,
    _multiply_mobius,
    _variable_masks,
    add,
    assign_each,
    bitset,
    mobius,
    multiply,
    multiply_monomial,
    normalize,
    pdep,
    pdep_portable,
    pext,
    pext_portable,
    reduce_by,
)

from FRLab.Cryptanalysis.Components.EquationStores.GrobnerEqStore import lead_term


@pytest.mark.parametrize("variables", [10, 70, 130])
def test_operations_match_boolean_anf(variables):
    # 70 and 130 variables need bitsets of two and three words
    rng = random.Random(variables)
    for _ in range(40):
        a, b = (BooleanANF([rng.sample(range(variables), rng.randint(0, 4)) for _ in range(rng.randint(0, 25))])
                for _ in range(2))
        graded_a, graded_b = GradedANF.from_anf(a), GradedANF.from_anf(b)
        assert graded_a.to_anf() == a
        assert (graded_a + graded_b).to_anf() == a + b
        assert (graded_a * graded_b).to_anf() == a * b
        assert (~graded_a).to_anf() == ~a
        assert graded_a.degree() == a.degree()
        assert len(graded_a) == len(a)
        for term in a.terms:
            assert sorted(term) in graded_a
        point = [rng.randint(0, 1) for _ in range(variables)]
        # an ANF's value: the parity of the monomials whose variables are all 1
        assert graded_a(point) == sum(all(point[v] for v in term) for term in a.terms) % 2
        # assigning values: a monomial with a variable at 0 vanishes, a variable
        # at 1 drops out, and monomials made equal cancel in pairs
        zeros, ones = (set(rng.sample(range(variables), 3)) for _ in range(2))
        ones -= zeros
        assigned = BooleanANF([term - ones for term in a.terms if not term & zeros])
        # the bitsets may be wider than the polynomial, which ignores the extra words
        words = -(-variables // 64)
        assert graded_a.assign(bitset(zeros, words), bitset(ones, words)).to_anf() == assigned


def test_monomials_are_in_the_graded_order():
    rng = random.Random(1)
    anf = BooleanANF([rng.sample(range(90), rng.randint(0, 5)) for _ in range(60)])
    graded = GradedANF.from_anf(anf)
    # each row as (degree, the bitset as an integer) must increase strictly
    keys = [(len(m), sum(1 << v for v in m)) for m in graded.monomials()]
    assert keys == sorted(keys)
    assert len(set(keys)) == len(keys)
    for d in range(graded.degree() + 1):
        assert all(len(m) == d for m in list(graded.monomials())[graded.starts[d]:graded.starts[d + 1]])
    # the last row is the leading monomial the Gröbner store's order chooses
    assert frozenset(list(graded.monomials())[-1]) == lead_term(anf)


def test_repeated_monomials_cancel():
    assert not GradedANF([[1, 2], [2, 1]])
    assert GradedANF([[3], [], [3]]).is_one()
    assert GradedANF([[0], [0], [0]]) == GradedANF([[0]])
    x = GradedANF([[5]])
    assert not (x + x)
    assert x * x == x  # x^2 = x in the Boolean ring


def test_polynomials_of_different_widths_are_equal_when_their_monomials_are():
    narrow = GradedANF([[1, 3], [2]])
    wide = GradedANF([[1, 3], [2]], words=3)
    assert narrow == wide
    assert hash(narrow) == hash(wide)
    assert (narrow + GradedANF([[100]])).to_anf() == BooleanANF([[1, 3], [2], [100]])


def test_variables_need_not_be_contiguous_ints():
    variables = Variables()
    anf = BooleanANF([["k", 1000], [("s", 3)], []])
    graded = GradedANF.from_anf(anf, variables)
    # three variables take indices 0, 1, 2, so one word holds them
    assert len(variables) == 3
    assert graded.words == 1
    assert graded.to_anf(variables) == anf


def test_reduction_cancels_the_leading_monomial_by_the_first_divisor():
    # basis: x0 x1 + x2 and x1 + 1; reducing x0 x1 x3 uses the first,
    # giving x2 x3, which no leading monomial divides
    basis = [GradedANF([[0, 1], [2]]), GradedANF([[1], []])]
    # the reducers' rows one after another; reducer i is rows offsets[i]:offsets[i + 1]
    rows = np.concatenate([g.terms for g in basis])
    offsets = np.cumsum([0] + [len(g) for g in basis])
    leads = np.array([g.terms[-1] for g in basis])
    poly = GradedANF([[0, 1, 3]])
    remainder = GradedANF.from_arrays(*reduce_by(poly.terms, poly.starts, rows, offsets, leads))
    assert remainder == GradedANF([[2, 3]])
    # a constant is not reduced further
    one = GradedANF.one()
    assert GradedANF.from_arrays(*reduce_by(one.terms, one.starts, rows, offsets, leads)).is_one()


@pytest.mark.parametrize("words", [1, 3])
def test_reduction_matches_reducing_one_step_at_a_time(words):
    # reduce_by keeps its remainder in reused buffers; it must give what the
    # definition gives, step by step: while some leading monomial l_i divides
    # the leading monomial m, take the first such i and add (m / l_i) g_i
    rng = random.Random(20 + words)
    top = 64 * words - 40  # with 3 words, the variables reach the third word
    cases = []
    for _ in range(60):
        pool = rng.sample(range(64 * words), 10)
        basis = []
        while len(basis) < rng.randint(2, 6):
            g = GradedANF([rng.sample(pool, rng.randint(0, 4)) for _ in range(rng.randint(1, 60))], words)
            if g.degree() >= 1:
                basis.append(g)
        cases.append((basis, GradedANF([rng.sample(pool, rng.randint(0, 5)) for _ in range(rng.randint(0, 40))], words)))
    # Rows below a leading monomial have lower degree, so random reducers stay
    # short. This one has lead x0 x1 x2 over all 79 monomials of degree <= 2 in
    # 12 more variables; a quotient with 4 of those variables meets 42 rows,
    # past the 32 the kernel sorts by insertion, and quotients in variables of
    # their own meet none and add 79 new rows a step, outgrowing the buffers.
    low = [top + i for i in range(12)]
    rows_below = [[]] + [[v] for v in low] + [[u, v] for u in low for v in low if u < v]
    long_reducer = GradedANF([[0, 1, 2]] + rows_below, words)
    fresh = [top + 12 + i for i in range(20)]
    poly = GradedANF([[0, 1, 2, *low[:4]]] + [[0, 1, 2, *fresh[4 * k:4 * k + 4]] for k in range(5)], words)
    cases.append(([long_reducer], poly))

    for basis, poly in cases:
        expected = poly
        while expected.degree() >= 1:
            m = expected.terms[-1]
            divisors = [g for g in basis if not np.any(g.terms[-1] & ~m)]
            if not divisors:
                break
            q = m & ~divisors[0].terms[-1]
            quotient = GradedANF([[64 * w + b for w in range(words) for b in range(64) if int(q[w]) >> b & 1]], words)
            expected = expected + quotient * divisors[0]

        rows = np.concatenate([g.terms for g in basis])
        offsets = np.cumsum([0] + [len(g) for g in basis])
        leads = np.array([g.terms[-1] for g in basis])
        remainder = GradedANF.from_arrays(*reduce_by(poly.terms, poly.starts, rows, offsets, leads))
        assert remainder == expected
        assert np.array_equal(remainder.starts, expected.starts)


@pytest.mark.parametrize("words", [1, 3])
def test_every_product_method_gives_the_product(words):
    # multiply chooses among four methods by their estimated cost; each must
    # give the normal form of the list of all pairwise ORs, which is the
    # product by definition (x^2 = x, and equal monomials cancel in pairs)
    rng = random.Random(30 + words)
    for variables in (1, 5, 9, 14, 20):
        for _ in range(12):
            pool = rng.sample(range(64 * words), variables)
            a, b = (GradedANF([rng.sample(pool, rng.randint(0, min(variables, 5))) for _ in range(rng.randint(0, 40))],
                              words) for _ in range(2))
            ors = (a.terms[:, None, :] | b.terms[None, :, :]).reshape(-1, words)
            expected = GradedANF.from_arrays(*normalize(ors.copy()))
            masks, offsets = _variable_masks(a.terms, b.terms)
            for product in (multiply(a.terms, b.terms),
                            _multiply_by_insertion(a.terms, b.terms),
                            _multiply_by_sorting(a.terms, b.terms),
                            _multiply_dense(a.terms, b.terms, masks, offsets),
                            _multiply_mobius(a.terms, b.terms, masks, offsets)):
                assert GradedANF.from_arrays(*product) == expected
                assert np.array_equal(product[1], expected.starts)


@pytest.mark.parametrize(("variables", "degree", "a_count", "b_count"), [(20, 4, 2300, 1000), (100, 3, 6000, 400)])
def test_a_product_of_more_pairs_than_a_block_is_the_sum_of_its_blocks(variables, degree, a_count, b_count):
    from FRLab.BooleanLogic.GradedANF import SORT_BLOCK_PAIRS

    # past SORT_BLOCK_PAIRS pairs the ORs are sorted a block of a's rows at a
    # time and the blocks added; the product is the same as sorting them all.
    # Over 20 variables the product, of degree at most 8, has fewer monomials
    # than a block and every block is the same size; over 100 it outgrows
    # one, and the blocks grow with it.
    rng = random.Random(variables)
    words = (variables + 63) // 64
    monomials = set()
    while len(monomials) < a_count + b_count:
        monomials.add(frozenset(rng.sample(range(variables), rng.randint(1, degree))))
    monomials = sorted(sorted(m) for m in monomials)
    rng.shuffle(monomials)
    a, b = GradedANF(monomials[:a_count], words), GradedANF(monomials[a_count:], words)
    assert len(a) * len(b) > 2 * SORT_BLOCK_PAIRS
    ors = (a.terms[:, None, :] | b.terms[None, :, :]).reshape(-1, words)
    expected = GradedANF.from_arrays(*normalize(ors.copy()))
    assert (len(expected) < SORT_BLOCK_PAIRS) == (variables == 20)
    product = GradedANF.from_arrays(*_multiply_by_sorting(a.terms, b.terms))
    assert product == expected
    assert np.array_equal(product.starts, expected.starts)


def test_the_mobius_transform_turns_coefficients_into_the_truth_table():
    # bit k of the coefficient vector is the monomial of the variables in k;
    # the transform gives bit x = f(x), the parity of the monomials whose
    # variables are all set in x, and applied again gives the coefficients back
    rng = random.Random(4)
    for variables in (0, 3, 6, 9):
        size = 1 << variables
        coefficients = [rng.randint(0, 1) for _ in range(size)]
        bits = np.zeros(max(1, size // 64), np.uint64)
        for k, c in enumerate(coefficients):
            bits[k // 64] |= np.uint64(c << (k % 64))
        mobius(bits, variables)
        truth = [sum(coefficients[k] for k in range(size) if k & x == k) % 2 for x in range(size)]
        assert [int(bits[x // 64]) >> (x % 64) & 1 for x in range(size)] == truth
        mobius(bits, variables)
        assert [int(bits[k // 64]) >> (k % 64) & 1 for k in range(size)] == coefficients


def test_pext_and_pdep_pack_and_unpack_the_bits_of_a_mask():
    # pext(x, mask): the bits of x where mask is 1, packed low in order;
    # pdep puts the low bits back at the mask's positions. The portable loops
    # and the instructions (where this machine has them) agree with that.
    # Instructions run only in compiled code, so both pairs are called there.
    @njit
    def each(x, mask):
        return pext(x, mask), pdep(x, mask), pext_portable(x, mask), pdep_portable(x, mask)

    rng = random.Random(6)
    for _ in range(300):
        x, mask = rng.getrandbits(64), rng.getrandbits(64) & rng.getrandbits(64)
        positions = [i for i in range(64) if mask >> i & 1]
        packed = sum((x >> p & 1) << j for j, p in enumerate(positions))
        spread = sum((x >> j & 1) << p for j, p in enumerate(positions))
        results = [int(r) for r in each(np.uint64(x), np.uint64(mask))]
        assert results == [packed, spread, packed, spread]


@pytest.mark.parametrize("words", [1, 3])
def test_products_small_and_large_match_sorting_every_pair(words):
    # multiply inserts each pair's OR into a sorted array while the product is
    # small and sorts them all at once above INSERT_PAIR_WORDS; both must give
    # the normal form of the full list of ORs, cancellations included
    rng = random.Random(10 + words)
    variables = 64 * words
    for _ in range(150):
        pool = rng.sample(range(variables), 9)
        a, b = (GradedANF([rng.sample(pool, rng.randint(0, 4)) for _ in range(rng.randint(0, 40))], words)
                for _ in range(2))
        ors = (a.terms[:, None, :] | b.terms[None, :, :]).reshape(-1, words)
        expected = GradedANF.from_arrays(*normalize(ors.copy()))
        product = GradedANF.from_arrays(*multiply(a.terms, b.terms))
        assert product == expected
        assert np.array_equal(product.starts, expected.starts)


@pytest.mark.parametrize("words", [1, 3])
def test_a_product_with_one_monomial_matches_the_general_product(words):
    # multiply_monomial keeps the rows disjoint from the monomial in place and
    # sorts only the rest; it must give exactly what sorting every product gives
    rng = random.Random(words)
    variables = 64 * words
    for _ in range(200):
        # few variables, so that the monomial often meets rows and products cancel
        pool = rng.sample(range(variables), 10)
        poly = GradedANF([rng.sample(pool, rng.randint(0, 4)) for _ in range(rng.randint(0, 60))], words)
        monomial = GradedANF([rng.sample(pool, rng.randint(0, 3))], words)
        expected = GradedANF.from_arrays(*multiply(poly.terms, monomial.terms))
        product = GradedANF.from_arrays(*multiply_monomial(poly.terms, monomial.terms[0]))
        assert product == expected
        assert np.array_equal(product.starts, expected.starts)


def test_assigning_values_in_each_of_a_list_matches_assigning_one_at_a_time():
    rng = random.Random(3)
    polys = [GradedANF([rng.sample(range(100), rng.randint(0, 3)) for _ in range(rng.randint(0, 12))], 2)
             for _ in range(20)]
    # a list of polynomials as one array: polynomial i is rows offsets[i]:offsets[i + 1]
    rows = np.concatenate([p.terms for p in polys])
    offsets = np.cumsum([0] + [len(p) for p in polys])
    zeros, ones = bitset(range(0, 100, 7), 2), bitset(range(3, 100, 5), 2)
    out, out_offsets, starts, start_offsets = assign_each(rows, offsets, zeros, ones)
    for i, p in enumerate(polys):
        assigned = GradedANF.from_arrays(out[out_offsets[i]:out_offsets[i + 1]],
                                         starts[start_offsets[i]:start_offsets[i + 1]])
        expected = p.assign(zeros, ones)
        assert assigned == expected
        assert np.array_equal(assigned.starts, expected.starts)


def test_the_kernels_run_inside_a_users_numba_function():
    @njit
    def square_plus(terms, starts):
        product, product_starts = multiply(terms, terms)
        return add(product, product_starts, terms, starts)

    f = GradedANF([[0], [1, 2], []])
    # in the Boolean ring f^2 = f, so f^2 + f = 0
    assert not GradedANF.from_arrays(*square_plus(f.terms, f.starts))
