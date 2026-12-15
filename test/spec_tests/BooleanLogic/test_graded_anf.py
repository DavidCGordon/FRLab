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
    _core,
    _multiply_by_insertion,
    _multiply_by_sorting,
    _multiply_dense,
    _multiply_mobius,
    _multiply_whole,
    _variable_masks,
    add,
    assign_each,
    bitset,
    by_highest,
    keys_of,
    mobius,
    multiply,
    multiply_monomial,
    multiply_on_threads,
    normalize,
    pdep,
    pdep_portable,
    pext,
    pext_portable,
    pieces_by_highest,
    reduce_by,
    spaced_add,
    spaced_add_rows,
    spaced_from_keys,
    spaced_from_rows,
    spaced_multiply,
    spaced_multiply_rows,
)

from FRLab.Cryptanalysis.Components.EquationStores.GrobnerEqStore import lead_term


@pytest.mark.parametrize("variables", [10, 70, 130])
def test_operations_match_boolean_anf(variables):
    # 70 and 130 variables need bitsets of two and three words
    rng = random.Random(variables)
    for _ in range(40):
        a, b = (
            BooleanANF([rng.sample(range(variables), rng.randint(0, 4)) for _ in range(rng.randint(0, 25))])
            for _ in range(2)
        )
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
        assigned = BooleanANF([term - ones for term in a.frozensets() if not term & zeros])
        # the bitsets may be wider than the polynomial, which ignores the extra
        # words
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
    # x^2 = x in the Boolean ring
    assert x * x == x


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
    # the reducers' rows one after another; reducer i is rows
    # offsets[i]:offsets[i + 1]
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
    # with 3 words, the variables reach the third word
    top = 64 * words - 40

    cases = []
    for _ in range(60):
        pool = rng.sample(range(64 * words), 10)
        basis = []
        while len(basis) < rng.randint(2, 6):
            g = GradedANF([rng.sample(pool, rng.randint(0, 4)) for _ in range(rng.randint(1, 60))], words)
            if g.degree() >= 1:
                basis.append(g)

        cases.append((
            basis,
            GradedANF([rng.sample(pool, rng.randint(0, 5)) for _ in range(rng.randint(0, 40))], words)
        ))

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
        # reduce by the definition, a step at a time
        expected = poly
        while expected.degree() >= 1:
            m = expected.terms[-1]
            divisors = [g for g in basis if not np.any(g.terms[-1] & ~m)]
            if not divisors:
                break

            q = m & ~divisors[0].terms[-1]
            quotient = GradedANF(
                [[64 * w + b for w in range(words) for b in range(64) if int(q[w]) >> b & 1]], words
            )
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
            a, b = (
                GradedANF(
                    [rng.sample(pool, rng.randint(0, min(variables, 5))) for _ in range(rng.randint(0, 40))],
                    words
                )
                for _ in range(2)
            )

            ors = (a.terms[:, None, :] | b.terms[None, :, :]).reshape(-1, words)
            expected = GradedANF.from_arrays(*normalize(ors.copy()))

            masks, offsets = _variable_masks(a.terms, b.terms)
            for product in (
                multiply(a.terms, b.terms),
                _multiply_by_insertion(a.terms, b.terms),
                _multiply_by_sorting(a.terms, b.terms),
                _multiply_dense(a.terms, b.terms, masks, offsets),
                _multiply_mobius(a.terms, b.terms, masks, offsets)
            ):
                assert GradedANF.from_arrays(*product) == expected
                assert np.array_equal(product[1], expected.starts)


@pytest.mark.parametrize(
    ("variables", "degree", "a_count", "b_count"), [(20, 4, 2300, 1000), (100, 3, 6000, 400)]
)
def test_a_product_of_more_pairs_than_a_block_is_the_sum_of_its_blocks(
    variables,
    degree,
    a_count,
    b_count
):
    from FRLab.BooleanLogic.GradedANF import SORT_BLOCK_PAIRS

    # past SORT_BLOCK_PAIRS pairs the ORs are sorted a block of a's rows at a
    # time and the blocks added; the product is the same as sorting them all.
    # Over 20 variables the product, of degree at most 8, has fewer monomials
    # than a block and every block is the same size; over 100 it outgrows
    # one, and the blocks grow with it.
    rng = random.Random(variables)
    words = (variables + 63) // 64

    # a_count + b_count distinct monomials, dealt at random to a and b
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


def test_a_product_over_a_dense_core_and_a_sparse_tail_is_the_product():
    from FRLab.BooleanLogic.GradedANF import DENSE_VARIABLES, SPLIT_FROM_PAIRS

    # each operand is many monomials over 12 variables (the core) and a few
    # over 100 others: too many variables for one vector, so multiply may
    # split f = f1 + f2, g = g1 + g2 and add f1 g1 (in a vector) to the three
    # other products (sorted), which by distributivity is fg
    rng = random.Random(41)
    core, tail = list(range(12)), list(range(12, 112))
    a, b = (
        GradedANF(
            [rng.sample(core, rng.randint(0, 6)) for _ in range(500)]
            + [rng.sample(tail, rng.randint(1, 3)) for _ in range(100)],
            2
        )
        for _ in range(2)
    )
    assert len(a) * len(b) >= SPLIT_FROM_PAIRS
    assert _variable_masks(a.terms, b.terms)[1][-1] > DENSE_VARIABLES

    # the core is the variables in the most monomials, which takes in all 12
    mask = _core(a.terms, b.terms)
    assert all(int(mask[0]) >> v & 1 for v in core)

    ors = (a.terms[:, None, :] | b.terms[None, :, :]).reshape(-1, 2)
    expected = GradedANF.from_arrays(*normalize(ors.copy()))
    for product in (multiply(a.terms, b.terms), _multiply_whole(a.terms, b.terms)):
        assert GradedANF.from_arrays(*product) == expected
        assert np.array_equal(product[1], expected.starts)


@pytest.mark.parametrize("keys", [
    # one word; the keys' positions come from a table
    list(range(30)),
    # 134 variables: up to three words
    list(range(0, 400, 3)),
    # keys far apart: six bits all the same, found by search
    [3, 64, 5000, 2**40, 2**61 + 1, 2**61 + 9],
    # far apart, and many: some share a slot of the table of recent keys
    [2**40 * (i % 7) + 3 * i for i in range(300)],
])
def test_polynomials_over_spaces_of_their_own_combine_as_their_monomials_do(keys):
    # bit i of a row is the variable whose key is space[i]. Renumbering the
    # bits in increasing order keeps degrees and the highest differing bit of
    # two rows, so the graded order survives moving to the union of two spaces
    rng = random.Random(len(keys))

    def spaced(monomials):
        flat = np.array([key for monomial in monomials for key in monomial], np.int64)
        return spaced_from_keys(flat, np.array([len(monomial) for monomial in monomials], np.int64))

    def read(terms, starts, space):
        # the keys increase and each is used; the rows are in the graded order
        assert np.array_equal(space, np.unique(space))
        used = np.bitwise_or.reduce(terms, axis=0) if terms.shape[0] else np.zeros(1, np.uint64)
        assert sum(int(word).bit_count() for word in used) == space.shape[0]
        assert terms.shape[1] == max(1, -(-space.shape[0] // 64))

        ordered, ordered_starts = normalize(terms)
        assert np.array_equal(ordered, terms)
        assert np.array_equal(ordered_starts, starts)

        flat, offsets = keys_of(terms, space)
        return {frozenset(flat[offsets[r]:offsets[r + 1]].tolist()) for r in range(terms.shape[0])}

    # a key repeated within a monomial counts once; a monomial given twice
    # cancels
    assert (
        read(*spaced([[keys[1], keys[1], keys[4]], [keys[4], keys[1]], [keys[2]]]))
        == {frozenset({keys[2]})}
    )

    for _ in range(30):
        # each polynomial over a few of the keys, so the two spaces differ and
        # overlap
        a, b = (
            {frozenset(rng.sample(own, rng.randint(0, min(3, len(own))))) for _ in range(rng.randint(1, 50))}
            for own in (rng.sample(keys, rng.randint(1, min(len(keys), 40))) for _ in range(2))
        )
        product = set()
        for x in a:
            for y in b:
                product ^= {x | y}

        assert read(*spaced(list(a))) == a
        assert read(*spaced_add(*spaced(list(a)), *spaced(list(b)))) == a ^ b
        assert read(*spaced_add(*spaced(list(a)), *spaced(list(a)))) == set()
        assert read(*spaced_multiply(*spaced(list(a)), *spaced(list(b)))) == product


@pytest.mark.parametrize(("variables", "degree"), [(100, 4), (200, 3), (100, 12)])
def test_many_wide_rows_sort_into_the_graded_order(variables, degree):
    from collections import Counter

    from FRLab.BooleanLogic.GradedANF import PACK_ROWS_FROM

    # wide rows of one degree are sorted as one word each, the positions of
    # their variables side by side, when there are enough of them and the
    # positions fit: over 100 variables a position takes 7 bits, so degrees up
    # to 9 are packed and 10 to 12 merge-sorted. Either way the result is the
    # monomials that occur an odd number of times, by (degree, integer)
    rng = random.Random(variables + degree)
    monomials = [rng.sample(range(variables), rng.randint(0, degree)) for _ in range(4000)]
    # given twice they cancel, three times they stay
    monomials += monomials[:500] + monomials[:100]
    counts = Counter(sum(1 << v for v in m) for m in monomials)
    expected = sorted((m for m, times in counts.items() if times % 2), key=lambda m: (m.bit_count(), m))
    assert max(Counter(m.bit_count() for m in expected).values()) >= PACK_ROWS_FROM

    words = -(-variables // 64)
    terms, starts = normalize(np.array([bitset(m, words) for m in monomials]))
    assert [sum(word << (64 * w) for w, word in enumerate(row)) for row in terms.tolist()] == expected
    assert starts.tolist() == [
        sum(m.bit_count() < d for m in expected) for d in range(expected[-1].bit_count() + 2)
    ]


def test_the_kernels_call_one_numba_sort():
    import inspect
    import re
    import sys

    # numba compiles `np.sort`, `np.argsort` and `np.unique` from closures
    # whose symbol names carry a counter of the compiling process, so two
    # kernels cached by different processes can name different sorts of one
    # element type alike, and a process that loads both runs one's sort in
    # the other: `np.unique` on int64 keys returned an argsort's indices that
    # way. The kernels therefore call a single numba sort, `np.sort` of
    # uint64 words (both in `normalize`), and sort anything else in code of
    # their own.
    source = inspect.getsource(sys.modules[GradedANF.__module__])
    calls = re.findall(
        r"np\.(sort|argsort|lexsort|unique|searchsorted|partition|argpartition|median)\(", source
    )
    assert set(calls) == {"sort"}
    assert re.findall(r"np\.sort\((\w+)", source) == ["words", "keys"]


def test_a_few_monomials_join_a_polynomial_over_its_own_space_in_one_call():
    # `spaced_add_rows` and `spaced_multiply_rows` take the other operand as
    # rows whose bit i is the variable with key i, and renumber only those
    # into the polynomial's space. They must give the arrays that converting
    # the rows to a polynomial first does, whether the rows' variables are in
    # the space or not, and when a cancelled monomial takes a variable with it
    rng = random.Random(77)
    for trial in range(120):
        keys = rng.sample(range(70), rng.randint(1, 30))
        monomials = [rng.sample(keys, rng.randint(0, min(3, len(keys)))) for _ in range(rng.randint(1, 40))]
        terms, starts, space = spaced_from_keys(
            np.array([key for m in monomials for key in m], np.int64),
            np.array([len(m) for m in monomials], np.int64)
        )

        # some of the polynomial's own monomials, and some over any variables
        # below 64
        few = (
            [m for m in monomials if all(key < 64 for key in m)][:rng.randint(0, 2)]
            + [rng.sample(range(64), rng.randint(0, 3)) for _ in range(rng.randint(0, 3))]
        )
        if trial % 3 == 0:
            few = few[:1]
        rows = np.array([sum(1 << key for key in set(m)) for m in few], np.uint64).reshape(len(few), 1)
        other = spaced_from_rows(rows)

        for fused, general in ((spaced_add_rows, spaced_add), (spaced_multiply_rows, spaced_multiply)):
            expected = general(terms, starts, space, *other)
            for got, wanted in zip(fused(terms, starts, space, rows), expected, strict=True):
                assert np.array_equal(got, wanted)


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
        a, b = (
            GradedANF([rng.sample(pool, rng.randint(0, 4)) for _ in range(rng.randint(0, 40))], words)
            for _ in range(2)
        )
        ors = (a.terms[:, None, :] | b.terms[None, :, :]).reshape(-1, words)
        expected = GradedANF.from_arrays(*normalize(ors.copy()))

        product = GradedANF.from_arrays(*multiply(a.terms, b.terms))
        assert product == expected
        assert np.array_equal(product.starts, expected.starts)


@pytest.mark.parametrize(("words", "variables", "rows"), [
    # inserted
    (1, 9, 6),
    # sorted
    (3, 150, 60),
    # a vector, one bit per monomial
    (1, 12, 300),
    # truth tables and Möbius transforms
    (1, 20, 2500),
    # by parts: a dense core and a tail
    (3, 150, 400),
])
def test_a_product_does_not_depend_on_the_order_of_its_operands_rows(words, variables, rows):
    # a product on threads multiplies slices of rows grouped by highest
    # variable, which are not in the graded order: every method must form
    # the same product from the rows in any order
    rng = random.Random(variables + rows)
    core = rng.sample(range(variables), min(variables, 14))
    a, b = (
        GradedANF(
            [rng.sample(core, rng.randint(0, 6)) for _ in range(rows)]
            + [rng.sample(range(variables), rng.randint(1, 3)) for _ in range(rows // 8)],
            words
        )
        for _ in range(2)
    )
    expected_terms, expected_starts = multiply(a.terms, b.terms)

    for _ in range(3):
        shuffled_a = a.terms[np.array(rng.sample(range(len(a)), len(a)))]
        shuffled_b = b.terms[np.array(rng.sample(range(len(b)), len(b)))]

        terms, starts = multiply(shuffled_a, shuffled_b)
        assert np.array_equal(terms, expected_terms)
        assert np.array_equal(starts, expected_starts)


def test_rows_are_grouped_by_their_highest_variable_in_the_order_they_had():
    rng = random.Random(77)
    anf = GradedANF([rng.sample(range(150), rng.randint(0, 4)) for _ in range(300)] + [[], [149], [0]], 3)
    rows, offsets = by_highest(anf.terms)

    # slot s holds the monomials whose highest variable is s - 1; slot 0 the
    # constant
    assert offsets.shape[0] == 64 * 3 + 2
    assert offsets[0] == 0
    assert offsets[-1] == len(anf)

    order = {tuple(row): i for i, row in enumerate(anf.terms.tolist())}
    for slot in range(64 * 3 + 1):
        group = rows[offsets[slot]:offsets[slot + 1]].tolist()
        for row in group:
            value = sum(word << (64 * w) for w, word in enumerate(row))
            assert value.bit_length() == slot

        # the graded order within a group is the order the rows came in
        came = [order[tuple(row)] for row in group]
        assert came == sorted(came)


def test_the_pieces_of_a_product_hold_each_pair_once_in_the_chunk_of_its_highest_variable():
    rng = random.Random(5)
    for _ in range(40):
        slots = rng.randint(1, 30)
        a_offsets, b_offsets = (
            np.cumsum([0] + [rng.choice((0, 0, 1, 3, 20)) for _ in range(slots)]) for _ in range(2)
        )
        pieces = pieces_by_highest(a_offsets, b_offsets, rng.choice((1, 7, 50, 10_000))).tolist()
        a_slot, b_slot = (np.repeat(np.arange(slots), np.diff(offsets)) for offsets in (a_offsets, b_offsets))

        # the times each pair is covered, and the chunk that covers it
        covered = np.zeros((a_offsets[-1], b_offsets[-1]), np.int64)
        chunk_of = np.full(covered.shape, -1)
        for chunk, a_low, a_high, b_low, b_high in pieces:
            covered[a_low:a_high, b_low:b_high] += 1
            chunk_of[a_low:a_high, b_low:b_high] = chunk
        assert (covered == 1).all()

        # a product's highest variable is the higher of its factors': chunks
        # take the pairs in runs of it, so a later chunk's are all higher
        highest = np.maximum(a_slot[:, None], b_slot[None, :])
        chunks = [chunk for chunk, *_ in pieces]
        assert chunks == sorted(chunks)
        assert sorted(set(chunks)) == list(range(len(set(chunks))))

        for chunk in range(len(set(chunks)) - 1):
            assert highest[chunk_of == chunk].max() < highest[chunk_of == chunk + 1].min()


@pytest.mark.parametrize(("variables", "degree", "rows"), [
    # highest variables spread over three words
    (150, 3, 120),
    # few variables: many products cancel
    (40, 5, 150),
    # one monomial by many
    (150, 3, 1),
])
def test_a_product_cut_into_sub_products_on_threads_is_the_product(
    variables,
    degree,
    rows,
    monkeypatch
):
    from concurrent.futures import ThreadPoolExecutor

    from FRLab.BooleanLogic import GradedANF as graded

    # (fg) with highest variable in [u, v) is f_[u,v) g_<v + f_<u g_[u,v): the
    # chunks are multiplied apart and each degree's rows laid chunk after
    # chunk. Small pieces, so that small products are cut into many.
    monkeypatch.setattr(graded, "PIECE_PAIRS", 64)
    rng = random.Random(variables + rows)

    with ThreadPoolExecutor(3) as pool:
        for trial in range(12):
            a = GradedANF([rng.sample(range(variables), rng.randint(0, degree)) for _ in range(rows)], 3)
            b = GradedANF([rng.sample(range(variables), rng.randint(0, degree)) for _ in range(120)], 3)
            if trial == 0:
                # every monomial has the same highest variable: one chunk, cut
                # into slices
                a, b = (GradedANF.from_arrays(*multiply_monomial(p.terms, bitset([149], 3))) for p in (a, b))
            if trial == 1:
                b = GradedANF([], 3)

            expected_terms, expected_starts = multiply(a.terms, b.terms)
            terms, starts, used = multiply_on_threads(a.terms, b.terms, pool, 3)
            assert np.array_equal(terms, expected_terms)
            assert np.array_equal(starts, expected_starts)
            assert np.array_equal(used, np.bitwise_or.reduce(expected_terms, axis=0, initial=np.uint64(0)))


def test_every_kernel_releases_the_gil():
    import sys

    from numba.core.dispatcher import Dispatcher

    # operations on different polynomials run at once on a caller's threads,
    # and a product's own sub-products on FRLab's, only while no kernel that
    # Python calls holds the GIL (the helpers inlined into kernels are never
    # called from Python)
    module = sys.modules[GradedANF.__module__]
    kernels = {
        name: value for name, value in vars(module).items()
        if isinstance(value, Dispatcher) and value.targetoptions.get("inline") != "always"
    }
    assert len(kernels) > 40
    assert [name for name, kernel in kernels.items() if not kernel.targetoptions.get("nogil")] == []


@pytest.mark.parametrize("words", [1, 3])
def test_a_product_with_one_monomial_matches_the_general_product(words):
    # multiply_monomial keeps the rows disjoint from the monomial in place and
    # sorts only the rest; it must give exactly what sorting every product gives
    rng = random.Random(words)
    variables = 64 * words
    for _ in range(200):
        # few variables, so that the monomial often meets rows and products
        # cancel
        pool = rng.sample(range(variables), 10)
        poly = GradedANF([rng.sample(pool, rng.randint(0, 4)) for _ in range(rng.randint(0, 60))], words)
        monomial = GradedANF([rng.sample(pool, rng.randint(0, 3))], words)

        expected = GradedANF.from_arrays(*multiply(poly.terms, monomial.terms))
        product = GradedANF.from_arrays(*multiply_monomial(poly.terms, monomial.terms[0]))
        assert product == expected
        assert np.array_equal(product.starts, expected.starts)


def test_assigning_values_in_each_of_a_list_matches_assigning_one_at_a_time():
    rng = random.Random(3)
    polys = [
        GradedANF([rng.sample(range(100), rng.randint(0, 3)) for _ in range(rng.randint(0, 12))], 2)
        for _ in range(20)
    ]
    # a list of polynomials as one array: polynomial i is rows
    # offsets[i]:offsets[i + 1]
    rows = np.concatenate([p.terms for p in polys])
    offsets = np.cumsum([0] + [len(p) for p in polys])

    zeros, ones = bitset(range(0, 100, 7), 2), bitset(range(3, 100, 5), 2)
    out, out_offsets, starts, start_offsets = assign_each(rows, offsets, zeros, ones)

    for i, p in enumerate(polys):
        assigned = GradedANF.from_arrays(
            out[out_offsets[i]:out_offsets[i + 1]],
            starts[start_offsets[i]:start_offsets[i + 1]]
        )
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
