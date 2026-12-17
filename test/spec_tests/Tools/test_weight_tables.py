"""Monomial profiles and root expressions as tables of weights.

`MonomialProfile` and `RootExpression` hold their terms as one array each
(`Tools/RootCounting/WeightTables.py`) and add and multiply them in numba
kernels. These tests state what the arithmetic computes, against the sets of
monomials and of (root, Jordan length) pairs the terms stand for, and that a
profile or expression has one form however it was built. Their use inside
`numba.njit` functions is in `test_numba_profiles.py`.
"""
import itertools
import math
import random

import galois
import numpy as np
import pytest

from FRLab.BooleanLogic import AND, VAR, XOR
from FRLab.BooleanLogic.ChainingGeneration.Templates import arman_template

from FRLab.FeedbackFunctions import CMPR, MPR
from FRLab.FeedbackRegister import FeedbackRegister

from FRLab.Tools.RegisterSynthesis.lfsrSynthesis import berlekamp_massey
from FRLab.Tools.RootCounting.Combinatorics import binsum, choose
from FRLab.Tools.RootCounting.JordanPartition import JP_solve
from FRLab.Tools.RootCounting.JordanSet import JordanSet
from FRLab.Tools.RootCounting.MonomialProfile import MonomialProfile, TermSet
from FRLab.Tools.RootCounting.RootExpression import RootExpression

# ── monomial profiles ────────────────────────────────────────────────────────

def test_a_profile_keeps_only_its_maximal_terms():
    # <7.2> contains <7.1>: both are over block 0, and 1 <= 2 (Proposition 5).
    # <5.1> is over another block, so it shares no monomial with either.
    small = TermSet({0: 7}, {0: 1})
    large = TermSet({0: 7}, {0: 2})
    other = TermSet({1: 5}, {1: 1})
    profile = MonomialProfile([small, large, other])
    assert len(profile) == 2
    assert str(profile) == "<1:1/5> + <0:2/7>"
    assert profile == MonomialProfile([other, large])


def test_terms_over_different_blocks_are_never_merged():
    # <7.7><5.1> does not contain <5.1>: every monomial of the first uses a
    # variable of block 0, and no monomial of the second does.
    both = TermSet({0: 7, 1: 5}, {0: 7, 1: 1})
    one = TermSet({1: 5}, {1: 1})
    assert len(MonomialProfile([both, one])) == 2


def test_sums_and_products_are_those_of_the_sets_of_monomials():
    # A term <e1.w1>...<ek.wk> stands for the monomials using 1 to wi variables
    # of block i, for each of its blocks, and no others. A sum is the union of
    # the two sets (Proposition 4). A product is, term by term, the class whose
    # weights are the sums, capped at the block sizes (Propositions 2 and 3).
    sizes = [2, 3, 2]
    variables = [[(block, i) for i in range(size)] for block, size in enumerate(sizes)]

    def monomials_of_term(counts):
        choices = []
        for block, count in counts.items():
            choices.append([
                frozenset(subset)
                for k in range(1, count + 1)
                for subset in itertools.combinations(variables[block], k)
            ])
        return {frozenset().union(*parts) for parts in itertools.product(*choices)}

    def monomials(profile):
        found = set()
        for term in profile.terms:
            found |= monomials_of_term(term.counts)
        return found

    random.seed(11)
    for _ in range(300):
        profiles = []
        for _ in range(2):
            terms = []
            for _ in range(random.randint(0, 4)):
                blocks = random.sample(range(3), random.randint(0, 3))
                terms.append(TermSet(
                    {b: sizes[b] for b in blocks}, {b: random.randint(1, sizes[b]) for b in blocks}
                ))
            profiles.append(MonomialProfile(terms))
        a, b = profiles

        assert monomials(a + b) == monomials(a) | monomials(b)
        assert (a + b).upper() == len(monomials(a) | monomials(b))

        expected = set()
        for s in a.terms:
            for t in b.terms:
                expected |= monomials_of_term((s * t).counts)
        assert monomials(a * b) == expected
        assert (a * b).upper() == len(expected)


def test_a_profile_has_one_form_however_it_is_built():
    x = MonomialProfile([TermSet({0: 7}, {0: 1})])
    y = MonomialProfile([TermSet({1: 5}, {1: 1})])
    z = MonomialProfile([TermSet({2: 3}, {2: 1})])
    one = MonomialProfile.logical_one()
    zero = MonomialProfile.logical_zero()

    assert x + y == y + x
    assert x * y == y * x
    assert (x + y) + z == x + (y + z)
    assert (x * y) * z == x * (y * z)
    assert x * (y + z) == x * y + x * z
    assert x + x == x
    assert x + zero == x
    assert x * one == x
    assert x * zero == zero
    assert x ^ y == x + y
    assert x & y == x * y
    assert ~x == x + one

    # the weight stops at the size of the block
    assert x * x * x * x * x * x * x * x == MonomialProfile([TermSet({0: 7}, {0: 7})])

    assert hash(x * y + z) == hash(z + y * x)
    assert x != y
    assert x != "x"


def test_from_arrays_gives_the_profile_of_the_rows():
    # columns are blocks 2 and 0, given out of order; -1 marks a block the term
    # leaves out
    profile = MonomialProfile.from_arrays([2, 0], [3, 7], [[1, 2], [-1, 4], [1, 1]])
    expected = MonomialProfile([
        TermSet({0: 7, 2: 3}, {0: 2, 2: 1}),
        TermSet({0: 7}, {0: 4}),
    ])
    assert profile == expected


def test_the_terms_of_a_profile_are_copies():
    profile = MonomialProfile([TermSet({0: 7}, {0: 2})])
    for term in profile.terms:
        term.counts[0] = 7
    assert profile == MonomialProfile([TermSet({0: 7}, {0: 2})])
    assert profile.upper() == binsum(7, 2)


def test_one_block_cannot_have_two_sizes():
    with pytest.raises(ValueError, match="size"):
        MonomialProfile([TermSet({0: 7}, {0: 1}), TermSet({0: 5}, {0: 1})])

    seven = MonomialProfile([TermSet({0: 7}, {0: 1})])
    five = MonomialProfile([TermSet({0: 5}, {0: 1})])
    with pytest.raises(ValueError, match="sizes"):
        seven + five
    with pytest.raises(ValueError, match="sizes"):
        seven * five

    with pytest.raises(ValueError, match="count"):
        MonomialProfile.from_arrays([0], [7], [[-5]])


# ── root expressions ─────────────────────────────────────────────────────────

def test_a_term_gives_up_a_length_that_a_larger_term_records():
    # <3.1> with lengths {1, 2} under <3.2> with length {1}: the roots of
    # <3.1> are among those of <3.2>, which already counts them with length
    # 1, so the smaller term keeps length 2 alone.
    expression = RootExpression({(3,): {JordanSet({3: 1}, {1, 2}), JordanSet({3: 2}, {1})}})
    assert expression == RootExpression({(3,): {JordanSet({3: 1}, {2}), JordanSet({3: 2}, {1})}})
    assert str(expression) == "{\n(3,): <3:2 (1)> + <3:1 (2)>\n}"

    # a term every length of which a larger term records is dropped
    covered = RootExpression({(3,): {JordanSet({3: 1}, {1, 2}), JordanSet({3: 2}, {1, 2, 3})}})
    assert covered == RootExpression({(3,): {JordanSet({3: 2}, {1, 2, 3})}})
    assert len(covered) == 1


def test_a_product_takes_the_jordan_lengths_of_the_tensor_products():
    # J_2 (x) J_3 = J_4 + J_2 in characteristic 2 (Root Multiplicities and
    # Jordan Decomposition, the table of products)
    two = RootExpression({(3,): {JordanSet({3: 1}, {2})}})
    three = RootExpression({(5,): {JordanSet({5: 1}, {3})}})
    product = two * three
    assert product == RootExpression({(3, 5): {JordanSet({3: 1, 5: 1}, {2, 4})}})
    assert {length for length, _ in JP_solve(2, 3, 2)} == {2, 4}


def test_sums_and_products_keep_every_root_with_every_length():
    # A term covers the pairs (v, m): v a weight vector over its fields with
    # 1 <= v <= w on each, m one of its Jordan lengths. A sum covers what
    # either operand covers. A product covers what the products of a term of
    # each cover, a product of terms being `JordanSet.__mul__`: weights added
    # up to the degree, lengths from the Jordan partitions.
    degrees = [2, 3, 4]

    def covered_by_term(term):
        fields = sorted(term.roots)
        vectors = itertools.product(*(range(1, term.roots[field] + 1) for field in fields))
        return {(tuple(fields), vector, length) for vector in vectors for length in term.mults}

    def covered(expression):
        found = set()
        for terms in expression.root_table.values():
            for term in terms:
                found |= covered_by_term(term)
        return found

    random.seed(12)
    for _ in range(300):
        expressions = []
        for _ in range(2):
            table = {}
            for _ in range(random.randint(0, 4)):
                fields = tuple(sorted(random.sample(degrees, random.randint(0, 3))))
                term = JordanSet(
                    {field: random.randint(1, field) for field in fields},
                    set(random.sample(range(1, 5), random.randint(1, 3)))
                )
                if fields not in table:
                    table[fields] = set()
                table[fields].add(term)
            expressions.append(RootExpression(table))
        a, b = expressions

        assert covered(a + b) == covered(a) | covered(b)

        expected = set()
        for s_terms in a.root_table.values():
            for s in s_terms:
                for t_terms in b.root_table.values():
                    for t in t_terms:
                        expected |= covered_by_term(s * t)
        assert covered(a * b) == expected

        # for each length, the terms over one set of fields are pairwise
        # incomparable
        for terms in (a * b).root_table.values():
            for s, t in itertools.permutations(terms, 2):
                if s.mults & t.mults:
                    assert any(s.roots[field] > t.roots[field] for field in s.roots)


def test_an_expression_has_one_form_however_it_is_built():
    x = RootExpression({(7,): {JordanSet({7: 1}, {1})}})
    y = RootExpression({(5,): {JordanSet({5: 1}, {1})}})
    z = RootExpression({(3,): {JordanSet({3: 1}, {1, 2})}})
    one = RootExpression.logical_one()
    zero = RootExpression.logical_zero()

    assert x + y == y + x
    assert x * y == y * x
    assert (x + y) + z == x + (y + z)
    assert (x * y) * z == x * (y * z)
    assert x + x == x
    assert x + zero == x
    assert x * one == x
    assert x * zero == zero
    assert x ^ y == x + y
    assert x & y == x * y
    assert ~x == x + one

    assert hash(x * y + z) == hash(z + y * x)
    assert x != y
    assert x != "x"

    # the field tuple a term is given under is not read: its own fields file it
    assert RootExpression({(): {JordanSet({7: 1}, {1})}}) == x


def test_extend_records_one_length_above_the_terms_that_contain_the_roots():
    # The block's own class <3.1> is contained in <3.2> (weight 1 <= 2), which
    # records lengths up to 2, so it is added with length 3. <5.1> is over
    # another field and does not contain it.
    expression = RootExpression({(3,): {JordanSet({3: 2}, {1, 2})}, (5,): {JordanSet({5: 1}, {4})}})
    extended = expression.extend(JordanSet({3: 1}, {1}))
    assert extended == expression + RootExpression({(3,): {JordanSet({3: 1}, {3})}})

    # A full class holds the root 1, so <5.5> contains the root 1 of a one-bit
    # block, and <5.4> does not.
    full = RootExpression({(5,): {JordanSet({5: 5}, {2})}})
    assert full.extend(JordanSet({}, {1})) == full + RootExpression({(): {JordanSet({}, {3})}})
    partial = RootExpression({(5,): {JordanSet({5: 4}, {2})}})
    assert partial.extend(JordanSet({}, {1})) == partial + RootExpression.logical_one()


def test_consecutive_lengths_given_as_a_range_are_the_same_set():
    # more than 64 lengths: they take several words of the table
    as_range = RootExpression({(): {JordanSet({}, range(1, 200))}})
    as_set = RootExpression({(): {JordanSet({}, set(range(1, 200)))}})
    assert as_range == as_set
    assert as_range.upper() == 199
    assert as_range.root_table[()].pop().mults == set(range(1, 200))


def test_lengths_at_the_edge_of_a_word_give_the_same_expression_either_way():
    # Lengths are held 64 to a word, length m as bit m, so 63 is the last bit
    # of the first word and 64 the first of the second. A term built directly
    # and the same term after arithmetic must be one expression: equal, with
    # equal hashes.
    zero = RootExpression.logical_zero()
    for length in (1, 62, 63, 64, 65, 126, 127, 128, 191, 192):
        built = RootExpression({(3,): {JordanSet({3: 1}, {length})}})
        assert built == built + zero
        assert hash(built) == hash(built + zero)
        assert built.root_table[(3,)].pop().mults == {length}

        up_to = RootExpression({(): {JordanSet({}, range(1, length + 1))}})
        assert up_to == up_to + zero
        assert up_to.upper() == length


def test_the_terms_of_an_expression_are_copies():
    expression = RootExpression({(3,): {JordanSet({3: 1}, {1})}})
    for terms in expression.root_table.values():
        for term in terms:
            term.roots[3] = 3
            term.mults.add(9)

    assert expression == RootExpression({(3,): {JordanSet({3: 1}, {1})}})
    assert expression.upper() == 3


def test_lengths_and_degrees_below_one_are_refused():
    with pytest.raises(ValueError, match="Jordan length"):
        RootExpression({(3,): {JordanSet({3: 1}, {0})}})
    with pytest.raises(ValueError, match="degree"):
        RootExpression({(0,): {JordanSet({0: 1}, {1})}})


# ── counting ─────────────────────────────────────────────────────────────────

def test_binomial_counts_are_exact_for_large_blocks():
    # C(61, 30) has 57 bits, more than a float holds exactly; the count of a
    # class of a 61-bit block must still be the exact integer.
    assert choose(61, 30) == math.comb(61, 30) == 232714176627630544
    # no subset has more elements than the set, or fewer than none
    assert choose(5, 6) == 0
    assert choose(5, -1) == 0
    assert binsum(61, 61) == 2**61 - 1
    assert MonomialProfile([TermSet({0: 61}, {0: 61})]).upper() == 2**61 - 1
    # the full class <127.127> is every nonzero element of GF(2^127)
    assert RootExpression({(127,): {JordanSet({127: 127}, {1})}}).upper() == 2**127 - 1


# ── At scale ─────────────────────────────────────────────────────────────────
#
# The tests above enumerate monomials and roots, which limits them to blocks of
# a few bits and to a handful of terms. These run long programs over blocks of
# up to 127 bits and fields of degree up to 11, with Jordan lengths filling
# several 64-bit words, so that results have more than 16 rows (where the
# kernels' sort changes method) and counts pass 2^64; and they check the bound
# against registers whose sequences are tens of thousands of bits long.

def test_large_profiles_count_and_combine_their_degree_vectors():
    # Over one set S of blocks, a term with weights w allows the monomials whose
    # number of variables d_b in each block b of S satisfies 1 <= d_b <= w_b:
    # its degree vectors are the box below w. A profile allows, over S, the
    # union of its terms' boxes, and C(e_b, d_b) monomials for each vector, so
    # its count is the sum over that union of the products of C(e_b, d_b).
    # Computed here by listing the union, independently of `rectangle_solve`.
    sizes = [127, 61, 5, 3]

    def covered(profile):
        vectors = set()
        for term in profile.terms:
            blocks = tuple(sorted(term.counts))
            for d in itertools.product(*(range(1, term.counts[b] + 1) for b in blocks)):
                vectors.add((blocks, d))
        return vectors

    random.seed(40)
    largest = 0
    biggest = 0

    for _ in range(25):
        # each leaf three terms over two of the blocks (-1 for the block a
        # term leaves out), so that sums build wide antichains
        pool = []
        for _ in range(5):
            blocks = random.sample(range(4), 2)
            rows = [[random.randint(1, 3), random.choice([-1, random.randint(1, 3)])] for _ in range(3)]
            pool.append(MonomialProfile.from_arrays(blocks, [sizes[b] for b in blocks], rows))

        for _ in range(random.randint(6, 10)):
            a, b = random.choice(pool), random.choice(pool)
            if random.random() < 0.6:
                result = a + b
                assert covered(result) == covered(a) | covered(b)
            else:
                result = a * b
                expected = set()
                for s in a.terms:
                    for t in b.terms:
                        expected |= covered(MonomialProfile([s * t]))
                assert covered(result) == expected

            # the count, summed over the degree vectors listed
            count = 0
            for blocks, d in covered(result):
                count += math.prod(math.comb(sizes[b], k) for b, k in zip(blocks, d, strict=True))
            assert result.upper() == count

            largest = max(largest, len(result))
            biggest = max(biggest, count)
            pool.append(result)

    # the programs reach the merge sort of tables of more than 16 rows, and
    # counts past what a 64-bit word holds
    assert largest > 16
    assert biggest > 2**64


def test_large_expressions_cover_what_their_terms_cover():
    # The same statement as test_sums_and_products_keep_every_root_with_every_length,
    # over larger fields and with Jordan lengths up to 150 (three 64-bit
    # words), and for each length the terms recording it pairwise
    # incomparable.
    degrees = [3, 5, 7, 11]

    def covered_by_term(term):
        fields = tuple(sorted(term.roots))
        vectors = itertools.product(*(range(1, term.roots[field] + 1) for field in fields))
        return {(fields, vector, length) for vector in vectors for length in term.mults}

    def covered(expression):
        found = set()
        for terms in expression.root_table.values():
            for term in terms:
                found |= covered_by_term(term)
        return found

    random.seed(41)
    longest = 0

    for _ in range(25):
        pool = []
        for _ in range(5):
            field = random.choice(degrees)
            pool.append(RootExpression({
                (field,): {JordanSet({field: random.randint(1, 2)}, set(random.sample(range(1, 151), 2)))}
            }))

        for _ in range(random.randint(5, 9)):
            a, b = random.choice(pool), random.choice(pool)
            if random.random() < 0.6:
                result = a + b
                assert covered(result) == covered(a) | covered(b)
            else:
                result = a * b
                expected = set()
                for s_terms in a.root_table.values():
                    for s in s_terms:
                        for t_terms in b.root_table.values():
                            for t in t_terms:
                                expected |= covered_by_term(s * t)
                assert covered(result) == expected

            for terms in result.root_table.values():
                for s, t in itertools.permutations(terms, 2):
                    if s.mults & t.mults:
                        assert any(s.roots[field] > t.roots[field] for field in s.roots)
                longest = max([longest] + [max(term.mults) for term in terms])
            pool.append(result)

    assert longest > 128


def test_upper_bounds_the_linear_complexity_of_long_register_sequences():
    # upper() bounds the linear complexity of the sequence an expression
    # describes (Root Expressions and LC Estimation). Measured here by
    # Berlekamp-Massey, which needs twice the complexity in bits: every bit of
    # a 28-bit CMPR, from 141,764 bits, and three output functions of a 23-bit
    # CMPR, the largest bound about 104,000, from twice their bounds.
    random.seed(42)
    np.random.seed(42)
    cmpr = CMPR([
        MPR(size, [int(c) for c in galois.primitive_poly(2, size).coeffs[::-1]]) for size in (13, 7, 5, 3)
    ])
    cmpr.generate_chaining(template=arman_template(max_and=2))
    bounds = [expression.upper() for expression in cmpr.root_expressions()]
    cmpr.compile()

    states = np.array([
        r._state.copy() for r in FeedbackRegister((1 << cmpr.size) - 1, cmpr).run(2 * max(bounds) + 200)
    ])
    for bit, bound in enumerate(bounds):
        assert berlekamp_massey(states[:, bit])[0] <= bound

    random.seed(43)
    np.random.seed(43)
    cmpr = CMPR([
        MPR(size, [int(c) for c in galois.primitive_poly(2, size).coeffs[::-1]]) for size in (11, 7, 5)
    ])
    cmpr.generate_chaining(template=arman_template(max_and=2))
    expressions = cmpr.root_expressions()
    cmpr.compile()

    outputs = [
        [[0, 22], [1, 11, 2]],
        [[0, 1], [5, 12], [3]],
        [[2, 9, 20]],
    ]
    for output in outputs:
        function = XOR(*[AND(*[VAR(b) for b in term]) for term in output])
        bound = function.eval_ANF(expressions).upper()

        states = np.array([
            r._state.copy() for r in FeedbackRegister((1 << cmpr.size) - 1, cmpr).run(2 * bound + 200)
        ])
        sequence = np.zeros(states.shape[0], np.uint8)
        for term in output:
            sequence ^= np.bitwise_and.reduce(states[:, term], axis=1).astype(np.uint8)
        assert berlekamp_massey(sequence)[0] <= bound
